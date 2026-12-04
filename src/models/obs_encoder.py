"""共享观测编码器（State 模式与 Image 模式统一输出 [B, cond_dim]）。

关键工程细节（面试高频）：
1. Image 模式采用 ResNet18，但必须把全部 BatchNorm2d 替换为 GroupNorm：
   Diffusion Policy 论文证实，BN 的滑动均值/方差与 EMA 权重和闭环推理分布不兼容，
   会导致闭环成功率严重崩塌；GroupNorm 仅按单样本通道分组归一化，彻底消除此问题。
2. Image 模式末层用 SpatialSoftmax 替代 GlobalAvgPool：
   GlobalAvgPool 会把空间坐标信息平均丢掉，而 PushT 需要精确知道蓝点和 T 块在画布上的
   (x, y) 位置；SpatialSoftmax 计算每个通道特征图的期望坐标 (E[x], E[y])，天然保留几何位置！
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.data.pusht_dataset import ObsMode


def replace_bn_with_gn(module: nn.Module, num_groups: int = 16) -> nn.Module:
    """递归将网络中的所有 BatchNorm2d 替换为 GroupNorm。"""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            channels = child.num_features
            # 确保分组数能整除通道数
            groups = min(num_groups, channels)
            while channels % groups != 0 and groups > 1:
                groups -= 1
            setattr(module, name, nn.GroupNorm(num_groups=groups, num_channels=channels))
        else:
            replace_bn_with_gn(child, num_groups=num_groups)
    return module


class SpatialSoftmax(nn.Module):
    """空间 Softmax：把 [B, C, H, W] 特征图压缩为 [B, 2*C] 的 2D 关键点期望坐标。"""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        # 注册为非训练 buffer，自动跟随 .to(device)
        self.register_buffer("pos_x", pos_x.reshape(1, 1, height * width))
        self.register_buffer("pos_y", pos_y.reshape(1, 1, height * width))

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature_map.shape
        # 在每个通道的 H*W 空间维度上做 softmax 得到注意力权重
        attn = torch.softmax(feature_map.reshape(b, c, h * w), dim=-1)
        expected_x = torch.sum(attn * self.pos_x, dim=-1)  # [B, C]
        expected_y = torch.sum(attn * self.pos_y, dim=-1)  # [B, C]
        return torch.cat([expected_x, expected_y], dim=-1)  # [B, 2*C]


class StateObsEncoder(nn.Module):
    """低维状态观测编码器：将单帧 5 维状态编码为逐帧潜向量，并拼成条件向量。"""

    def __init__(
        self,
        state_dim: int = 5,
        obs_horizon: int = 2,
        frame_latent_dim: int = 128,
        cond_dim: int = 256,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.frame_latent_dim = frame_latent_dim
        self.cond_dim = cond_dim

        # 逐帧编码器（保留单帧潜表示 z_t，供可选世界模型潜空间预测器使用）
        self.frame_mlp = nn.Sequential(
            nn.Linear(state_dim, frame_latent_dim),
            nn.LayerNorm(frame_latent_dim),
            nn.Mish(),
            nn.Linear(frame_latent_dim, frame_latent_dim),
            nn.LayerNorm(frame_latent_dim),
            nn.Mish(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(frame_latent_dim * obs_horizon, cond_dim),
            nn.Mish(),
        )

    def encode_frames(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """返回逐帧潜向量 [B, T_o, frame_latent_dim]。"""
        obs = obs_dict["obs"]  # [B, T_o, 5]
        return self.frame_mlp(obs)

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        z_seq = self.encode_frames(obs_dict)  # [B, T_o, D_f]
        return self.cond_proj(z_seq.flatten(start_dim=1))  # [B, cond_dim]


class ImageObsEncoder(nn.Module):
    """视觉观测编码器：ResNet18(GroupNorm) + SpatialSoftmax + 本体位置 agent_pos。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        agent_pos_dim: int = 2,
        image_size: int = 96,
        frame_latent_dim: int = 128,
        cond_dim: int = 256,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.frame_latent_dim = frame_latent_dim
        self.cond_dim = cond_dim

        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet18(weights=weights)
        # 去掉 avgpool 与 fc，保留空间特征图；并将所有 BatchNorm2d 换成 GroupNorm
        backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.backbone = replace_bn_with_gn(backbone, num_groups=16)

        # 96x96 经 ResNet18 32 倍下采样后特征图尺寸为 3x3，通道数 512
        feat_hw = max(1, image_size // 32)
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw)
        # 512 通道 -> 1024 维 (x, y) 关键点坐标 -> 压缩到视觉潜向量
        self.frame_head = nn.Sequential(
            nn.Linear(512 * 2 + agent_pos_dim, frame_latent_dim),
            nn.LayerNorm(frame_latent_dim),
            nn.Mish(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(frame_latent_dim * obs_horizon, cond_dim),
            nn.Mish(),
        )

    def encode_frames(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """返回逐帧视觉+本体融合潜向量 [B, T_o, frame_latent_dim]。"""
        img = obs_dict["image"]          # [B, T_o, 3, H, W]
        agent_pos = obs_dict["agent_pos"]  # [B, T_o, 2]
        b, t, c, h, w = img.shape

        feat_map = self.backbone(img.reshape(b * t, c, h, w))        # [B*T_o, 512, 3, 3]
        keypoints = self.spatial_softmax(feat_map).reshape(b, t, -1)  # [B, T_o, 1024]
        fused = torch.cat([keypoints, agent_pos], dim=-1)             # [B, T_o, 1026]
        return self.frame_head(fused)                                 # [B, T_o, D_f]

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        z_seq = self.encode_frames(obs_dict)
        return self.cond_proj(z_seq.flatten(start_dim=1))  # [B, cond_dim]


def build_obs_encoder(
    obs_mode: ObsMode,
    obs_horizon: int = 2,
    frame_latent_dim: int = 128,
    cond_dim: int = 256,
    pretrained_vision: bool = False,
) -> StateObsEncoder | ImageObsEncoder:
    """工厂函数：按 obs_mode 构造对应观测编码器。"""
    if obs_mode == "state":
        return StateObsEncoder(
            state_dim=5,
            obs_horizon=obs_horizon,
            frame_latent_dim=frame_latent_dim,
            cond_dim=cond_dim,
        )
    if obs_mode == "image":
        return ImageObsEncoder(
            obs_horizon=obs_horizon,
            agent_pos_dim=2,
            image_size=96,
            frame_latent_dim=frame_latent_dim,
            cond_dim=cond_dim,
            pretrained=pretrained_vision,
        )
    raise ValueError(f"不支持的 obs_mode: {obs_mode}")
