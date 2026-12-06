"""共享观测编码器（State 模式与 Image 模式统一输出 [B, cond_dim]）。

支持审查对照开关：
- use_bn=False（默认 GroupNorm） vs use_bn=True（保留 ResNet18 原生 BatchNorm2d，用于亮度/EMA 对照）
- high_res_feat=False（默认 96x96 -> 3x3 特征图） vs high_res_feat=True（将 layer4 stride 改为 1，
  输出 6x6 特征图，每格对应 16px 而非 32px，用于分辨率对照）
- encode_single_frame()：供严格因果对齐的世界模型单步前向预测 (z_t, a_t) -> z_{t+1} 使用
- extract_spatial_keypoints()：导出 512 通道 SpatialSoftmax 2D 关键点坐标，用于 cutout 诊断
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
            groups = min(num_groups, channels)
            while channels % groups != 0 and groups > 1:
                groups -= 1
            setattr(module, name, nn.GroupNorm(num_groups=groups, num_channels=channels))
        else:
            replace_bn_with_gn(child, num_groups=num_groups)
    return module


def _set_layer4_stride_one(resnet: nn.Module) -> None:
    """将 ResNet18 layer4[0] 的下采样步幅从 2 改为 1，使 96x96 输入输出 6x6 特征图。"""
    block0 = resnet.layer4[0]  # type: ignore[index]
    block0.conv1.stride = (1, 1)
    if block0.downsample is not None:
        block0.downsample[0].stride = (1, 1)


class SpatialSoftmax(nn.Module):
    """空间 Softmax：把 [B, C, H, W] 特征图压缩为 [B, 2*C] 的 2D 关键点期望坐标。"""

    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        self.height = height
        self.width = width
        pos_y, pos_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height),
            torch.linspace(-1.0, 1.0, width),
            indexing="ij",
        )
        self.register_buffer("pos_x", pos_x.reshape(1, 1, height * width))
        self.register_buffer("pos_y", pos_y.reshape(1, 1, height * width))

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feature_map.shape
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

    def encode_next_frame(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """编码真实下一步观测 next_obs [B, 1, 5] -> [B, frame_latent_dim]。"""
        next_obs = batch["next_obs"]
        if next_obs.ndim == 3:
            next_obs = next_obs[:, 0]
        return self.frame_mlp(next_obs)

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        z_seq = self.encode_frames(obs_dict)
        return self.cond_proj(z_seq.flatten(start_dim=1))


class ImageObsEncoder(nn.Module):
    """视觉观测编码器：ResNet18(GroupNorm/BN) + SpatialSoftmax(3x3 或 6x6) + 本体位置 agent_pos。"""

    def __init__(
        self,
        obs_horizon: int = 2,
        agent_pos_dim: int = 2,
        image_size: int = 96,
        frame_latent_dim: int = 128,
        cond_dim: int = 256,
        pretrained: bool = False,
        use_bn: bool = False,
        high_res_feat: bool = False,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.frame_latent_dim = frame_latent_dim
        self.cond_dim = cond_dim
        self.use_bn = use_bn
        self.high_res_feat = high_res_feat

        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet18(weights=weights)
        if high_res_feat:
            _set_layer4_stride_one(resnet)
        backbone = nn.Sequential(*list(resnet.children())[:-2])
        self.backbone = backbone if use_bn else replace_bn_with_gn(backbone, num_groups=16)

        # 96x96 经 ResNet18：默认 32x 下采样 -> 3x3；high_res_feat=True 为 16x 下采样 -> 6x6
        stride_factor = 16 if high_res_feat else 32
        feat_hw = max(1, image_size // stride_factor)
        self.feat_hw = feat_hw
        self.spatial_softmax = SpatialSoftmax(feat_hw, feat_hw)

        self.frame_head = nn.Sequential(
            nn.Linear(512 * 2 + agent_pos_dim, frame_latent_dim),
            nn.LayerNorm(frame_latent_dim),
            nn.Mish(),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(frame_latent_dim * obs_horizon, cond_dim),
            nn.Mish(),
        )

    def extract_spatial_keypoints(self, img_bchw: torch.Tensor) -> torch.Tensor:
        """提取单批图像 [N, 3, H, W] 的 512 通道 SpatialSoftmax 关键点坐标，返回 [N, 512, 2] in [-1, 1]。"""
        feat_map = self.backbone(img_bchw)
        kp = self.spatial_softmax(feat_map)  # [N, 1024] = [x_0..x_511, y_0..y_511]
        c = kp.shape[-1] // 2
        return torch.stack([kp[:, :c], kp[:, c:]], dim=-1)  # [N, 512, 2]

    def _encode_img_pos(self, img: torch.Tensor, agent_pos: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = img.shape
        feat_map = self.backbone(img.reshape(b * t, c, h, w))
        keypoints = self.spatial_softmax(feat_map).reshape(b, t, -1)  # [B, T, 1024]
        fused = torch.cat([keypoints, agent_pos], dim=-1)             # [B, T, 1026]
        return self.frame_head(fused)                                 # [B, T, D_f]

    def encode_frames(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """返回逐帧视觉+本体融合潜向量 [B, T_o, frame_latent_dim]。"""
        return self._encode_img_pos(obs_dict["image"], obs_dict["agent_pos"])

    def encode_next_frame(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """编码真实下一步观测 next_image [B, 1, 3, H, W] + next_agent_pos [B, 1, 2] -> [B, D_f]。"""
        z_next = self._encode_img_pos(batch["next_image"], batch["next_agent_pos"])
        return z_next[:, 0]

    def forward(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        z_seq = self.encode_frames(obs_dict)
        return self.cond_proj(z_seq.flatten(start_dim=1))


def build_obs_encoder(
    obs_mode: ObsMode,
    obs_horizon: int = 2,
    frame_latent_dim: int = 128,
    cond_dim: int = 256,
    pretrained_vision: bool = False,
    use_bn: bool = False,
    high_res_feat: bool = False,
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
            use_bn=use_bn,
            high_res_feat=high_res_feat,
        )
    raise ValueError(f"不支持的 obs_mode: {obs_mode}")
