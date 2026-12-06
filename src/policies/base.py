"""三大动作生成策略的统一抽象基类（锁死同骨架，确保公平对比）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.obs_encoder import ImageObsEncoder, StateObsEncoder
from src.models.unet1d import ConditionalUnet1D
from src.world_model.latent_predictor import LatentStepPredictor, WMAlignment


class BasePolicy(nn.Module, ABC):
    """BC / Diffusion / Flow Matching 的共同基类。"""

    def __init__(
        self,
        obs_encoder: StateObsEncoder | ImageObsEncoder,
        backbone: ConditionalUnet1D,
        pred_horizon: int = 16,
        action_dim: int = 2,
        use_world_model: bool = False,
        wm_loss_weight: float = 0.1,
        wm_alignment: WMAlignment = "causal",
    ) -> None:
        super().__init__()
        self.obs_encoder = obs_encoder
        self.backbone = backbone
        self.pred_horizon = pred_horizon
        self.action_dim = action_dim
        self.use_world_model = use_world_model
        self.wm_loss_weight = wm_loss_weight
        self.wm_alignment: WMAlignment = wm_alignment

        self.world_model: Optional[LatentStepPredictor] = None
        if use_world_model:
            self.world_model = LatentStepPredictor(
                latent_dim=obs_encoder.frame_latent_dim,
                action_dim=action_dim,
                alignment=wm_alignment,
            )

    def encode_obs(self, obs_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """将观测字典编码为全局条件向量 [B, cond_dim]。"""
        return self.obs_encoder(obs_dict)

    @abstractmethod
    def compute_action_loss(
        self,
        action_gt: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        """子类各自实现的核心动作生成损失。"""
        ...

    def compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """统一训练入口：计算主动作损失 +（可选）严格因果对齐的世界模型潜空间预测辅助损失。"""
        action_gt = batch["action"]  # [B, T_p, action_dim]
        z_seq = self.obs_encoder.encode_frames(batch)  # [B, T_o, D_f]
        obs_cond = self.obs_encoder.cond_proj(z_seq.flatten(start_dim=1))  # [B, cond_dim]

        action_loss = self.compute_action_loss(action_gt, obs_cond)
        total_loss = action_loss
        metrics: Dict[str, float] = {"action_loss": float(action_loss.item())}

        if self.world_model is not None and self.wm_loss_weight > 0.0:
            z_next = None
            if self.world_model.alignment == "causal":
                # 目标分支不反传梯度，用 no_grad 省显存并防止表示坍缩
                with torch.no_grad():
                    z_next = self.obs_encoder.encode_next_frame(batch)
            wm_loss = self.world_model.compute_loss(z_seq, action_gt, z_next=z_next)
            total_loss = total_loss + self.wm_loss_weight * wm_loss
            metrics["wm_loss"] = float(wm_loss.item())

        metrics["total_loss"] = float(total_loss.item())
        return total_loss, metrics

    @abstractmethod
    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """根据观测窗口生成归一化空间的动作块 [B, T_p, action_dim]。"""
        ...

    def count_parameters(self, include_world_model: bool = False) -> int:
        """统计可训练参数量。"""
        total = sum(p.numel() for p in self.obs_encoder.parameters()) + sum(
            p.numel() for p in self.backbone.parameters()
        )
        if include_world_model and self.world_model is not None:
            total += sum(p.numel() for p in self.world_model.parameters())
        return total
