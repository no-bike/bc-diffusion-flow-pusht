"""策略工厂与导出：一键切换 bc / diffusion / flow，支持审查对照开关。"""

from __future__ import annotations

from typing import Literal, Tuple

from src.data.pusht_dataset import ObsMode
from src.models import ConditionalUnet1D, build_obs_encoder
from src.policies.base import BasePolicy
from src.policies.bc import BCPolicy
from src.policies.diffusion import DiffusionPolicy
from src.policies.flow_matching import FlowMatchingPolicy
from src.world_model import WMAlignment

PolicyType = Literal["bc", "diffusion", "flow"]


def build_policy(
    policy_type: PolicyType,
    obs_mode: ObsMode = "state",
    obs_horizon: int = 2,
    pred_horizon: int = 16,
    action_dim: int = 2,
    frame_latent_dim: int = 128,
    cond_dim: int = 256,
    down_dims: Tuple[int, int, int] = (128, 256, 512),
    pretrained_vision: bool = False,
    use_bn: bool = False,
    high_res_feat: bool = False,
    use_world_model: bool = False,
    wm_loss_weight: float = 0.1,
    wm_alignment: WMAlignment = "causal",
    num_train_steps: int = 100,
    time_scale: float = 100.0,
    clip_sample: bool = True,
) -> BasePolicy:
    """用完全一致的编码器与 1D-UNet 骨干构建指定范式的策略。"""
    obs_encoder = build_obs_encoder(
        obs_mode=obs_mode,
        obs_horizon=obs_horizon,
        frame_latent_dim=frame_latent_dim,
        cond_dim=cond_dim,
        pretrained_vision=pretrained_vision,
        use_bn=use_bn,
        high_res_feat=high_res_feat,
    )
    backbone = ConditionalUnet1D(
        action_dim=action_dim,
        global_cond_dim=cond_dim,
        down_dims=down_dims,
    )
    common_kwargs = dict(
        obs_encoder=obs_encoder,
        backbone=backbone,
        pred_horizon=pred_horizon,
        action_dim=action_dim,
        use_world_model=use_world_model,
        wm_loss_weight=wm_loss_weight,
        wm_alignment=wm_alignment,
    )

    if policy_type == "bc":
        return BCPolicy(**common_kwargs)
    if policy_type == "diffusion":
        return DiffusionPolicy(
            **common_kwargs,
            num_train_steps=num_train_steps,
            clip_sample=clip_sample,
        )
    if policy_type == "flow":
        return FlowMatchingPolicy(**common_kwargs, time_scale=time_scale)
    raise ValueError(f"不支持的 policy_type: {policy_type}")


__all__ = [
    "BasePolicy",
    "BCPolicy",
    "DiffusionPolicy",
    "FlowMatchingPolicy",
    "PolicyType",
    "build_policy",
]
