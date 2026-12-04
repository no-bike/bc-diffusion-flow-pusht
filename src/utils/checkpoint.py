"""统一 Checkpoint 保存与加载（同时打包 EMA 权重、归一化统计量与模型超参）。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import torch

from src.data.normalizer import MinMaxNormalizer
from src.policies import BasePolicy, build_policy


def save_checkpoint(
    save_path: str | Path,
    policy: BasePolicy,
    ema_policy: BasePolicy,
    normalizers: Dict[str, MinMaxNormalizer],
    config: Dict[str, Any],
    step: int,
    metrics: Dict[str, Any] | None = None,
) -> Path:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "config": config,
        "policy_state_dict": policy.state_dict(),
        "ema_state_dict": ema_policy.state_dict(),
        "normalizers": {k: v.state_dict() for k, v in normalizers.items()},
        "metrics": metrics or {},
    }
    torch.save(payload, path)
    return path


def load_checkpoint(
    ckpt_path: str | Path,
    device: str | torch.device = "cpu",
    use_ema: bool = True,
) -> Tuple[BasePolicy, Dict[str, MinMaxNormalizer], Dict[str, Any]]:
    """一键恢复策略模型（默认加载 EMA 权重）、归一化器字典和训练配置。"""
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    cfg = ckpt["config"]

    policy = build_policy(
        policy_type=cfg["policy_type"],
        obs_mode=cfg["obs_mode"],
        obs_horizon=cfg["obs_horizon"],
        pred_horizon=cfg["pred_horizon"],
        action_dim=cfg.get("action_dim", 2),
        frame_latent_dim=cfg.get("frame_latent_dim", 128),
        cond_dim=cfg.get("cond_dim", 256),
        down_dims=tuple(cfg.get("down_dims", (128, 256, 512))),
        pretrained_vision=False,
        use_world_model=cfg.get("use_world_model", False),
        wm_loss_weight=cfg.get("wm_loss_weight", 0.1),
        num_train_steps=cfg.get("num_train_steps", 100),
    )

    state_key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "policy_state_dict"
    policy.load_state_dict(ckpt[state_key])
    policy.to(device).eval()

    normalizers: Dict[str, MinMaxNormalizer] = {}
    for k, state in ckpt["normalizers"].items():
        normalizers[k] = MinMaxNormalizer().load_state_dict(state)

    return policy, normalizers, cfg
