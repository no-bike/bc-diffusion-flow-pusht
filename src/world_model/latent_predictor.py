"""可选加分彩蛋：极简潜空间单步前向动力学预测器（World Model / JEPA 雏形）。

严格因果对齐（alignment="causal"，默认）：
  在 PushT 中，动作 a_t 是专家看到状态 s_t 之后执行的指令，它驱动物理环境从 s_t 转移到 s_{t+1}。
  因此真正的单步前向预测必须是：
      z_hat_{t+1} = f_psi(z_t, a_t)
  目标为 stop_grad(z_{t+1})，在 L2 单位超球面上计算预测误差防止表示坍缩：
      L_wm = || normalize(z_hat_{t+1}) - normalize(stop_grad(z_{t+1})) ||^2

注：保留 alignment="legacy_buggy"（即用 (z_{t-1}, a_t) -> z_t）仅用于审查诊断实验，
    定量验证错位动作如何通过信息泄漏走捷径。
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

WMAlignment = Literal["causal", "legacy_buggy"]


class LatentStepPredictor(nn.Module):
    """极简潜空间单步前向预测头：f_psi(z_t, a_t) -> z_hat_{t+1}。"""

    def __init__(
        self,
        latent_dim: int = 128,
        action_dim: int = 2,
        hidden_dim: int = 256,
        alignment: WMAlignment = "causal",
    ) -> None:
        super().__init__()
        if alignment not in ("causal", "legacy_buggy"):
            raise ValueError(f"不支持的 alignment: {alignment}")
        self.alignment: WMAlignment = alignment
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def predict_next_latent(self, z_curr: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """由当前潜向量 z 与动作 a 预测下一帧潜向量。"""
        return self.net(torch.cat([z_curr, action], dim=-1))

    def compute_loss(
        self,
        z_seq: torch.Tensor,
        action_chunk: torch.Tensor,
        z_next: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算潜空间一步动力学预测损失。

        Args:
            z_seq: 观测编码器提取的逐帧潜向量，形状 [B, T_o, latent_dim]，末帧 z_seq[:, -1] 为 z_t。
            action_chunk: 归一化动作块，形状 [B, T_p, action_dim]，首步 action_chunk[:, 0] 为 a_t。
            z_next: 真实下一步观测 s_{t+1} 的潜向量 [B, latent_dim]（causal 模式必需）。
        """
        act_curr = action_chunk[:, 0]  # a_t，驱动 s_t -> s_{t+1}

        if self.alignment == "causal":
            if z_next is None:
                raise ValueError(
                    "causal 前向预测模式必须提供真实下一步潜向量 z_next（请在 Dataset 开启 return_next_obs=True）。"
                )
            z_in = z_seq[:, -1]        # 当前帧潜向量 z_t
            z_target = z_next.detach() # 真实下一帧潜向量 stop_grad(z_{t+1})
        else:
            # 仅用于诊断对照：旧错位版本 (z_{t-1}, a_t) -> z_t
            if z_seq.shape[1] < 2:
                raise ValueError("legacy_buggy 诊断模式需要 obs_horizon >= 2。")
            z_in = z_seq[:, -2]
            z_target = z_seq[:, -1].detach()

        z_pred = self.predict_next_latent(z_in, act_curr)

        z_pred_norm = F.normalize(z_pred, dim=-1)
        z_target_norm = F.normalize(z_target, dim=-1)
        return F.mse_loss(z_pred_norm, z_target_norm)
