"""可选加分彩蛋：极简潜空间单步动力学预测器（World Model / JEPA 雏形）。

核心思想：
  在共享观测编码器的潜空间里，已知上一帧潜向量 z_{t-1} 和当前动作摘要 a_t，
  训练一个轻量级动力学预测头预测当前帧潜向量：
      z_hat_t = f_psi(z_{t-1}, a_t)
  目标为 stop_grad(z_t)，并在 L2 单位球面上计算预测误差（防表示坍缩）：
      L_wm = || normalize(z_hat_t) - normalize(stop_grad(z_t)) ||^2

优势：
  1. 迫使观测编码器提取“与物理交互动力学相关”的特征（T 块位置、相对推力方向），过滤背景光照/噪声；
  2. 仅作为训练期辅助正则损失（wm_loss_weight 如 0.1），推理时完全不执行，零额外推理延迟！
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LatentStepPredictor(nn.Module):
    """极简潜空间单步前向预测头：f_psi(z_{t-1}, a) -> z_hat_t。"""

    def __init__(
        self,
        latent_dim: int = 128,
        action_dim: int = 2,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Mish(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def compute_loss(
        self,
        z_seq: torch.Tensor,
        action_chunk: torch.Tensor,
    ) -> torch.Tensor:
        """计算潜空间一步动力学预测损失。

        Args:
            z_seq: 观测编码器提取的逐帧潜向量，形状 [B, T_o, latent_dim]（要求 T_o >= 2）。
            action_chunk: 归一化动作块，形状 [B, T_p, action_dim]。
        """
        if z_seq.shape[1] < 2:
            raise ValueError("LatentStepPredictor 需要 obs_horizon >= 2 才能构造相邻帧预测对。")

        z_prev = z_seq[:, -2]              # 上一帧潜向量 z_{t-1}，[B, D]
        z_target = z_seq[:, -1].detach()   # 当前帧潜向量 stop_grad(z_t)，防止表示坍缩！
        act_curr = action_chunk[:, 0]      # 当前执行动作 a_t，[B, action_dim]

        z_pred = self.net(torch.cat([z_prev, act_curr], dim=-1))

        # 在 L2 单位超球面上对齐方向（等价于 BYOL / JEPA 的防坍缩余弦回归损失）
        z_pred_norm = F.normalize(z_pred, dim=-1)
        z_target_norm = F.normalize(z_target, dim=-1)
        return F.mse_loss(z_pred_norm, z_target_norm)
