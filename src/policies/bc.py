"""范式 1：Behavioral Cloning（BC，MSE 直接回归基线）。

核心特点：
  - 使用与 Diffusion / Flow Matching 完全相同的 obs_encoder + ConditionalUnet1D 骨架；
  - 向 UNet 输入全零占位轨迹与固定时间步 t = 0，一步前向直接输出整段动作块；
  - 推理极快（NFE = 1），但在多模态动作分布（如从左侧绕推 vs 从右侧绕推）下，
    MSE 最小化的理论最优解是条件期望 E[a | o]，会导致“多模态均值坍缩”——撞向中心死区！
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F

from src.policies.base import BasePolicy


class BCPolicy(BasePolicy):
    """基于 MSE 直接回归动作块的模仿学习基线策略。"""

    def _forward_regression(self, obs_cond: torch.Tensor) -> torch.Tensor:
        batch_size = obs_cond.shape[0]
        device = obs_cond.device
        dtype = obs_cond.dtype

        dummy_action = torch.zeros(
            (batch_size, self.pred_horizon, self.action_dim),
            device=device,
            dtype=dtype,
        )
        zero_t = torch.zeros((batch_size,), device=device, dtype=torch.float32)
        return self.backbone(dummy_action, zero_t, obs_cond)

    def compute_action_loss(
        self,
        action_gt: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        pred_action = self._forward_regression(obs_cond)
        return F.mse_loss(pred_action, action_gt)

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """单步确定性前向（忽略 num_inference_steps，NFE 恒为 1）。"""
        del num_inference_steps
        obs_cond = self.encode_obs(obs_dict)
        return self._forward_regression(obs_cond)
