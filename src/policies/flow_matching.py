"""范式 3：Flow Matching Policy（纯 PyTorch 极简实现 Conditional Flow Matching / Rectified Flow）。

与项目一 pi0 / pi0.5 动作专家一脉相承的核心数学（仅 4 行训练 + 5 行采样，面试必背！）：
1. 线性传输路径（时间 t ∈ [0, 1]：t=0 为纯高斯噪声 x_0，t=1 为目标真实动作 x_1）：
       x_t = (1 - t) * x_0 + t * x_1
2. 目标条件速度场（沿直线匀速前进，速度恒定为终点减起点）：
       u_t = d(x_t)/dt = x_1 - x_0
3. 训练损失（速度场回归）：
       L_fm = E_{t, x_0, x_1} [ || v_theta(x_t, t, obs_cond) - (x_1 - x_0) ||^2 ]
4. ODE 推理采样（从 t=0 积到 t=1，步长 dt = 1 / N）：
   - Euler 一阶法：x <- x + dt * v_theta(x, t, obs_cond)
   - Midpoint 二阶法（RK2）：先探半步再算中点速度，低步数下更准！

为什么 Flow Matching 在 3~10 步就能打赢 100 步 Diffusion？
  因为扩散 SDE/PF-ODE 的传输轨迹是弯曲的，低步数离散化误差大；
  而 Conditional Flow Matching 显式拉直了噪声到数据的传输路径（近似直线），
  沿直线用大步长 Euler 积分几乎没有曲率误差！
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

import torch
import torch.nn.functional as F

from src.policies.base import BasePolicy

ODESolver = Literal["euler", "midpoint"]


class FlowMatchingPolicy(BasePolicy):
    """纯 PyTorch 手写 Conditional Flow Matching Policy，支持 Euler / Midpoint ODE 采样。"""

    def __init__(
        self,
        *args,
        default_solver: ODESolver = "euler",
        default_inference_steps: int = 10,
        time_scale: float = 100.0,
        **kwargs,
    ) -> None:
        """
        Args:
            default_solver: 默认 ODE 求解器 ("euler" 或 "midpoint")。
            default_inference_steps: 默认推理步数（NFE），如 10 或 5。
            time_scale: 送入 SinusoidalPosEmb 前对 t ∈ [0, 1] 的缩放倍率（默认 100.0，
                        对齐 Diffusion 的 [0, 100] 频率尺度，避免 t ∈ [0, 1] 正弦编码过于接近）。
        """
        super().__init__(*args, **kwargs)
        self.default_solver: ODESolver = default_solver
        self.default_inference_steps = default_inference_steps
        self.time_scale = time_scale

    def _predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        """调用共享 1D-UNet 预测速度场 v_theta(x_t, t, obs_cond)。"""
        return self.backbone(x_t, t * self.time_scale, obs_cond)

    def compute_action_loss(
        self,
        action_gt: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Flow Matching 训练核心（仅 6 行！）：线性插值 + 速度场 MSE。"""
        batch_size = action_gt.shape[0]
        device = action_gt.device

        # 1) x_0 为纯高斯噪声起点，x_1 为真实专家动作终点
        x_0 = torch.randn_like(action_gt)
        x_1 = action_gt
        # 2) 均匀采样连续时间 t ∈ [0, 1]
        t = torch.rand((batch_size,), device=device)
        t_view = t.view(-1, 1, 1)
        # 3) 线性插值构造中间态 x_t，目标速度场为 u_t = x_1 - x_0
        x_t = (1.0 - t_view) * x_0 + t_view * x_1
        target_v = x_1 - x_0
        # 4) 预测速度场并算 MSE
        pred_v = self._predict_velocity(x_t, t, obs_cond)
        return F.mse_loss(pred_v, target_v)

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
        solver: Optional[ODESolver] = None,
    ) -> torch.Tensor:
        """从纯高斯噪声 x(0) ~ N(0, I) 沿速度场积分到 t = 1，还原动作块。"""
        obs_cond = self.encode_obs(obs_dict)
        b = obs_cond.shape[0]
        device = obs_cond.device

        steps = max(1, num_inference_steps or self.default_inference_steps)
        use_solver = solver or self.default_solver
        dt = 1.0 / steps

        x = torch.randn((b, self.pred_horizon, self.action_dim), device=device)

        if use_solver == "euler":
            for i in range(steps):
                t = torch.full((b,), i * dt, device=device)
                v = self._predict_velocity(x, t, obs_cond)
                x = x + dt * v
            return x

        if use_solver == "midpoint":
            # 二阶 Runge-Kutta (RK2) 中点法：每步调用 2 次网络（注意统计 NFE 时为 2 * steps）
            for i in range(steps):
                t = torch.full((b,), i * dt, device=device)
                t_mid = torch.full((b,), (i + 0.5) * dt, device=device)
                v1 = self._predict_velocity(x, t, obs_cond)
                x_mid = x + 0.5 * dt * v1
                v_mid = self._predict_velocity(x_mid, t_mid, obs_cond)
                x = x + dt * v_mid
            return x

        raise ValueError(f"不支持的 Flow Matching 求解器: {use_solver}")
