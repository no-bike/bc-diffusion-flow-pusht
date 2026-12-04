"""范式 2：Diffusion Policy（纯 PyTorch 极简实现 DDPM 训练 + DDPM/DDIM 双采样器）。

核心数学公式（面试手撕核心，与下方代码逐行对应）：
1. 前向加噪（闭式一步到位）：
       x_k = sqrt(alpha_bar_k) * x_0 + sqrt(1 - alpha_bar_k) * eps,   eps ~ N(0, I)
2. 训练目标（噪声预测 epsilon-prediction）：
       L_diff = E_{k, eps} [ || eps - eps_theta(x_k, k, obs_cond) ||^2 ]
3. DDPM 反向去噪（随机采样，需走完 K 步）：
       mean = (1 / sqrt(alpha_k)) * (x_k - (beta_k / sqrt(1 - alpha_bar_k)) * eps_pred)
       x_{k-1} = mean + sqrt(posterior_var_k) * z   （k > 0 时加噪声，k = 0 时不加）
4. DDIM 加速去噪（确定性跳步 eta = 0，支持 100 / 20 / 10 / 5 / 3 步）：
       x0_hat  = clamp((x_k - sqrt(1 - alpha_bar_k) * eps_pred) / sqrt(alpha_bar_k), -1, 1)
       x_prev  = sqrt(alpha_bar_prev) * x0_hat + sqrt(1 - alpha_bar_prev) * eps_pred
"""

from __future__ import annotations

import math
from typing import Dict, Literal, Optional

import torch
import torch.nn.functional as F

from src.policies.base import BasePolicy

DiffusionSampler = Literal["ddpm", "ddim"]


def make_cosine_beta_schedule(num_train_steps: int = 100, s: float = 0.008) -> torch.Tensor:
    """Nichol & Dhariwal (2021) 余弦噪声调度：在动作生成任务中比线性调度更平滑稳定。"""
    steps = num_train_steps + 1
    t = torch.linspace(0, num_train_steps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((t / num_train_steps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clamp(betas, min=1e-4, max=0.999).float()


class DiffusionPolicy(BasePolicy):
    """纯 PyTorch 手写 Diffusion Policy，支持 DDPM（全步）与 DDIM（任意步数跳步加速）。"""

    def __init__(
        self,
        *args,
        num_train_steps: int = 100,
        default_sampler: DiffusionSampler = "ddim",
        default_inference_steps: int = 20,
        clip_sample: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.num_train_steps = num_train_steps
        self.default_sampler: DiffusionSampler = default_sampler
        self.default_inference_steps = default_inference_steps
        self.clip_sample = clip_sample

        # 预计算扩散调度常数表并注册为 buffer（自动跟随 .to(device) 且存入 state_dict）
        betas = make_cosine_beta_schedule(num_train_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

        # DDPM 后验方差：\tilde{\beta}_k = \beta_k * (1 - \bar{\alpha}_{k-1}) / (1 - \bar{\alpha}_k)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("posterior_variance", posterior_variance)

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """前向加噪过程：一步将干净动作 x_0 加噪到时间步 k。"""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ab = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_one_minus_ab = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        return sqrt_ab * x_start + sqrt_one_minus_ab * noise

    def compute_action_loss(
        self,
        action_gt: torch.Tensor,
        obs_cond: torch.Tensor,
    ) -> torch.Tensor:
        """Diffusion 训练核心（仅 5 行！）：随机采样 k 与噪声 eps，预测噪声算 MSE。"""
        batch_size = action_gt.shape[0]
        device = action_gt.device

        # 1) 为每个样本随机采样离散扩散步 k ∈ {0, ..., K-1}
        timesteps = torch.randint(0, self.num_train_steps, (batch_size,), device=device)
        # 2) 采样标准高斯噪声并加噪得到 x_k
        noise = torch.randn_like(action_gt)
        noisy_action = self.q_sample(action_gt, timesteps, noise)
        # 3) 用共享 1D-UNet 预测注入的噪声，计算 MSE
        eps_pred = self.backbone(noisy_action, timesteps, obs_cond)
        return F.mse_loss(eps_pred, noise)

    @torch.no_grad()
    def _sample_ddpm(self, obs_cond: torch.Tensor) -> torch.Tensor:
        """经典 DDPM 随机反向采样：从 k = K-1 一步步去噪到 k = 0。"""
        b = obs_cond.shape[0]
        device = obs_cond.device
        x = torch.randn((b, self.pred_horizon, self.action_dim), device=device)

        for k in reversed(range(self.num_train_steps)):
            t_batch = torch.full((b,), k, device=device, dtype=torch.long)
            eps_pred = self.backbone(x, t_batch, obs_cond)

            alpha_k = self.alphas[k]
            alpha_bar_k = self.alphas_cumprod[k]
            beta_k = self.betas[k]

            # 先由 eps_pred 估计干净动作 x0_hat（若开启 clip_sample 则在 [-1, 1] 截断防发散）
            x0_hat = (x - torch.sqrt(1.0 - alpha_bar_k) * eps_pred) / torch.sqrt(alpha_bar_k)
            if self.clip_sample:
                x0_hat = torch.clamp(x0_hat, -1.0, 1.0)

            if k > 0:
                alpha_bar_prev = self.alphas_cumprod[k - 1]
                # DDPM 后验均值闭式公式（用裁剪后的 x0_hat 计算，等价于 Diffusers DDPMScheduler）
                coef1 = torch.sqrt(alpha_bar_prev) * beta_k / (1.0 - alpha_bar_k)
                coef2 = torch.sqrt(alpha_k) * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar_k)
                mean = coef1 * x0_hat + coef2 * x
                sigma = torch.sqrt(self.posterior_variance[k])
                x = mean + sigma * torch.randn_like(x)
            else:
                x = x0_hat

        return x

    @torch.no_grad()
    def _sample_ddim(
        self,
        obs_cond: torch.Tensor,
        num_inference_steps: int,
        eta: float = 0.0,
    ) -> torch.Tensor:
        """DDIM 跳步加速采样（默认 eta=0 确定性采样，支持 100/20/10/5/3 步）。"""
        b = obs_cond.shape[0]
        device = obs_cond.device
        steps = max(1, min(num_inference_steps, self.num_train_steps))

        # 在 [0, K-1] 上均匀取 steps 个降序离散时间步，例如 K=100, steps=5 -> [99, 74, 49, 24, 0]
        step_indices = torch.linspace(
            self.num_train_steps - 1, 0, steps, device=device
        ).round().long()

        x = torch.randn((b, self.pred_horizon, self.action_dim), device=device)

        for idx in range(steps):
            k = int(step_indices[idx].item())
            t_batch = torch.full((b,), k, device=device, dtype=torch.long)
            eps_pred = self.backbone(x, t_batch, obs_cond)

            alpha_bar_k = self.alphas_cumprod[k]
            sqrt_ab_k = torch.sqrt(alpha_bar_k)
            sqrt_one_minus_ab_k = torch.sqrt(1.0 - alpha_bar_k)

            # 1) 估计干净动作 x0_hat
            x0_hat = (x - sqrt_one_minus_ab_k * eps_pred) / sqrt_ab_k
            if self.clip_sample:
                x0_hat = torch.clamp(x0_hat, -1.0, 1.0)
                # 若 x0_hat 被截断，按 DDIM 几何关系重算一致的等效噪声方向
                eps_eff = (x - sqrt_ab_k * x0_hat) / torch.clamp(sqrt_one_minus_ab_k, min=1e-6)
            else:
                eps_eff = eps_pred

            if idx == steps - 1:
                x = x0_hat
                break

            k_prev = int(step_indices[idx + 1].item())
            alpha_bar_prev = self.alphas_cumprod[k_prev]

            # 2) DDIM 更新步：eta=0 时 sigma=0，为纯确定性非马尔可夫跳步
            sigma = eta * torch.sqrt(
                torch.clamp(
                    (1.0 - alpha_bar_prev)
                    / (1.0 - alpha_bar_k)
                    * (1.0 - alpha_bar_k / alpha_bar_prev),
                    min=0.0,
                )
            )
            dir_xt = torch.sqrt(torch.clamp(1.0 - alpha_bar_prev - sigma ** 2, min=0.0)) * eps_eff
            noise = sigma * torch.randn_like(x) if eta > 0.0 else 0.0
            x = torch.sqrt(alpha_bar_prev) * x0_hat + dir_xt + noise

        return x

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
        sampler: Optional[DiffusionSampler] = None,
    ) -> torch.Tensor:
        obs_cond = self.encode_obs(obs_dict)
        use_sampler = sampler or self.default_sampler
        if use_sampler == "ddpm":
            return self._sample_ddpm(obs_cond)
        if use_sampler == "ddim":
            steps = num_inference_steps or self.default_inference_steps
            return self._sample_ddim(obs_cond, num_inference_steps=steps, eta=0.0)
        raise ValueError(f"不支持的 Diffusion 采样器: {use_sampler}")
