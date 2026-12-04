"""三范式完全共享的动作生成骨干网络：Conditional 1D-UNet（FiLM 条件注入）。

设计亮点：
1. 为什么用 1D 卷积沿时间轴 T_p 滑动？
   动作块形状为 [B, T_p, action_dim]（如 [B, 16, 2]），是一段短时序轨迹。
   1D-UNet 既能捕捉相邻时间步的局部平滑性，又能通过下采样/跳跃连接捕捉整段 16 步的全局轨迹规划。
2. 为什么用 FiLM（Feature-wise Linear Modulation）注入观测与时间步条件？
   把时间步嵌入 t_emb 与观测条件 obs_cond 拼在一起，预测每个通道的缩放 scale 与平移 bias：
       h = scale * h + bias
   让网络在“去噪早期（高噪声，规划全局方向）”与“去噪后期（低噪声，微调精确落点）”自动切换行为。
3. 严格控制变量：
   BC / Diffusion / Flow Matching 全部复用这同一个 ConditionalUnet1D 类，参数量 100% 一致！
"""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalPosEmb(nn.Module):
    """Transformer / DDPM 经典正弦余弦时间步编码。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """输入标量时间步 [B]（int 或 float），输出正弦嵌入 [B, dim]。"""
        device = t.device
        half_dim = self.dim // 2
        freq_scale = math.log(10000.0) / max(half_dim - 1, 1)
        freqs = torch.exp(torch.arange(half_dim, device=device, dtype=torch.float32) * -freq_scale)
        args = t.float()[:, None] * freqs[None, :]
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class Conv1dBlock(nn.Module):
    """基础 1D 卷积块：Conv1d -> GroupNorm -> Mish。"""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, n_groups: int = 8) -> None:
        super().__init__()
        groups = min(n_groups, out_ch)
        while out_ch % groups != 0 and groups > 1:
            groups -= 1
        self.block = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(groups, out_ch),
            nn.Mish(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """带 FiLM 条件调制的 1D 残差块。"""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        cond_dim: int,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.conv1 = Conv1dBlock(in_ch, out_ch, kernel_size=kernel_size)
        self.conv2 = Conv1dBlock(out_ch, out_ch, kernel_size=kernel_size)
        # FiLM 映射：从全局条件 [B, cond_dim] 预测每个通道的 (scale, bias)
        self.film_proj = nn.Sequential(
            nn.Mish(),
            nn.Linear(cond_dim, out_ch * 2),
        )
        self.residual_conv = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, in_ch, T]
            cond: [B, cond_dim]
        """
        h = self.conv1(x)
        scale, bias = self.film_proj(cond).chunk(2, dim=-1)  # 各 [B, out_ch]
        h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
        h = self.conv2(h)
        return h + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """极简 3 层 Conditional 1D-UNet（支持任意偶数/4 倍数 T_p，并自动兼容非 4 倍数长度）。"""

    def __init__(
        self,
        action_dim: int = 2,
        global_cond_dim: int = 256,
        time_emb_dim: int = 128,
        down_dims: Tuple[int, int, int] = (128, 256, 512),
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.time_mlp = nn.Sequential(
            SinusoidalPosEmb(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 2),
            nn.Mish(),
            nn.Linear(time_emb_dim * 2, time_emb_dim),
        )
        cond_dim = global_cond_dim + time_emb_dim

        d0, d1, d2 = down_dims

        # 编码路径（下采样 2 次：T -> T/2 -> T/4）
        self.down1_block1 = ConditionalResidualBlock1D(action_dim, d0, cond_dim, kernel_size)
        self.down1_block2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)
        self.downsample1 = nn.Conv1d(d0, d0, kernel_size=3, stride=2, padding=1)

        self.down2_block1 = ConditionalResidualBlock1D(d0, d1, cond_dim, kernel_size)
        self.down2_block2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)
        self.downsample2 = nn.Conv1d(d1, d1, kernel_size=3, stride=2, padding=1)

        # 瓶颈层（最粗时间尺度，看整段动作块全局结构）
        self.mid_block1 = ConditionalResidualBlock1D(d1, d2, cond_dim, kernel_size)
        self.mid_block2 = ConditionalResidualBlock1D(d2, d2, cond_dim, kernel_size)

        # 解码路径（上采样 + UNet Skip Connection 拼接）
        self.upsample2 = nn.ConvTranspose1d(d2, d1, kernel_size=4, stride=2, padding=1)
        self.up2_block1 = ConditionalResidualBlock1D(d1 * 2, d1, cond_dim, kernel_size)
        self.up2_block2 = ConditionalResidualBlock1D(d1, d1, cond_dim, kernel_size)

        self.upsample1 = nn.ConvTranspose1d(d1, d0, kernel_size=4, stride=2, padding=1)
        self.up1_block1 = ConditionalResidualBlock1D(d0 * 2, d0, cond_dim, kernel_size)
        self.up1_block2 = ConditionalResidualBlock1D(d0, d0, cond_dim, kernel_size)

        # 输出投影：回到动作维度 [B, action_dim, T_p]
        self.final_conv = nn.Sequential(
            Conv1dBlock(d0, d0, kernel_size=kernel_size),
            nn.Conv1d(d0, action_dim, kernel_size=1),
        )

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            sample: 输入动作轨迹（噪声动作 / 插值动作 / BC 零占位），形状 [B, T_p, action_dim]。
            timestep: 时间步张量，形状 [B]（支持标量自动广播）。
            global_cond: 观测编码器输出的条件向量，形状 [B, global_cond_dim]。

        Returns:
            预测张量（BC 动作 / Diffusion 噪声 / Flow Matching 速度场），形状 [B, T_p, action_dim]。
        """
        b, orig_t, _ = sample.shape
        if timestep.ndim == 0:
            timestep = timestep.expand(b)

        # 拼接时间步嵌入与观测条件，作为所有 FiLM 层的统一条件向量
        t_emb = self.time_mlp(timestep)
        cond = torch.cat([t_emb, global_cond], dim=-1)  # [B, time_emb_dim + global_cond_dim]

        # [B, T_p, D] -> [B, D, T_p] 适配 PyTorch Conv1d
        x = sample.transpose(1, 2)

        # 若 T_p 不是 4 的倍数（例如 Horizon 消融实验测 T_p=10），自动右侧边界填充再截回
        pad_len = (4 - (orig_t % 4)) % 4
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode="replicate")

        # Down 1
        h1 = self.down1_block1(x, cond)
        h1 = self.down1_block2(h1, cond)
        x = self.downsample1(h1)

        # Down 2
        h2 = self.down2_block1(x, cond)
        h2 = self.down2_block2(h2, cond)
        x = self.downsample2(h2)

        # Bottleneck
        x = self.mid_block1(x, cond)
        x = self.mid_block2(x, cond)

        # Up 2 + Skip
        x = self.upsample2(x)
        x = torch.cat([x, h2], dim=1)
        x = self.up2_block1(x, cond)
        x = self.up2_block2(x, cond)

        # Up 1 + Skip
        x = self.upsample1(x)
        x = torch.cat([x, h1], dim=1)
        x = self.up1_block1(x, cond)
        x = self.up1_block2(x, cond)

        out = self.final_conv(x)
        if pad_len > 0:
            out = out[..., :orig_t]

        return out.transpose(1, 2)  # [B, T_p, action_dim]
