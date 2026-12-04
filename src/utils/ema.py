"""指数移动平均权重（EMA）：Diffusion Policy / Flow Matching 稳步提分的关键技巧。

核心公式：
    theta_ema <- decay * theta_ema + (1 - decay) * theta
其中前期采用 warmup 衰减：
    decay(step) = min(max_decay, (1 + step) / (10 + step))
防止训练早期把随机初始化的垃圾权重长期滞留在 EMA 里。
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class EMAModel:
    """维护模型权重的滑动平均副本，评测与保存时直接使用 ema.model。"""

    def __init__(
        self,
        model: nn.Module,
        max_decay: float = 0.995,
    ) -> None:
        self.max_decay = max_decay
        self.step = 0
        self.model = copy.deepcopy(model)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def get_decay(self) -> float:
        return min(self.max_decay, (1.0 + self.step) / (10.0 + self.step))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.step += 1
        decay = self.get_decay()
        one_minus_decay = 1.0 - decay

        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=one_minus_decay)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b)
