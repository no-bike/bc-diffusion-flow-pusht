"""Min-Max 归一化器：将连续状态与动作线性映射到 [-1, 1]。

为什么 Diffusion Policy / Flow Matching 偏爱 [-1, 1] 归一化？
1. 扩散/流匹配的先验噪声是标准高斯 N(0, I)，数据落在 [-1, 1] 才能匹配噪声调度的信噪比假设；
2. PushT 坐标原始范围是 [0, 512]，不归一化时方差高达 10^4，加 N(0, 1) 噪声几乎没有破坏效果；
3. 采样结束时可以对预测动作安全地做 clamp(-1, 1)，避免越界发散。
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch


class MinMaxNormalizer:
    """按特征维度计算 min/max，并在原始物理尺度与 [-1, 1] 之间可逆转换。"""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.min: np.ndarray | None = None  # shape: [D]
        self.max: np.ndarray | None = None  # shape: [D]

    @property
    def is_fitted(self) -> bool:
        return self.min is not None and self.max is not None

    def fit(self, data: np.ndarray) -> "MinMaxNormalizer":
        """在训练集数组上统计每个特征维度的最小值和最大值。

        Args:
            data: 形状为 [..., D] 的数组（例如 [N, 2] 的 action 或 [N, 5] 的 state）。
        """
        arr = np.asarray(data, dtype=np.float32)
        flat = arr.reshape(-1, arr.shape[-1])
        self.min = flat.min(axis=0)
        self.max = flat.max(axis=0)
        return self

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("请先调用 fit() 或 load_state_dict() 初始化统计量。")

    def _get_min_max(self, x: np.ndarray | torch.Tensor):
        """根据输入类型（numpy 或 torch）返回对齐设备与 dtype 的 (min, max)。"""
        self._check_fitted()
        assert self.min is not None and self.max is not None
        if isinstance(x, torch.Tensor):
            min_val = torch.as_tensor(self.min, dtype=x.dtype, device=x.device)
            max_val = torch.as_tensor(self.max, dtype=x.dtype, device=x.device)
            return min_val, max_val
        return self.min.astype(np.float32), self.max.astype(np.float32)

    def _get_denom(self, x: np.ndarray | torch.Tensor):
        """返回 max - min，若某维全相等则用 eps 替代，避免除零。"""
        min_val, max_val = self._get_min_max(x)
        denom = max_val - min_val
        if isinstance(x, torch.Tensor):
            denom = torch.where(
                denom < self.eps,
                torch.tensor(self.eps, dtype=denom.dtype, device=denom.device),
                denom,
            )
        else:
            denom = np.where(denom < self.eps, self.eps, denom).astype(np.float32)
        return denom

    def normalize(self, x: np.ndarray | torch.Tensor):
        """将原始数据线性映射到 [-1, 1]。"""
        min_val, _ = self._get_min_max(x)
        denom = self._get_denom(x)
        x_01 = (x - min_val) / denom
        return x_01 * 2.0 - 1.0

    def unnormalize(self, x: np.ndarray | torch.Tensor):
        """将 [-1, 1] 数据反归一化回原始物理尺度（normalize 的严格逆变换）。"""
        min_val, _ = self._get_min_max(x)
        denom = self._get_denom(x)
        x_01 = (x + 1.0) / 2.0
        return x_01 * denom + min_val

    def state_dict(self) -> Dict[str, np.ndarray]:
        """导出统计量，方便随模型 checkpoint 一同保存。"""
        self._check_fitted()
        assert self.min is not None and self.max is not None
        return {"min": self.min.copy(), "max": self.max.copy()}

    def load_state_dict(self, state: Dict[str, np.ndarray]) -> "MinMaxNormalizer":
        """从保存的字典恢复统计量。"""
        self.min = np.asarray(state["min"], dtype=np.float32)
        self.max = np.asarray(state["max"], dtype=np.float32)
        return self
