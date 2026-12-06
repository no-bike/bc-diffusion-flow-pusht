"""PushT 视觉 OOD（Out-of-Distribution）扰动模块。

仅在闭环评测阶段、图像送入策略前注入可控视觉退化，不影响底层物理仿真。
支持模式：
  - "none": 原图不变
  - "brightness": 全局亮度线性缩放（severity=1.0 时系数 0.65）
  - "color_jitter": RGB 通道增益偏移与轻微随机色偏
  - "gaussian_noise": 加性高斯噪声（sigma = 0.06 * severity）
  - "cutout": 每帧在中心工作区随机位置叠加黑色矩形遮挡块
  - "cutout_fixed": 每局固定同一位置的黑色矩形遮挡块（模拟固定镜头污渍）
  - "cutout_corner": 固定放在图像左上角远离 T 块的黑色方块（对照检验遮挡位置效应）
  - "combined": brightness + gaussian_noise + cutout 组合扰动
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple

import numpy as np

OODMode = Literal[
    "none",
    "brightness",
    "color_jitter",
    "gaussian_noise",
    "cutout",
    "cutout_fixed",
    "cutout_corner",
    "combined",
]


def sample_cutout_box(
    height: int,
    width: int,
    severity: float,
    rng: np.random.Generator,
) -> Tuple[int, int, int]:
    """在中心工作区内采样一个黑色遮挡块 (y0, x0, box_size)。"""
    box_size = int(np.clip(round(20 * severity), 8, min(height, width) // 2))
    y0 = int(rng.integers(height // 6, max(height // 6 + 1, height - height // 6 - box_size)))
    x0 = int(rng.integers(width // 6, max(width // 6 + 1, width - width // 6 - box_size)))
    return y0, x0, box_size


def apply_visual_ood(
    img_chw: np.ndarray,
    mode: OODMode = "none",
    severity: float = 1.0,
    rng: np.random.Generator | None = None,
    fixed_box: Optional[Tuple[int, int, int]] = None,
) -> np.ndarray:
    """对单帧 [3, H, W] float32（值域 [0, 1]）图像注入指定类型的视觉 OOD 扰动。"""
    if mode == "none":
        return img_chw.copy()

    if rng is None:
        rng = np.random.default_rng()

    out = img_chw.astype(np.float32, copy=True)
    _, h, w = out.shape

    if mode == "brightness":
        factor = max(0.25, 1.0 - 0.35 * severity)
        out = out * factor

    elif mode == "color_jitter":
        base_gains = np.array([1.0 + 0.20 * severity, 1.0 - 0.15 * severity, 1.0 - 0.25 * severity])
        jitter = rng.uniform(-0.08 * severity, 0.08 * severity, size=(3,))
        gains = np.clip(base_gains + jitter, 0.3, 1.6).astype(np.float32)[:, None, None]
        out = out * gains

    elif mode == "gaussian_noise":
        sigma = 0.06 * severity
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = out + noise

    elif mode == "cutout":
        y0, x0, box_size = sample_cutout_box(h, w, severity, rng)
        out[:, y0 : y0 + box_size, x0 : x0 + box_size] = 0.0

    elif mode == "cutout_fixed":
        y0, x0, box_size = fixed_box if fixed_box is not None else sample_cutout_box(h, w, severity, rng)
        out[:, y0 : y0 + box_size, x0 : x0 + box_size] = 0.0

    elif mode == "cutout_corner":
        # 固定放在左上角远离中心 T 块工作区的位置（对照检验遮挡位置敏感性）
        box_size = int(np.clip(round(20 * severity), 8, min(h, w) // 2))
        out[:, 2 : 2 + box_size, 2 : 2 + box_size] = 0.0

    elif mode == "combined":
        out = apply_visual_ood(out, mode="brightness", severity=0.7 * severity, rng=rng)
        out = apply_visual_ood(out, mode="gaussian_noise", severity=0.8 * severity, rng=rng)
        out = apply_visual_ood(out, mode="cutout", severity=0.8 * severity, rng=rng)

    else:
        raise ValueError(f"不支持的视觉 OOD 模式: {mode}")

    return np.clip(out, 0.0, 1.0).astype(np.float32)
