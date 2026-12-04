"""PushT 视觉 OOD（Out-of-Distribution）扰动模块。

仅在闭环评测阶段、图像送入策略前注入可控视觉退化，不影响底层物理仿真，
用于核心实验 3：公平比较 BC / Diffusion / Flow Matching 在视觉偏移下的鲁棒性。
"""

from __future__ import annotations

from typing import Literal

import numpy as np

OODMode = Literal[
    "none",
    "brightness",
    "color_jitter",
    "gaussian_noise",
    "cutout",
    "combined",
]


def apply_visual_ood(
    img_chw: np.ndarray,
    mode: OODMode = "none",
    severity: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """对单帧 [3, H, W] float32（值域 [0, 1]）图像注入指定类型的视觉 OOD 扰动。

    Args:
        img_chw: 干净输入图像，形状 [3, H, W]，float32，范围 [0, 1]。
        mode: 扰动类型：
            - "none": 原图不变
            - "brightness": 光照变暗/对比度偏移（模拟环境照明变化）
            - "color_jitter": RGB 通道增益与色偏（模拟相机白平衡/颜色漂移）
            - "gaussian_noise": 传感器加性高斯噪声（sigma = 0.06 * severity）
            - "cutout": 随机黑色矩形遮挡块（模拟镜头污渍/机械臂遮挡）
            - "combined": 光照 + 噪声 + 遮挡的组合极端 OOD
        severity: 扰动强度倍率，默认 1.0（轻度 0.5 / 标准 1.0 / 重度 1.5）。
        rng: 可选随机数生成器，用于保证不同策略在相同种子下看到完全一致的扰动。

    Returns:
        扰动后的图像，形状 [3, H, W]，float32，严格裁剪到 [0, 1]。
    """
    if mode == "none":
        return img_chw.copy()

    if rng is None:
        rng = np.random.default_rng()

    out = img_chw.astype(np.float32, copy=True)
    _, h, w = out.shape

    if mode == "brightness":
        # 将整体画面压暗并略微拉低对比度，severity=1.0 时亮度缩放约 0.65
        factor = max(0.25, 1.0 - 0.35 * severity)
        out = out * factor

    elif mode == "color_jitter":
        # 固定偏暖/偏冷通道缩放 + 轻微随机抖动，改变视觉色彩分布
        base_gains = np.array([1.0 + 0.20 * severity, 1.0 - 0.15 * severity, 1.0 - 0.25 * severity])
        jitter = rng.uniform(-0.08 * severity, 0.08 * severity, size=(3,))
        gains = np.clip(base_gains + jitter, 0.3, 1.6).astype(np.float32)[:, None, None]
        out = out * gains

    elif mode == "gaussian_noise":
        sigma = 0.06 * severity
        noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
        out = out + noise

    elif mode == "cutout":
        # 在图像中央常见工作区内随机放置一个黑色遮挡方块
        box_size = int(np.clip(round(20 * severity), 8, min(h, w) // 2))
        y0 = int(rng.integers(h // 6, max(h // 6 + 1, h - h // 6 - box_size)))
        x0 = int(rng.integers(w // 6, max(w // 6 + 1, w - w // 6 - box_size)))
        out[:, y0 : y0 + box_size, x0 : x0 + box_size] = 0.0

    elif mode == "combined":
        out = apply_visual_ood(out, mode="brightness", severity=0.7 * severity, rng=rng)
        out = apply_visual_ood(out, mode="gaussian_noise", severity=0.8 * severity, rng=rng)
        out = apply_visual_ood(out, mode="cutout", severity=0.8 * severity, rng=rng)

    else:
        raise ValueError(f"不支持的视觉 OOD 模式: {mode}")

    return np.clip(out, 0.0, 1.0).astype(np.float32)
