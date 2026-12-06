"""生成 docs/figures/fig0_visual_ood_gallery.png（Clean + 5 类视觉 OOD 扰动共 6 组样例图）的可复现脚本。

用法：
    python scripts/generate_ood_gallery.py --out docs/figures/fig0_visual_ood_gallery.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.env import apply_visual_ood, make_pusht_env


def main() -> None:
    p = argparse.ArgumentParser(description="生成 6 种视觉 OOD 扰动样例图")
    p.add_argument("--seed", type=int, default=100000)
    p.add_argument("--severity", type=float, default=1.0)
    p.add_argument("--out", type=Path, default=Path("docs/figures/fig0_visual_ood_gallery.png"))
    args = p.parse_args()

    env = make_pusht_env("image")
    obs, _ = env.reset(seed=args.seed)
    env.close()
    clean_chw = np.transpose(obs["pixels"], (2, 0, 1)).astype(np.float32) / 255.0

    modes = ["none", "brightness", "color_jitter", "gaussian_noise", "cutout", "combined"]
    fig, axes = plt.subplots(1, 6, figsize=(13.5, 2.5), dpi=180)
    for ax, m in zip(axes, modes):
        aug = apply_visual_ood(clean_chw, mode=m, severity=args.severity, rng=np.random.default_rng(7))
        ax.imshow(np.transpose(aug, (1, 2, 0)))
        ax.set_title(m, fontsize=10, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"Visual OOD Perturbations (seed={args.seed}, severity={args.severity})", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {args.out}")


if __name__ == "__main__":
    main()
