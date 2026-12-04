"""读取 scripts/eval.py 产出的 JSON 结果，一键生成论文/简历级高清实验图表。

用法：
    python scripts/plot_results.py --inputs outputs/eval_*.json --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_records(paths: List[Path]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            records.extend(data)
        else:
            records.append(data)
    return records


def plot_nfe_pareto(records: List[Dict[str, Any]], out_path: Path) -> None:
    """绘制核心实验 2：NFE 推理步数 vs 闭环得分 & 推理延迟帕累托权衡曲线。"""
    clean = [r for r in records if r.get("ood_mode", "none") == "none"]
    if not clean:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=160)
    groups = {}
    for r in clean:
        key = f"{r['policy'].upper()} ({r['sampler']})"
        groups.setdefault(key, []).append(r)

    palette = {
        "BC (direct)": "#d62728",
        "DIFFUSION (ddpm)": "#ff7f0e",
        "DIFFUSION (ddim)": "#1f77b4",
        "FLOW (euler)": "#2ca02c",
        "FLOW (midpoint)": "#9467bd",
    }

    for label, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda x: x["effective_nfe"])
        nfes = [r["effective_nfe"] for r in rows]
        rewards = [r["mean_max_reward"] for r in rows]
        latencies = [r["mean_infer_ms"] for r in rows]
        color = palette.get(label, None)

        ax1.plot(nfes, rewards, marker="o", linewidth=2.2, label=label, color=color)
        ax2.plot(latencies, rewards, marker="s", linewidth=2.2, label=label, color=color)

    ax1.set_xscale("log")
    ax1.set_xticks([1, 3, 5, 10, 20, 100])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlabel("Number of Function Evaluations (NFE)", fontsize=11)
    ax1.set_ylabel("Mean Max Score (PushT Closed-Loop)", fontsize=11)
    ax1.set_title("Accuracy vs Denoising Steps (NFE)", fontsize=12, fontweight="bold")
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(frameon=True)

    ax2.set_xlabel("Inference Latency per Action Chunk (ms)", fontsize=11)
    ax2.set_ylabel("Mean Max Score (PushT Closed-Loop)", fontsize=11)
    ax2.set_title("Pareto Frontier: Score vs Latency", fontsize=12, fontweight="bold")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True)

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[已生成] {out_path}")


def plot_ood_comparison(records: List[Dict[str, Any]], out_path: Path) -> None:
    """绘制核心实验 3b：不同视觉 OOD 扰动下三范式闭环得分对比柱状图。"""
    ood_modes = sorted({r["ood_mode"] for r in records if r.get("ood_mode")})
    if len(ood_modes) <= 1:
        return

    policies = sorted({r["policy"] for r in records})
    x = np.arange(len(ood_modes))
    width = 0.8 / max(1, len(policies))

    fig, ax = plt.subplots(figsize=(10.5, 4.5), dpi=160)
    for idx, pol in enumerate(policies):
        vals = []
        for mode in ood_modes:
            matched = [r["mean_max_reward"] for r in records if r["policy"] == pol and r["ood_mode"] == mode]
            vals.append(max(matched) if matched else 0.0)
        offset = (idx - (len(policies) - 1) / 2.0) * width
        ax.bar(x + offset, vals, width=width * 0.92, label=pol.upper())

    ax.set_xticks(x)
    ax.set_xticklabels(ood_modes, fontsize=10)
    ax.set_ylabel("Mean Max Score", fontsize=11)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Visual OOD Perturbation Robustness", fontsize=12, fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[已生成] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 eval JSON 生成实验对比图")
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    records = load_records(args.inputs)
    plot_nfe_pareto(records, args.out_dir / "fig_nfe_pareto.png")
    plot_ood_comparison(records, args.out_dir / "fig_ood_robustness.png")


if __name__ == "__main__":
    main()
