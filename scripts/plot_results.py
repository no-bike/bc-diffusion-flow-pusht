"""从 results/ 下的真实评测 JSON 一键生成全套论文/简历级高清实验图表（300 DPI）。

用法：
    python scripts/plot_results.py --results-dir results --out-dir docs/figures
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

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    }
)

PALETTE = {
    "BC (Direct)": "#D62728",
    "Diffusion (DDPM)": "#FF7F0E",
    "Diffusion (DDIM)": "#1F77B4",
    "Flow Matching (Euler)": "#2CA02C",
    "Flow Matching (Midpoint)": "#9467BD",
    "Flow + WorldModel": "#17BECF",
}


def _load(path: Path) -> List[Dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_state_pareto(results_dir: Path, out_path: Path) -> None:
    """图 1：State 模式（50 种子）NFE 步数 vs 闭环得分 & 延迟帕累托前沿。"""
    bc = _load(results_dir / "eval_bc_state.json")
    ddpm = _load(results_dir / "eval_ddpm_state.json")
    ddim = sorted(_load(results_dir / "eval_ddim_state.json"), key=lambda r: r["effective_nfe"])
    flow_e = sorted(_load(results_dir / "eval_flow_euler_state.json"), key=lambda r: r["effective_nfe"])
    flow_m = sorted(_load(results_dir / "eval_flow_mid_state.json"), key=lambda r: r["effective_nfe"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)

    # 左图：NFE vs Mean Max Reward
    ax1.axhline(
        bc[0]["mean_max_reward"],
        color=PALETTE["BC (Direct)"],
        linestyle=":",
        linewidth=1.8,
        label=f"BC (NFE=1, best ckpt: {bc[0]['mean_max_reward']:.3f})",
    )
    ax1.scatter(
        [ddpm[0]["effective_nfe"]],
        [ddpm[0]["mean_max_reward"]],
        color=PALETTE["Diffusion (DDPM)"],
        marker="D",
        s=75,
        zorder=6,
        label=f"Diffusion DDPM (NFE=100: {ddpm[0]['mean_max_reward']:.3f})",
    )
    ax1.plot(
        [r["effective_nfe"] for r in ddim],
        [r["mean_max_reward"] for r in ddim],
        color=PALETTE["Diffusion (DDIM)"],
        marker="o",
        linewidth=2.3,
        markersize=7,
        label="Diffusion DDIM",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_e],
        [r["mean_max_reward"] for r in flow_e],
        color=PALETTE["Flow Matching (Euler)"],
        marker="s",
        linewidth=2.5,
        markersize=7.5,
        label="Flow Matching (Euler)",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_m],
        [r["mean_max_reward"] for r in flow_m],
        color=PALETTE["Flow Matching (Midpoint)"],
        marker="^",
        linewidth=1.8,
        linestyle="--",
        markersize=6.5,
        label="Flow Matching (Midpoint)",
    )

    # 高亮 3 步巨大差距
    ax1.annotate(
        "Flow NFE=3: 0.994\n(68% SR, 45.9 Hz)",
        xy=(3, flow_e[0]["mean_max_reward"]),
        xytext=(4.3, 0.9985),
        fontsize=8.5,
        fontweight="bold",
        color="#1B6E1B",
        arrowprops=dict(arrowstyle="->", color="#1B6E1B", lw=1.2),
    )
    ax1.annotate(
        "DDIM NFE=3 drops\nto 0.930 (54% SR)",
        xy=(3, ddim[0]["mean_max_reward"]),
        xytext=(5.2, 0.927),
        fontsize=8.5,
        fontweight="bold",
        color="#154D7A",
        arrowprops=dict(arrowstyle="->", color="#154D7A", lw=1.2),
    )

    ax1.set_xscale("log")
    ax1.set_xticks([1, 3, 5, 10, 20, 100])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlim(2.4, 125)
    ax1.set_ylim(0.915, 1.008)
    ax1.set_xlabel("Number of Function Evaluations (NFE, log scale)", fontsize=10.5)
    ax1.set_ylabel("Mean Max Score (50 Fixed Seeds)", fontsize=10.5)
    ax1.set_title("State Mode: Score vs Denoising Steps (NFE)", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True)

    # 右图：Latency (ms, log) vs Mean Max Reward（帕累托前沿）
    ax2.scatter(
        [bc[0]["mean_infer_ms"]],
        [bc[0]["mean_max_reward"]],
        color=PALETTE["BC (Direct)"],
        marker="*",
        s=150,
        zorder=7,
        label="BC (7.6 ms / 131 Hz)",
    )
    ax2.scatter(
        [ddpm[0]["mean_infer_ms"]],
        [ddpm[0]["mean_max_reward"]],
        color=PALETTE["Diffusion (DDPM)"],
        marker="D",
        s=75,
        zorder=6,
        label="DDPM-100 (721 ms / 1.4 Hz)",
    )
    ax2.plot(
        [r["mean_infer_ms"] for r in ddim],
        [r["mean_max_reward"] for r in ddim],
        color=PALETTE["Diffusion (DDIM)"],
        marker="o",
        linewidth=2.3,
        markersize=7,
        label="Diffusion DDIM",
    )
    ax2.plot(
        [r["mean_infer_ms"] for r in flow_e],
        [r["mean_max_reward"] for r in flow_e],
        color=PALETTE["Flow Matching (Euler)"],
        marker="s",
        linewidth=2.5,
        markersize=7.5,
        label="Flow Matching (Euler)",
    )
    ax2.annotate(
        "33x faster than DDPM\n21.8 ms | Score 0.994",
        xy=(flow_e[0]["mean_infer_ms"], flow_e[0]["mean_max_reward"]),
        xytext=(38, 0.999),
        fontsize=8.5,
        fontweight="bold",
        color="#1B6E1B",
        arrowprops=dict(arrowstyle="->", color="#1B6E1B", lw=1.2),
    )

    ax2.set_xscale("log")
    ax2.set_xticks([10, 20, 40, 75, 150, 700])
    ax2.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax2.set_ylim(0.915, 1.008)
    ax2.set_xlabel("Inference Latency per Action Chunk on NVIDIA L4 (ms, log scale)", fontsize=10.5)
    ax2.set_ylabel("Mean Max Score (50 Fixed Seeds)", fontsize=10.5)
    ax2.set_title("State Mode: Pareto Frontier (Upper-Left is Better)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True)

    fig.suptitle(
        "PushT State-Based Benchmark (Same 11.48M-Param 1D-UNet Backbone, 50 Seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_image_pareto(results_dir: Path, out_path: Path) -> None:
    """图 2：Image 模式（50 种子，ResNet18+GN+SpatialSoftmax）三范式与 NFE 权衡。"""
    bc = _load(results_dir / "eval_bc_image.json")
    ddpm = _load(results_dir / "eval_ddpm_image.json")
    ddim = sorted(_load(results_dir / "eval_ddim_image.json"), key=lambda r: r["effective_nfe"])
    flow_e = sorted(_load(results_dir / "eval_flow_euler_image.json"), key=lambda r: r["effective_nfe"])
    flow_m = sorted(_load(results_dir / "eval_flow_mid_image.json"), key=lambda r: r["effective_nfe"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=220)

    # 左图：NFE vs Success Rate (%)
    ax1.axhline(
        bc[0]["success_rate"] * 100,
        color=PALETTE["BC (Direct)"],
        linestyle=":",
        linewidth=2.0,
        label=f"BC (NFE=1: {bc[0]['success_rate']*100:.0f}% SR)",
    )
    ax1.scatter(
        [ddpm[0]["effective_nfe"]],
        [ddpm[0]["success_rate"] * 100],
        color=PALETTE["Diffusion (DDPM)"],
        marker="D",
        s=75,
        zorder=6,
        label=f"Diffusion DDPM-100 ({ddpm[0]['success_rate']*100:.0f}% SR)",
    )
    ax1.plot(
        [r["effective_nfe"] for r in ddim],
        [r["success_rate"] * 100 for r in ddim],
        color=PALETTE["Diffusion (DDIM)"],
        marker="o",
        linewidth=2.3,
        markersize=7,
        label="Diffusion DDIM",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_e],
        [r["success_rate"] * 100 for r in flow_e],
        color=PALETTE["Flow Matching (Euler)"],
        marker="s",
        linewidth=2.5,
        markersize=7.5,
        label="Flow Matching (Euler)",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_m],
        [r["success_rate"] * 100 for r in flow_m],
        color=PALETTE["Flow Matching (Midpoint)"],
        marker="^",
        linewidth=1.8,
        linestyle="--",
        markersize=6.5,
        label="Flow Matching (Midpoint)",
    )

    ax1.annotate(
        "Best SR: 30%\n(Flow NFE=5, 25.7 Hz)",
        xy=(5, 30.0),
        xytext=(9.5, 33.0),
        fontsize=8.5,
        fontweight="bold",
        color="#1B6E1B",
        arrowprops=dict(arrowstyle="->", color="#1B6E1B", lw=1.2),
    )
    ax1.annotate(
        "DDIM NFE=3 collapses\nto 8% SR (vs Flow 22%)",
        xy=(3, 8.0),
        xytext=(5.5, 7.0),
        fontsize=8.5,
        fontweight="bold",
        color="#154D7A",
        arrowprops=dict(arrowstyle="->", color="#154D7A", lw=1.2),
    )

    ax1.set_xscale("log")
    ax1.set_xticks([3, 5, 10, 20, 100])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlim(2.4, 125)
    ax1.set_ylim(3, 38)
    ax1.set_xlabel("Number of Function Evaluations (NFE, log scale)", fontsize=10.5)
    ax1.set_ylabel("Closed-Loop Success Rate (%, 50 Seeds)", fontsize=10.5)
    ax1.set_title("Image Mode: Success Rate vs NFE", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # 右图：代表设定下的 Mean Max Reward 柱状对比（直观呈现生成范式显著超越 BC）
    labels = [
        "BC\n(NFE=1)",
        "DDIM\n(NFE=3)",
        "Flow Euler\n(NFE=3)",
        "Flow Euler\n(NFE=5)",
        "DDIM\n(NFE=10)",
        "DDPM\n(NFE=100)",
    ]
    vals = [
        bc[0]["mean_max_reward"],
        ddim[0]["mean_max_reward"],
        flow_e[0]["mean_max_reward"],
        flow_e[1]["mean_max_reward"],
        ddim[2]["mean_max_reward"],
        ddpm[0]["mean_max_reward"],
    ]
    srs = [
        bc[0]["success_rate"] * 100,
        ddim[0]["success_rate"] * 100,
        flow_e[0]["success_rate"] * 100,
        flow_e[1]["success_rate"] * 100,
        ddim[2]["success_rate"] * 100,
        ddpm[0]["success_rate"] * 100,
    ]
    colors = [
        PALETTE["BC (Direct)"],
        "#7FB3D5",
        "#7DCEA0",
        PALETTE["Flow Matching (Euler)"],
        PALETTE["Diffusion (DDIM)"],
        PALETTE["Diffusion (DDPM)"],
    ]
    x = np.arange(len(labels))
    bars = ax2.bar(x, vals, width=0.58, color=colors, edgecolor="black", linewidth=0.6)
    for bar, v, sr in zip(bars, vals, srs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 0.015,
            f"{v:.3f}\n({sr:.0f}% SR)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.8)
    ax2.set_ylim(0.0, 0.92)
    ax2.set_ylabel("Mean Max Score (50 Fixed Seeds)", fontsize=10.5)
    ax2.set_title("Image Mode: Representative Score & SR Comparison", fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "PushT Image-Based Benchmark (Same 22.77M-Param ResNet18-GN-SpatialSoftmax + 1D-UNet, 25k Steps)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_horizon_ablation(results_dir: Path, out_path: Path) -> None:
    """图 3：Execution Horizon (T_a = 1, 4, 8, 16) 倒 U 型消融曲线（State & Image 双模式）。"""
    h_state = sorted(_load(results_dir / "eval_horizon_state.json"), key=lambda r: r["action_horizon"])
    h_image = sorted(_load(results_dir / "eval_horizon_image.json"), key=lambda r: r["action_horizon"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=220)

    for ax, rows, title, y_lim_r in [
        (ax1, h_state, "State Mode (Flow Euler, NFE=10)", (0.86, 1.02)),
        (ax2, h_image, "Image Mode (Flow Euler, NFE=10)", (0.38, 0.72)),
    ]:
        tas = [r["action_horizon"] for r in rows]
        rewards = [r["mean_max_reward"] for r in rows]
        srs = [r["success_rate"] * 100 for r in rows]
        x = np.arange(len(tas))

        l1 = ax.plot(
            x,
            rewards,
            color="#2CA02C",
            marker="s",
            linewidth=2.5,
            markersize=8,
            label="Mean Max Score (left axis)",
        )
        for xi, rv in zip(x, rewards):
            ax.text(xi, rv + (y_lim_r[1] - y_lim_r[0]) * 0.04, f"{rv:.3f}", ha="center", fontsize=8.8, fontweight="bold", color="#1B6E1B")

        ax.set_xticks(x)
        ax.set_xticklabels([f"Ta={t}" for t in tas], fontsize=10)
        ax.set_ylim(*y_lim_r)
        ax.set_xlabel("Execution Horizon $T_a$ (Fixed $T_p=16, T_o=2$)", fontsize=10.2)
        ax.set_ylabel("Mean Max Score", fontsize=10.2, color="#1B6E1B")
        ax.set_title(title, fontsize=11.5, fontweight="bold")

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        l2 = ax_r.plot(
            x,
            srs,
            color="#1F77B4",
            marker="o",
            linestyle="--",
            linewidth=2.0,
            markersize=7,
            label="Success Rate % (right axis)",
        )
        ax_r.set_ylabel("Success Rate (%)", fontsize=10.2, color="#154D7A")
        ax_r.set_ylim(0, 88 if rows is h_state else 40)

        # 标出甜点区间 Ta=4..8
        ax.axvspan(0.75, 2.25, color="#2CA02C", alpha=0.08)
        lines = l1 + l2
        labels = [l.get_label() for l in lines]
        ax.legend(lines, labels, loc="lower center", fontsize=8.3, frameon=True)

    fig.suptitle(
        "Execution Horizon Ablation: Inverted-U Trade-off (Mode Switching at Ta=1 vs Open-Loop Drift at Ta=16)",
        fontsize=11.8,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_visual_ood_and_wm(results_dir: Path, out_path: Path) -> None:
    """图 4：6 类视觉 OOD 扰动鲁棒性 + World Model 潜空间单步预测器消融对比。"""
    ood_files = [
        ("BC (NFE=1)", results_dir / "eval_ood_bc.json", PALETTE["BC (Direct)"]),
        ("Diffusion DDIM-10", results_dir / "eval_ood_diff.json", PALETTE["Diffusion (DDIM)"]),
        ("Flow Euler-10", results_dir / "eval_ood_flow.json", PALETTE["Flow Matching (Euler)"]),
        ("Flow + WorldModel", results_dir / "eval_ood_flow_wm.json", PALETTE["Flow + WorldModel"]),
    ]
    modes = ["none", "brightness", "color_jitter", "gaussian_noise", "cutout", "combined"]
    mode_labels = ["Clean\n(ID)", "Brightness\n(-35%)", "Color\nJitter", "Gaussian\nNoise", "Cutout\n(20x20)", "Combined\nOOD"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=220)
    x = np.arange(len(modes))
    width = 0.2

    for idx, (label, fpath, color) in enumerate(ood_files):
        rows = {r["ood_mode"]: r for r in _load(fpath)}
        rewards = [rows[m]["mean_max_reward"] for m in modes]
        srs = [rows[m]["success_rate"] * 100 for m in modes]
        offset = (idx - 1.5) * width

        ax1.bar(x + offset, rewards, width=width * 0.92, label=label, color=color, edgecolor="black", linewidth=0.45)
        ax2.bar(x + offset, srs, width=width * 0.92, label=label, color=color, edgecolor="black", linewidth=0.45)

    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=9)
    ax1.set_ylim(0.0, 0.95)
    ax1.set_ylabel("Mean Max Score (30 Fixed Seeds)", fontsize=10.5)
    ax1.set_title("Visual OOD Robustness: Mean Max Score", fontsize=11.5, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax1.annotate(
        "SpatialSoftmax hijacked\nby 20x20 black patch",
        xy=(4.0, 0.23),
        xytext=(3.55, 0.48),
        fontsize=8.3,
        fontweight="bold",
        color="#B03A2E",
        arrowprops=dict(arrowstyle="->", color="#B03A2E", lw=1.2),
    )

    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=9)
    ax2.set_ylim(0.0, 42)
    ax2.set_ylabel("Closed-Loop Success Rate (%, 30 Seeds)", fontsize=10.5)
    ax2.set_title("Visual OOD Robustness: Success Rate (%)", fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True)
    ax2.annotate(
        "WorldModel +13.3% SR\non Color Jitter!",
        xy=(2.3, 23.8),
        xytext=(2.35, 33.5),
        fontsize=8.3,
        fontweight="bold",
        color="#0E6251",
        arrowprops=dict(arrowstyle="->", color="#0E6251", lw=1.2),
    )

    fig.suptitle(
        "Visual OOD Perturbation & Latent World Model Ablation (Image Policies, 30 Fixed Seeds)",
        fontsize=12.2,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 results/ 生成全套 4 张论文/简历级高清实验图")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    plot_state_pareto(args.results_dir, args.out_dir / "fig1_state_nfe_pareto.png")
    plot_image_pareto(args.results_dir, args.out_dir / "fig2_image_nfe_pareto.png")
    plot_horizon_ablation(args.results_dir, args.out_dir / "fig3_horizon_ablation.png")
    plot_visual_ood_and_wm(args.results_dir, args.out_dir / "fig4_visual_ood_and_wm.png")


if __name__ == "__main__":
    main()
