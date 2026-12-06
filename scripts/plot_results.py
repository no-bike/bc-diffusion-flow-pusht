"""从 results/ 与 results/review_v2/ 下的真实评测 JSON 一键生成全套高清实验图表。

用法：
    python scripts/plot_results.py --results-dir results --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    "Flow + WM (Legacy)": "#8C564B",
    "Flow + BatchNorm": "#E377C2",
    "Flow 6x6 Feat": "#2E86C1",
}


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """计算二项比例的 Wilson 95% 置信区间（返回 [0, 1] 浮点元组）。"""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _sr_with_err_pct(row: Dict[str, Any]) -> Tuple[float, float, float]:
    """返回 (sr_pct, err_low_pct, err_high_pct)。"""
    n = int(row["num_episodes"])
    sr = float(row["success_rate"])
    if "wilson_ci95_low" in row and "wilson_ci95_high" in row:
        lo, hi = float(row["wilson_ci95_low"]), float(row["wilson_ci95_high"])
    else:
        k = int(row.get("num_success", round(sr * n)))
        lo, hi = wilson_ci95(k, n)
    return sr * 100.0, max(0.0, (sr - lo) * 100.0), max(0.0, (hi - sr) * 100.0)


def plot_state_pareto(results_dir: Path, out_path: Path) -> None:
    """图 1：左图为旧 v1 (L4, 50 种子) NFE vs 得分；右图为新 200 种子独立测试集 (T4) 配对成功率与 Wilson 95% CI。"""
    bc = _load(results_dir / "eval_bc_state.json")
    ddpm = _load(results_dir / "eval_ddpm_state.json")
    ddim = sorted(_load(results_dir / "eval_ddim_state.json"), key=lambda r: r["effective_nfe"])
    flow_e = sorted(_load(results_dir / "eval_flow_euler_state.json"), key=lambda r: r["effective_nfe"])
    flow_m = sorted(_load(results_dir / "eval_flow_mid_state.json"), key=lambda r: r["effective_nfe"])

    rev_dir = results_dir / "review_v2"
    has_paired200 = (rev_dir / "paired200_flow_state.json").exists()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), dpi=220)

    # 左图：旧 v1 (NVIDIA L4, 50 seeds 100000..100049) NFE vs Mean Max Coverage
    ax1.axhline(
        bc[0]["mean_max_coverage"],
        color=PALETTE["BC (Direct)"],
        linestyle=":",
        linewidth=1.8,
        label=f"BC (NFE=1: {bc[0]['mean_max_coverage']:.3f})",
    )
    ax1.scatter(
        [ddpm[0]["effective_nfe"]],
        [ddpm[0]["mean_max_coverage"]],
        color=PALETTE["Diffusion (DDPM)"],
        marker="D",
        s=70,
        zorder=6,
        label=f"DDPM-100 ({ddpm[0]['mean_max_coverage']:.3f})",
    )
    ax1.plot(
        [r["effective_nfe"] for r in ddim],
        [r["mean_max_coverage"] for r in ddim],
        color=PALETTE["Diffusion (DDIM)"],
        marker="o",
        linewidth=2.2,
        markersize=6.5,
        label="Diffusion DDIM",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_e],
        [r["mean_max_coverage"] for r in flow_e],
        color=PALETTE["Flow Matching (Euler)"],
        marker="s",
        linewidth=2.4,
        markersize=7.0,
        label="Flow Matching (Euler)",
    )
    ax1.plot(
        [r["effective_nfe"] for r in flow_m],
        [r["mean_max_coverage"] for r in flow_m],
        color=PALETTE["Flow Matching (Midpoint)"],
        marker="^",
        linewidth=1.8,
        linestyle="--",
        markersize=6.0,
        label="Flow Matching (Midpoint)",
    )
    ax1.set_xscale("log")
    ax1.set_xticks([3, 5, 10, 20, 100])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlim(2.4, 125)
    ax1.set_ylim(0.87, 0.97)
    ax1.set_xlabel("Effective NFE (log scale)", fontsize=10.2)
    ax1.set_ylabel("Mean Max Coverage (v1 L4, 50 Seeds)", fontsize=10.2)
    ax1.set_title("State v1 Sweep (L4, Seeds 100000..100049)", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="lower right", fontsize=8.0, frameon=True)

    # 右图：若有 200 种子独立配对数据，则展示 200 种子 SR + Wilson 95% CI；否则回退至 v1 延迟前沿
    if has_paired200:
        p_bc = _load(rev_dir / "paired200_bc_state.json")[0]
        p_ddim = {r["effective_nfe"]: r for r in _load(rev_dir / "paired200_ddim_state.json")}
        p_flow = {r["effective_nfe"]: r for r in _load(rev_dir / "paired200_flow_state.json")}

        items = [
            ("BC\n(NFE=1)", p_bc, PALETTE["BC (Direct)"]),
            ("DDIM\n(NFE=3)", p_ddim[3], "#7FB3D5"),
            ("Flow\n(NFE=3)", p_flow[3], "#7DCEA0"),
            ("DDIM\n(NFE=5)", p_ddim[5], "#3498DB"),
            ("Flow\n(NFE=5)", p_flow[5], "#27AE60"),
            ("DDIM\n(NFE=10)", p_ddim[10], PALETTE["Diffusion (DDIM)"]),
            ("Flow\n(NFE=10)", p_flow[10], PALETTE["Flow Matching (Euler)"]),
        ]
        x = np.arange(len(items))
        srs, elo, ehi = [], [], []
        for _, row, _ in items:
            s, l, h = _sr_with_err_pct(row)
            srs.append(s)
            elo.append(l)
            ehi.append(h)
        colors = [c for _, _, c in items]
        bars = ax2.bar(
            x,
            srs,
            yerr=[elo, ehi],
            capsize=4,
            width=0.60,
            color=colors,
            edgecolor="black",
            linewidth=0.6,
            error_kw={"elinewidth": 1.2, "ecolor": "#222222"},
        )
        for bar, s, h, (_, row, _) in zip(bars, srs, ehi, items):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                s + h + 1.5,
                f"{s:.1f}%\n(cov {row['mean_max_coverage']:.3f})",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
            )
        ax2.annotate(
            "Primary Test: +15.5 pp\nMcNemar p = 0.0032",
            xy=(2.0, srs[2] + ehi[2] + 9.5),
            xytext=(1.5, 92.0),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1B6E1B",
            bbox=dict(boxstyle="round,pad=0.25", fc="#EAFAF1", ec="#2CA02C", lw=0.8),
        )
        ax2.set_xticks(x)
        ax2.set_xticklabels([k for k, _, _ in items], fontsize=8.4)
        ax2.set_ylim(0, 102)
        ax2.set_ylabel("Success Rate % (Wilson 95% CI, n=200)", fontsize=10.2)
        ax2.set_title("State Paired Test (T4, Independent Seeds 200000..200199)", fontsize=11.0, fontweight="bold")
    else:
        ax2.scatter([bc[0]["mean_infer_ms"]], [bc[0]["mean_max_coverage"]], color=PALETTE["BC (Direct)"], marker="*", s=140, label="BC")
        ax2.scatter([ddpm[0]["mean_infer_ms"]], [ddpm[0]["mean_max_coverage"]], color=PALETTE["Diffusion (DDPM)"], marker="D", s=70, label="DDPM-100")
        ax2.plot([r["mean_infer_ms"] for r in ddim], [r["mean_max_coverage"] for r in ddim], color=PALETTE["Diffusion (DDIM)"], marker="o", label="DDIM")
        ax2.plot([r["mean_infer_ms"] for r in flow_e], [r["mean_max_coverage"] for r in flow_e], color=PALETTE["Flow Matching (Euler)"], marker="s", label="Flow Euler")
        ax2.set_xscale("log")
        ax2.set_xlabel("Inference Latency per Chunk (ms, log scale)", fontsize=10.2)
        ax2.set_ylabel("Mean Max Coverage (50 Seeds)", fontsize=10.2)
        ax2.set_title("State Mode: Latency vs Coverage", fontsize=11.0, fontweight="bold")
        ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "PushT State Benchmark (11.48M 1D-UNet; Left: v1 L4 Sweep, Right: Independent 200-Seed Paired Test on T4)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_image_pareto(results_dir: Path, out_path: Path) -> None:
    """图 2：Image 模式（旧 v1 L4, 50 种子），左图带 Wilson 95% CI 折线，右图补全 DDIM-5。"""
    bc = _load(results_dir / "eval_bc_image.json")
    ddpm = _load(results_dir / "eval_ddpm_image.json")
    ddim = sorted(_load(results_dir / "eval_ddim_image.json"), key=lambda r: r["effective_nfe"])
    flow_e = sorted(_load(results_dir / "eval_flow_euler_image.json"), key=lambda r: r["effective_nfe"])
    flow_m = sorted(_load(results_dir / "eval_flow_mid_image.json"), key=lambda r: r["effective_nfe"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=220)

    # 左图：NFE vs Success Rate (%) 带 Wilson 95% CI
    bc_s, _, _ = _sr_with_err_pct(bc[0])
    ax1.axhline(
        bc_s,
        color=PALETTE["BC (Direct)"],
        linestyle=":",
        linewidth=1.9,
        label=f"BC (NFE=1: {bc_s:.0f}%)",
    )
    ddpm_s, ddpm_lo, ddpm_hi = _sr_with_err_pct(ddpm[0])
    ax1.errorbar(
        [ddpm[0]["effective_nfe"]],
        [ddpm_s],
        yerr=[[ddpm_lo], [ddpm_hi]],
        fmt="D",
        color=PALETTE["Diffusion (DDPM)"],
        capsize=3.5,
        markersize=6.5,
        zorder=6,
        label=f"DDPM-100 ({ddpm_s:.0f}%)",
    )

    for rows, name, marker, ls, x_jitter in [
        (ddim, "Diffusion (DDIM)", "o", "-", 0.96),
        (flow_e, "Flow Matching (Euler)", "s", "-", 1.04),
        (flow_m, "Flow Matching (Midpoint)", "^", "--", 1.00),
    ]:
        xs = [r["effective_nfe"] * x_jitter for r in rows]
        stats = [_sr_with_err_pct(r) for r in rows]
        ys = [t[0] for t in stats]
        elos = [t[1] for t in stats]
        ehis = [t[2] for t in stats]
        ax1.errorbar(
            xs,
            ys,
            yerr=[elos, ehis],
            color=PALETTE[name],
            marker=marker,
            linestyle=ls,
            linewidth=2.0,
            markersize=6.5,
            capsize=3.0,
            alpha=0.92,
            label=name,
        )

    ax1.set_xscale("log")
    ax1.set_xticks([3, 5, 10, 20, 100])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_xlim(2.3, 130)
    ax1.set_ylim(0, 52)
    ax1.set_xlabel("Effective NFE (log scale)", fontsize=10.2)
    ax1.set_ylabel("Closed-Loop Success Rate % (Wilson 95% CI)", fontsize=10.2)
    ax1.set_title("Image v1 Sweep: Success Rate vs NFE (L4, 50 Seeds)", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)

    # 右图：补齐 DDIM-5，完整展示 7 个代表设定（Coverage + SR）
    ddim_map = {r["effective_nfe"]: r for r in ddim}
    flow_map = {r["effective_nfe"]: r for r in flow_e}
    rep = [
        ("BC\n(NFE=1)", bc[0], PALETTE["BC (Direct)"]),
        ("DDIM\n(NFE=3)", ddim_map[3], "#7FB3D5"),
        ("Flow\n(NFE=3)", flow_map[3], "#7DCEA0"),
        ("DDIM\n(NFE=5)", ddim_map[5], "#3498DB"),
        ("Flow\n(NFE=5)", flow_map[5], PALETTE["Flow Matching (Euler)"]),
        ("DDIM\n(NFE=10)", ddim_map[10], PALETTE["Diffusion (DDIM)"]),
        ("DDPM\n(NFE=100)", ddpm[0], PALETTE["Diffusion (DDPM)"]),
    ]
    x = np.arange(len(rep))
    covs = [r["mean_max_coverage"] for _, r, _ in rep]
    srs = [r["success_rate"] * 100.0 for _, r, _ in rep]
    colors = [c for _, _, c in rep]
    bars = ax2.bar(x, covs, width=0.60, color=colors, edgecolor="black", linewidth=0.6)
    for bar, cv, sr in zip(bars, covs, srs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            cv + 0.015,
            f"{cv:.3f}\n({sr:.0f}% SR)",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels([k for k, _, _ in rep], fontsize=8.4)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_ylabel("Mean Max Coverage (v1 L4, 50 Seeds)", fontsize=10.2)
    ax2.set_title("Image v1 Representative Comparison (Includes DDIM-5)", fontsize=11.0, fontweight="bold")

    fig.suptitle(
        "PushT Image-Based Benchmark (22.77M ResNet18-GN-SpatialSoftmax + 1D-UNet, v1 L4, 50 Seeds 100000..100049)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_horizon_ablation(results_dir: Path, out_path: Path) -> None:
    """图 3：Execution Horizon (T_a = 1, 4, 8, 16) 消融曲线（带 Wilson 95% CI，去除未经证实机理标题）。"""
    h_state = sorted(_load(results_dir / "eval_horizon_state.json"), key=lambda r: r["action_horizon"])
    h_image = sorted(_load(results_dir / "eval_horizon_image.json"), key=lambda r: r["action_horizon"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=220)

    for ax, rows, title, y_lim_c, y_lim_sr in [
        (ax1, h_state, "State Mode (Flow Euler, NFE=10, 50 Seeds)", (0.82, 0.99), (25, 95)),
        (ax2, h_image, "Image Mode (Flow Euler, NFE=10, 50 Seeds)", (0.35, 0.72), (0, 52)),
    ]:
        tas = [r["action_horizon"] for r in rows]
        covs = [r["mean_max_coverage"] for r in rows]
        stats = [_sr_with_err_pct(r) for r in rows]
        srs = [t[0] for t in stats]
        elos = [t[1] for t in stats]
        ehis = [t[2] for t in stats]
        x = np.arange(len(tas))

        l1 = ax.plot(
            x - 0.04,
            covs,
            color="#2CA02C",
            marker="s",
            linewidth=2.3,
            markersize=7.5,
            label="Mean Max Coverage (left axis)",
        )
        for xi, cv in zip(x, covs):
            ax.text(
                xi - 0.04,
                cv + (y_lim_c[1] - y_lim_c[0]) * 0.045,
                f"{cv:.3f}",
                ha="center",
                fontsize=8.3,
                fontweight="bold",
                color="#1B6E1B",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([f"Ta={t}" for t in tas], fontsize=9.8)
        ax.set_ylim(*y_lim_c)
        ax.set_xlabel("Execution Horizon $T_a$ (Fixed $T_p=16, T_o=2$)", fontsize=10.0)
        ax.set_ylabel("Mean Max Coverage", fontsize=10.0, color="#1B6E1B")
        ax.set_title(title, fontsize=11.0, fontweight="bold")

        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        eb = ax_r.errorbar(
            x + 0.04,
            srs,
            yerr=[elos, ehis],
            color="#1F77B4",
            marker="o",
            linestyle="--",
            linewidth=2.0,
            markersize=6.5,
            capsize=3.5,
            label="Success Rate % ± Wilson 95% CI (right)",
        )
        ax_r.set_ylabel("Success Rate (%)", fontsize=10.0, color="#154D7A")
        ax_r.set_ylim(*y_lim_sr)

        ax.axvspan(0.75, 2.25, color="#2CA02C", alpha=0.07)
        handles = l1 + [eb]
        labels = [h.get_label() for h in handles]
        ax.legend(handles, labels, loc="lower center", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Execution Horizon Ablation (v1 L4, 50 Seeds; State Drops at Ta=16, Image Drops at Ta=1)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_visual_ood_and_wm(results_dir: Path, out_path: Path) -> None:
    """图 4：旧 v1 30 种子视觉 OOD 对比（加 Wilson 95% CI，删除未经证实的机理标注）。"""
    ood_files = [
        ("BC (NFE=1)", results_dir / "eval_ood_bc.json", PALETTE["BC (Direct)"]),
        ("Diffusion DDIM-10", results_dir / "eval_ood_diff.json", PALETTE["Diffusion (DDIM)"]),
        ("Flow Euler-10", results_dir / "eval_ood_flow.json", PALETTE["Flow Matching (Euler)"]),
        ("Flow + WM (v1 legacy)", results_dir / "eval_ood_flow_wm.json", PALETTE["Flow + WorldModel"]),
    ]
    modes = ["none", "brightness", "color_jitter", "gaussian_noise", "cutout", "combined"]
    mode_labels = ["Clean\n(ID)", "Brightness\n(-35%)", "Color\nJitter", "Gaussian\nNoise", "Cutout\n(per-frame)", "Combined\nOOD"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), dpi=220)
    x = np.arange(len(modes))
    width = 0.2

    for idx, (label, fpath, color) in enumerate(ood_files):
        rows = {r["ood_mode"]: r for r in _load(fpath)}
        covs = [rows[m]["mean_max_coverage"] for m in modes]
        stats = [_sr_with_err_pct(rows[m]) for m in modes]
        srs = [t[0] for t in stats]
        elos = [t[1] for t in stats]
        ehis = [t[2] for t in stats]
        offset = (idx - 1.5) * width

        ax1.bar(x + offset, covs, width=width * 0.92, label=label, color=color, edgecolor="black", linewidth=0.45)
        ax2.bar(
            x + offset,
            srs,
            yerr=[elos, ehis],
            capsize=2.2,
            width=width * 0.92,
            label=label,
            color=color,
            edgecolor="black",
            linewidth=0.45,
            error_kw={"elinewidth": 0.9, "ecolor": "#333333"},
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=8.8)
    ax1.set_ylim(0.0, 0.90)
    ax1.set_ylabel("Mean Max Coverage (30 Fixed Seeds)", fontsize=10.2)
    ax1.set_title("Visual OOD (v1 L4): Mean Max Coverage", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True)

    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, fontsize=8.8)
    ax2.set_ylim(0.0, 62)
    ax2.set_ylabel("Success Rate % (Wilson 95% CI, n=30)", fontsize=10.2)
    ax2.set_title("Visual OOD (v1 L4): Success Rate (CI half-width ~17 pp)", fontsize=11.0, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Visual OOD Perturbation Suite (v1 Legacy Models on L4, 30 Fixed Seeds; See Fig. 7 for Same-Protocol Controls)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_valsplit_losses(rev_dir: Path, out_path: Path) -> None:
    """图 5：留出 20 局验证集（186/20 划分）State 三范式 train_loss (滚动平均) vs val_loss (EMA) 与闭环 SR。"""
    specs = [
        ("BC (Action MSE)", rev_dir / "valsplit_bc_state/train_history.json", PALETTE["BC (Direct)"]),
        ("Diffusion (Noise MSE)", rev_dir / "valsplit_diffusion_state/train_history.json", PALETTE["Diffusion (DDIM)"]),
        ("Flow Matching (Velocity MSE)", rev_dir / "valsplit_flow_state/train_history.json", PALETTE["Flow Matching (Euler)"]),
    ]
    if not all(p.exists() for _, p, _ in specs):
        print("[Skip] valsplit train_history.json not found.")
        return

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), dpi=220)
    for ax, (title, fpath, color) in zip(axes, specs):
        hist = _load(fpath)
        tl_steps = np.array([r["step"] for r in hist["train_loss"]], dtype=float)
        tl_vals = np.array([r["action_loss"] for r in hist["train_loss"]], dtype=float)
        # 15 点滚动平滑 train_loss
        win = 15
        kernel = np.ones(win) / win
        tl_smooth = np.convolve(tl_vals, kernel, mode="valid")
        tl_smooth_steps = tl_steps[win - 1 :]

        vl_steps = np.array([r["step"] for r in hist["val_loss"]], dtype=float)
        vl_vals = np.array([r["val_action_loss"] for r in hist["val_loss"]], dtype=float)

        ax.plot(tl_steps, tl_vals, color=color, alpha=0.18, linewidth=1.0)
        l1 = ax.plot(tl_smooth_steps, tl_smooth, color=color, linewidth=1.8, linestyle="--", label="train_loss (curr, MA-15)")
        l2 = ax.plot(vl_steps, vl_vals, color=color, marker="o", markersize=4.5, linewidth=2.2, label="val_loss (EMA, 20 eps)")
        ax.set_yscale("log")
        ax.set_xlabel("Training Step", fontsize=9.8)
        ax.set_ylabel("Offline Loss (log scale, task-specific unit)", fontsize=9.5)
        ax.set_title(title, fontsize=10.8, fontweight="bold")

        # 叠加闭环成功率（右轴）
        ev_steps = [r["step"] for r in hist["eval_logs"]]
        ev_srs = [r["success_rate"] * 100.0 for r in hist["eval_logs"]]
        ax_r = ax.twinx()
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)
        l3 = ax_r.plot(ev_steps, ev_srs, color="#333333", marker="s", markersize=5.5, linestyle=":", linewidth=1.8, label="Closed-loop SR % (@200000)")
        ax_r.set_ylim(0, 100)
        if ax is axes[-1]:
            ax_r.set_ylabel("Closed-Loop SR (%, 50 Seeds)", fontsize=9.5, color="#333333")

        lines = l1 + l2 + l3
        ax.legend(lines, [l.get_label() for l in lines], loc="upper right", fontsize=7.3, frameon=True)

    fig.suptitle(
        "Held-Out 20-Episode Val Loss vs Closed-Loop SR (State, 186/20 Split; Note Different Targets/Scales Across Paradigms)",
        fontsize=11.0,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_discretization_and_image200(rev_dir: Path, out_path: Path) -> None:
    """图 6：左图为 State 离散化误差（Flow vs DDIM clip/no-clip）；右图为 Image 200 种子独立配对评测。"""
    disc_path = rev_dir / "diag_discretization_state.json"
    img_flow_path = rev_dir / "paired200_flow_image.json"
    if not (disc_path.exists() and img_flow_path.exists()):
        print("[Skip] discretization or paired200_image not found.")
        return

    disc = _load(disc_path)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), dpi=220)

    # 左图：离散化误差
    nfes = [3, 5, 10, 20]
    flow_y = [disc["flow_euler_vs_1000"][str(n)]["mean_l2"] for n in nfes]
    ddim_clip_y = [disc["ddim_clip_vs_100"][str(n)]["mean_l2"] for n in nfes]
    ddim_noclip_y = [disc["ddim_noclip_vs_100"][str(n)]["mean_l2"] for n in nfes]

    ax1.plot(nfes, flow_y, color=PALETTE["Flow Matching (Euler)"], marker="s", linewidth=2.3, markersize=7, label="Flow Euler vs 1000-step ref")
    ax1.plot(nfes, ddim_clip_y, color=PALETTE["Diffusion (DDIM)"], marker="o", linewidth=2.3, markersize=7, label="DDIM (clip_sample=True) vs 100-step ref")
    ax1.plot(nfes, ddim_noclip_y, color=PALETTE["BC (Direct)"], marker="^", linestyle="--", linewidth=2.2, markersize=7, label="DDIM (clip_sample=False) vs 100-step ref")
    for n, y1, y2, y3 in zip(nfes, flow_y, ddim_clip_y, ddim_noclip_y):
        ax1.text(n, y3 * 1.18, f"{y3:.1f}", ha="center", fontsize=8.0, color=PALETTE["BC (Direct)"], fontweight="bold")
        ax1.text(n, y1 * 1.18 if n == 3 else y1 * 1.15, f"{y1:.3f}", ha="center", fontsize=7.8, color="#1B6E1B")
    ax1.set_yscale("log")
    ax1.set_xticks(nfes)
    ax1.set_ylim(0.015, 320)
    ax1.set_xlabel("Number of Function Evaluations (NFE)", fontsize=10.2)
    ax1.set_ylabel("Mean L2 Action Deviation (log scale)", fontsize=10.2)
    ax1.set_title("State Discretization Error (Different Ref Grids Noted)", fontsize=11.0, fontweight="bold")
    ax1.legend(loc="center right", fontsize=8.0, frameon=True)

    # 右图：Image 200 种子独立配对测试（T4, 200000..200199）
    p_bc = _load(rev_dir / "paired200_bc_image.json")[0]
    p_ddim = {r["effective_nfe"]: r for r in _load(rev_dir / "paired200_ddim_image.json")}
    p_flow = {r["effective_nfe"]: r for r in _load(rev_dir / "paired200_flow_image.json")}
    items = [
        ("BC\n(NFE=1)", p_bc, PALETTE["BC (Direct)"]),
        ("DDIM\n(NFE=3)", p_ddim[3], "#7FB3D5"),
        ("Flow\n(NFE=3)", p_flow[3], "#7DCEA0"),
        ("DDIM\n(NFE=5)", p_ddim[5], PALETTE["Diffusion (DDIM)"]),
        ("Flow\n(NFE=5)", p_flow[5], PALETTE["Flow Matching (Euler)"]),
    ]
    x = np.arange(len(items))
    srs, elos, ehis, covs = [], [], [], []
    for _, row, _ in items:
        s, l, h = _sr_with_err_pct(row)
        srs.append(s)
        elos.append(l)
        ehis.append(h)
        covs.append(row["mean_max_coverage"] * 100.0)
    w = 0.36
    bars1 = ax2.bar(
        x - w / 2,
        srs,
        yerr=[elos, ehis],
        capsize=3.5,
        width=w,
        color=[c for _, _, c in items],
        edgecolor="black",
        linewidth=0.6,
        label="Success Rate % (Wilson 95% CI)",
    )
    bars2 = ax2.bar(
        x + w / 2,
        covs,
        width=w,
        color=[c for _, _, c in items],
        alpha=0.38,
        edgecolor="black",
        linewidth=0.6,
        hatch="//",
        label="Mean Max Coverage (%)",
    )
    for b, s, h in zip(bars1, srs, ehis):
        ax2.text(b.get_x() + b.get_width() / 2, s + h + 1.5, f"{s:.1f}%", ha="center", fontsize=7.8, fontweight="bold")
    for b, cv in zip(bars2, covs):
        ax2.text(b.get_x() + b.get_width() / 2, cv + 1.5, f"{cv:.1f}%", ha="center", fontsize=7.8, color="#333333")
    ax2.set_xticks(x)
    ax2.set_xticklabels([k for k, _, _ in items], fontsize=8.8)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("Percentage (%)", fontsize=10.2)
    ax2.set_title("Image Paired Test (T4, Independent Seeds 200000..200199, n=200)", fontsize=10.8, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    fig.suptitle(
        "Discretization Stability (State) & Independent 200-Seed Evaluation (Image)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def plot_mechanism_controls(rev_dir: Path, out_path: Path) -> None:
    """图 7：Part 5 同协议（186 局训练 / 200000 选模 / 单种子）机理对照三联图，绝不与旧模型混表。"""
    req = [
        rev_dir / "eval_ood_flow_base.json",
        rev_dir / "eval_ood_flow_wm_causal.json",
        rev_dir / "eval_ood_flow_wm_legacy.json",
        rev_dir / "eval_ood_flow_bn.json",
        rev_dir / "eval_flow_image_base.json",
        rev_dir / "eval_flow_image_6x6.json",
    ]
    if not all(p.exists() for p in req):
        print("[Skip] Part 5 control JSONs incomplete.")
        return

    ood_base = {r["ood_mode"]: r for r in _load(rev_dir / "eval_ood_flow_base.json")}
    ood_wmc = {r["ood_mode"]: r for r in _load(rev_dir / "eval_ood_flow_wm_causal.json")}
    ood_wml = {r["ood_mode"]: r for r in _load(rev_dir / "eval_ood_flow_wm_legacy.json")}
    ood_bn = {r["ood_mode"]: r for r in _load(rev_dir / "eval_ood_flow_bn.json")}
    img_base = {r["effective_nfe"]: r for r in _load(rev_dir / "eval_flow_image_base.json")}
    img_6x6 = {r["effective_nfe"]: r for r in _load(rev_dir / "eval_flow_image_6x6.json")}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=220)

    # 子图 A：WM 三方对照（Mean Max Coverage，30 局）
    modes = ["none", "brightness", "color_jitter", "gaussian_noise"]
    mlabs = ["Clean", "Bright\n(-35%)", "Color\nJitter", "Gauss\nNoise"]
    x = np.arange(len(modes))
    w = 0.26
    for i, (name, d, col) in enumerate([
        ("Base (No WM)", ood_base, PALETTE["Flow Matching (Euler)"]),
        ("WM Causal", ood_wmc, PALETTE["Flow + WorldModel"]),
        ("WM Legacy", ood_wml, PALETTE["Flow + WM (Legacy)"]),
    ]):
        ys = [d[m]["mean_max_coverage"] for m in modes]
        ax1.bar(x + (i - 1) * w, ys, width=w * 0.92, label=name, color=col, edgecolor="black", linewidth=0.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mlabs, fontsize=8.8)
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("Mean Max Coverage (n=30)", fontsize=9.8)
    ax1.set_title("A. Same-Protocol WM Control", fontsize=10.6, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    # 子图 B：GN vs BN（Clean & Brightness，Mean Coverage + SR 标注）
    bmodes = ["none", "brightness"]
    blabs = ["Clean (ID)", "Brightness (-35%)"]
    xb = np.arange(len(bmodes))
    wb = 0.34
    for i, (name, d, col) in enumerate([
        ("GroupNorm (Base)", ood_base, PALETTE["Flow Matching (Euler)"]),
        ("BatchNorm", ood_bn, PALETTE["Flow + BatchNorm"]),
    ]):
        covs = [d[m]["mean_max_coverage"] for m in bmodes]
        srs = [d[m]["success_rate"] * 100.0 for m in bmodes]
        bars = ax2.bar(xb + (i - 0.5) * wb, covs, width=wb * 0.92, label=name, color=col, edgecolor="black", linewidth=0.55)
        for b, cv, sr in zip(bars, covs, srs):
            ax2.text(b.get_x() + b.get_width() / 2, cv + 0.02, f"{cv:.3f}\n({sr:.0f}% SR)", ha="center", fontsize=7.8, fontweight="bold")
    ax2.annotate(
        "Brightness: p=0.0039 (SR)\nKeypoint shift: 0.01 vs 37.9 px",
        xy=(1.0, 0.77),
        ha="center",
        fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FDEDEC", ec="#C0392B", lw=0.7),
    )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(blabs, fontsize=9.2)
    ax2.set_ylim(0, 0.88)
    ax2.set_ylabel("Mean Max Coverage (n=30)", fontsize=9.8)
    ax2.set_title("B. GroupNorm vs BatchNorm", fontsize=10.6, fontweight="bold")
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True)

    # 子图 C：3x3 vs 6x6 特征图（50 局 SR + Wilson 95% CI）
    nfes = [5, 10]
    xc = np.arange(len(nfes))
    wc = 0.34
    for i, (name, d, col) in enumerate([
        ("3x3 Feat (Base)", img_base, PALETTE["Flow Matching (Euler)"]),
        ("6x6 Feat (stride=1)", img_6x6, PALETTE["Flow 6x6 Feat"]),
    ]):
        stats = [_sr_with_err_pct(d[n]) for n in nfes]
        srs = [t[0] for t in stats]
        elos = [t[1] for t in stats]
        ehis = [t[2] for t in stats]
        bars = ax3.bar(
            xc + (i - 0.5) * wc,
            srs,
            yerr=[elos, ehis],
            capsize=3.5,
            width=wc * 0.92,
            label=name,
            color=col,
            edgecolor="black",
            linewidth=0.55,
        )
        for b, s, h in zip(bars, srs, ehis):
            ax3.text(b.get_x() + b.get_width() / 2, s + h + 1.5, f"{s:.0f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax3.set_xticks(xc)
    ax3.set_xticklabels(["Flow Euler\n(NFE=5)", "Flow Euler\n(NFE=10)"], fontsize=9.2)
    ax3.set_ylim(0, 60)
    ax3.set_ylabel("Success Rate % (Wilson 95% CI, n=50)", fontsize=9.8)
    ax3.set_title("C. Feature Map 3x3 vs 6x6", fontsize=10.6, fontweight="bold")
    ax3.legend(loc="upper right", fontsize=7.8, frameon=True)

    fig.suptitle(
        "Same-Protocol Image Mechanism Controls (186/20 Split, 1 Training Seed Each, Eval on T4 Seeds 100000+)",
        fontsize=11.3,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="从 results/ 生成全套高清实验图")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    plot_state_pareto(args.results_dir, args.out_dir / "fig1_state_nfe_pareto.png")
    plot_image_pareto(args.results_dir, args.out_dir / "fig2_image_nfe_pareto.png")
    plot_horizon_ablation(args.results_dir, args.out_dir / "fig3_horizon_ablation.png")
    plot_visual_ood_and_wm(args.results_dir, args.out_dir / "fig4_visual_ood_and_wm.png")

    rev_dir = args.results_dir / "review_v2"
    if rev_dir.exists():
        plot_valsplit_losses(rev_dir, args.out_dir / "fig5_valsplit_loss_curves.png")
        plot_discretization_and_image200(rev_dir, args.out_dir / "fig6_discretization_and_paired200.png")
        plot_mechanism_controls(rev_dir, args.out_dir / "fig7_mechanism_controls.png")


if __name__ == "__main__":
    main()
