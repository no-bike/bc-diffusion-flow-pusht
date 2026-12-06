"""统一闭环评测与消融扫描脚本（逐局落盘 + 按局配对种子 + 完整元数据 + Wilson 95% CI）。

审查修复（对照 10 号文档第 1、3、4、6 节）：
1. 完整元数据写入 JSON：ckpt_path、ckpt_step、use_ema、clip_sample、git_commit、torch/gym-pusht 版本、seed_start；
2. 逐局明细 `episodes` 全部落盘（seed/success/max_reward/max_coverage/steps/mean_replan_jump_px），
   且每局开始重置 `torch.manual_seed(seed)`，支持严格配对 McNemar / Wilcoxon 检验；
3. 自动汇报 Wilson 95% 置信区间与失败局覆盖率落在 [0.90, 0.95) 的局数；
4. 支持 `--no-clip-sample`（DDIM 截断对照）、`--no-ema`（EMA 消融）、`cutout_fixed` / `cutout_corner` 对照；
5. 术语修正：将推理吞吐明确命名为 `infer_throughput_hz`（环境步长 0.1s，T_a=8 对应重规划周期 0.8s）。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch

from src.env import PushTEvaluator, save_rollout_gif
from src.policies import DiffusionPolicy, FlowMatchingPolicy
from src.utils import load_checkpoint, resolve_device, set_seed


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "unknown"


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """计算二项比例的 Wilson 95% 置信区间。"""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PushT 统一闭环评测与消融扫描脚本（逐局配对落盘版）")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--num-episodes", type=int, default=50)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--nfe-sweep", type=str, default="10")
    p.add_argument(
        "--sampler",
        type=str,
        default=None,
        choices=["ddpm", "ddim", "euler", "midpoint"],
    )
    p.add_argument("--action-horizons", type=str, default=None)
    p.add_argument("--ood-modes", type=str, default="none")
    p.add_argument("--ood-severity", type=float, default=1.0)
    p.add_argument("--save-gif", action="store_true")
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-ema", action="store_true", help="加载原始权重而非 EMA 权重（EMA 消融用）")
    p.add_argument("--no-clip-sample", action="store_true", help="关闭 Diffusion 采样期 x0_hat 截断（机理对照用）")
    p.add_argument("--no-episode-seed", action="store_true", help="关闭按局重置策略噪声种子（默认开启以支持配对检验）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = resolve_device(args.device)

    policy, normalizers, cfg = load_checkpoint(args.ckpt, device=device, use_ema=not args.no_ema)
    policy_type = cfg["policy_type"]

    if args.sampler is not None:
        if isinstance(policy, DiffusionPolicy) and args.sampler in ("ddpm", "ddim"):
            policy.default_sampler = args.sampler  # type: ignore[assignment]
        elif isinstance(policy, FlowMatchingPolicy) and args.sampler in ("euler", "midpoint"):
            policy.default_solver = args.sampler  # type: ignore[assignment]

    if args.no_clip_sample and isinstance(policy, DiffusionPolicy):
        policy.clip_sample = False

    nfe_list = [1] if policy_type == "bc" else _parse_int_list(args.nfe_sweep)
    ta_list = (
        _parse_int_list(args.action_horizons)
        if args.action_horizons
        else [int(cfg.get("action_horizon", 8))]
    )
    ood_list = _parse_str_list(args.ood_modes)
    seeds = list(range(args.seed_start, args.seed_start + args.num_episodes))

    git_commit = _get_git_commit()
    torch_ver = torch.__version__
    gym_pusht_ver = _pkg_version("gym-pusht")
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)

    records = []
    gif_dir = args.ckpt.parent / "gifs"

    for ood_mode in ood_list:
        for ta in ta_list:
            for nfe in nfe_list:
                evaluator = PushTEvaluator(
                    normalizers=normalizers,
                    obs_mode=cfg["obs_mode"],
                    obs_horizon=cfg["obs_horizon"],
                    action_horizon=ta,
                    max_steps=300,
                    device=device,
                    ood_mode=ood_mode,  # type: ignore[arg-type]
                    ood_severity=args.ood_severity,
                    seed_policy_per_episode=not args.no_episode_seed,
                )

                # 先完整跑 1 局预热 GPU/PyTorch 内核，不计入正式统计
                _ = evaluator.rollout_episode(policy, seed=seeds[0], num_inference_steps=nfe)

                if args.no_episode_seed:
                    set_seed(42)

                summary = evaluator.evaluate(
                    policy=policy,
                    seeds=seeds,
                    num_inference_steps=nfe,
                    record_first_n=(min(5, len(seeds)) if args.save_gif else 0),
                    record_ood_view=(ood_mode != "none" and cfg["obs_mode"] == "image"),
                )

                sampler_name = (
                    args.sampler
                    or getattr(policy, "default_sampler", None)
                    or getattr(policy, "default_solver", "direct")
                )
                effective_nfe = (2 * nfe) if sampler_name == "midpoint" else nfe
                ci_low, ci_high = wilson_ci(summary["num_success"], summary["num_episodes"])

                row = {
                    "ckpt_path": str(args.ckpt),
                    "ckpt_step": int(cfg.get("_ckpt_step", -1)),
                    "use_ema": not args.no_ema,
                    "clip_sample": bool(getattr(policy, "clip_sample", False)),
                    "seed_policy_per_episode": not args.no_episode_seed,
                    "git_commit": git_commit,
                    "torch_version": torch_ver,
                    "gym_pusht_version": gym_pusht_ver,
                    "device_name": device_name,
                    "policy": policy_type,
                    "obs_mode": cfg["obs_mode"],
                    "use_bn": bool(cfg.get("use_bn", False)),
                    "high_res_feat": bool(cfg.get("high_res_feat", False)),
                    "use_world_model": bool(cfg.get("use_world_model", False)),
                    "wm_alignment": cfg.get("wm_alignment", "none"),
                    "sampler": sampler_name,
                    "steps_arg": nfe,
                    "effective_nfe": effective_nfe,
                    "obs_horizon": cfg["obs_horizon"],
                    "pred_horizon": cfg["pred_horizon"],
                    "action_horizon": ta,
                    "ood_mode": ood_mode,
                    "ood_severity": args.ood_severity,
                    "seed_start": args.seed_start,
                    "num_episodes": summary["num_episodes"],
                    "num_success": summary["num_success"],
                    "success_rate": summary["success_rate"],
                    "wilson_ci95_low": ci_low,
                    "wilson_ci95_high": ci_high,
                    "mean_max_reward": summary["mean_max_reward"],
                    "mean_max_coverage": summary["mean_max_coverage"],
                    "mean_steps": summary["mean_steps"],
                    "mean_infer_ms": summary["mean_infer_ms"],
                    "p95_infer_ms": summary["p95_infer_ms"],
                    "infer_throughput_hz": summary["infer_throughput_hz"],
                    "mean_replan_jump_px": summary["mean_replan_jump_px"],
                    "fail_cov_090_095_count": summary["fail_cov_090_095_count"],
                    "episodes": [ep.to_dict() for ep in summary["episodes"]],
                }
                records.append(row)

                print(
                    f"[{policy_type:9s} | {sampler_name:8s} | NFE={effective_nfe:3d} | "
                    f"Ta={ta:2d} | OOD={ood_mode:13s} | step={row['ckpt_step']}] "
                    f"SR={row['success_rate']*100:5.1f}% ({row['num_success']}/{row['num_episodes']}, "
                    f"95%CI [{ci_low*100:.1f}%, {ci_high*100:.1f}%]) | "
                    f"Cov={row['mean_max_coverage']:.3f} | Rew={row['mean_max_reward']:.3f} | "
                    f"NearMiss[0.90,0.95)={row['fail_cov_090_095_count']} | "
                    f"Jump={row['mean_replan_jump_px']:.1f}px | "
                    f"Lat={row['mean_infer_ms']:.1f}ms (P95 {row['p95_infer_ms']:.1f}ms, "
                    f"{row['infer_throughput_hz']:.1f} chunks/s)",
                    flush=True,
                )

                if args.save_gif:
                    recorded = [ep for ep in summary["episodes"] if ep.frames]
                    succ = next((ep for ep in recorded if ep.success), None)
                    fail = next((ep for ep in recorded if not ep.success), None)
                    tag = f"{policy_type}_{sampler_name}_nfe{nfe}_ta{ta}_{ood_mode}"
                    if succ is not None:
                        p_gif = save_rollout_gif(succ.frames, gif_dir / f"{tag}_success.gif")
                        print(f"  -> 已保存成功 GIF: {p_gif}", flush=True)
                    if fail is not None:
                        p_gif = save_rollout_gif(fail.frames, gif_dir / f"{tag}_fail.gif")
                        print(f"  -> 已保存失败 GIF: {p_gif}", flush=True)

    out_json = args.out_json or (args.ckpt.parent / "eval_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"==> 评测结果（含逐局明细与元数据）已写入: {out_json}", flush=True)


if __name__ == "__main__":
    main()
