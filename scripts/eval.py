"""统一闭环评测与消融扫描脚本（一键覆盖全部 4 大核心实验）。

用法示例：
  # 1) 标准 50 种子评测并导出最佳与失败 GIF
  python scripts/eval.py --ckpt outputs/flow_state/best.pt --num-episodes 50 --save-gif

  # 2) 实验 2：NFE 步数 vs 推理延迟帕累托曲线扫描
  python scripts/eval.py --ckpt outputs/flow_state/best.pt --nfe-sweep 100,20,10,5,3 --sampler euler --num-episodes 50

  # 3) 实验 3a：Execution Horizon (T_a) 消融扫描
  python scripts/eval.py --ckpt outputs/flow_state/best.pt --action-horizons 1,4,8,16 --num-episodes 50

  # 4) 实验 3b：视觉 OOD 扰动消融扫描（Image 模型）
  python scripts/eval.py --ckpt outputs/flow_image/best.pt --ood-modes none,brightness,color_jitter,gaussian_noise,cutout,combined --num-episodes 30
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.env import PushTEvaluator, save_rollout_gif
from src.policies import DiffusionPolicy, FlowMatchingPolicy
from src.utils import load_checkpoint, resolve_device, set_seed


def _parse_int_list(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_str_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PushT 统一闭环评测与消融扫描脚本")
    p.add_argument("--ckpt", type=Path, required=True, help="checkpoint 路径（best.pt / last.pt）")
    p.add_argument("--num-episodes", type=int, default=50, help="固定评测局数（默认 50）")
    p.add_argument("--seed-start", type=int, default=100000, help="评测起始种子")
    p.add_argument("--nfe-sweep", type=str, default="10", help="逗号分隔的推理步数列表，如 100,20,10,5,3")
    p.add_argument(
        "--sampler",
        type=str,
        default=None,
        choices=["ddpm", "ddim", "euler", "midpoint"],
        help="覆盖 Diffusion/Flow 默认采样器",
    )
    p.add_argument("--action-horizons", type=str, default=None, help="逗号分隔的执行步长消融，如 1,4,8,16")
    p.add_argument("--ood-modes", type=str, default="none", help="逗号分隔的视觉 OOD 模式列表")
    p.add_argument("--ood-severity", type=float, default=1.0)
    p.add_argument("--save-gif", action="store_true", help="保存第 1 个成功与第 1 个失败案例 GIF")
    p.add_argument("--out-json", type=Path, default=None, help="保存评测结果 JSON 路径")
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--no-ema", action="store_true", help="使用原始权重而非 EMA 权重")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(42)
    device = resolve_device(args.device)

    policy, normalizers, cfg = load_checkpoint(args.ckpt, device=device, use_ema=not args.no_ema)
    policy_type = cfg["policy_type"]

    # 如指定采样器，覆盖策略默认采样器
    if args.sampler is not None:
        if isinstance(policy, DiffusionPolicy) and args.sampler in ("ddpm", "ddim"):
            policy.default_sampler = args.sampler  # type: ignore[assignment]
        elif isinstance(policy, FlowMatchingPolicy) and args.sampler in ("euler", "midpoint"):
            policy.default_solver = args.sampler  # type: ignore[assignment]

    nfe_list = [1] if policy_type == "bc" else _parse_int_list(args.nfe_sweep)
    ta_list = (
        _parse_int_list(args.action_horizons)
        if args.action_horizons
        else [int(cfg.get("action_horizon", 8))]
    )
    ood_list = _parse_str_list(args.ood_modes)
    seeds = list(range(args.seed_start, args.seed_start + args.num_episodes))

    records = []
    gif_dir = args.ckpt.parent / "gifs"

    for ood_mode in ood_list:
        for ta in ta_list:
            for nfe in nfe_list:
                # 每次实验前重置 PyTorch 种子，保证随机采样起点可控
                set_seed(42)
                evaluator = PushTEvaluator(
                    normalizers=normalizers,
                    obs_mode=cfg["obs_mode"],
                    obs_horizon=cfg["obs_horizon"],
                    action_horizon=ta,
                    max_steps=300,
                    device=device,
                    ood_mode=ood_mode,  # type: ignore[arg-type]
                    ood_severity=args.ood_severity,
                )

                # 先预热 5 次前向，保证延迟测速不含首次编译/缓存冷启动
                first_res = evaluator.rollout_episode(policy, seed=seeds[0], num_inference_steps=nfe)
                del first_res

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

                row = {
                    "policy": policy_type,
                    "obs_mode": cfg["obs_mode"],
                    "use_world_model": bool(cfg.get("use_world_model", False)),
                    "sampler": sampler_name,
                    "steps_arg": nfe,
                    "effective_nfe": effective_nfe,
                    "obs_horizon": cfg["obs_horizon"],
                    "pred_horizon": cfg["pred_horizon"],
                    "action_horizon": ta,
                    "ood_mode": ood_mode,
                    "ood_severity": args.ood_severity,
                    "num_episodes": summary["num_episodes"],
                    "success_rate": summary["success_rate"],
                    "mean_max_reward": summary["mean_max_reward"],
                    "mean_max_coverage": summary["mean_max_coverage"],
                    "mean_steps": summary["mean_steps"],
                    "mean_infer_ms": summary["mean_infer_ms"],
                    "control_hz": summary["control_hz"],
                }
                records.append(row)

                print(
                    f"[{policy_type:9s} | {sampler_name:8s} | NFE={effective_nfe:3d} | "
                    f"Ta={ta:2d} | OOD={ood_mode:14s}] "
                    f"SR={row['success_rate']*100:5.1f}% | "
                    f"Reward={row['mean_max_reward']:.3f} | "
                    f"Cov={row['mean_max_coverage']:.3f} | "
                    f"Latency={row['mean_infer_ms']:.2f}ms ({row['control_hz']:.1f}Hz)"
                )

                if args.save_gif:
                    recorded = [ep for ep in summary["episodes"] if ep.frames]
                    succ = next((ep for ep in recorded if ep.success), None)
                    fail = next((ep for ep in recorded if not ep.success), None)
                    tag = f"{policy_type}_{sampler_name}_nfe{nfe}_ta{ta}_{ood_mode}"
                    if succ is not None:
                        p_gif = save_rollout_gif(succ.frames, gif_dir / f"{tag}_success.gif")
                        print(f"  -> 已保存成功 GIF: {p_gif}")
                    if fail is not None:
                        p_gif = save_rollout_gif(fail.frames, gif_dir / f"{tag}_fail.gif")
                        print(f"  -> 已保存失败 GIF: {p_gif}")

    out_json = args.out_json or (args.ckpt.parent / "eval_results.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"==> 评测结果已写入: {out_json}")


if __name__ == "__main__":
    main()
