"""统一训练入口：支持 BC / Diffusion Policy / Flow Matching Policy 公平同骨架训练。

用法示例：
  # 本机快速验证（State 模式）
  python scripts/train.py --policy flow --obs-mode state --total-steps 4000 --eval-every 1000

  # Colab GPU 完整主实验（Image 模式）
  python scripts/train.py --policy flow --obs-mode image --total-steps 30000 --batch-size 64
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import PushTDataset
from src.env import PushTEvaluator
from src.policies import build_policy
from src.utils import EMAModel, resolve_device, save_checkpoint, set_seed


def build_cosine_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    """线性 Warmup + 余弦退火学习率调度。"""

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PushT 三范式公平对比训练脚本")
    p.add_argument("--policy", type=str, required=True, choices=["bc", "diffusion", "flow"])
    p.add_argument("--obs-mode", type=str, default="state", choices=["state", "image"])
    p.add_argument("--zarr-path", type=Path, default=Path("data/pusht_cchi_v7_replay.zarr"))
    p.add_argument("--out-dir", type=Path, default=None, help="默认 outputs/{policy}_{obs_mode}")

    # Horizon 与网络骨架超参（三范式锁死同一组默认值）
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--pred-horizon", type=int, default=16)
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--down-dims", type=int, nargs=3, default=[128, 256, 512])
    p.add_argument("--cond-dim", type=int, default=256)
    p.add_argument("--frame-latent-dim", type=int, default=128)

    # 训练超参（按总步数对齐，保证公平对比）
    p.add_argument("--total-steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="CUDA 下开启自动混合精度（L4/A100 用 BF16，T4 用 FP16）")

    # 可选世界模型彩蛋
    p.add_argument("--use-world-model", action="store_true")
    p.add_argument("--wm-loss-weight", type=float, default=0.1)

    # 中途闭环评测配置
    p.add_argument("--eval-every", type=int, default=3000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-steps", type=int, default=10, help="中途评测的推理步数 (DDIM/Flow)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    run_name = f"{args.policy}_{args.obs_mode}" + ("_wm" if args.use_world_model else "")
    out_dir = args.out_dir or (Path("outputs") / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_tag = f" | amp={str(amp_dtype).split('.')[-1]}" if use_amp else ""
    print(f"==> 启动训练: {run_name} | device={device}{amp_tag} | total_steps={args.total_steps}")
    dataset = PushTDataset.from_zarr(
        zarr_path=args.zarr_path,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        obs_mode=args.obs_mode,
    )
    loader_kwargs = dict(
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    policy = build_policy(
        policy_type=args.policy,
        obs_mode=args.obs_mode,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        frame_latent_dim=args.frame_latent_dim,
        cond_dim=args.cond_dim,
        down_dims=tuple(args.down_dims),
        use_world_model=args.use_world_model,
        wm_loss_weight=args.wm_loss_weight,
    ).to(device)
    ema = EMAModel(policy, max_decay=args.ema_decay)

    print(
        f"==> 数据样本: {len(dataset)} | 核心参数量: {policy.count_parameters():,}"
        + (
            f" (含世界模型: {policy.count_parameters(include_world_model=True):,})"
            if args.use_world_model
            else ""
        )
    )

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_cosine_lr_scheduler(optimizer, args.warmup_steps, args.total_steps)

    evaluator = PushTEvaluator(
        normalizers=dataset.normalizers,
        obs_mode=args.obs_mode,
        obs_horizon=args.obs_horizon,
        action_horizon=args.action_horizon,
        max_steps=300,
        device=device,
    )

    config = {
        "policy_type": args.policy,
        "obs_mode": args.obs_mode,
        "obs_horizon": args.obs_horizon,
        "pred_horizon": args.pred_horizon,
        "action_horizon": args.action_horizon,
        "action_dim": 2,
        "frame_latent_dim": args.frame_latent_dim,
        "cond_dim": args.cond_dim,
        "down_dims": list(args.down_dims),
        "use_world_model": args.use_world_model,
        "wm_loss_weight": args.wm_loss_weight,
        "num_train_steps": 100,
        "total_steps": args.total_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
    }

    history = {"train_loss": [], "eval_logs": []}
    best_reward = -1.0
    data_iter = iter(loader)
    t_start = time.perf_counter()

    pbar = tqdm(range(1, args.total_steps + 1), desc=run_name)
    for step in pbar:
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        policy.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            loss, metrics = policy.compute_loss(batch)

        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(policy.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        ema.update(policy)

        if step % 50 == 0 or step == 1:
            history["train_loss"].append({"step": step, **metrics})
            pbar.set_postfix(
                loss=f"{metrics['total_loss']:.4f}",
                lr=f"{scheduler.get_last_lr()[0]:.1e}",
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
            eval_seeds = range(100000, 100000 + args.eval_episodes)
            summary = evaluator.evaluate(
                ema.model,
                seeds=eval_seeds,
                num_inference_steps=args.eval_steps,
            )
            log_item = {
                "step": step,
                "success_rate": summary["success_rate"],
                "mean_max_reward": summary["mean_max_reward"],
                "mean_max_coverage": summary["mean_max_coverage"],
                "mean_infer_ms": summary["mean_infer_ms"],
                "elapsed_sec": time.perf_counter() - t_start,
            }
            history["eval_logs"].append(log_item)
            tqdm.write(
                f"[Step {step:5d}] SR={summary['success_rate']*100:5.1f}% | "
                f"Reward={summary['mean_max_reward']:.3f} | "
                f"Cov={summary['mean_max_coverage']:.3f} | "
                f"Infer={summary['mean_infer_ms']:.2f}ms"
            )

            if summary["mean_max_reward"] >= best_reward:
                best_reward = summary["mean_max_reward"]
                save_checkpoint(
                    out_dir / "best.pt",
                    policy,
                    ema.model,
                    dataset.normalizers,
                    config,
                    step=step,
                    metrics=log_item,
                )

    save_checkpoint(
        out_dir / "last.pt",
        policy,
        ema.model,
        dataset.normalizers,
        config,
        step=args.total_steps,
        metrics=history["eval_logs"][-1] if history["eval_logs"] else {},
    )
    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"==> 训练完成！耗时 {(time.perf_counter() - t_start)/60:.1f} min | "
        f"最优闭环 Reward={best_reward:.3f} | 输出目录: {out_dir}"
    )


if __name__ == "__main__":
    main()
