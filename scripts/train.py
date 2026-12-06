"""统一训练入口：严格隔离 train/val 轨迹划分与独立选模种子，支持全部审查对照开关。

核心修复（对照 10 号审查文档第 1、2 节）：
1. 默认按固定种子留出 20 条轨迹做验证集（--val-episodes 20），归一化统计量仅在训练局上拟合；
2. 每 --val-every 1000 步计算留出验证集上的 val_loss 并记录进 train_history.json；
3. 中途闭环选 best.pt 改用独立验证种子 --eval-seed-start 200000（绝不碰测试种子 100000..100049）；
4. 开启 --use-world-model 时，Dataset 自动启用 return_next_obs=True 实现严格前向因果对齐 (z_t, a_t) -> z_{t+1}；
5. 支持全部对照开关：--use-bn、--high-res-feat、--time-scale、--wm-alignment。
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import PushTDataset, load_pusht_zarr, split_episode_indices
from src.env import PushTEvaluator
from src.policies import build_policy
from src.utils import EMAModel, resolve_device, save_checkpoint, set_seed


def _get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT_DIR), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def build_cosine_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


@torch.no_grad()
def evaluate_val_loss(
    policy: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_batches: int = 20,
) -> Dict[str, float]:
    """在留出验证轨迹上计算固定批数的验证损失（用固定种子确保不同 step 间噪声可比）。"""
    was_training = policy.training
    policy.eval()
    # 保存并固定局部随机数，避免 Diffusion/Flow 验证 loss 因随机时间步采样剧烈抖动
    rng_cpu = torch.get_rng_state()
    rng_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(12345)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(12345)

    sums: Dict[str, float] = {}
    count = 0
    try:
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                _, metrics = policy.compute_loss(batch)
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + float(v)
            count += 1
    finally:
        torch.set_rng_state(rng_cpu)
        if rng_cuda is not None:
            torch.cuda.set_rng_state_all(rng_cuda)
        if was_training:
            policy.train()

    if count == 0:
        return {}
    return {f"val_{k}": v / count for k, v in sums.items()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PushT 三范式公平对比训练脚本（带验证集划分与独立选模种子）")
    p.add_argument("--policy", type=str, required=True, choices=["bc", "diffusion", "flow"])
    p.add_argument("--obs-mode", type=str, default="state", choices=["state", "image"])
    p.add_argument("--zarr-path", type=Path, default=Path("data/pusht_cchi_v7_replay.zarr"))
    p.add_argument("--out-dir", type=Path, default=None)

    # 数据划分（默认留 20 局做验证集，防止泄漏）
    p.add_argument("--val-episodes", type=int, default=20, help="留出验证轨迹局数（0 表示全量训练）")
    p.add_argument("--split-seed", type=int, default=42)

    # Horizon 与网络骨架超参
    p.add_argument("--obs-horizon", type=int, default=2)
    p.add_argument("--pred-horizon", type=int, default=16)
    p.add_argument("--action-horizon", type=int, default=8)
    p.add_argument("--down-dims", type=int, nargs=3, default=[128, 256, 512])
    p.add_argument("--cond-dim", type=int, default=256)
    p.add_argument("--frame-latent-dim", type=int, default=128)

    # 审查对照开关
    p.add_argument("--use-bn", action="store_true", help="Image 模式保留 ResNet18 原生 BatchNorm2d（对照实验）")
    p.add_argument("--high-res-feat", action="store_true", help="Image 模式将特征图从 3x3 提升为 6x6（对照实验）")
    p.add_argument("--time-scale", type=float, default=100.0, help="Flow Matching 时间编码缩放倍率（消融用）")

    # 训练超参
    p.add_argument("--total-steps", type=int, default=15000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-6)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--ema-decay", type=float, default=0.995)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="CUDA 下开启自动混合精度（L4/A100 用 BF16，T4 用 FP16）")

    # 可选世界模型彩蛋（默认严格前向因果对齐）
    p.add_argument("--use-world-model", action="store_true")
    p.add_argument("--wm-loss-weight", type=float, default=0.1)
    p.add_argument("--wm-alignment", type=str, default="causal", choices=["causal", "legacy_buggy"])

    # 验证与独立闭环选模配置（注意：选模默认从 200000 起，绝不碰 100000 起测试集！）
    p.add_argument("--val-every", type=int, default=1000, help="每隔多少步计算留出验证集 loss")
    p.add_argument("--eval-every", type=int, default=5000)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--eval-seed-start", type=int, default=200000, help="独立选模种子起点（严禁与最终测试种子重叠）")
    p.add_argument("--eval-steps", type=int, default=10)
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
    # 关键修复：PyTorch 2.x 的 is_bf16_supported() 默认含软件模拟，会在 T4 (sm_75) 返回 True 导致暴慢 30 倍！
    # 仅在 Ampere 及以上架构 (sm_80+, 如 L4/A100) 才启用硬件原生 BF16，T4 走硬件 FP16 + GradScaler。
    has_native_bf16 = (
        use_amp
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    amp_dtype = torch.bfloat16 if has_native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    run_name = f"{args.policy}_{args.obs_mode}" + ("_wm" if args.use_world_model else "")
    out_dir = args.out_dir or (Path("outputs") / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)

    amp_tag = f" | amp={str(amp_dtype).split('.')[-1]}" if use_amp else ""
    print(f"==> 启动训练: {run_name} | device={device}{amp_tag} | total_steps={args.total_steps}")

    raw_data = load_pusht_zarr(args.zarr_path, load_images=(args.obs_mode == "image"))
    num_episodes = len(raw_data["episode_ends"])
    train_ids, val_ids = split_episode_indices(
        num_episodes=num_episodes,
        val_episodes=args.val_episodes,
        seed=args.split_seed,
    )
    need_next_obs = bool(args.use_world_model and args.wm_alignment == "causal")

    train_dataset = PushTDataset(
        raw_data=raw_data,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        obs_mode=args.obs_mode,
        episode_indices=train_ids,
        normalizers=None,  # 严格仅在训练集局上拟合归一化统计量
        return_next_obs=need_next_obs,
    )
    val_loader = None
    if val_ids:
        val_dataset = PushTDataset(
            raw_data=raw_data,
            obs_horizon=args.obs_horizon,
            pred_horizon=args.pred_horizon,
            obs_mode=args.obs_mode,
            episode_indices=val_ids,
            normalizers=train_dataset.normalizers,  # 验证集复用训练集统计量
            return_next_obs=need_next_obs,
        )
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)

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
    loader = DataLoader(train_dataset, **loader_kwargs)

    policy = build_policy(
        policy_type=args.policy,
        obs_mode=args.obs_mode,
        obs_horizon=args.obs_horizon,
        pred_horizon=args.pred_horizon,
        frame_latent_dim=args.frame_latent_dim,
        cond_dim=args.cond_dim,
        down_dims=tuple(args.down_dims),
        use_bn=args.use_bn,
        high_res_feat=args.high_res_feat,
        use_world_model=args.use_world_model,
        wm_loss_weight=args.wm_loss_weight,
        wm_alignment=args.wm_alignment,  # type: ignore[arg-type]
        time_scale=args.time_scale,
    ).to(device)
    ema = EMAModel(policy, max_decay=args.ema_decay)

    print(
        f"==> 轨迹划分: train={len(train_ids)} 局 ({len(train_dataset)} 样本), "
        f"val={len(val_ids)} 局 | 核心参数量: {policy.count_parameters():,}"
        + (f" | wm={args.wm_alignment}" if args.use_world_model else "")
    )

    optimizer = torch.optim.AdamW(
        policy.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = build_cosine_lr_scheduler(optimizer, args.warmup_steps, args.total_steps)

    evaluator = PushTEvaluator(
        normalizers=train_dataset.normalizers,
        obs_mode=args.obs_mode,
        obs_horizon=args.obs_horizon,
        action_horizon=args.action_horizon,
        max_steps=300,
        device=device,
        seed_policy_per_episode=True,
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
        "use_bn": args.use_bn,
        "high_res_feat": args.high_res_feat,
        "time_scale": args.time_scale,
        "use_world_model": args.use_world_model,
        "wm_loss_weight": args.wm_loss_weight,
        "wm_alignment": args.wm_alignment,
        "num_train_steps": 100,
        "total_steps": args.total_steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "train_episode_indices": train_ids,
        "val_episode_indices": val_ids,
        "eval_seed_start": args.eval_seed_start,
        "git_commit": _get_git_commit(),
        "torch_version": torch.__version__,
    }

    history = {"config": config, "train_loss": [], "val_loss": [], "eval_logs": []}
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

        if val_loader is not None and args.val_every > 0 and (step % args.val_every == 0 or step == args.total_steps):
            val_metrics = evaluate_val_loss(ema.model, val_loader, device, amp_dtype, use_amp)
            history["val_loss"].append({"step": step, **val_metrics})
            tqdm.write(
                f"[Val  {step:5d}] train_loss={metrics['action_loss']:.5f} | "
                f"val_loss={val_metrics.get('val_action_loss', float('nan')):.5f}"
            )

        if args.eval_every > 0 and (step % args.eval_every == 0 or step == args.total_steps):
            eval_seeds = range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes)
            summary = evaluator.evaluate(
                ema.model,
                seeds=eval_seeds,
                num_inference_steps=args.eval_steps,
            )
            log_item = {
                "step": step,
                "eval_seed_start": args.eval_seed_start,
                "num_episodes": summary["num_episodes"],
                "num_success": summary["num_success"],
                "success_rate": summary["success_rate"],
                "mean_max_reward": summary["mean_max_reward"],
                "mean_max_coverage": summary["mean_max_coverage"],
                "mean_infer_ms": summary["mean_infer_ms"],
                "elapsed_sec": time.perf_counter() - t_start,
            }
            history["eval_logs"].append(log_item)
            tqdm.write(
                f"[Step {step:5d} | ValSeeds {args.eval_seed_start}..] "
                f"SR={summary['success_rate']*100:5.1f}% ({summary['num_success']}/{summary['num_episodes']}) | "
                f"Reward={summary['mean_max_reward']:.3f} | "
                f"Cov={summary['mean_max_coverage']:.3f}"
            )

            if summary["mean_max_reward"] >= best_reward:
                best_reward = summary["mean_max_reward"]
                save_checkpoint(
                    out_dir / "best.pt",
                    policy,
                    ema.model,
                    train_dataset.normalizers,
                    config,
                    step=step,
                    metrics=log_item,
                )

    save_checkpoint(
        out_dir / "last.pt",
        policy,
        ema.model,
        train_dataset.normalizers,
        config,
        step=args.total_steps,
        metrics=history["eval_logs"][-1] if history["eval_logs"] else {},
    )
    (out_dir / "train_history.json").write_text(
        json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"==> 训练完成！耗时 {(time.perf_counter() - t_start)/60:.1f} min | "
        f"最优验证闭环 Reward={best_reward:.3f} | 输出目录: {out_dir}"
    )


if __name__ == "__main__":
    main()
