"""10 号审查文档全套机理诊断脚本（零黑盒定量检验）。

支持 5 个独立诊断子任务：
  1. wm-shortcut      : 同初始化下对比旧错位 (z_{t-1}, a_t)->z_t 与新因果 (z_t, a_t)->z_{t+1} 的 wm_loss 曲线
  2. time-scale       : State 模式 2000 步消融 time_scale ∈ {1, 10, 100} 的训练与留出验证 loss
  3. discretization   : 固定同一批初始噪声，计算 Flow(Euler) 与 DDIM 在 N=3/5/10/20/100 相对 N=1000 的 ‖x_N - x_1000‖
  4. cutout-keypoints : 量化 clean vs cutout(中心) vs cutout_corner vs brightness 下 512 个 SpatialSoftmax 关键点位移
  5. inspect-ckpts    : 一键导出目录下全部 checkpoint 的训练步数 step、版本信息与配置摘要
"""

from __future__ import annotations

import argparse
import copy
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data import PushTDataset, load_pusht_zarr, split_episode_indices
from src.env import apply_visual_ood, make_pusht_env
from src.models import ImageObsEncoder
from src.policies import DiffusionPolicy, FlowMatchingPolicy, build_policy
from src.utils import load_checkpoint, resolve_device, set_seed


def run_wm_shortcut_diag(zarr_path: Path, steps: int, out_json: Path, device: torch.device) -> None:
    """诊断 1：同初始化对比 legacy_buggy vs causal 的 wm_loss 收敛差异。"""
    raw = load_pusht_zarr(zarr_path, load_images=False)
    train_ids, val_ids = split_episode_indices(len(raw["episode_ends"]), val_episodes=20, seed=42)

    train_ds = PushTDataset(raw, obs_mode="state", episode_indices=train_ids, return_next_obs=True)
    val_ds = PushTDataset(
        raw, obs_mode="state", episode_indices=val_ids, normalizers=train_ds.normalizers, return_next_obs=True
    )
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    set_seed(42)
    base_policy = build_policy(
        "flow", obs_mode="state", down_dims=(64, 128, 256), use_world_model=True, wm_alignment="causal"
    )
    init_state = copy.deepcopy(base_policy.state_dict())

    results: Dict[str, List[Dict[str, float]]] = {}
    for align in ("legacy_buggy", "causal"):
        set_seed(42)
        pol = build_policy(
            "flow",
            obs_mode="state",
            down_dims=(64, 128, 256),
            use_world_model=True,
            wm_alignment=align,  # type: ignore[arg-type]
            wm_loss_weight=1.0,
        ).to(device)
        pol.load_state_dict(init_state)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4)

        curve: List[Dict[str, float]] = []
        it = iter(train_loader)
        for step in range(1, steps + 1):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            batch = {k: v.to(device) for k, v in batch.items()}
            pol.train()
            opt.zero_grad(set_to_none=True)
            loss, metrics = pol.compute_loss(batch)
            loss.backward()
            opt.step()

            if step == 1 or step % 50 == 0 or step == steps:
                pol.eval()
                val_wm_list = []
                with torch.no_grad():
                    for i, vb in enumerate(val_loader):
                        if i >= 10:
                            break
                        vb = {k: v.to(device) for k, v in vb.items()}
                        _, vm = pol.compute_loss(vb)
                        val_wm_list.append(vm["wm_loss"])
                val_wm = float(np.mean(val_wm_list))
                curve.append(
                    {
                        "step": step,
                        "train_wm_loss": metrics["wm_loss"],
                        "val_wm_loss": val_wm,
                        "train_action_loss": metrics["action_loss"],
                    }
                )
        results[align] = curve
        print(
            f"[wm-shortcut | {align:12s}] step={steps} "
            f"train_wm={curve[-1]['train_wm_loss']:.5f}, val_wm={curve[-1]['val_wm_loss']:.5f}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_json}")


def run_time_scale_diag(zarr_path: Path, steps: int, out_json: Path, device: torch.device) -> None:
    """诊断 2：State 模式快速消融 Flow Matching 的 time_scale ∈ {1, 10, 100}。"""
    raw = load_pusht_zarr(zarr_path, load_images=False)
    train_ids, val_ids = split_episode_indices(len(raw["episode_ends"]), val_episodes=20, seed=42)
    train_ds = PushTDataset(raw, obs_mode="state", episode_indices=train_ids)
    val_ds = PushTDataset(raw, obs_mode="state", episode_indices=val_ids, normalizers=train_ds.normalizers)
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    set_seed(42)
    init_state = copy.deepcopy(build_policy("flow", obs_mode="state", down_dims=(64, 128, 256)).state_dict())

    results: Dict[str, List[Dict[str, float]]] = {}
    for ts in (1.0, 10.0, 100.0):
        set_seed(42)
        pol = build_policy("flow", obs_mode="state", down_dims=(64, 128, 256), time_scale=ts).to(device)
        pol.load_state_dict(init_state)
        opt = torch.optim.AdamW(pol.parameters(), lr=3e-4)

        curve: List[Dict[str, float]] = []
        it = iter(train_loader)
        for step in range(1, steps + 1):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            batch = {k: v.to(device) for k, v in batch.items()}
            pol.train()
            opt.zero_grad(set_to_none=True)
            loss, metrics = pol.compute_loss(batch)
            loss.backward()
            opt.step()

            if step == 1 or step % 200 == 0 or step == steps:
                pol.eval()
                torch.manual_seed(999)
                v_losses = []
                with torch.no_grad():
                    for i, vb in enumerate(val_loader):
                        if i >= 10:
                            break
                        vb = {k: v.to(device) for k, v in vb.items()}
                        _, vm = pol.compute_loss(vb)
                        v_losses.append(vm["action_loss"])
                val_l = float(np.mean(v_losses))
                curve.append({"step": step, "train_loss": metrics["action_loss"], "val_loss": val_l})
        results[f"time_scale_{int(ts)}"] = curve
        print(
            f"[time-scale={int(ts):3d}] step={steps} "
            f"train_loss={curve[-1]['train_loss']:.5f}, val_loss={curve[-1]['val_loss']:.5f}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_json}")


@torch.no_grad()
def _sample_flow_from_noise(policy: FlowMatchingPolicy, obs_cond: torch.Tensor, x0: torch.Tensor, steps: int) -> torch.Tensor:
    b = x0.shape[0]
    x = x0.clone()
    dt = 1.0 / steps
    for i in range(steps):
        t = torch.full((b,), i * dt, device=x.device)
        x = x + dt * policy._predict_velocity(x, t, obs_cond)
    return x


@torch.no_grad()
def _sample_ddim_from_noise(
    policy: DiffusionPolicy,
    obs_cond: torch.Tensor,
    x0: torch.Tensor,
    steps: int,
    clip_sample: bool = True,
) -> torch.Tensor:
    b = x0.shape[0]
    device = x0.device
    # 支持 steps > num_train_steps（如用连续余弦插值做参考，或用 num_train_steps=100 做最大离散网格）
    max_k = policy.num_train_steps
    if steps <= max_k:
        step_indices = torch.linspace(max_k - 1, 0, steps, device=device).round().long()
    else:
        # 当 steps > 100 时对连续 k ∈ [K-1, 0] 做插值参考（与 100 步离散网格对比）
        step_indices = torch.linspace(max_k - 1, 0, max_k, device=device).round().long()

    x = x0.clone()
    n = len(step_indices)
    for idx in range(n):
        k = int(step_indices[idx].item())
        t_batch = torch.full((b,), k, device=device, dtype=torch.long)
        eps_pred = policy.backbone(x, t_batch, obs_cond)
        ab_k = policy.alphas_cumprod[k]
        sqrt_ab_k = torch.sqrt(ab_k)
        sqrt_1m_ab_k = torch.sqrt(1.0 - ab_k)
        x0_hat = (x - sqrt_1m_ab_k * eps_pred) / sqrt_ab_k
        if clip_sample:
            x0_hat = torch.clamp(x0_hat, -1.0, 1.0)
            eps_eff = (x - sqrt_ab_k * x0_hat) / torch.clamp(sqrt_1m_ab_k, min=1e-6)
        else:
            eps_eff = eps_pred
        if idx == n - 1:
            x = x0_hat
            break
        k_prev = int(step_indices[idx + 1].item())
        ab_prev = policy.alphas_cumprod[k_prev]
        x = torch.sqrt(ab_prev) * x0_hat + torch.sqrt(torch.clamp(1.0 - ab_prev, min=0.0)) * eps_eff
    return x


def run_discretization_diag(
    flow_ckpt: Path,
    diff_ckpt: Path,
    zarr_path: Path,
    out_json: Path,
    device: torch.device,
    num_samples: int = 64,
) -> None:
    """诊断 3：同初始噪声下计算 Flow(Euler) 和 DDIM 的 N 步 vs 参考步离散化误差 ‖x_N - x_ref‖。"""
    flow_pol, norms_f, cfg_f = load_checkpoint(flow_ckpt, device=device, use_ema=True)
    diff_pol, _, _ = load_checkpoint(diff_ckpt, device=device, use_ema=True)
    assert isinstance(flow_pol, FlowMatchingPolicy) and isinstance(diff_pol, DiffusionPolicy)

    raw = load_pusht_zarr(zarr_path, load_images=(cfg_f["obs_mode"] == "image"))
    _, val_ids = split_episode_indices(len(raw["episode_ends"]), val_episodes=20, seed=42)
    ds = PushTDataset(raw, obs_mode=cfg_f["obs_mode"], episode_indices=val_ids, normalizers=norms_f)
    loader = DataLoader(ds, batch_size=num_samples, shuffle=True)
    set_seed(42)
    batch = {k: v.to(device) for k, v in next(iter(loader)).items()}

    torch.manual_seed(2026)
    x0 = torch.randn((num_samples, flow_pol.pred_horizon, flow_pol.action_dim), device=device)

    with torch.no_grad():
        cond_f = flow_pol.encode_obs(batch)
        cond_d = diff_pol.encode_obs(batch)

        # Flow 参考解：1000 步 Euler ODE
        ref_flow_1000 = _sample_flow_from_noise(flow_pol, cond_f, x0, steps=1000)
        # DDIM 参考解：全 100 步离散网格（分别测 clip_sample=True 与 False）
        ref_ddim_clip = _sample_ddim_from_noise(diff_pol, cond_d, x0, steps=100, clip_sample=True)
        ref_ddim_noclip = _sample_ddim_from_noise(diff_pol, cond_d, x0, steps=100, clip_sample=False)

        report: Dict[str, Dict[str, Dict[str, float]]] = {
            "flow_euler_vs_1000": {},
            "ddim_clip_vs_100": {},
            "ddim_noclip_vs_100": {},
        }
        for nfe in (3, 5, 10, 20, 100):
            xf = _sample_flow_from_noise(flow_pol, cond_f, x0, steps=nfe)
            ef = (xf - ref_flow_1000).flatten(1).norm(dim=-1)
            report["flow_euler_vs_1000"][str(nfe)] = {
                "mean_l2": float(ef.mean()),
                "std_l2": float(ef.std()),
                "mean_rmse_per_dim": float((xf - ref_flow_1000).pow(2).mean().sqrt()),
            }

            xd_c = _sample_ddim_from_noise(diff_pol, cond_d, x0, steps=nfe, clip_sample=True)
            ed_c = (xd_c - ref_ddim_clip).flatten(1).norm(dim=-1)
            report["ddim_clip_vs_100"][str(nfe)] = {
                "mean_l2": float(ed_c.mean()),
                "std_l2": float(ed_c.std()),
                "mean_rmse_per_dim": float((xd_c - ref_ddim_clip).pow(2).mean().sqrt()),
            }

            xd_nc = _sample_ddim_from_noise(diff_pol, cond_d, x0, steps=nfe, clip_sample=False)
            ed_nc = (xd_nc - ref_ddim_noclip).flatten(1).norm(dim=-1)
            report["ddim_noclip_vs_100"][str(nfe)] = {
                "mean_l2": float(ed_nc.mean()),
                "std_l2": float(ed_nc.std()),
                "mean_rmse_per_dim": float((xd_nc - ref_ddim_noclip).pow(2).mean().sqrt()),
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_json}")


def run_cutout_keypoints_diag(image_ckpt: Path, out_json: Path, device: torch.device, num_frames: int = 30) -> None:
    """诊断 4：量化 clean vs cutout(中心) vs cutout_corner vs brightness 下的 SpatialSoftmax 关键点位移。"""
    pol, _, _ = load_checkpoint(image_ckpt, device=device, use_ema=True)
    assert isinstance(pol.obs_encoder, ImageObsEncoder)
    enc = pol.obs_encoder

    env = make_pusht_env("image")
    clean_imgs = []
    for s in range(100000, 100000 + num_frames):
        obs, _ = env.reset(seed=s)
        clean_imgs.append(np.transpose(obs["pixels"], (2, 0, 1)).astype(np.float32) / 255.0)
    env.close()

    clean_t = torch.from_numpy(np.stack(clean_imgs, axis=0)).to(device)  # [N, 3, 96, 96]

    with torch.no_grad():
        kp_clean = enc.extract_spatial_keypoints(clean_t)  # [N, 512, 2] in [-1, 1]
        # 顺手检查第一层 conv1+norm1 对 0.65 亮度缩放的激活变化
        conv1 = enc.backbone[0]
        norm1 = enc.backbone[1]
        act_clean = norm1(conv1(clean_t))
        act_dark = norm1(conv1(clean_t * 0.65))
        first_layer_rel_diff = float((act_dark - act_clean).norm() / act_clean.norm().clamp(min=1e-6))

        summary: Dict[str, object] = {
            "ckpt": str(image_ckpt),
            "use_bn": enc.use_bn,
            "feat_hw": enc.feat_hw,
            "first_layer_brightness_065_rel_l2_diff": first_layer_rel_diff,
            "keypoint_shift_px_96x96": {},
        }
        for mode in ("brightness", "color_jitter", "gaussian_noise", "cutout", "cutout_corner"):
            rng = np.random.default_rng(777)
            aug = np.stack([apply_visual_ood(im, mode=mode, severity=1.0, rng=rng) for im in clean_imgs], axis=0)
            kp_aug = enc.extract_spatial_keypoints(torch.from_numpy(aug).to(device))
            # [-1, 1] 映射到 96 像素：乘以 48.0
            shift_px = (kp_aug - kp_clean).norm(dim=-1) * 48.0  # [N, 512]
            summary["keypoint_shift_px_96x96"][mode] = {
                "mean_px": float(shift_px.mean()),
                "median_px": float(shift_px.median()),
                "p90_px": float(torch.quantile(shift_px, 0.90)),
                "max_px": float(shift_px.max()),
            }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_json}")


def run_inspect_ckpts(root_dir: Path, out_json: Path) -> None:
    """诊断 5：导出目录下全部 best.pt / last.pt 的训练步数 step 与运行环境版本。"""
    ckpts = sorted(root_dir.rglob("*.pt"))
    rows = []
    for p in ckpts:
        payload = torch.load(str(p), map_location="cpu", weights_only=False)
        cfg = payload.get("config", {})
        rows.append(
            {
                "path": str(p),
                "step": int(payload.get("step", -1)),
                "policy_type": cfg.get("policy_type"),
                "obs_mode": cfg.get("obs_mode"),
                "use_world_model": cfg.get("use_world_model", False),
                "wm_alignment": cfg.get("wm_alignment", "legacy_or_unset"),
                "use_bn": cfg.get("use_bn", False),
                "high_res_feat": cfg.get("high_res_feat", False),
                "val_episodes": len(cfg.get("val_episode_indices", [])),
                "metrics": payload.get("metrics", {}),
            }
        )
    env_info = {
        "torch_version": torch.__version__,
        "gym_pusht_version": importlib.metadata.version("gym-pusht"),
        "checkpoints": rows,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(env_info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(env_info, indent=2, ensure_ascii=False))
    print(f"[Saved] {out_json}")


def main() -> None:
    p = argparse.ArgumentParser(description="10 号审查文档全套机理定量诊断脚本")
    p.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["wm-shortcut", "time-scale", "discretization", "cutout-keypoints", "inspect-ckpts"],
    )
    p.add_argument("--zarr-path", type=Path, default=Path("data/pusht_cchi_v7_replay.zarr"))
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--flow-ckpt", type=Path, default=None)
    p.add_argument("--diff-ckpt", type=Path, default=None)
    p.add_argument("--image-ckpt", type=Path, default=None)
    p.add_argument("--root-dir", type=Path, default=Path("outputs"))
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    if args.task == "wm-shortcut":
        run_wm_shortcut_diag(args.zarr_path, args.steps, args.out_json, device)
    elif args.task == "time-scale":
        run_time_scale_diag(args.zarr_path, args.steps, args.out_json, device)
    elif args.task == "discretization":
        assert args.flow_ckpt and args.diff_ckpt
        run_discretization_diag(args.flow_ckpt, args.diff_ckpt, args.zarr_path, args.out_json, device)
    elif args.task == "cutout-keypoints":
        assert args.image_ckpt
        run_cutout_keypoints_diag(args.image_ckpt, args.out_json, device)
    elif args.task == "inspect-ckpts":
        run_inspect_ckpts(args.root_dir, args.out_json)


if __name__ == "__main__":
    main()
