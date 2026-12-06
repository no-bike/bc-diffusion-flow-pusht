"""PushT 闭环仿真评测器（Receding Horizon Control 滚动时域控制）。

关键设计说明：
1. 环境物理步长为 0.1s（10 个 0.01s pymunk 子步）；当 T_a=8 时每 0.8s 重规划一次（重规划需求 1.25 Hz）。
   统计字段 infer_throughput_hz = 1000 / mean_infer_ms 表示连续推理时的动作块吞吐率（chunks/s），
   而非机械臂底层伺服控制频率。
2. 按局配对随机种子：当 seed_policy_per_episode=True 时，每局开始前重置 torch.manual_seed(seed)，
   使不同模型与不同 NFE 在同一环境种子上共享配对的策略初始噪声流，支持严格的逐局配对统计检验。
3. 完整逐局统计：记录每局 success、max_reward、max_coverage、steps、mean/p95 延迟与相邻规划首步动作跳变距离。
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Protocol, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import gym_pusht  # noqa: F401
import imageio.v2 as imageio
import numpy as np
import torch

from src.data.normalizer import MinMaxNormalizer
from src.data.pusht_dataset import ObsMode
from src.env.visual_ood import OODMode, apply_visual_ood, sample_cutout_box


class ActionPolicy(Protocol):
    """闭环评测器依赖的最小策略协议。"""

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        ...


@dataclass
class EpisodeResult:
    """单局闭环评测完整结果（支持逐局 JSON 落盘与配对检验）。"""

    seed: int
    success: bool
    max_reward: float
    max_coverage: float
    steps: int
    num_replan: int
    mean_infer_ms: float
    p95_infer_ms: float = 0.0
    mean_replan_jump_px: float = 0.0
    frames: List[np.ndarray] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "success": self.success,
            "max_reward": self.max_reward,
            "max_coverage": self.max_coverage,
            "steps": self.steps,
            "num_replan": self.num_replan,
            "mean_infer_ms": self.mean_infer_ms,
            "p95_infer_ms": self.p95_infer_ms,
            "mean_replan_jump_px": self.mean_replan_jump_px,
        }


def make_pusht_env(obs_mode: ObsMode = "state", max_steps: int = 300) -> gym.Env:
    """创建与数据模式一致的 PushT 仿真环境。"""
    obs_type = "state" if obs_mode == "state" else "pixels_agent_pos"
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type=obs_type,
        render_mode="rgb_array",
        max_episode_steps=max_steps,
    )


def save_rollout_gif(
    frames: List[np.ndarray],
    save_path: str | Path,
    fps: int = 15,
    resize_to: int | None = 256,
) -> Path:
    """将单局仿真帧列表导出为轻量化 GIF。"""
    if not frames:
        raise ValueError("frames 为空，无法保存 GIF（请在 rollout 时传 record_video=True）。")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    processed = frames
    if resize_to is not None and frames[0].shape[0] != resize_to:
        from PIL import Image

        processed = [
            np.asarray(Image.fromarray(f).resize((resize_to, resize_to), Image.BILINEAR))
            for f in frames
        ]

    imageio.mimsave(str(out_path), processed, duration=1000.0 / fps, loop=0)
    return out_path


class PushTEvaluator:
    """PushT 闭环评测器：统一支持 state/image 双模式、视觉 OOD 扰动与按局配对种子。"""

    def __init__(
        self,
        normalizers: Dict[str, MinMaxNormalizer],
        obs_mode: ObsMode = "state",
        obs_horizon: int = 2,
        action_horizon: int = 8,
        max_steps: int = 300,
        device: str | torch.device = "cpu",
        ood_mode: OODMode = "none",
        ood_severity: float = 1.0,
        seed_policy_per_episode: bool = True,
    ) -> None:
        self.normalizers = normalizers
        self.obs_mode = obs_mode
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.ood_mode = ood_mode
        self.ood_severity = ood_severity
        self.seed_policy_per_episode = seed_policy_per_episode

    def _preprocess_obs(
        self,
        raw_obs: Any,
        ood_rng: np.random.Generator,
        fixed_box: Optional[Tuple[int, int, int]] = None,
    ) -> Dict[str, np.ndarray]:
        if self.obs_mode == "state":
            state = np.asarray(raw_obs, dtype=np.float32)
            return {"obs": self.normalizers["obs"].normalize(state)}

        img_hwc = raw_obs["pixels"]
        img_chw = np.transpose(img_hwc, (2, 0, 1)).astype(np.float32) / 255.0
        if self.ood_mode != "none":
            img_chw = apply_visual_ood(
                img_chw,
                mode=self.ood_mode,
                severity=self.ood_severity,
                rng=ood_rng,
                fixed_box=fixed_box,
            )

        agent_pos = np.asarray(raw_obs["agent_pos"], dtype=np.float32)
        pos_norm = self.normalizers["agent_pos"].normalize(agent_pos)
        return {"image": img_chw, "agent_pos": pos_norm}

    def _build_obs_batch(self, obs_queue: Deque[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        keys = obs_queue[0].keys()
        batch: Dict[str, torch.Tensor] = {}
        for k in keys:
            stacked = np.stack([step_obs[k] for step_obs in obs_queue], axis=0)
            batch[k] = torch.from_numpy(stacked).unsqueeze(0).to(self.device)
        return batch

    def _sync_device(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    @torch.no_grad()
    def rollout_episode(
        self,
        policy: ActionPolicy,
        seed: int,
        num_inference_steps: Optional[int] = None,
        record_video: bool = False,
        record_ood_view: bool = False,
    ) -> EpisodeResult:
        """在指定种子上跑完一整局 PushT 闭环交互。"""
        if self.seed_policy_per_episode:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        env = make_pusht_env(obs_mode=self.obs_mode, max_steps=self.max_steps)
        ood_rng = np.random.default_rng(seed + 1000003)
        fixed_box: Optional[Tuple[int, int, int]] = None
        if self.ood_mode == "cutout_fixed":
            fixed_box = sample_cutout_box(96, 96, self.ood_severity, ood_rng)

        try:
            raw_obs, info = env.reset(seed=seed)
            first_obs = self._preprocess_obs(raw_obs, ood_rng, fixed_box=fixed_box)

            obs_queue: Deque[Dict[str, np.ndarray]] = deque(
                [first_obs] * self.obs_horizon, maxlen=self.obs_horizon
            )

            frames: List[np.ndarray] = []
            if record_video:
                frames.append(self._grab_frame(env, first_obs, record_ood_view))

            max_reward = 0.0
            max_coverage = float(info.get("coverage", 0.0))
            is_success = bool(info.get("is_success", False))
            step_count = 0
            infer_times_ms: List[float] = []
            replan_jumps_px: List[float] = []
            prev_first_action: Optional[np.ndarray] = None

            while step_count < self.max_steps:
                obs_batch = self._build_obs_batch(obs_queue)

                self._sync_device()
                t0 = time.perf_counter()
                pred_norm = policy.predict_action(
                    obs_batch, num_inference_steps=num_inference_steps
                )
                self._sync_device()
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

                pred_norm_clamped = torch.clamp(pred_norm[0], -1.0, 1.0).cpu().numpy()
                pred_actions = self.normalizers["action"].unnormalize(pred_norm_clamped)
                pred_actions = np.clip(pred_actions, 0.0, 512.0).astype(np.float32)

                # 记录相邻两次重规划的首步动作跳变距离（用于 T_a=1 抖动机理定量诊断）
                if prev_first_action is not None:
                    replan_jumps_px.append(float(np.linalg.norm(pred_actions[0] - prev_first_action)))
                prev_first_action = pred_actions[0].copy()

                exec_steps = min(self.action_horizon, len(pred_actions), self.max_steps - step_count)
                done = False
                for i in range(exec_steps):
                    raw_obs, reward, terminated, truncated, info = env.step(pred_actions[i])
                    step_count += 1

                    max_reward = max(max_reward, float(reward))
                    max_coverage = max(max_coverage, float(info.get("coverage", reward * 0.95)))
                    if info.get("is_success", False) or terminated:
                        is_success = True

                    proc_obs = self._preprocess_obs(raw_obs, ood_rng, fixed_box=fixed_box)
                    obs_queue.append(proc_obs)
                    if record_video:
                        frames.append(self._grab_frame(env, proc_obs, record_ood_view))

                    if terminated or truncated:
                        done = True
                        break

                if done:
                    break

            return EpisodeResult(
                seed=seed,
                success=is_success,
                max_reward=max_reward,
                max_coverage=max_coverage,
                steps=step_count,
                num_replan=len(infer_times_ms),
                mean_infer_ms=float(np.mean(infer_times_ms)) if infer_times_ms else 0.0,
                p95_infer_ms=float(np.percentile(infer_times_ms, 95)) if infer_times_ms else 0.0,
                mean_replan_jump_px=float(np.mean(replan_jumps_px)) if replan_jumps_px else 0.0,
                frames=frames,
            )
        finally:
            env.close()

    def _grab_frame(
        self,
        env: gym.Env,
        proc_obs: Dict[str, np.ndarray],
        record_ood_view: bool,
    ) -> np.ndarray:
        if record_ood_view and "image" in proc_obs:
            return np.clip(np.transpose(proc_obs["image"], (1, 2, 0)) * 255.0, 0, 255).astype(
                np.uint8
            )
        frame = env.render()
        assert frame is not None
        return frame

    def evaluate(
        self,
        policy: ActionPolicy,
        seeds: Iterable[int],
        num_inference_steps: Optional[int] = None,
        record_first_n: int = 0,
        record_ood_view: bool = False,
    ) -> Dict[str, Any]:
        """在一组固定种子上批量跑闭环评测并汇总统计指标。"""
        seed_list = list(seeds)
        results: List[EpisodeResult] = []
        for idx, seed in enumerate(seed_list):
            res = self.rollout_episode(
                policy=policy,
                seed=seed,
                num_inference_steps=num_inference_steps,
                record_video=(idx < record_first_n),
                record_ood_view=record_ood_view,
            )
            results.append(res)

        mean_infer_ms = float(np.mean([r.mean_infer_ms for r in results]))
        p95_infer_ms = float(np.mean([r.p95_infer_ms for r in results]))
        throughput_hz = 1000.0 / mean_infer_ms if mean_infer_ms > 0 else 0.0
        fail_near_miss = sum(1 for r in results if (not r.success) and (0.90 <= r.max_coverage < 0.95))

        return {
            "num_episodes": len(results),
            "num_success": int(sum(1 for r in results if r.success)),
            "success_rate": float(np.mean([r.success for r in results])),
            "mean_max_reward": float(np.mean([r.max_reward for r in results])),
            "mean_max_coverage": float(np.mean([r.max_coverage for r in results])),
            "mean_steps": float(np.mean([r.steps for r in results])),
            "mean_infer_ms": mean_infer_ms,
            "p95_infer_ms": p95_infer_ms,
            "infer_throughput_hz": throughput_hz,
            "control_hz": throughput_hz,  # 兼容旧字段名
            "mean_replan_jump_px": float(np.mean([r.mean_replan_jump_px for r in results])),
            "fail_cov_090_095_count": int(fail_near_miss),
            "episodes": results,
        }
