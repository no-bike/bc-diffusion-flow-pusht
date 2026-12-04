"""PushT 闭环仿真评测器（Receding Horizon Control 滚动时域控制）。

三大关键设计保证与训练期 100% 对齐：
1. 观测队列 Head Padding：env.reset() 后立即把第 0 帧复制 T_o 份填满队列，
   与 PushTDataset 轨迹开头的重复首帧填充完全一致；
2. 归一化统计量严格复用：使用训练集 fit 好的 normalizers，对观测做 normalize，
   对策略吐出的 [-1, 1] 动作先 clamp 再 unnormalize 回 [0, 512] 物理坐标；
3. Receding Horizon 控制：一次预测 T_p 步动作块，但只执行前 T_a（action_horizon）步，
   然后立刻用最新观测重新规划，在平滑度与闭环纠错能力间取得平衡。
"""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Protocol

# 无显示器服务器 / Colab / 后台评测时必须用 dummy 视频驱动，防止 pygame 弹窗崩溃
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import gymnasium as gym
import gym_pusht  # noqa: F401 - 注册 gym_pusht/PushT-v0 环境
import imageio.v2 as imageio
import numpy as np
import torch

from src.data.normalizer import MinMaxNormalizer
from src.data.pusht_dataset import ObsMode
from src.env.visual_ood import OODMode, apply_visual_ood


class ActionPolicy(Protocol):
    """闭环评测器依赖的最小策略协议（BC / Diffusion / Flow Matching 统一遵守）。"""

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """返回归一化空间动作块，形状 [B, T_p, action_dim]。"""
        ...


@dataclass
class EpisodeResult:
    """单局闭环评测结果。"""

    seed: int
    success: bool
    max_reward: float
    max_coverage: float
    steps: int
    num_replan: int
    mean_infer_ms: float
    frames: List[np.ndarray] = field(default_factory=list, repr=False)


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
    """将单局仿真帧列表导出为轻量化 GIF（便于 README 与实验报告展示）。"""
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
    """PushT 闭环评测器：统一支持 state/image 双模式、视觉 OOD 扰动与 GIF 录制。"""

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
    ) -> None:
        self.normalizers = normalizers
        self.obs_mode = obs_mode
        self.obs_horizon = obs_horizon
        self.action_horizon = action_horizon
        self.max_steps = max_steps
        self.device = torch.device(device)
        self.ood_mode = ood_mode
        self.ood_severity = ood_severity

    def _preprocess_obs(
        self,
        raw_obs: Any,
        ood_rng: np.random.Generator,
    ) -> Dict[str, np.ndarray]:
        """将单帧环境原始观测转为与训练集完全一致的格式（若开启 OOD 则注入图像扰动）。"""
        if self.obs_mode == "state":
            state = np.asarray(raw_obs, dtype=np.float32)  # [5]
            return {"obs": self.normalizers["obs"].normalize(state)}

        # image 模式：pixels [96, 96, 3] uint8 -> [3, 96, 96] float32 [0, 1]
        img_hwc = raw_obs["pixels"]
        img_chw = np.transpose(img_hwc, (2, 0, 1)).astype(np.float32) / 255.0
        if self.ood_mode != "none":
            img_chw = apply_visual_ood(
                img_chw, mode=self.ood_mode, severity=self.ood_severity, rng=ood_rng
            )

        agent_pos = np.asarray(raw_obs["agent_pos"], dtype=np.float32)  # [2]
        pos_norm = self.normalizers["agent_pos"].normalize(agent_pos)
        return {"image": img_chw, "agent_pos": pos_norm}

    def _build_obs_batch(self, obs_queue: Deque[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
        """将长度为 T_o 的观测队列拼成带 batch 维的张量字典 [1, T_o, ...]。"""
        keys = obs_queue[0].keys()
        batch: Dict[str, torch.Tensor] = {}
        for k in keys:
            stacked = np.stack([step_obs[k] for step_obs in obs_queue], axis=0)  # [T_o, ...]
            batch[k] = torch.from_numpy(stacked).unsqueeze(0).to(self.device)    # [1, T_o, ...]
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
        """在指定种子上跑完一整局 PushT 闭环交互。

        Args:
            policy: 实现 predict_action 的策略模型。
            seed: 环境随机种子（同时用于初始化本局的视觉 OOD 随机流，确保公平对比）。
            num_inference_steps: 可选，传给 Diffusion/Flow Matching 控制 NFE 步数。
            record_video: 是否录制每帧画面用于导出 GIF。
            record_ood_view: image + OOD 模式下为 True 时录制模型实际看到的扰动后 96x96 画面。
        """
        env = make_pusht_env(obs_mode=self.obs_mode, max_steps=self.max_steps)
        ood_rng = np.random.default_rng(seed + 1000003)

        try:
            raw_obs, info = env.reset(seed=seed)
            first_obs = self._preprocess_obs(raw_obs, ood_rng)

            # 1) 观测历史队列 Head Padding：开局用第 0 帧填满长度 T_o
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

            # 2) Receding Horizon 闭环主循环
            while step_count < self.max_steps:
                obs_batch = self._build_obs_batch(obs_queue)

                # 精确计时：策略规划未来 T_p 步动作块
                self._sync_device()
                t0 = time.perf_counter()
                pred_norm = policy.predict_action(
                    obs_batch, num_inference_steps=num_inference_steps
                )
                self._sync_device()
                infer_times_ms.append((time.perf_counter() - t0) * 1000.0)

                # 归一化空间 [-1, 1] 截断后反归一化回物理桌面坐标 [0, 512]
                pred_norm_clamped = torch.clamp(pred_norm[0], -1.0, 1.0).cpu().numpy()
                pred_actions = self.normalizers["action"].unnormalize(pred_norm_clamped)
                pred_actions = np.clip(pred_actions, 0.0, 512.0).astype(np.float32)

                # 仅执行动作块的前 T_a（action_horizon）步，随即用新观测重新规划
                exec_steps = min(self.action_horizon, len(pred_actions), self.max_steps - step_count)
                done = False
                for i in range(exec_steps):
                    raw_obs, reward, terminated, truncated, info = env.step(pred_actions[i])
                    step_count += 1

                    max_reward = max(max_reward, float(reward))
                    max_coverage = max(max_coverage, float(info.get("coverage", reward * 0.95)))
                    if info.get("is_success", False) or terminated:
                        is_success = True

                    proc_obs = self._preprocess_obs(raw_obs, ood_rng)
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
            # CHW float32 [0, 1] -> HWC uint8 [0, 255]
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
        return {
            "num_episodes": len(results),
            "success_rate": float(np.mean([r.success for r in results])),
            "mean_max_reward": float(np.mean([r.max_reward for r in results])),
            "mean_max_coverage": float(np.mean([r.max_coverage for r in results])),
            "mean_steps": float(np.mean([r.steps for r in results])),
            "mean_infer_ms": mean_infer_ms,
            "control_hz": 1000.0 / mean_infer_ms if mean_infer_ms > 0 else 0.0,
            "episodes": results,
        }
