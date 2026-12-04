"""模块 2 单元测试：验证视觉 OOD 扰动、Receding Horizon 闭环评测器、可复现性与 GIF 导出。"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pytest
import torch

from src.data.normalizer import MinMaxNormalizer
from src.env import PushTEvaluator, apply_visual_ood, save_rollout_gif


def _make_dummy_normalizers() -> Dict[str, MinMaxNormalizer]:
    """按 PushT 物理范围构造归一化器。"""
    state_bounds = np.array(
        [[0.0, 0.0, 0.0, 0.0, 0.0], [512.0, 512.0, 512.0, 512.0, 2 * np.pi]],
        dtype=np.float32,
    )
    pos_bounds = np.array([[0.0, 0.0], [512.0, 512.0]], dtype=np.float32)
    return {
        "obs": MinMaxNormalizer().fit(state_bounds),
        "agent_pos": MinMaxNormalizer().fit(pos_bounds),
        "action": MinMaxNormalizer().fit(pos_bounds),
    }


class _SpyConstantPolicy:
    """记录每次调用输入的假策略：永远输出指向画布中心 (0, 0) 附近的动作块。"""

    def __init__(self, pred_horizon: int = 16) -> None:
        self.pred_horizon = pred_horizon
        self.received_obs: List[Dict[str, torch.Tensor]] = []
        self.received_steps: List[Optional[int]] = []

    def predict_action(
        self,
        obs_dict: Dict[str, torch.Tensor],
        num_inference_steps: Optional[int] = None,
    ) -> torch.Tensor:
        self.received_obs.append({k: v.clone() for k, v in obs_dict.items()})
        self.received_steps.append(num_inference_steps)
        # 在 [-1, 1] 归一化空间输出全 0（对应桌面正中心 256, 256）
        return torch.zeros((1, self.pred_horizon, 2), dtype=torch.float32)


@pytest.mark.parametrize(
    "mode", ["brightness", "color_jitter", "gaussian_noise", "cutout", "combined"]
)
def test_visual_ood_modes_and_reproducibility(mode):
    """验证 5 种视觉 OOD 扰动维持维度与 [0, 1] 值域、确实改变图像且同种子可复现。"""
    img = np.full((3, 96, 96), 0.7, dtype=np.float32)

    out1 = apply_visual_ood(img, mode=mode, severity=1.0, rng=np.random.default_rng(42))
    out2 = apply_visual_ood(img, mode=mode, severity=1.0, rng=np.random.default_rng(42))

    assert out1.shape == (3, 96, 96)
    assert out1.dtype == np.float32
    assert float(out1.min()) >= 0.0 and float(out1.max()) <= 1.0
    assert np.allclose(out1, out2)
    assert not np.allclose(out1, img)


def test_evaluator_state_receding_horizon_and_head_padding():
    """验证 State 模式下 Receding Horizon 规划次数、Head Padding 及确定性复现。"""
    norms = _make_dummy_normalizers()
    evaluator = PushTEvaluator(
        normalizers=norms,
        obs_mode="state",
        obs_horizon=2,
        action_horizon=8,
        max_steps=20,
    )
    policy = _SpyConstantPolicy(pred_horizon=16)

    res = evaluator.rollout_episode(policy, seed=100000, num_inference_steps=5)

    # max_steps=20, action_horizon=8 -> 规划 3 次（8 + 8 + 4 步）
    assert res.steps == 20
    assert res.num_replan == 3
    assert len(policy.received_obs) == 3
    assert policy.received_steps == [5, 5, 5]

    # 第 1 次规划（开局）：两帧观测必须完全相同（Head Padding）
    first_obs = policy.received_obs[0]["obs"]
    assert first_obs.shape == (1, 2, 5)
    assert torch.allclose(first_obs[0, 0], first_obs[0, 1])

    # 同种子再跑一次，得分必须完全一致
    res2 = evaluator.rollout_episode(_SpyConstantPolicy(pred_horizon=16), seed=100000)
    assert res.max_reward == pytest.approx(res2.max_reward, abs=1e-6)
    assert res.max_coverage == pytest.approx(res2.max_coverage, abs=1e-6)


def test_evaluator_image_ood_and_gif_export(tmp_path: Path):
    """验证 Image + OOD 模式张量形状、批量评测接口与 GIF 导出。"""
    norms = _make_dummy_normalizers()
    evaluator = PushTEvaluator(
        normalizers=norms,
        obs_mode="image",
        obs_horizon=2,
        action_horizon=8,
        max_steps=16,
        ood_mode="combined",
        ood_severity=1.0,
    )
    policy = _SpyConstantPolicy(pred_horizon=16)

    summary = evaluator.evaluate(
        policy=policy,
        seeds=[100000, 100001],
        record_first_n=1,
        record_ood_view=False,
    )

    assert summary["num_episodes"] == 2
    assert 0.0 <= summary["success_rate"] <= 1.0
    assert 0.0 <= summary["mean_max_reward"] <= 1.0
    assert summary["control_hz"] > 0.0

    # 检查策略收到的图像与本体坐标张量形状
    obs0 = policy.received_obs[0]
    assert obs0["image"].shape == (1, 2, 3, 96, 96)
    assert obs0["agent_pos"].shape == (1, 2, 2)
    assert float(obs0["image"].min()) >= 0.0 and float(obs0["image"].max()) <= 1.0

    # 第 0 局录制了 1 帧初始画面 + 16 步交互画面 = 17 帧，验证 GIF 导出
    ep0 = summary["episodes"][0]
    assert len(ep0.frames) == 17
    gif_path = save_rollout_gif(ep0.frames, tmp_path / "rollout.gif", fps=10, resize_to=128)
    assert gif_path.exists() and gif_path.stat().st_size > 0
