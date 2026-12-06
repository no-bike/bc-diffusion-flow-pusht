"""模块 1 单元测试：验证归一化可逆性、Episode 边界零泄漏、首尾 Padding 与双模式维度。"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.data import MinMaxNormalizer, PushTDataset, slice_episode_with_padding


def _make_fake_pusht_data():
    """构造 2 条极易人工核对的假轨迹：
    - Episode 0（长度 5）：数值为 0, 1, 2, 3, 4
    - Episode 1（长度 4）：数值为 100, 101, 102, 103
    这样一旦发生跨 Episode 泄漏，数值跳变立刻被抓出来！
    """
    ep0_vals = np.arange(0, 5, dtype=np.float32)
    ep1_vals = np.arange(100, 104, dtype=np.float32)
    all_vals = np.concatenate([ep0_vals, ep1_vals], axis=0)  # N = 9

    state = np.stack([all_vals + d * 0.1 for d in range(5)], axis=-1)   # [9, 5]
    action = np.stack([all_vals, all_vals * 2.0], axis=-1)              # [9, 2]
    # 图像：每个时间步填充固定像素值（方便检查帧索引与 CHW 归一化）
    img = np.zeros((9, 96, 96, 3), dtype=np.uint8)
    for i in range(9):
        img[i, :, :, 0] = i * 20
        img[i, :, :, 1] = i * 10
        img[i, :, :, 2] = 255

    return {
        "state": state,
        "action": action,
        "img": img,
        "episode_ends": np.array([5, 9], dtype=np.int64),
    }


def test_normalizer_roundtrip_numpy_and_torch():
    """验证 numpy 与 torch 下的 [-1, 1] 归一化范围与严格可逆性。"""
    raw = np.array([[0.0, 10.0], [256.0, 20.0], [512.0, 30.0]], dtype=np.float32)
    norm = MinMaxNormalizer().fit(raw)

    x_np = norm.normalize(raw)
    assert np.allclose(x_np.min(axis=0), [-1.0, -1.0], atol=1e-5)
    assert np.allclose(x_np.max(axis=0), [1.0, 1.0], atol=1e-5)
    assert np.allclose(norm.unnormalize(x_np), raw, atol=1e-5)

    t = torch.from_numpy(raw)
    t_norm = norm.normalize(t)
    assert isinstance(t_norm, torch.Tensor)
    assert torch.allclose(norm.unnormalize(t_norm), t, atol=1e-5)


def test_normalizer_constant_feature_no_nan():
    """验证当某一维全为常数（max == min）时不出现 NaN/Inf 且可还原。"""
    raw = np.array([[5.0, 0.0], [5.0, 10.0], [5.0, 20.0]], dtype=np.float32)
    norm = MinMaxNormalizer().fit(raw)

    x_norm = norm.normalize(raw)
    assert np.isfinite(x_norm).all()
    assert np.allclose(norm.unnormalize(x_norm), raw, atol=1e-4)


def test_slice_episode_with_padding():
    """验证单条轨迹开头越界、正常区间、结尾越界三种切片行为。"""
    ep = np.array([[10], [20], [30], [40], [50]], dtype=np.float32)

    # 开头越界：[-2, 1) -> 索引 [-2, -1, 0] -> clip 为 [0, 0, 0]
    head = slice_episode_with_padding(ep, -2, 1)
    assert np.array_equal(head.squeeze(-1), [10, 10, 10])

    # 正常区间：[1, 4) -> 索引 [1, 2, 3]
    mid = slice_episode_with_padding(ep, 1, 4)
    assert np.array_equal(mid.squeeze(-1), [20, 30, 40])

    # 结尾越界：[3, 7) -> 索引 [3, 4, 5, 6] -> clip 为 [3, 4, 4, 4]
    tail = slice_episode_with_padding(ep, 3, 7)
    assert np.array_equal(tail.squeeze(-1), [40, 50, 50, 50])


def test_dataset_state_mode_alignment_and_no_episode_leak():
    """验证 State 模式下：时间对齐、首尾 Padding、且绝不跨 Episode 泄漏。"""
    raw = _make_fake_pusht_data()
    ds = PushTDataset(raw, obs_horizon=3, pred_horizon=4, obs_mode="state")
    assert len(ds) == 9  # 5 + 4

    # 1) Episode 0 起点（idx=0, local_t=0）：obs 应为 [0, 0, 0]，action 应为 [0, 1, 2, 3]
    s0 = ds[0]
    assert s0["obs"].shape == (3, 5)
    assert s0["action"].shape == (4, 2)
    obs0_raw = ds.normalizers["obs"].unnormalize(s0["obs"]).numpy()[:, 0]
    act0_raw = ds.normalizers["action"].unnormalize(s0["action"]).numpy()[:, 0]
    assert np.allclose(obs0_raw, [0, 0, 0], atol=1e-4)
    assert np.allclose(act0_raw, [0, 1, 2, 3], atol=1e-4)

    # 2) Episode 0 倒数第 2 帧（idx=3, local_t=3）：
    #    obs 应为 [1, 2, 3]，action 应为 [3, 4, 4, 4]（绝不能读到 Episode 1 的 100！）
    s3 = ds[3]
    obs3_raw = ds.normalizers["obs"].unnormalize(s3["obs"]).numpy()[:, 0]
    act3_raw = ds.normalizers["action"].unnormalize(s3["action"]).numpy()[:, 0]
    assert np.allclose(obs3_raw, [1, 2, 3], atol=1e-4)
    assert np.allclose(act3_raw, [3, 4, 4, 4], atol=1e-4)

    # 3) Episode 1 起点（idx=5, local_t=0）：
    #    obs 应为 [100, 100, 100]（绝不能读到 Episode 0 的 4！），action 为 [100, 101, 102, 103]
    s5 = ds[5]
    obs5_raw = ds.normalizers["obs"].unnormalize(s5["obs"]).numpy()[:, 0]
    act5_raw = ds.normalizers["action"].unnormalize(s5["action"]).numpy()[:, 0]
    assert np.allclose(obs5_raw, [100, 100, 100], atol=1e-4)
    assert np.allclose(act5_raw, [100, 101, 102, 103], atol=1e-4)


def test_dataset_image_mode_shapes_and_range():
    """验证 Image 模式下输出图像为 [T_o, 3, 96, 96] 且值域在 [0, 1]，同时含 agent_pos。"""
    raw = _make_fake_pusht_data()
    ds = PushTDataset(raw, obs_horizon=2, pred_horizon=4, obs_mode="image")
    sample = ds[1]  # Episode 0, local_t=1 -> 图像帧应为 [0, 1]

    assert sample["image"].shape == (2, 3, 96, 96)
    assert sample["image"].dtype == torch.float32
    assert float(sample["image"].min()) >= 0.0
    assert float(sample["image"].max()) <= 1.0
    # 第 0 帧 R 通道=0，第 1 帧 R 通道=20/255
    assert pytest.approx(float(sample["image"][0, 0, 0, 0]), abs=1e-5) == 0.0
    assert pytest.approx(float(sample["image"][1, 0, 0, 0]), abs=1e-5) == 20.0 / 255.0

    assert sample["agent_pos"].shape == (2, 2)
    assert sample["action"].shape == (4, 2)


def test_split_episode_indices_disjoint_and_reproducible():
    """验证 train/val 轨迹划分严格互斥、全覆盖且同种子可复现。"""
    from src.data import split_episode_indices

    tr1, va1 = split_episode_indices(206, val_episodes=20, seed=42)
    tr2, va2 = split_episode_indices(206, val_episodes=20, seed=42)
    assert tr1 == tr2 and va1 == va2
    assert len(va1) == 20 and len(tr1) == 186
    assert set(tr1).isdisjoint(set(va1))
    assert set(tr1) | set(va1) == set(range(206))


def test_dataset_return_next_obs_causal_alignment_and_drop_last_frame():
    """10 号审查第 2.4 节必检单测：验证 return_next_obs 严格返回真实 s_{t+1} 且丢弃末帧。"""
    # 构造确定性物理轨迹：s_{t+1} = s_t + a_t（动作 a_t 驱动 s_t -> s_{t+1}）
    ep_len = 6
    actions = np.array([[1, 2], [3, -1], [0, 5], [-2, 1], [4, 0], [99, 99]], dtype=np.float32)
    states = np.zeros((ep_len, 5), dtype=np.float32)
    for t in range(ep_len - 1):
        states[t + 1, :2] = states[t, :2] + actions[t]
        states[t + 1, 2:] = t + 1

    raw = {"state": states, "action": actions, "episode_ends": np.array([ep_len], dtype=np.int64)}
    ds = PushTDataset(raw, obs_horizon=2, pred_horizon=4, obs_mode="state", return_next_obs=True)

    # 丢弃每条轨迹最后 1 帧（t=5 无真实 s_6），样本数必须为 ep_len - 1 = 5
    assert len(ds) == ep_len - 1

    for idx in range(len(ds)):
        s = ds[idx]
        obs_t = ds.normalizers["obs"].unnormalize(s["obs"][-1]).numpy()
        next_obs_t = ds.normalizers["obs"].unnormalize(s["next_obs"][0]).numpy()
        act_t = ds.normalizers["action"].unnormalize(s["action"][0]).numpy()
        # 严格因果检验：s_{t+1}[:2] == s_t[:2] + a_t
        assert np.allclose(next_obs_t[:2], obs_t[:2] + act_t, atol=1e-4)
