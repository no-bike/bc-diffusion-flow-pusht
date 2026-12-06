"""PushT 数据集加载与 Episode-aware Action Chunking 滑窗。

时间对齐约定（与 ACT / pi0.5 对齐）：
设一条专家轨迹长为 L，当前决策时刻为 local_t ∈ [0, L - 1]：
  - 观测窗口（长 T_o）：取过去到当前 [local_t - (T_o - 1), ..., local_t]
    * 轨迹开头不够 T_o 帧时，用第 0 帧重复填充（对应闭环 reset 后的初始画面）
  - 动作块（长 T_p）：取当前到未来 [local_t, local_t + 1, ..., local_t + T_p - 1]
    * 轨迹结尾不够 T_p 步时，用最后一帧动作重复填充（教会策略推到位后稳住不动）
  - 严禁跨 episode 边界拼接两条不同轨迹的数据！

世界模型前向因果对齐约定（return_next_obs=True 时启用）：
  - 动作 a_t 是在观察到 s_t 之后执行的动作，驱动物理环境从 s_t 转移到 s_{t+1}；
  - 因此单步前向动力学预测严格为 (z_t, a_t) -> z_{t+1}；
  - 轨迹末尾帧 local_t == L - 1 不存在真实的 s_{t+1}，在 return_next_obs=True 时直接丢弃，绝不填充伪标签。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.normalizer import MinMaxNormalizer

ObsMode = Literal["state", "image"]


def build_episode_ranges(episode_ends: np.ndarray) -> List[Tuple[int, int]]:
    """根据 episode_ends 构造每条轨迹的左闭右开区间 [(ep_start, ep_end), ...]。"""
    ends = np.asarray(episode_ends, dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def split_episode_indices(
    num_episodes: int,
    val_episodes: int = 20,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """按固定随机种子将轨迹编号划分为互斥的 (train_ids, val_ids)，防止轨迹级泄漏。"""
    if val_episodes < 0 or val_episodes >= num_episodes:
        raise ValueError(f"val_episodes 必须满足 0 <= val_episodes < {num_episodes}，当前为 {val_episodes}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_episodes).tolist()
    val_ids = sorted(perm[:val_episodes])
    train_ids = sorted(perm[val_episodes:])
    return train_ids, val_ids


def slice_episode_with_padding(
    ep_array: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    """在单条轨迹数组 ep_array（长度 L）上切取逻辑区间 [start, end)，越界用边界帧重复填充。"""
    ep_len = len(ep_array)
    if ep_len <= 0:
        raise ValueError("轨迹长度必须 >= 1")

    # 快速路径（占 ~95% 样本）：完全不越界时直接返回零拷贝连续切片
    if start >= 0 and end <= ep_len:
        return ep_array[start:end]

    logic_indices = np.arange(start, end)
    clipped_indices = np.clip(logic_indices, 0, ep_len - 1)
    return ep_array[clipped_indices]


def load_pusht_zarr(zarr_path: str | Path, load_images: bool = True) -> Dict[str, np.ndarray]:
    """从官方 pusht_cchi_v7_replay.zarr 读取全量数组到内存。"""
    import zarr

    root = zarr.open(str(zarr_path), mode="r")
    raw: Dict[str, np.ndarray] = {
        "state": np.asarray(root["data"]["state"][:], dtype=np.float32),
        "action": np.asarray(root["data"]["action"][:], dtype=np.float32),
        "episode_ends": np.asarray(root["meta"]["episode_ends"][:], dtype=np.int64),
    }
    if load_images:
        img = root["data"]["img"][:]
        if img.dtype != np.uint8:
            img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        raw["img"] = img
    return raw


class PushTDataset(Dataset):
    """PushT 模仿学习数据集，统一支持 state/image 双模式、train/val 划分与前向世界模型目标帧。"""

    def __init__(
        self,
        raw_data: Dict[str, np.ndarray],
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        obs_mode: ObsMode = "state",
        episode_indices: List[int] | None = None,
        normalizers: Dict[str, MinMaxNormalizer] | None = None,
        return_next_obs: bool = False,
    ) -> None:
        """
        Args:
            raw_data: 包含 "state" [N, 5], "action" [N, 2], "episode_ends" [E],
                      以及（image 模式下）"img" [N, H, W, 3] 的字典。
            obs_horizon: 观测窗口长度 T_o（默认 2）。
            pred_horizon: 预测动作块长度 T_p（默认 16）。
            obs_mode: "state" 或 "image"。
            episode_indices: 指定使用哪些轨迹编号（用于严格划分 train / val 轨迹）。
            normalizers: 传入在训练集上拟合好的归一化器字典；为 None 时在当前数据上自动拟合。
            return_next_obs: 为 True 时额外返回下一帧真实观测（用于真正的前向单步预测
                             (z_t, a_t) -> z_{t+1}），同时自动丢弃每条轨迹的末帧。
        """
        super().__init__()
        if obs_mode not in ("state", "image"):
            raise ValueError(f"不支持的 obs_mode: {obs_mode}")
        if obs_mode == "image" and "img" not in raw_data:
            raise ValueError("image 模式下 raw_data 必须包含 'img' 键")

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.obs_mode = obs_mode
        self.return_next_obs = return_next_obs

        all_ranges = build_episode_ranges(raw_data["episode_ends"])
        selected_ids = (
            list(range(len(all_ranges))) if episode_indices is None else list(episode_indices)
        )
        self.episode_indices = selected_ids

        self.episodes: List[Dict[str, np.ndarray]] = []
        self.sample_index: List[Tuple[int, int]] = []

        for local_ep_id, global_ep_id in enumerate(selected_ids):
            ep_start, ep_end = all_ranges[global_ep_id]
            ep_dict: Dict[str, np.ndarray] = {
                "state": raw_data["state"][ep_start:ep_end],          # [L, 5]
                "agent_pos": raw_data["state"][ep_start:ep_end, :2],  # [L, 2]
                "action": raw_data["action"][ep_start:ep_end],        # [L, 2]
            }
            if obs_mode == "image":
                ep_dict["img"] = raw_data["img"][ep_start:ep_end]     # [L, H, W, 3]

            self.episodes.append(ep_dict)
            ep_len = ep_end - ep_start
            # 若需要真实的下一步观测 s_{t+1}，丢弃轨迹最后一帧（不存在真实 s_{L}）
            max_t = (ep_len - 1) if return_next_obs else ep_len
            for local_t in range(max(0, max_t)):
                self.sample_index.append((local_ep_id, local_t))

        # 仅在当前选中的轨迹上拟合归一化器（验证集必须传入训练集的 normalizers）
        if normalizers is None:
            self.normalizers = self._fit_normalizers()
        else:
            self.normalizers = normalizers

        # 性能优化：一次性提前矢量归一化全量低维数据，并将图像提前转置为 CHW uint8
        self.episodes_cached: List[Dict[str, np.ndarray]] = []
        for ep in self.episodes:
            cached: Dict[str, np.ndarray] = {
                "action": np.ascontiguousarray(
                    self.normalizers["action"].normalize(ep["action"]), dtype=np.float32
                ),
            }
            if self.obs_mode == "state":
                cached["obs"] = np.ascontiguousarray(
                    self.normalizers["obs"].normalize(ep["state"]), dtype=np.float32
                )
            else:
                cached["agent_pos"] = np.ascontiguousarray(
                    self.normalizers["agent_pos"].normalize(ep["agent_pos"]), dtype=np.float32
                )
                cached["img_chw"] = np.ascontiguousarray(np.transpose(ep["img"], (0, 3, 1, 2)))
            self.episodes_cached.append(cached)

    def _fit_normalizers(self) -> Dict[str, MinMaxNormalizer]:
        all_actions = np.concatenate([ep["action"] for ep in self.episodes], axis=0)
        norms = {"action": MinMaxNormalizer().fit(all_actions)}
        if self.obs_mode == "state":
            all_states = np.concatenate([ep["state"] for ep in self.episodes], axis=0)
            norms["obs"] = MinMaxNormalizer().fit(all_states)
        else:
            all_pos = np.concatenate([ep["agent_pos"] for ep in self.episodes], axis=0)
            norms["agent_pos"] = MinMaxNormalizer().fit(all_pos)
        return norms

    @classmethod
    def from_zarr(
        cls,
        zarr_path: str | Path,
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        obs_mode: ObsMode = "state",
        episode_indices: List[int] | None = None,
        normalizers: Dict[str, MinMaxNormalizer] | None = None,
        return_next_obs: bool = False,
    ) -> "PushTDataset":
        raw_data = load_pusht_zarr(zarr_path, load_images=(obs_mode == "image"))
        return cls(
            raw_data=raw_data,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            obs_mode=obs_mode,
            episode_indices=episode_indices,
            normalizers=normalizers,
            return_next_obs=return_next_obs,
        )

    def __len__(self) -> int:
        return len(self.sample_index)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        ep_idx, local_t = self.sample_index[idx]
        ep = self.episodes_cached[ep_idx]

        obs_start = local_t - (self.obs_horizon - 1)
        obs_end = local_t + 1
        act_start = local_t
        act_end = local_t + self.pred_horizon

        action_norm = slice_episode_with_padding(ep["action"], act_start, act_end)
        sample: Dict[str, torch.Tensor] = {
            "action": torch.from_numpy(action_norm),  # [T_p, 2] float32
        }

        if self.obs_mode == "state":
            obs_norm = slice_episode_with_padding(ep["obs"], obs_start, obs_end)
            sample["obs"] = torch.from_numpy(obs_norm)  # [T_o, 5] float32
            if self.return_next_obs:
                # 真实下一步观测 s_{t+1}，形状 [1, 5]，与 obs 序列格式统一
                sample["next_obs"] = torch.from_numpy(ep["obs"][local_t + 1 : local_t + 2])
        else:
            img_chw = slice_episode_with_padding(ep["img_chw"], obs_start, obs_end)
            pos_norm = slice_episode_with_padding(ep["agent_pos"], obs_start, obs_end)
            sample["image"] = torch.from_numpy(img_chw).float().mul_(1.0 / 255.0)
            sample["agent_pos"] = torch.from_numpy(pos_norm)  # [T_o, 2] float32
            if self.return_next_obs:
                next_img = ep["img_chw"][local_t + 1 : local_t + 2]  # [1, 3, H, W]
                next_pos = ep["agent_pos"][local_t + 1 : local_t + 2]  # [1, 2]
                sample["next_image"] = torch.from_numpy(next_img).float().mul_(1.0 / 255.0)
                sample["next_agent_pos"] = torch.from_numpy(next_pos)

        return sample
