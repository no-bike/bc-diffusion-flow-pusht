"""PushT 数据集加载与 Episode-aware Action Chunking 滑窗。

时间对齐约定（与 ACT / pi0.5 对齐）：
设一条专家轨迹长为 L，当前决策时刻为 local_t ∈ [0, L - 1]：
  - 观测窗口（长 T_o）：取过去到当前 [local_t - (T_o - 1), ..., local_t]
    * 轨迹开头不够 T_o 帧时，用第 0 帧重复填充（对应闭环 reset 后的初始画面）
  - 动作块（长 T_p）：取当前到未来 [local_t, local_t + 1, ..., local_t + T_p - 1]
    * 轨迹结尾不够 T_p 步时，用最后一帧动作重复填充（教会策略推到位后稳住不动）
  - 严禁跨 episode 边界拼接两条不同轨迹的数据！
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
    """根据 episode_ends 构造每条轨迹的左闭右开区间 [(ep_start, ep_end), ...]。

    例如 episode_ends = [100, 230] -> [(0, 100), (100, 230)]。
    """
    ends = np.asarray(episode_ends, dtype=np.int64)
    starts = np.concatenate([[0], ends[:-1]])
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def slice_episode_with_padding(
    ep_array: np.ndarray,
    start: int,
    end: int,
) -> np.ndarray:
    """在单条轨迹数组 ep_array（长度 L）上切取逻辑区间 [start, end)，越界用边界帧重复填充。

    示例（假设 L = 5，索引为 0, 1, 2, 3, 4）：
      - 开头越界：start = -1, end = 1  -> 逻辑下标 [-1, 0] -> clip 到 [0, 0] -> 取 [ep[0], ep[0]]
      - 正常区间：start = 1,  end = 3  -> 逻辑下标 [1, 2]  -> 取 [ep[1], ep[2]]
      - 结尾越界：start = 3,  end = 7  -> 逻辑下标 [3, 4, 5, 6] -> clip 到 [3, 4, 4, 4]

    Args:
        ep_array: 单条轨迹的数据数组，形状 [L, ...]（L >= 1）。
        start: 逻辑起始下标（允许 < 0）。
        end: 逻辑结束下标（左闭右开，允许 > L）。

    Returns:
        切片后的数组，形状 [end - start, ...]。
    """
    ep_len = len(ep_array)
    if ep_len <= 0:
        raise ValueError("轨迹长度必须 >= 1")

    # 快速路径（占 ~95% 样本）：完全不越界时直接返回零拷贝连续切片，省去 fancy indexing 开销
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
        # 官方 zarr 里的图像可能是 float32 [0, 255] 或 uint8 [0, 255]，统一转 uint8 省 4 倍内存
        img = root["data"]["img"][:]
        if img.dtype != np.uint8:
            img = np.clip(np.rint(img), 0, 255).astype(np.uint8)
        raw["img"] = img
    return raw


class PushTDataset(Dataset):
    """PushT 模仿学习数据集，统一支持 state 与 image 两种观测模式。"""

    def __init__(
        self,
        raw_data: Dict[str, np.ndarray],
        obs_horizon: int = 2,
        pred_horizon: int = 16,
        obs_mode: ObsMode = "state",
        episode_indices: List[int] | None = None,
        normalizers: Dict[str, MinMaxNormalizer] | None = None,
    ) -> None:
        """
        Args:
            raw_data: 包含 "state" [N, 5], "action" [N, 2], "episode_ends" [E],
                      以及（image 模式下）"img" [N, H, W, 3] 的字典。
            obs_horizon: 观测窗口长度 T_o（默认 2）。
            pred_horizon: 预测动作块长度 T_p（默认 16）。
            obs_mode: "state"（5维低维状态）或 "image"（RGB 图像 + 2维 agent_pos）。
            episode_indices: 可选，指定使用哪些轨迹编号（用于划分 train / val 轨迹，防止数据泄漏）。
            normalizers: 可选，传入在训练集上拟合好的归一化器字典；为 None 时在当前数据上自动拟合。
        """
        super().__init__()
        if obs_mode not in ("state", "image"):
            raise ValueError(f"不支持的 obs_mode: {obs_mode}")
        if obs_mode == "image" and "img" not in raw_data:
            raise ValueError("image 模式下 raw_data 必须包含 'img' 键")

        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon
        self.obs_mode = obs_mode

        all_ranges = build_episode_ranges(raw_data["episode_ends"])
        selected_ids = (
            list(range(len(all_ranges))) if episode_indices is None else list(episode_indices)
        )

        # 按轨迹拆开存储视图（零拷贝切片），彻底杜绝跨 episode 越界读取
        self.episodes: List[Dict[str, np.ndarray]] = []
        # 样本索引表：每项为 (ep_idx_in_self, local_t)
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
            for local_t in range(ep_len):
                self.sample_index.append((local_ep_id, local_t))

        # 拟合或复用归一化器（仅用当前选中的轨迹统计，避免验证集泄漏）
        if normalizers is None:
            self.normalizers = self._fit_normalizers()
        else:
            self.normalizers = normalizers

        # 性能优化：一次性提前矢量归一化全量低维数据，并将图像提前转置为 CHW uint8，
        # 彻底消除 DataLoader __getitem__ 中每步数百次的重复计算与内存拷贝！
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
                # [L, H, W, 3] -> [L, 3, H, W] uint8，既省 4 倍内存又省掉每次 transpose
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
    ) -> "PushTDataset":
        raw_data = load_pusht_zarr(zarr_path, load_images=(obs_mode == "image"))
        return cls(
            raw_data=raw_data,
            obs_horizon=obs_horizon,
            pred_horizon=pred_horizon,
            obs_mode=obs_mode,
            episode_indices=episode_indices,
            normalizers=normalizers,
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
        else:
            img_chw = slice_episode_with_padding(ep["img_chw"], obs_start, obs_end)  # [T_o, 3, H, W] uint8
            pos_norm = slice_episode_with_padding(ep["agent_pos"], obs_start, obs_end)
            sample["image"] = torch.from_numpy(img_chw).float().mul_(1.0 / 255.0)
            sample["agent_pos"] = torch.from_numpy(pos_norm)  # [T_o, 2] float32

        return sample
