"""下载并解压官方 PushT 专家示范数据集（pusht_cchi_v7_replay.zarr）。

用法：
    python scripts/download_pusht.py
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

DEFAULT_URL = "https://diffusion-policy.cs.columbia.edu/data/training/pusht.zip"


class _TqdmHook:
    def __init__(self, pbar: tqdm) -> None:
        self.pbar = pbar
        self.last_b = 0

    def __call__(self, blocks: int, block_size: int, total_size: int) -> None:
        if total_size > 0 and self.pbar.total != total_size:
            self.pbar.total = total_size
        downloaded = blocks * block_size
        self.pbar.update(downloaded - self.last_b)
        self.last_b = downloaded


def download_and_extract(url: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    zarr_dir = out_dir / "pusht_cchi_v7_replay.zarr"
    if zarr_dir.exists():
        print(f"[跳过] 数据集已存在：{zarr_dir}")
        return zarr_dir

    zip_path = out_dir / "pusht.zip"
    if not zip_path.exists():
        print(f"正在下载 PushT 数据集：{url}")
        with tqdm(unit="B", unit_scale=True, desc="pusht.zip") as pbar:
            urllib.request.urlretrieve(url, zip_path, reporthook=_TqdmHook(pbar))

    print(f"正在解压到：{out_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(out_dir)

    if not zarr_dir.exists():
        # 兼容部分压缩包多套一层 pusht/ 目录的情况
        nested = out_dir / "pusht" / "pusht_cchi_v7_replay.zarr"
        if nested.exists():
            nested.rename(zarr_dir)

    if not zarr_dir.exists():
        raise FileNotFoundError(f"解压完成但未找到 {zarr_dir}，请检查 {out_dir} 内容。")

    print(f"[完成] PushT Zarr 已就绪：{zarr_dir}")
    return zarr_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="下载官方 PushT Zarr 数据集")
    parser.add_argument("--url", type=str, default=DEFAULT_URL, help="数据集压缩包 URL")
    parser.add_argument("--out-dir", type=Path, default=Path("data"), help="保存目录")
    args = parser.parse_args()
    download_and_extract(args.url, args.out_dir)


if __name__ == "__main__":
    main()
