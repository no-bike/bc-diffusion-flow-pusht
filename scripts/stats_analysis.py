"""配对统计检验工具：从 eval.py 落盘的逐局 JSON 计算 Wilson 95% CI、McNemar 检验与 Wilcoxon / 配对 t 检验。

用法示例：
    python scripts/stats_analysis.py --file-a results_v2/eval_flow.json --idx-a 0 \
                                     --file-b results_v2/eval_ddim.json --idx-b 0
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
from scipy import stats


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def paired_comparison(rec_a: Dict[str, Any], rec_b: Dict[str, Any]) -> Dict[str, Any]:
    """对两组包含逐局 `episodes` 的评测结果执行严格配对统计检验。"""
    eps_a = {ep["seed"]: ep for ep in rec_a["episodes"]}
    eps_b = {ep["seed"]: ep for ep in rec_b["episodes"]}
    common_seeds = sorted(set(eps_a.keys()) & set(eps_b.keys()))
    if not common_seeds:
        raise ValueError("两组评测结果没有共同的种子，无法执行配对检验。")

    succ_a = np.array([bool(eps_a[s]["success"]) for s in common_seeds])
    succ_b = np.array([bool(eps_b[s]["success"]) for s in common_seeds])
    cov_a = np.array([float(eps_a[s]["max_coverage"]) for s in common_seeds])
    cov_b = np.array([float(eps_b[s]["max_coverage"]) for s in common_seeds])

    # McNemar 精确检验（关注 discordant pairs：a成功b失败 n10 与 a失败b成功 n01）
    n10 = int(np.sum(succ_a & (~succ_b)))
    n01 = int(np.sum((~succ_a) & succ_b))
    if n10 + n01 == 0:
        mcnemar_p = 1.0
    else:
        mcnemar_p = float(stats.binomtest(min(n10, n01), n10 + n01, 0.5, alternative="two-sided").pvalue)

    # 覆盖率配对 t 检验与 Wilcoxon 符号秩检验
    diff_cov = cov_a - cov_b
    if np.allclose(diff_cov, 0.0):
        ttest_p, wilcoxon_p = 1.0, 1.0
    else:
        ttest_p = float(stats.ttest_rel(cov_a, cov_b).pvalue)
        wilcoxon_p = float(stats.wilcoxon(cov_a, cov_b, zero_method="wilcox").pvalue)

    n = len(common_seeds)
    ka, kb = int(succ_a.sum()), int(succ_b.sum())
    return {
        "n_paired": n,
        "a_success": f"{ka}/{n} ({ka/n*100:.1f}%)",
        "a_wilson_ci95": wilson_ci(ka, n),
        "b_success": f"{kb}/{n} ({kb/n*100:.1f}%)",
        "b_wilson_ci95": wilson_ci(kb, n),
        "sr_diff_pct": (ka - kb) / n * 100.0,
        "mcnemar_n10_n01": (n10, n01),
        "mcnemar_p": mcnemar_p,
        "a_mean_cov": float(cov_a.mean()),
        "b_mean_cov": float(cov_b.mean()),
        "cov_diff": float(diff_cov.mean()),
        "paired_ttest_cov_p": ttest_p,
        "wilcoxon_cov_p": wilcoxon_p,
        "a_fail_cov_090_095": int(np.sum((~succ_a) & (cov_a >= 0.90) & (cov_a < 0.95))),
        "b_fail_cov_090_095": int(np.sum((~succ_b) & (cov_b >= 0.90) & (cov_b < 0.95))),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="PushT 逐局配对统计检验")
    p.add_argument("--file-a", type=Path, required=True)
    p.add_argument("--idx-a", type=int, default=0)
    p.add_argument("--file-b", type=Path, required=True)
    p.add_argument("--idx-b", type=int, default=0)
    args = p.parse_args()

    rec_a = json.loads(args.file_a.read_text(encoding="utf-8"))[args.idx_a]
    rec_b = json.loads(args.file_b.read_text(encoding="utf-8"))[args.idx_b]
    res = paired_comparison(rec_a, rec_b)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
