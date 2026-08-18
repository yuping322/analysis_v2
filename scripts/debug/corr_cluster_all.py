"""981 因子全量 rank Spearman 相关性 + 层次聚类。

复用 FactorCache + clustering.compute_correlation + cluster_factors。
用法:
    uv run python3 scripts/debug/corr_cluster_all.py [--limit N]
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.composite.clustering import cluster_factors


def compute_corr_aligned(
    panels: dict[str, pd.DataFrame],
    sample_date_step: int = 6,
    sample_stocks: int = 400,
) -> tuple[list[str], np.ndarray]:
    """Time-series avg rank Spearman corr,全因子共享同一组 top-N stocks。

    与 clustering.compute_correlation 的差异:此处先求全因子 coverage 之和的
    top-N stocks(对齐),再做 rank。原版每因子独立选 top-N 致 columns 不对齐。
    """
    names = sorted(panels.keys())
    n = len(names)
    if n == 0:
        return [], np.zeros((0, 0))

    # 全因子共用 sample_dates(取第一个 panel 的 index 作 sample)
    sample_dates = sorted(panels[names[0]].index)[::sample_date_step]

    # 全因子 coverage 之和 → 选 top-N common stocks(确保 columns 对齐)
    cov_sum = None
    panel_count = None
    for ni in names:
        pi = panels[ni].loc[sample_dates]
        cov = pi.notna().sum()
        cov_sum = cov if cov_sum is None else cov_sum.add(cov, fill_value=0)
        present = pd.Series(1, index=cov.index)
        panel_count = (
            present if panel_count is None else panel_count.add(present, fill_value=0)
        )
    # 至少要在 50% 因子中出现过
    panel_count = panel_count.fillna(0)
    coverage_threshold = max(2, len(names) // 2)
    eligible_mask = panel_count >= coverage_threshold
    eligible = cov_sum[eligible_mask]
    common_stocks = eligible.nlargest(sample_stocks).index

    rank_mats = []
    for ni in names:
        pi = panels[ni].loc[sample_dates]
        pi = pi.reindex(columns=common_stocks)
        r = pi.rank(axis=1)
        rank_mats.append(r.values)

    n_dates = len(sample_dates)
    # 累加每日 corr 矩阵;对 NaN 用 0 替代(即该 pair 在该日无贡献),
    # 同时累加计数,最后用 count 做平均。
    corr_sum = np.zeros((n, n))
    cnt = np.zeros((n, n), dtype=int)
    for d in range(n_dates):
        x = np.array([rm[d] for rm in rank_mats], dtype=float)  # (n_factors, n_stocks)
        # 至少要有 2 个因子有 ≥ 30 个非 NaN 值,才计算该日 corr
        valid_per_factor = (~np.isnan(x)).sum(axis=1)
        if (valid_per_factor >= 30).sum() < 2:
            continue
        df_d = pd.DataFrame(x.T, columns=names)
        corr_d = df_d.corr(
            method="pearson"
        ).values  # rank 已算,pandas 自动 pairwise NaN
        finite = np.isfinite(corr_d)
        corr_sum = corr_sum + np.where(finite, corr_d, 0.0)
        cnt = cnt + finite.astype(int)

    with np.errstate(invalid="ignore"):
        corr = np.where(cnt > 0, corr_sum / np.maximum(cnt, 1), 0.0)
    np.fill_diagonal(corr, 1.0)
    corr = (corr + corr.T) / 2
    return names, corr


OUT = Path("data_cache/temp/evaluation/full_scan_20260708/corr_cluster")
P1_PATH = Path("data_cache/temp/evaluation/full_scan_20260708/results_p1.csv")
START, END = "2026-01-05", "2026-06-30"
SAMPLE_DATE_STEP = 6
SAMPLE_STOCKS = 400
THRESHOLDS = [0.5, 0.7]
TOP_PAIRS = 5000
N_WORKERS = 8


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="仅前 N 个因子(0 = 全量)")
    parser.add_argument("--workers", type=int, default=N_WORKERS)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    p1 = pd.read_csv(P1_PATH)
    factors = p1["factor"].tolist()
    if args.limit > 0:
        factors = factors[: args.limit]
    print(f"[1/5] factors to cluster: {len(factors)}")

    cache = FactorCache()

    def _get(name: str):
        f = cache.get(name, START, END)
        return (name, f) if f is not None and not f.empty else None

    panels: dict[str, pd.DataFrame] = {}
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for r in ex.map(_get, factors):
            if r is not None:
                panels[r[0]] = r[1]
    print(f"[2/5] loaded {len(panels)} panels in {time.time() - t0:.0f}s")

    if len(panels) < 2:
        print("not enough panels; aborting")
        return

    t0 = time.time()
    names, corr = compute_corr_aligned(
        panels,
        sample_date_step=SAMPLE_DATE_STEP,
        sample_stocks=SAMPLE_STOCKS,
    )
    print(
        f"[3/5] correlation matrix {len(names)}x{len(names)} in {time.time() - t0:.0f}s"
    )

    np.savez(OUT / "corr_matrix.npz", names=np.array(names), corr=corr)

    iu = np.triu_indices(len(names), k=1)
    pairs = pd.DataFrame(
        {
            "factor_a": np.array(names)[iu[0]],
            "factor_b": np.array(names)[iu[1]],
            "r": corr[iu],
        }
    )
    pairs["abs_r"] = pairs["r"].abs()
    pairs_sorted = pairs.sort_values("abs_r", ascending=False)
    pairs_sorted.head(TOP_PAIRS).to_csv(OUT / "top_corr_pairs.csv", index=False)

    p1_lookup = p1.set_index("factor")

    for thr in THRESHOLDS:
        labels, _linkage = cluster_factors(names, corr, threshold=thr)
        pd.DataFrame({"factor": names, "cluster_id": labels}).to_csv(
            OUT / f"clusters_{thr}.csv", index=False
        )

        rows = []
        for cid in sorted(set(labels)):
            members = [n for n, l in zip(names, labels, strict=False) if l == cid]
            irs = p1_lookup.loc[members, "ic_ir"].abs()
            rep = irs.idxmax()
            rows.append(
                {
                    "cluster_id": int(cid),
                    "size": len(members),
                    "representative": rep,
                    "rep_ic_ir": float(p1_lookup.loc[rep, "ic_ir"]),
                    "members_top5": "|".join(members[:5])
                    + ("..." if len(members) > 5 else ""),
                }
            )
        pd.DataFrame(rows).to_csv(OUT / f"cluster_summary_{thr}.csv", index=False)

    sym = (corr + corr.T) / 2
    try:
        eigvals = np.linalg.eigvalsh(sym)
    except np.linalg.LinAlgError:
        eigvals = np.array([])
    eigvals_pos = eigvals[eigvals > 1e-10]
    if len(eigvals_pos) > 0:
        w = eigvals_pos / eigvals_pos.sum()
        enb = float(np.exp(-(w * np.log(w)).sum()))
        cond = float(eigvals_pos[-1] / eigvals_pos[0])
    else:
        enb = 0.0
        cond = float("nan")

    n_gt_07 = int((pairs["abs_r"] > 0.7).sum())
    n_gt_09 = int((pairs["abs_r"] > 0.9).sum())

    with open(OUT / "report.md", "w") as f:
        f.write("# Factor Correlation Cluster\n\n")
        f.write(f"- N factors evaluated: {len(panels)}\n")
        f.write(f"- Sample: date_step={SAMPLE_DATE_STEP}, stocks={SAMPLE_STOCKS}\n")
        f.write(f"- Period: {START} ~ {END}\n\n")
        f.write("## Diagnostics\n")
        f.write(f"- Effective N (ENB): {enb:.1f}\n")
        f.write(f"- Condition number: {cond:.0f}\n")
        f.write(f"- Pairs (|r|>0.7): {n_gt_07}\n")
        f.write(f"- Pairs (|r|>0.9): {n_gt_09}\n")
        for thr in THRESHOLDS:
            df = pd.read_csv(OUT / f"clusters_{thr}.csv")
            f.write(f"- Clusters @ |r|>={thr}: {df['cluster_id'].nunique()}\n")
        f.write("\n## Top 20 near-collinear pairs\n\n")
        f.write("| factor_a | factor_b | r |\n|---|---|---|\n")
        f.writelines(
            f"| {row['factor_a']} | {row['factor_b']} | {row['r']:+.3f} |\n"
            for _, row in pairs_sorted.head(20).iterrows()
        )

    print(
        f"[5/5] done → {OUT} | ENB={enb:.1f} | |r|>0.7: {n_gt_07} | |r|>0.9: {n_gt_09}"
    )


if __name__ == "__main__":
    main()
