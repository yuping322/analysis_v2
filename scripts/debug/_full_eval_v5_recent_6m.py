"""算最近 6 个月滚动 IC，对比 2.5y 全样本，挑"最近比较有用"的因子。"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.statistics.facade import FactorEval

START = "2024-01-01"
END = "2026-07-21"
RECENT_START = "2026-01-21"  # 最近 6 个月


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor-list", required=True, help="因子列表 CSV (列名 factor)")
    ap.add_argument(
        "--recent-start",
        default=RECENT_START,
        help="最近窗口起始日（默认 2026-01-21，最近 6 个月）",
    )
    ap.add_argument("--recent-end", default=END)
    ap.add_argument("--full-start", default=START, help="全样本起始日（用于算 decay）")
    ap.add_argument("--full-end", default=END)
    args = ap.parse_args()

    factor_df = pd.read_csv(args.factor_list)
    factors = factor_df["factor"].tolist()
    print(f"Loaded {len(factors)} candidate factors", flush=True)

    cache = FactorCache()
    # 用 --recent-start 作为加载窗口，只读最近 6 个月 parquet，加速 5x
    print(
        f"Loading market panel ({args.recent_start} ~ {args.recent_end})...", flush=True
    )
    ohlcv = cache.load_market_panel(args.recent_start, args.recent_end)
    close = ohlcv["close"]
    rets = close.shift(-1) / close - 1
    print(f"  close shape={close.shape}", flush=True)

    evaluator = FactorEval()

    recent_start_pd = pd.Timestamp(args.recent_start)
    recent_end_pd = pd.Timestamp(args.recent_end)

    rows: list[dict] = []
    t0 = time.time()
    n = len(factors)
    for i, name in enumerate(factors):
        try:
            # 只读最近 6 个月因子面板，跳过 2.5y 历史
            f = cache.get(name, args.recent_start, args.recent_end)
        except Exception as e:
            rows.append(
                {
                    "factor": name,
                    "recent_ic_mean": np.nan,
                    "recent_ic_ir": np.nan,
                    "recent_n_dates": 0,
                    "error": f"load: {type(e).__name__}",
                }
            )
            continue
        if f is None or f.empty:
            rows.append(
                {
                    "factor": name,
                    "recent_ic_mean": np.nan,
                    "recent_ic_ir": np.nan,
                    "recent_n_dates": 0,
                    "error": "no_data",
                }
            )
            continue
        common_d = f.index.intersection(rets.index)
        common_s = f.columns.intersection(rets.columns)
        if len(common_d) < 5 or len(common_s) < 30:
            rows.append(
                {
                    "factor": name,
                    "recent_ic_mean": np.nan,
                    "recent_ic_ir": np.nan,
                    "recent_n_dates": 0,
                    "error": "insufficient_overlap",
                }
            )
            continue
        f_a = f.loc[common_d, common_s]
        r_a = rets.loc[common_d, common_s]

        try:
            ic_series = evaluator.ic(f_a, r_a)
            summary = evaluator.ic_summary(ic_series)
            rows.append(
                {
                    "factor": name,
                    "recent_ic_mean": float(summary.get("mean_ic", np.nan) or np.nan),
                    "recent_ic_ir": float(summary.get("ir", np.nan) or np.nan),
                    "recent_ic_t_stat": float(summary.get("t_stat", np.nan) or np.nan),
                    "recent_ic_p_value": float(
                        summary.get("p_value", np.nan) or np.nan
                    ),
                    "recent_n_dates": int(ic_series.notna().sum()),
                }
            )
        except Exception as e:
            rows.append(
                {
                    "factor": name,
                    "recent_ic_mean": np.nan,
                    "recent_ic_ir": np.nan,
                    "recent_n_dates": 0,
                    "error": f"ic: {type(e).__name__}",
                }
            )

        if (i + 1) % 10 == 0 or (i + 1) == n:
            elapsed = time.time() - t0
            eta = (n - i - 1) / max((i + 1) / max(elapsed, 1e-6), 1e-6)
            print(f"  [{i + 1}/{n}] elapsed {elapsed:.0f}s, ETA {eta:.0f}s", flush=True)

    df_recent = pd.DataFrame(rows)
    out_dir = Path(
        "data_cache/temp/evaluation/evaluation_full-scan_20260722_164516_df3217/full_eval_all_1405"
    )
    df_recent.to_csv(out_dir / "recent_6m_ic.csv", index=False)
    print(f"\nSaved → {out_dir / 'recent_6m_ic.csv'}", flush=True)

    # 合并
    df_full = pd.read_csv(out_dir / "full_eval.csv")
    merged = df_full.merge(df_recent, on="factor", how="left")
    merged["abs_ir_full"] = merged["ic_ir"].abs()
    merged["abs_ir_recent"] = merged["recent_ic_ir"].abs()
    merged["ir_decay"] = (merged["abs_ir_full"] - merged["abs_ir_recent"]) / merged[
        "abs_ir_full"
    ].replace(0, np.nan)
    merged.to_csv(out_dir / "full_eval_with_recent.csv", index=False)
    print(f"Merged → {out_dir / 'full_eval_with_recent.csv'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
