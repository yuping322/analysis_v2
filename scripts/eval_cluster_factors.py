"""评估每个聚类内的因子 IC/IR 表现。

Usage:
    uv run python scripts/eval_cluster_factors.py --cluster-dir <dir> --start YYYY-MM-DD --end YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

logger = logging.getLogger(__name__)

_DATA_CACHE = Path(__file__).resolve().parents[1] / "data_cache"
FACTORS_ALL_DIR = _DATA_CACHE / "ml_data" / "factors_all"
DEFAULT_OUTPUT_DIR = TEMP_EVALUATION_DIR / "cluster_eval"

META_COLS = frozenset(
    {
        "instrument",
        "trade_date",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "amount",
        "is_suspended",
        "is_st",
        "risk_flag",
        "is_limit",
        "future_return_1d",
        "price_no_fq",
    }
)


def load_factors_csv(date: str, pool_symbols: set[str] | None = None) -> pd.DataFrame:
    date_str = date.replace("-", "")
    year = date_str[:4]
    csv_path = FACTORS_ALL_DIR / f"factors_{date_str}.csv"
    if not csv_path.exists():
        csv_path = FACTORS_ALL_DIR / year / f"factors_{date_str}.csv"
    if not csv_path.exists():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if pool_symbols:
        df = df[df["instrument"].isin(pool_symbols)]
    return df


def build_returns_panel(factor_df: pd.DataFrame) -> pd.DataFrame:
    if "future_return_1d" in factor_df.columns:
        return factor_df.pivot_table(
            index="trade_date",
            columns="instrument",
            values="future_return_1d",
        )
    panel = factor_df.pivot_table(
        index="trade_date",
        columns="instrument",
        values="close",
    )
    return panel.pct_change().shift(-1)


def evaluate_cluster(
    symbols: list[str],
    cluster_name: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    dates = pd.bdate_range(start_date, end_date).strftime("%Y-%m-%d").tolist()
    sym_set = set(symbols)

    dfs = []
    for d in dates:
        df = load_factors_csv(d, sym_set)
        if not df.empty:
            dfs.append(df)

    if not dfs:
        logger.warning("No data for cluster %s", cluster_name)
        return pd.DataFrame()

    factor_df = pd.concat(dfs, ignore_index=True)
    factor_names = [c for c in factor_df.columns if c not in META_COLS]
    returns_panel = build_returns_panel(factor_df)

    if returns_panel.empty or len(returns_panel) < 10:
        logger.warning("Not enough dates for cluster %s", cluster_name)
        return pd.DataFrame()

    results = []
    for fname in factor_names:
        try:
            fp = factor_df.pivot_table(
                index="trade_date",
                columns="instrument",
                values=fname,
            )
            ic_series = cross_sectional_ic(
                fp, returns_panel, method="rank", min_stocks=10
            )
            if ic_series.empty or len(ic_series) < 10:
                continue
            s = ic_summary(ic_series)
            results.append(
                {
                    "factor": fname,
                    "cluster": cluster_name,
                    "ic_mean": s["ic_mean"],
                    "ic_std": s["ic_std"],
                    "ic_ir": s["ic_ir"],
                    "ic_positive_ratio": s["ic_positive_ratio"],
                    "ic_significance": s["ic_significance"],
                    "ic_decay": s["ic_decay"],
                    "ic_half_life": s["ic_half_life"],
                    "n_dates": s["n_dates"],
                }
            )
        except Exception:
            continue

    if not results:
        return pd.DataFrame()

    return pd.DataFrame(results).sort_values("ic_ir", ascending=False)


def run(
    cluster_dir: Path,
    start_date: str,
    end_date: str,
    output_dir: Path | None = None,
) -> None:
    out_dir = output_dir or DEFAULT_OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    sd = start_date.replace("-", "")
    ed = end_date.replace("-", "")

    csv_files = sorted(cluster_dir.glob("cluster_*.csv"))
    if not csv_files:
        logger.warning("No cluster CSV files found in %s", cluster_dir)
        return

    all_results = []
    for f in csv_files:
        name = f.stem
        symbols = pd.read_csv(f)["instrument"].tolist()
        logger.info("Evaluating %s: %d symbols", name, len(symbols))

        df = evaluate_cluster(symbols, name, start_date, end_date)
        if not df.empty:
            all_results.append(df)
            out_file = out_dir / f"eval_{name}_{sd}_{ed}.csv"
            df.to_csv(out_file, index=False)
            logger.info("  Saved %s (%d factors)", out_file, len(df))
            top = df.head(3)[["factor", "ic_mean", "ic_ir"]].to_string(index=False)
            for line in top.split("\n"):
                logger.info("    %s", line.strip())

    if not all_results:
        logger.warning("No evaluation results produced")
        return

    combined = pd.concat(all_results, ignore_index=True)
    combined.to_csv(out_dir / f"eval_all_clusters_{sd}_{ed}.csv", index=False)

    pivot = combined.pivot_table(
        index="factor",
        columns="cluster",
        values="ic_ir",
        aggfunc="mean",
    )
    pivot.to_csv(out_dir / f"eval_ic_ir_matrix_{sd}_{ed}.csv")
    logger.info(
        "Saved IC_IR matrix to %s", out_dir / f"eval_ic_ir_matrix_{sd}_{ed}.csv"
    )

    print("\nTop 10 factors by mean IC_IR across clusters:")
    top10 = (
        combined.groupby("factor")["ic_ir"].mean().sort_values(ascending=False).head(10)
    )
    for f, v in top10.items():
        print(f"  {f:40s}  {v:.4f}")


def main() -> None:
    p = argparse.ArgumentParser(description="评估每个聚类内的因子表现")
    p.add_argument(
        "--cluster-dir",
        type=Path,
        required=True,
        help="聚类结果目录（含 cluster_*.csv）",
    )
    p.add_argument("--start", type=str, default="2026-02-01", help="起始日期")
    p.add_argument("--end", type=str, default="2026-05-22", help="截止日期")
    p.add_argument("--output", type=Path, default=None, help="输出目录")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(args.cluster_dir, args.start, args.end, args.output)


if __name__ == "__main__":
    main()
