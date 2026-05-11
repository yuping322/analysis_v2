"""
eval_2026.py — 评估 2026 年所有因子

用法:
    python scripts/eval_2026.py [--workers N] [--output OUTPUT]
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from scipy.stats import spearmanr
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from analysis_v2.core.ic_core import cross_sectional_ic, ic_decay, ic_half_life

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

# ── data paths ───────────────────────────────────────────────────────────────

FACTOR_BASE = PROJECT / "data_cache" / "factors" / "2026"
OUTPUT_DIR = PROJECT / "data_cache" / "temp" / "evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── loader ────────────────────────────────────────────────────────────────────

META_COLS = {
    "date",
    "symbol",
    "__fragment_index",
    "__batch_index",
    "__last_in_fragment",
    "__filename",
}


def discover_factors() -> list[str]:
    """从所有 parquet 文件的 schema 聚合获取所有因子列名"""
    import pyarrow.parquet as pq

    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))
    all_cols: set[str] = set()
    for fp in parquet_files:
        schema = pq.read_schema(fp)
        all_cols.update(schema.names)
    factor_cols = sorted(all_cols - META_COLS)
    logger.info(
        "Discovered %d factor columns from %d files",
        len(factor_cols),
        len(parquet_files),
    )
    return factor_cols


def load_factor_panels(
    factor_names: list[str],
    start_date: str | None = "2026-01-01",
    end_date: str | None = "2026-05-08",
    date_filter: set[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """
    加载所有因子面板 (date x symbol)

    Args:
        date_filter: 如果提供，只加载这些日期的面板（用于匹配有 close 数据的日期）
    """
    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))

    filtered = []
    for fp in parquet_files:
        date_str = fp.parent.name
        if start_date and date_str < start_date:
            continue
        if end_date and date_str > end_date:
            continue
        if date_filter is not None and date_str not in date_filter:
            continue
        filtered.append(fp)

    logger.info("Loading %d date files from 2026", len(filtered))

    records: list[dict] = []
    for fp in tqdm(filtered, desc="Loading factor files"):
        try:
            df = pd.read_parquet(fp)
            if "date" in df.columns and "symbol" in df.columns:
                records.append(df)
        except Exception as e:
            logger.debug("Failed to read %s: %s", fp, e)
            continue

    if not records:
        logger.error("No factor data loaded")
        return {}

    logger.info("Concatenating %d records", len(records))
    all_data = pd.concat(records, ignore_index=True)
    all_data["date"] = pd.to_datetime(all_data["date"])

    panels = {}
    factor_cols = [f for f in factor_names if f in all_data.columns]

    for fname in tqdm(factor_cols, desc="Building panels"):
        try:
            pivoted = all_data.pivot_table(
                index="date", columns="symbol", values=fname, aggfunc="first"
            )
            pivoted.index = pd.to_datetime(pivoted.index)
            pivoted = pivoted.sort_index().sort_index(axis=1)
            panels[fname] = pivoted
        except Exception as e:
            logger.debug("Pivot failed for %s: %s", fname, e)
            continue

    logger.info("Built %d factor panels", len(panels))
    return panels


def load_close_panel(
    start_date: str | None = "2026-01-01",
    end_date: str | None = "2026-05-08",
) -> pd.DataFrame:
    """从因子数据中提取 close 价格构建收盘价面板"""
    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))

    filtered = []
    for fp in parquet_files:
        date_str = fp.parent.name
        if start_date and date_str < start_date:
            continue
        if end_date and date_str > end_date:
            continue
        filtered.append(fp)

    close_records = []
    for fp in tqdm(filtered, desc="Loading close"):
        try:
            df = pd.read_parquet(fp)
            if (
                "close" in df.columns
                and "date" in df.columns
                and "symbol" in df.columns
            ):
                close_records.append(df[["date", "symbol", "close"]].copy())
        except Exception:
            continue

    if not close_records:
        logger.error("No close data found")
        return pd.DataFrame()

    all_close = pd.concat(close_records, ignore_index=True)
    all_close["date"] = pd.to_datetime(all_close["date"])

    panel = all_close.pivot_table(
        index="date", columns="symbol", values="close", aggfunc="first"
    )
    panel.index = pd.to_datetime(panel.index)
    panel = panel.sort_index().sort_index(axis=1)

    logger.info(
        "Close panel: %s (dates=%d, stocks=%d)",
        panel.shape,
        panel.shape[0],
        panel.shape[1],
    )
    return panel


def align_panels(
    fp: pd.DataFrame,
    cp: pd.DataFrame,
    min_dates: int = 30,
    min_stocks: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    """对齐因子面板和收盘价面板"""
    if fp.empty or cp.empty:
        return None, None

    common_dates = fp.index.intersection(cp.index)
    common_stocks = fp.columns.intersection(cp.columns)
    if not common_dates or not common_stocks:
        return None, None

    fp = fp.loc[common_dates, common_stocks]
    cp = cp.loc[common_dates, common_stocks]

    fp = fp.dropna(how="all", axis=0)
    cp = cp.loc[fp.index] if len(fp) else pd.DataFrame()
    if cp.empty:
        return None, None

    fp = fp.dropna(how="all", axis=1)
    cp = cp.loc[:, fp.columns] if len(fp.columns) else pd.DataFrame()
    if fp.empty or cp.empty:
        return None, None

    if len(fp) < min_dates or fp.shape[1] < min_stocks:
        return None, None

    return fp, cp


def evaluate_single(
    fname: str,
    fp: pd.DataFrame,
    close_panel: pd.DataFrame,
) -> dict | None:
    """评估单个因子"""
    try:
        fp_aligned, cp_aligned = align_panels(fp, close_panel)
        if fp_aligned is None:
            return None

        n_dates = len(fp_aligned)
        n_stocks_avg = int(fp_aligned.notna().sum(axis=1).mean())

        # 构建前向收益率面板
        returns = cp_aligned.pct_change(fill_method=None).shift(-1)
        returns = returns.dropna(how="all")

        # IC analysis
        rank_ic = cross_sectional_ic(fp_aligned, returns)
        valid_ic = rank_ic.dropna()

        if len(valid_ic) < 5:
            return None

        ic_mean = float(valid_ic.mean())
        ic_std = float(valid_ic.std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_pos_ratio = float((valid_ic > 0).mean())
        ic_decay_val = float(ic_decay(valid_ic))
        ic_half_life_val = float(ic_half_life(valid_ic))
        t_stat, p_val = sp_stats.ttest_1samp(valid_ic, 0)

        # Group return analysis
        quantiles = 5
        rank_mat = fp_aligned.rank(axis=1, pct=True)
        q_mat = (rank_mat * quantiles).clip(0, quantiles - 1e-10).astype(int) + 1

        mean_returns_list = []
        for q in range(1, quantiles + 1):
            mask = q_mat == q
            q_ret = (returns * mask).sum(axis=1) / mask.sum(axis=1)
            mean_returns_list.append(q_ret.mean())

        q1_ret = mean_returns_list[0]
        q5_ret = mean_returns_list[-1]
        spread_ret = q5_ret - q1_ret
        ann_spread = spread_ret * np.sqrt(252)
        spread_t = (
            ann_spread / (np.sqrt(252) * ic_std / np.sqrt(len(valid_ic)))
            if ic_std > 0
            else 0.0
        )

        # Monotonicity
        mono_vals = []
        for _, row in fp_aligned.iterrows():
            valid = row.notna()
            if valid.sum() > 10:
                r_ret = returns.loc[row.name].dropna()
                common_idx = row.index[valid].intersection(r_ret.index)
                if len(common_idx) > 10:
                    ic, _ = spearmanr(row[common_idx], r_ret[common_idx])
                    if not np.isnan(ic):
                        mono_vals.append(ic)
        monotonicity = float(np.mean(mono_vals)) if mono_vals else 0.0

        # Stability: rolling IC
        roll_ic_vals = []
        window = min(60, len(valid_ic))
        for i in range(window, len(valid_ic) + 1):
            roll_ic_vals.append(valid_ic.iloc[i - window : i].mean())
        roll_ic_mean = float(np.mean(roll_ic_vals)) if roll_ic_vals else 0.0
        roll_ic_std = float(np.std(roll_ic_vals)) if roll_ic_vals else 0.0

        # Turnover (top quantile)
        prev_q = None
        turnovers = []
        for date in fp_aligned.index:
            if date not in q_mat.index:
                continue
            cur_q = set(q_mat.loc[date][q_mat.loc[date] == quantiles].index)
            if prev_q is not None and len(prev_q) > 0 and len(cur_q) > 0:
                overlap = len(cur_q & prev_q) / len(prev_q)
                turnovers.append(1 - overlap)
            prev_q = cur_q
        turnover = float(np.mean(turnovers)) if turnovers else 0.0

        # Coverage
        coverage = float(fp_aligned.notna().sum().sum() / fp_aligned.size)

        # Score
        score = 0.0
        score += min(25, max(0, ic_mean * 500))
        score += min(25, max(0, ic_ir * 25))
        score += min(25, max(0, ann_spread * 200))
        score += min(25, max(0, monotonicity * 25))
        grade = (
            "A" if score >= 80 else "B" if score >= 60 else "C" if score >= 40 else "D"
        )

        return {
            "factor": fname,
            "n_dates": n_dates,
            "n_stocks_avg": n_stocks_avg,
            "ic_mean": round(ic_mean, 6),
            "ic_std": round(ic_std, 6),
            "ic_ir": round(ic_ir, 4),
            "ic_pos_ratio": round(ic_pos_ratio, 4),
            "ic_pvalue": round(float(p_val), 4),
            "ic_half_life": round(ic_half_life_val, 2),
            "ic_decay": round(ic_decay_val, 4),
            "q1_ret": round(q1_ret, 6),
            "q5_ret": round(q5_ret, 6),
            "spread_ret": round(spread_ret, 6),
            "ann_spread": round(ann_spread, 4),
            "spread_t": round(spread_t, 4),
            "monotonicity": round(monotonicity, 4),
            "roll_ic_mean": round(roll_ic_mean, 6),
            "roll_ic_std": round(roll_ic_std, 6),
            "turnover": round(turnover, 4),
            "coverage": round(coverage, 4),
            "total_score": round(score, 2),
            "grade": grade,
        }
    except Exception as e:
        logger.debug("Evaluation failed for %s: %s", fname, e)
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 2026 factors")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit factor count for testing"
    )
    args = parser.parse_args()

    t_start = time.time()

    factor_names = discover_factors()
    if args.limit:
        factor_names = factor_names[: args.limit]
        logger.info("Testing mode: limited to %d factors", len(factor_names))

    logger.info("Loading close panel...")
    close_panel = load_close_panel()
    if close_panel.empty:
        logger.error("No close data — abort")
        return 1

    # 只评估有 close 数据的日期
    date_filter = set(close_panel.index.strftime("%Y-%m-%d"))
    logger.info(
        "Loading factor panels (filtered to %d dates with close data)...",
        len(date_filter),
    )
    panels = load_factor_panels(factor_names, date_filter=date_filter)
    valid_factors = [f for f in factor_names if f in panels]
    logger.info(
        "Evaluating %d factors with %d workers...", len(valid_factors), args.workers
    )

    results = []
    if args.workers > 1 and len(valid_factors) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(evaluate_single, f, panels[f], close_panel): f
                for f in valid_factors
            }
            for fut in tqdm(
                as_completed(futures), total=len(futures), desc="Evaluating"
            ):
                r = fut.result()
                if r:
                    results.append(r)
    else:
        for f in tqdm(valid_factors, desc="Evaluating"):
            r = evaluate_single(f, panels[f], close_panel)
            if r:
                results.append(r)

    if not results:
        logger.error("No factors evaluated successfully")
        return 1

    df = pd.DataFrame(results)
    if "total_score" in df.columns:
        df = df.sort_values("total_score", ascending=False).reset_index(drop=True)

    output_name = (
        args.output
        or f"2026_factor_evaluation_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    output_path = OUTPUT_DIR / output_name
    df.to_csv(output_path, index=False)

    elapsed = time.time() - t_start
    logger.info(
        "Done: %d/%d factors evaluated in %.0fs → %s",
        len(df),
        len(valid_factors),
        elapsed,
        output_path,
    )

    print("\n=== Top 20 Factors (by total_score) ===")
    print(df.head(20).to_string(index=False))

    print("\n=== Summary Stats ===")
    print(f"  Total evaluated: {len(df)}")
    print(f"  Mean IC:   {df['ic_mean'].mean():.4f}")
    print(f"  Mean IR:   {df['ic_ir'].mean():.4f}")
    print(f"  Mean Ann Spread: {df['ann_spread'].mean():.4f}")
    print(f"  Grade A:   {(df['grade'] == 'A').sum()}")
    print(f"  Grade B:   {(df['grade'] == 'B').sum()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
