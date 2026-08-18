"""
eval_2026.py — 评估 2026 年所有因子（含 IC 衰减曲线、多空夏普、Q1/Q5 波动率、因子相关性矩阵）

用法:
    python scripts/eval_2026.py [--workers N] [--output OUTPUT] [--limit N]
    python scripts/eval_2026.py --correlation-only
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats
from tqdm import tqdm

# ── paths ──────────────────────────────────────────────────────────────────

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import importlib.util

_ic_core_spec = importlib.util.spec_from_file_location(
    "ic_core", PROJECT / "analysis_v2" / "core" / "ic_core.py"
)
_ic_core = importlib.util.module_from_spec(_ic_core_spec)
_ic_core_spec.loader.exec_module(_ic_core)
cross_sectional_ic = _ic_core.cross_sectional_ic
ic_decay = _ic_core.ic_decay
ic_half_life = _ic_core.ic_half_life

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

# ── meta columns to exclude from factors ────────────────────────────────────

META_COLS = {
    "date",
    "symbol",
    "__fragment_index",
    "__batch_index",
    "__last_in_fragment",
    "__filename",
    "close",
    "open",
    "high",
    "low",
    "volume",
    "amount",
}


# ─────────────────────────────────────────────────────────────────────────────


def discover_factors_from_loaded_data(df: pd.DataFrame) -> list[str]:
    """从已加载数据框的列中识别因子，排除元数据和价格列"""
    factor_cols = sorted(set(df.columns) - META_COLS)
    logger.info("Discovered %d factor columns", len(factor_cols))
    return factor_cols


def load_all_data(
    start_date: str | None = "2026-01-01",
    end_date: str | None = "2026-05-08",
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    加载所有数据（因子 + 收盘价），返回 (all_data, close_panel, factor_names)
    一次性读取所有文件，只读一次。
    """
    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))

    filtered_files = []
    for fp in parquet_files:
        date_str = fp.parent.name
        if start_date and date_str < start_date:
            continue
        if end_date and date_str > end_date:
            continue
        filtered_files.append(fp)

    logger.info("Loading %d date files (single pass)", len(filtered_files))

    records: list[pd.DataFrame] = []
    for fp in tqdm(filtered_files, desc="Loading data"):
        try:
            df = pd.read_parquet(fp)
            if "close" in df.columns:
                records.append(df)
        except Exception as e:
            logger.debug("Failed: %s", e)
            continue

    if not records:
        logger.error("No files with close data found")
        return pd.DataFrame(), pd.DataFrame(), []

    all_data = pd.concat(records, ignore_index=True)
    all_data["date"] = pd.to_datetime(all_data["date"])
    logger.info("Loaded %d rows, %d columns", len(all_data), len(all_data.columns))

    # 提取 close 面板
    close_panel = (
        all_data[["date", "symbol", "close"]]
        .copy()
        .pivot_table(index="date", columns="symbol", values="close", aggfunc="first")
    )
    close_panel.index = pd.to_datetime(close_panel.index)
    close_panel = close_panel.sort_index().sort_index(axis=1)
    logger.info(
        "Close panel: %s (dates=%d, stocks=%d)",
        close_panel.shape,
        close_panel.shape[0],
        close_panel.shape[1],
    )

    factor_names = discover_factors_from_loaded_data(all_data)
    return all_data, close_panel, factor_names


def build_factor_panels(
    all_data: pd.DataFrame,
    factor_names: list[str],
) -> dict[str, pd.DataFrame]:
    """为每个因子构建 date x symbol 面板"""
    panels = {}
    for fname in tqdm(factor_names, desc="Building panels"):
        try:
            pivoted = all_data.pivot_table(
                index="date", columns="symbol", values=fname, aggfunc="first"
            )
            pivoted.index = pd.to_datetime(pivoted.index)
            pivoted = pivoted.sort_index().sort_index(axis=1)
            panels[fname] = pivoted
        except Exception:
            continue
    logger.info("Built %d/%d factor panels", len(panels), len(factor_names))
    return panels


def align_panels(
    fp: pd.DataFrame,
    cp: pd.DataFrame,
    min_dates: int = 15,
    min_stocks: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    """对齐因子面板和收盘价面板（同时对齐股票和日期）"""
    try:
        if not isinstance(fp, pd.DataFrame) or not isinstance(cp, pd.DataFrame):
            return None, None

        common_stocks = fp.columns.intersection(cp.columns)
        if len(common_stocks) == 0:
            return None, None

        fp = fp.copy()
        cp = cp.copy()
        fp.index = pd.to_datetime(fp.index)
        cp.index = pd.to_datetime(cp.index)

        common_dates = fp.index.intersection(cp.index)
        if len(common_dates) < min_dates:
            return None, None

        fp = fp.loc[common_dates, common_stocks]
        cp = cp.loc[common_dates, common_stocks]

        fp = fp.dropna(how="all", axis=0)
        if fp.shape[0] == 0:
            return None, None

        fp = fp.dropna(how="all", axis=1)
        if fp.shape[1] == 0:
            return None, None
        cp = cp.loc[fp.index, fp.columns]

        if fp.shape[0] < min_dates or fp.shape[1] < min_stocks:
            return None, None

        return fp, cp
    except Exception:
        raise


def evaluate_single(
    fname: str,
    fp: pd.DataFrame,
    close_panel: pd.DataFrame,
) -> dict | None:
    """评估单个因子（含 IC 衰减曲线、多空夏普、Q1/Q5 波动率）"""
    try:
        fp_aligned, cp_aligned = align_panels(fp, close_panel)
        if fp_aligned is None:
            return None

        n_dates = len(fp_aligned)
        n_stocks_avg = int(fp_aligned.notna().sum(axis=1).mean())

        # 前向收益率
        returns = cp_aligned.pct_change(fill_method=None).shift(-1)
        returns = returns.dropna(how="all")

        # ════════════════════════════════════════════════════════════════
        # IC 分析
        # ════════════════════════════════════════════════════════════════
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
        _t_stat, p_val = sp_stats.ttest_1samp(valid_ic, 0)

        # ── IC 多持有期衰减曲线 (lag 1, 5, 10, 20) ──
        ic_decay_lags: dict[int, float] = {}
        for lag in [1, 5, 10, 20]:
            lag_returns = cp_aligned.pct_change(fill_method=None).shift(-lag)
            lag_ic = cross_sectional_ic(fp_aligned, lag_returns)
            valid_lag = lag_ic.dropna()
            ic_decay_lags[lag] = float(valid_lag.mean()) if len(valid_lag) >= 5 else 0.0

        # ════════════════════════════════════════════════════════════════
        # 分组收益（逐行计算，避免 rank(axis=1) 的 NaN 问题）
        # ════════════════════════════════════════════════════════════════
        quantiles = 5
        common_group_dates = fp_aligned.index.intersection(returns.index)
        n_group_dates = len(common_group_dates)
        q_returns = np.full((n_group_dates, quantiles), np.nan)

        # 同时保存每日 Q1 和 Q5 的收益序列（用于波动率和夏普）
        q1_daily = np.full(n_group_dates, np.nan)
        q5_daily = np.full(n_group_dates, np.nan)

        for idx, date in enumerate(common_group_dates):
            fv = fp_aligned.loc[date].dropna()
            rv = returns.loc[date].reindex(fv.index).dropna()
            common = fv.index.intersection(rv.index)
            fv = fv[common]
            rv = rv[common]
            if len(fv) < quantiles:
                continue
            pct = fv.rank(pct=True)
            q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
            for j in range(quantiles):
                mask = q == j
                if mask.sum() > 0:
                    q_returns[idx, j] = rv[mask].mean()
            # 保存 Q1(Q=0) 和 Q5(Q=4) 日收益
            q1_mask = q == 0
            q5_mask = q == (quantiles - 1)
            q1_daily[idx] = rv[q1_mask].mean() if q1_mask.sum() > 0 else np.nan
            q5_daily[idx] = rv[q5_mask].mean() if q5_mask.sum() > 0 else np.nan

        mean_returns = np.nanmean(q_returns, axis=0)
        if len(mean_returns) < quantiles or np.any(np.isnan(mean_returns)):
            return None

        q1_ret = float(mean_returns[0])
        q5_ret = float(mean_returns[-1])
        spread_ret = q5_ret - q1_ret
        ann_spread = spread_ret * np.sqrt(252)

        # ── 多空夏普比率 ──
        spread_daily = q5_daily - q1_daily
        valid_spread = spread_daily[~np.isnan(spread_daily)]
        if len(valid_spread) > 5:
            ls_sharpe = float(
                np.mean(valid_spread) * 252 / (np.std(valid_spread) * np.sqrt(252))
                if np.std(valid_spread) > 0
                else 0.0
            )
            # 最大回撤
            cum_spread = np.cumsum(valid_spread)
            peak = np.maximum.accumulate(cum_spread)
            dd = cum_spread - peak
            ls_max_dd = float(np.min(dd))
            # Q1 / Q5 年化波动率
            q1_valid = q1_daily[~np.isnan(q1_daily)]
            q5_valid = q5_daily[~np.isnan(q5_daily)]
            q1_vol = (
                float(np.std(q1_valid) * np.sqrt(252)) if len(q1_valid) > 5 else 0.0
            )
            q5_vol = (
                float(np.std(q5_valid) * np.sqrt(252)) if len(q5_valid) > 5 else 0.0
            )
        else:
            ls_sharpe = 0.0
            ls_max_dd = 0.0
            q1_vol = 0.0
            q5_vol = 0.0

        spread_t = (
            ann_spread / (np.sqrt(252) * ic_std / np.sqrt(len(valid_ic)))
            if ic_std > 0
            else 0.0
        )

        # Monotonicity
        diffs = np.diff(mean_returns)
        monotonicity = float(np.mean(diffs > 0))

        # Rolling IC
        roll_ic_vals = []
        window = min(60, len(valid_ic))
        for i in range(window, len(valid_ic) + 1):
            roll_ic_vals.append(valid_ic.iloc[i - window : i].mean())
        roll_ic_mean = float(np.mean(roll_ic_vals)) if roll_ic_vals else 0.0
        roll_ic_std = float(np.std(roll_ic_vals)) if roll_ic_vals else 0.0

        # Turnover
        prev_q5 = None
        turnovers = []
        for date in common_group_dates:
            fv = fp_aligned.loc[date].dropna()
            if len(fv) < quantiles:
                continue
            pct = fv.rank(pct=True)
            q = (pct * quantiles).clip(0, quantiles - 1e-10).astype(int)
            cur_top = set(fv.index[q == (quantiles - 1)])
            if prev_q5 is not None and len(prev_q5) > 0 and len(cur_top) > 0:
                overlap = len(cur_top & prev_q5) / len(prev_q5)
                turnovers.append(1 - overlap)
            prev_q5 = cur_top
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
            # IC 多持有期衰减曲线
            "ic_lag1": round(ic_decay_lags[1], 6),
            "ic_lag5": round(ic_decay_lags[5], 6),
            "ic_lag10": round(ic_decay_lags[10], 6),
            "ic_lag20": round(ic_decay_lags[20], 6),
            # 分组收益
            "q1_ret": round(q1_ret, 6),
            "q5_ret": round(q5_ret, 6),
            "spread_ret": round(spread_ret, 6),
            "ann_spread": round(ann_spread, 4),
            "spread_t": round(spread_t, 4),
            "monotonicity": round(monotonicity, 4),
            # 多空夏普 + 最大回撤 + 分组波动率
            "ls_sharpe": round(ls_sharpe, 4),
            "ls_max_dd": round(ls_max_dd, 6),
            "q1_vol": round(q1_vol, 4),
            "q5_vol": round(q5_vol, 4),
            # 稳定性
            "roll_ic_mean": round(roll_ic_mean, 6),
            "roll_ic_std": round(roll_ic_std, 6),
            "turnover": round(turnover, 4),
            "coverage": round(coverage, 4),
            # 综合评分
            "total_score": round(score, 2),
            "grade": grade,
        }
    except Exception as e:
        import sys as _sys
        import traceback as _tb

        print(
            f"  {fname} FAILED: {type(e).__name__}: {e}", file=_sys.stderr, flush=True
        )
        _tb.print_exc(file=_sys.stderr)
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 因子相关性矩阵
# ─────────────────────────────────────────────────────────────────────────────


def compute_factor_correlation_matrix(
    panels: dict[str, pd.DataFrame],
    valid_factors: list[str],
    min_factors_pct: float = 0.5,
    min_stocks_pct: float = 0.3,
) -> tuple[pd.DataFrame, list[tuple[str, str, float]]]:
    """
    计算有效因子间的 Spearman 截面相关矩阵。

    策略（处理因子间股票覆盖不一致的问题）：
    1. 找到因子覆盖最密集的日期（取 Top-N 日期，按可计算因子数排序）
    2. 对每个日期，构建 stocks × factors 稀疏矩阵
    3. 只保留有足够因子覆盖的股票 (≥min_factors_pct 的因子有值)
    4. 只保留有足够股票覆盖的因子 (≥min_stocks_pct 的股票有值)
    5. 用 pandas .corr(method='spearman') 计算相关矩阵
    6. 对每天的矩阵取时间序列均值

    返回 (correlation_matrix, high_corr_pairs)
    """
    logger.info(
        "Computing factor correlation matrix for %d factors...", len(valid_factors)
    )
    if len(valid_factors) < 2:
        return pd.DataFrame(), []

    # ── 第1步：找到因子覆盖最密集的日期 ──
    all_dates: set[pd.Timestamp] = set()
    for fname in valid_factors:
        all_dates |= set(panels[fname].index)
    if not all_dates:
        return pd.DataFrame(), []
    all_dates = sorted(all_dates)

    # 对每个日期，统计至少有 min_stocks 只股票的因子数
    min_stocks = 50
    date_factor_counts: list[tuple[pd.Timestamp, int]] = []
    for date in all_dates:
        count = 0
        for fname in valid_factors:
            if date in panels[fname].index:
                row = panels[fname].loc[date].dropna()
                if len(row) >= min_stocks:
                    count += 1
        date_factor_counts.append((date, count))

    date_factor_counts.sort(key=lambda x: -x[1])
    # 取 Top 20 日期
    top_dates = [d for d, _ in date_factor_counts[:20]]
    top_count = date_factor_counts[0][1] if date_factor_counts else 0
    logger.info(
        "  Top dates: %s (%d factors), using top %d dates",
        str(top_dates[0].date()) if top_dates else "N/A",
        top_count,
        len(top_dates),
    )

    # ── 第2步：对每个日期计算相关矩阵 ──
    factor_index = {fname: i for i, fname in enumerate(valid_factors)}
    n_factors = len(valid_factors)
    corr_sum = np.zeros((n_factors, n_factors))
    corr_count = 0

    for date in tqdm(top_dates, desc="Correlation"):
        # 构建 stocks × factors DataFrame（只取当天有足够数据的因子）
        series_dict = {}
        for fname in valid_factors:
            if date in panels[fname].index:
                row = panels[fname].loc[date].dropna()
                if len(row) >= min_stocks:
                    series_dict[fname] = row
        if not series_dict:
            continue

        # 用所有股票构建 DataFrame
        all_stocks = sorted(set().union(*[set(s.index) for s in series_dict.values()]))
        date_df = pd.DataFrame(
            {fname: series_dict[fname].reindex(all_stocks) for fname in series_dict}
        )

        # 只保留被至少 min_factors_pct% 的因子覆盖的股票
        min_factor_count = max(10, int(len(series_dict) * min_factors_pct))
        stock_nan_pct = date_df.isna().sum(axis=1)
        keep_stocks = stock_nan_pct[
            stock_nan_pct < (len(series_dict) - min_factor_count)
        ].index
        if len(keep_stocks) < 30:
            continue
        date_df = date_df.loc[keep_stocks]

        # 只保留有足够股票覆盖的因子
        keep_factors = date_df.columns[
            date_df.isna().sum(axis=0) < len(date_df) * (1 - min_stocks_pct)
        ]
        if len(keep_factors) < 5:
            continue
        date_df = date_df[keep_factors]

        # 删除几乎全空的股票（超过 20% 的因子对该股票无值）
        max_nan_cols = int(len(date_df.columns) * 0.2)
        date_df = date_df.dropna(thresh=len(date_df.columns) - max_nan_cols, axis=0)

        if date_df.shape[0] < 30 or date_df.shape[1] < 5:
            continue

        logger.debug(
            "  Date %s: %d stocks × %d factors → correlating",
            date.date() if hasattr(date, "date") else date,
            date_df.shape[0],
            date_df.shape[1],
        )

        # 用 pandas .corr(method='spearman') 计算（自动处理 NaN）
        corr_mat = date_df.corr(method="spearman").values
        avail_factors = list(date_df.columns)
        avail_indices = [factor_index[f] for f in avail_factors]
        for i_local, i_global in enumerate(avail_indices):
            for j_local, j_global in enumerate(avail_indices):
                if i_local != j_local and not np.isnan(corr_mat[i_local, j_local]):
                    corr_sum[i_global, j_global] += corr_mat[i_local, j_local]
        corr_count += 1

    if corr_count == 0:
        logger.error("No valid dates for correlation (insufficient common stocks)")
        return pd.DataFrame(), []

    # ── 第3步：归一化 ──
    corr_matrix = corr_sum / np.maximum(corr_count, 1)
    np.fill_diagonal(corr_matrix, 1.0)

    df_corr = pd.DataFrame(
        corr_matrix,
        index=valid_factors,
        columns=valid_factors,
    )

    # 找高相关性因子对（上三角，|corr| > 0.7）
    threshold = 0.7
    i_idx, j_idx = np.triu_indices(n_factors, k=1)
    corr_vals = corr_matrix[i_idx, j_idx]
    mask = np.abs(corr_vals) > threshold
    high_pairs = []
    for ii, jj, cc in zip(i_idx[mask], j_idx[mask], corr_vals[mask], strict=False):
        high_pairs.append((valid_factors[ii], valid_factors[jj], round(float(cc), 4)))
    high_pairs.sort(key=lambda x: -abs(x[2]))

    logger.info(
        "  Computed over %d dates. Found %d high-corr pairs (|corr| > %.1f)",
        corr_count,
        len(high_pairs),
        threshold,
    )
    return df_corr, high_pairs


def _compute_and_save_correlation(
    panels: dict[str, pd.DataFrame],
    valid_factors: list[str],
) -> None:
    """计算并保存因子相关性矩阵（独立模式入口）"""
    corr_matrix, high_pairs = compute_factor_correlation_matrix(panels, valid_factors)
    if corr_matrix.empty:
        logger.error("Correlation matrix computation failed")
        return

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    corr_path = OUTPUT_DIR / f"factor_correlation_matrix_{timestamp}.csv"
    corr_matrix.to_csv(corr_path)
    logger.info("Correlation matrix saved to %s", corr_path)

    if high_pairs:
        pairs_path = OUTPUT_DIR / f"high_corr_pairs_{timestamp}.csv"
        pd.DataFrame(high_pairs, columns=["factor1", "factor2", "corr"]).to_csv(
            pairs_path, index=False
        )
        logger.info(
            "High correlation pairs saved to %s (%d pairs)", pairs_path, len(high_pairs)
        )

        print("\n=== Top 20 High-Correlation Pairs (|corr| > 0.7) ===")
        for f1, f2, c in high_pairs[:20]:
            print(f"  {f1:40s} ↔ {f2:40s}  corr={c:+.4f}")
    else:
        logger.info("No high-correlation pairs found (|corr| > 0.7)")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 2026 factors")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit factor count")
    parser.add_argument("--min-dates", type=int, default=15, help="Min trading dates")
    parser.add_argument(
        "--no-correlation",
        action="store_true",
        help="Skip factor correlation matrix computation",
    )
    parser.add_argument(
        "--correlation-only",
        action="store_true",
        help="Only compute factor correlation matrix (skip evaluation)",
    )
    args = parser.parse_args()

    t_start = time.time()

    # ── 加载数据 ──
    all_data, close_panel, factor_names = load_all_data()
    if close_panel.empty or not factor_names:
        logger.error("No data loaded — abort")
        return 1

    if args.limit:
        factor_names = factor_names[: args.limit]
        logger.info("Limited to %d factors", len(factor_names))

    # ── 构建因子面板 ──
    panels = build_factor_panels(all_data, factor_names)

    # ── 过滤有效因子 ──
    valid_factors = []
    for f in factor_names:
        fp = panels.get(f)
        if fp is None:
            continue
        if len(fp) < args.min_dates:
            continue
        if fp.shape[1] < 10:
            continue
        valid_factors.append(f)

    if args.correlation_only:
        logger.info(
            "Correlation-only mode: computing %d-factor correlation matrix...",
            len(valid_factors),
        )
        _compute_and_save_correlation(panels, valid_factors)
        return 0

    logger.info(
        "Evaluating %d factors with %d workers...", len(valid_factors), args.workers
    )

    # ── 单线程评估 ──
    results = []
    for f in tqdm(valid_factors, desc="Evaluating"):
        try:
            r = evaluate_single(f, panels[f], close_panel)
        except Exception as e:
            import sys as _sys
            import traceback as _tb

            print(
                f"  EXCEPTION evaluating {f}: {type(e).__name__}: {e}",
                file=_sys.stderr,
                flush=True,
            )
            _tb.print_exc(file=_sys.stderr)
            r = None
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

    # ── 因子相关性矩阵 ──
    if not args.no_correlation:
        corr_matrix, high_pairs = compute_factor_correlation_matrix(
            panels, valid_factors
        )
        if not corr_matrix.empty:
            corr_path = OUTPUT_DIR / output_name.replace(".csv", "_corr_matrix.csv")
            corr_matrix.to_csv(corr_path)
            logger.info("Correlation matrix saved to %s", corr_path)

            if high_pairs:
                pairs_path = OUTPUT_DIR / output_name.replace(
                    ".csv", "_high_corr_pairs.csv"
                )
                pd.DataFrame(high_pairs, columns=["factor1", "factor2", "corr"]).to_csv(
                    pairs_path, index=False
                )
                logger.info(
                    "High correlation pairs saved to %s (%d pairs)",
                    pairs_path,
                    len(high_pairs),
                )

                print("\n=== Top 20 High-Correlation Pairs (|corr| > 0.7) ===")
                for f1, f2, c in high_pairs[:20]:
                    print(f"  {f1:40s} ↔ {f2:40s}  corr={c:+.4f}")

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
    print(f"  Total evaluated:  {len(df)}")
    print(f"  Mean IC:          {df['ic_mean'].mean():.4f}")
    print(f"  Mean IR:          {df['ic_ir'].mean():.4f}")
    print(f"  Mean Ann Spread:  {df['ann_spread'].mean():.4f}")
    print(f"  Mean LS Sharpe:   {df['ls_sharpe'].mean():.4f}")
    print(f"  Grade A:          {(df['grade'] == 'A').sum()}")
    print(f"  Grade B:          {(df['grade'] == 'B').sum()}")
    print(f"  Grade C:          {(df['grade'] == 'C').sum()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
