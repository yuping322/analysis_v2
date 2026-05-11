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
    # Also exclude price/OHLC columns used for close panel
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

    关键点：只加载有 close 数据的日期，保证因子与价格面板对齐
    """
    parquet_files = sorted(FACTOR_BASE.glob("*/factors.parquet"))

    # 找出有 close 数据的文件
    has_close: dict[str, Path] = {}
    for fp in tqdm(parquet_files, desc="Scanning schemas"):
        try:
            df = pd.read_parquet(fp)
            if "close" in df.columns:
                has_close[fp.parent.name] = fp
        except Exception:
            continue

    logger.info("Found %d/%d files with close data", len(has_close), len(parquet_files))

    if not has_close:
        logger.error("No files with close data found")
        return pd.DataFrame(), pd.DataFrame(), []

    # 过滤日期
    filtered = {}
    for date_str, fp in sorted(has_close.items()):
        if start_date and date_str < start_date:
            continue
        if end_date and date_str > end_date:
            continue
        filtered[date_str] = fp

    logger.info("Loading %d date files", len(filtered))

    # 加载所有数据
    records: list[pd.DataFrame] = []
    for fp in tqdm(filtered.values(), desc="Loading data"):
        try:
            df = pd.read_parquet(fp)
            records.append(df)
        except Exception as e:
            logger.debug("Failed: %s", e)
            continue

    if not records:
        return pd.DataFrame(), pd.DataFrame(), []

    all_data = pd.concat(records, ignore_index=True)
    all_data["date"] = pd.to_datetime(all_data["date"])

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

        # 确保索引是 datetime
        fp = fp.copy()
        cp = cp.copy()
        fp.index = pd.to_datetime(fp.index)
        cp.index = pd.to_datetime(cp.index)

        common_dates = fp.index.intersection(cp.index)
        if len(common_dates) < min_dates:
            return None, None

        fp = fp.loc[common_dates, common_stocks]
        cp = cp.loc[common_dates, common_stocks]

        # 删除全空行（该日期无任何因子值）
        fp = fp.dropna(how="all", axis=0)
        if fp.shape[0] == 0:
            return None, None

        # 删除全空列
        fp = fp.dropna(how="all", axis=1)
        if fp.shape[1] == 0:
            return None, None
        cp = cp.loc[fp.index, fp.columns]

        if fp.shape[0] < min_dates or fp.shape[1] < min_stocks:
            return None, None

        return fp, cp
    except Exception as e:
        # Re-raise so the caller catches it
        raise


def evaluate_single(
    fname: str,
    fp: pd.DataFrame,
    close_panel: pd.DataFrame,
) -> dict | None:
    """评估单个因子"""
    try:
        fp_aligned, cp_aligned = align_panels(fp, close_panel)
        if fp_aligned is None:
            print(f"  {fname}: align_panels returned None", flush=True)
            return None
        print(f"  {fname}: align ok, shape={fp_aligned.shape}", flush=True)

        n_dates = len(fp_aligned)
        n_stocks_avg = int(fp_aligned.notna().sum(axis=1).mean())

        # 前向收益率
        returns = cp_aligned.pct_change(fill_method=None).shift(-1)
        returns = returns.dropna(how="all")

        # IC
        try:
            rank_ic = cross_sectional_ic(fp_aligned, returns)
        except Exception as ic_e:
            import sys as _sys, traceback as _tb
            print(f"  {fname} IC EXCEPTION: {ic_e}", file=_sys.stderr, flush=True)
            _tb.print_exc(file=_sys.stderr)
            return None
        valid_ic = rank_ic.dropna()
        print(f"  {fname}: valid_ic={len(valid_ic)}", flush=True)

        if len(valid_ic) < 5:
            print(f"  {fname}: FAIL (valid_ic < 5)", flush=True)
            return None

        print(f"  {fname}: computing metrics...", flush=True)
        ic_mean = float(valid_ic.mean())
        print(f"  {fname}: ic_mean={ic_mean:.4f}", flush=True)
        ic_std = float(valid_ic.std())
        ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
        ic_pos_ratio = float((valid_ic > 0).mean())
        print(f"  {fname}: ic_decay start", flush=True)
        ic_decay_val = float(ic_decay(valid_ic))
        print(f"  {fname}: ic_decay done", flush=True)
        ic_half_life_val = float(ic_half_life(valid_ic))
        print(f"  {fname}: ic_half_life done", flush=True)
        t_stat, p_val = sp_stats.ttest_1samp(valid_ic, 0)
        print(f"  {fname}: ttest done", flush=True)

        # 分组收益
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
                    ic_s, _ = spearmanr(row[common_idx], r_ret[common_idx])
                    if not np.isnan(ic_s):
                        mono_vals.append(ic_s)
        monotonicity = float(np.mean(mono_vals)) if mono_vals else 0.0

        # Rolling IC
        roll_ic_vals = []
        window = min(60, len(valid_ic))
        for i in range(window, len(valid_ic) + 1):
            roll_ic_vals.append(valid_ic.iloc[i - window : i].mean())
        roll_ic_mean = float(np.mean(roll_ic_vals)) if roll_ic_vals else 0.0
        roll_ic_std = float(np.std(roll_ic_vals)) if roll_ic_vals else 0.0

        # Turnover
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


def _make_worker_func(project_path):
    """Factory that returns a pickable worker function for multiprocessing."""
    import importlib.util as _util

    def _worker(args_tuple):
        fname, fp, cp = args_tuple
        # Re-load ic_core in each worker to avoid stale references
        _spec = _util.spec_from_file_location(
            "_ic_core_w", project_path / "analysis_v2" / "core" / "ic_core.py"
        )
        _mod = _util.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        # Inject into this module so evaluate_single finds them
        import sys as _sys
        _sys.modules[__name__].cross_sectional_ic = _mod.cross_sectional_ic
        _sys.modules[__name__].ic_decay = _mod.ic_decay
        _sys.modules[__name__].ic_half_life = _mod.ic_half_life
        return evaluate_single(fname, fp, cp)

    return _worker


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 2026 factors")
    parser.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit factor count")
    parser.add_argument("--min-dates", type=int, default=15, help="Min trading dates")
    args = parser.parse_args()

    t_start = time.time()

    # 一次性加载所有数据（因子 + close，从有 close 的文件中）
    all_data, close_panel, factor_names = load_all_data()
    if close_panel.empty or not factor_names:
        logger.error("No data loaded — abort")
        return 1

    if args.limit:
        factor_names = factor_names[: args.limit]
        logger.info("Limited to %d factors", len(factor_names))

    # 构建因子面板
    panels = build_factor_panels(all_data, factor_names)
    valid_factors = [f for f in factor_names if f in panels]

    # 过滤掉明显没有足够数据的因子
    valid_factors = []
    for f in factor_names:
        fp = panels.get(f)
        if fp is None:
            continue
        # 至少需要15个日期
        if len(fp) < 15:
            continue
        # 至少要有10只股票
        if fp.shape[1] < 10:
            continue
        valid_factors.append(f)

    logger.info(
        "Evaluating %d factors with %d workers...", len(valid_factors), args.workers
    )

    results = []
    if args.workers > 1 and len(valid_factors) > 1:
        _worker_fn = _make_worker_func(PROJECT)
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(_worker_fn, (f, panels[f], close_panel)): f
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
            try:
                r = evaluate_single(f, panels[f], close_panel)
            except Exception as e:
                import sys as _sys, traceback as _tb
                print(f"  EXCEPTION evaluating {f}: {type(e).__name__}: {e}", file=_sys.stderr, flush=True)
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
    print(f"  Mean IC:        {df['ic_mean'].mean():.4f}")
    print(f"  Mean IR:        {df['ic_ir'].mean():.4f}")
    print(f"  Mean Ann Spread: {df['ann_spread'].mean():.4f}")
    print(f"  Grade A:        {(df['grade'] == 'A').sum()}")
    print(f"  Grade B:        {(df['grade'] == 'B').sum()}")
    print(f"  Grade C:        {(df['grade'] == 'C').sum()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
