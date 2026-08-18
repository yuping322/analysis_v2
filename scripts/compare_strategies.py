#!/usr/bin/env python3
"""
比较策略 — 对 dedup 分组的 top 因子构建组合策略并回测收益。

策略:
  1. Single-best: 单个最佳因子
  2. Top-5 EW: 前5因子等权
  3. Top-10 ICW: 前10因子按 IC 加权
  4. ml/v2-style: 按类别分组 → intra-family PCA+ridge → cross-family ridge

工作原理:
  1. 从 IC 结果读取 top 因子
  2. 按类别分组（从 factor list 获取类别信息）
  3. 加载因子面板 + 日收益率
  4. 构建各策略日收益率序列
  5. 计算绩效指标（年化收益率、夏普、最大回撤等）
  6. 输出对比报告

用法:
    python3 scripts/compare_strategies.py --group strict
    python3 scripts/compare_strategies.py --group all
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)

DEDUP_DIR = Path("data_cache/temp/research/dedup_groups")
IC_DIR = Path("data_cache/temp/evaluation/dedup_ic")
OUTPUT_DIR = Path("data_cache/temp/evaluation/strategy_compare")
FACTOR_CACHE_DIR = Path("data_cache/factors")
HORIZONS_DAILY = 1

# ── 参数 ──
TOP_N_EW = 10  # 等权 top-N
TOP_N_ICW = 15  # IC 加权 top-N
ROLLING_WINDOW = 60  # ml/v2 滚动训练窗口
RIDGE_ALPHA = 1.0  # ridge 正则化强度
DATE_START = "2025-07-01"
DATE_END = "2026-07-01"


def read_factor_list(filepath: Path) -> list[str]:
    with open(filepath) as f:
        return [line.strip() for line in f if line.strip()]


def load_ic_results(group: str) -> pd.DataFrame:
    """Load IC results and sort by |h1_mean_ic|."""
    path = IC_DIR / group / "ic_results.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "h1_mean_ic" in df.columns:
        df = df.sort_values("h1_mean_ic", ascending=False, key=abs)
    return df


def build_factor_cache(
    factor_names: list[str], s_dt: pd.Timestamp, e_dt: pd.Timestamp
) -> dict[str, pd.DataFrame]:
    """Load factor panels directly from parquet."""
    # Build factor-to-parquet mapping
    import pyarrow.parquet as pq

    pmap: dict[str, set[str]] = defaultdict(set)
    for year in [2025, 2026]:
        year_dir = FACTOR_CACHE_DIR / str(year)
        if not year_dir.exists():
            continue
        dates = sorted(d for d in year_dir.iterdir() if d.is_dir())
        if not dates:
            continue
        for pfile in dates[0].glob("*.parquet"):
            column_names = set(s.name for s in pq.ParquetFile(pfile).schema_arrow)
            for factor in factor_names:
                if factor in column_names:
                    pmap[pfile.name].add(factor)

    # Load date by date
    all_mapped = set()
    for v in pmap.values():
        all_mapped.update(v)
    unmapped = [f for f in factor_names if f not in all_mapped]
    if unmapped:
        logger.info("  Unmapped factors: %d (skipped)", len(unmapped))

    factor_data: dict[str, dict[str, dict]] = defaultdict(dict)
    for year_dir in sorted(FACTOR_CACHE_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for date_dir in sorted(year_dir.iterdir()):
            if not date_dir.is_dir():
                continue
            try:
                dt = pd.Timestamp(date_dir.name)
            except Exception:
                continue
            if dt < s_dt or dt > e_dt:
                continue
            if dt.weekday() >= 5:
                continue
            date_str = dt.strftime("%Y-%m-%d")

            for pfile_path in date_dir.glob("*.parquet"):
                pname = pfile_path.name
                if pname not in pmap:
                    continue
                cols = ["symbol"] + [f for f in pmap[pname]]
                try:
                    table = pq.read_table(str(pfile_path), columns=cols)
                except Exception:
                    continue
                if table.num_rows == 0:
                    continue
                pdf = table.to_pandas()
                pdf["symbol"] = pdf["symbol"].str.lower()
                for factor in pmap[pname]:
                    if factor not in pdf.columns:
                        continue
                    vals = pdf[["symbol", factor]].dropna()
                    if vals.empty:
                        continue
                    factor_data[factor][date_str] = dict(
                        zip(vals["symbol"].values, vals[factor].values, strict=False)
                    )

    # Build panels
    panels: dict[str, pd.DataFrame] = {}
    for fname, data in factor_data.items():
        if len(data) < 30:
            continue
        records = []
        for date_str, sym_vals in data.items():
            for symbol, val in sym_vals.items():
                records.append((date_str, symbol, val))
        if not records:
            continue
        pdf = pd.DataFrame(records, columns=["date", "symbol", fname])
        panel = pdf.pivot_table(
            index="date", columns="symbol", values=fname, aggfunc="first"
        )
        panel.index = pd.to_datetime(panel.index)
        panel = panel.sort_index()
        panel = panel.dropna(axis=1, how="all")
        if panel.shape[1] >= 30:
            panels[fname] = panel

    return panels


def load_daily_returns(start: str, end: str) -> pd.DataFrame:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    return cache.daily_returns(start, end)


def factor_category_map(factor_names: list[str]) -> dict[str, str]:
    """Get category for each factor from factor list."""
    import json

    result = subprocess.run(
        ["python3", "-m", "analysis_v2.cli", "factor", "list", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode != 0:
        return {}
    data = json.loads(result.stdout)
    cat_map: dict[str, str] = {}
    for item in data:
        fn = item["factor"]
        if fn in factor_names:
            cat_map[fn] = item.get("category", "unknown")
    return cat_map


def rank_normalize(panel: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional rank normalize (0-1)."""
    ranks = panel.rank(axis=1, pct=True)
    return (ranks - 0.5) * 2  # center around 0


def compute_long_short_returns(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    top_pct: float = 0.2,
    min_stocks: int = 50,
) -> pd.Series:
    """Long top quintile - short bottom quintile returns (daily)."""
    common_dates = factor_panel.index.intersection(returns_panel.index)
    if len(common_dates) < 5:
        return pd.Series(dtype=float)

    fp = factor_panel.loc[common_dates]
    rp = returns_panel.loc[common_dates]

    # Winsorize returns at ±20% to avoid data errors
    rp = rp.clip(-0.20, 0.20)

    daily_returns = []
    for dt in fp.index:
        f_row = fp.loc[dt].dropna()
        r_row = rp.loc[dt]

        common = f_row.index.intersection(r_row.index)
        if len(common) < min_stocks:
            continue

        f_sorted = f_row[common].sort_values()
        n = len(f_sorted)
        n_long = max(1, int(n * top_pct))
        n_short = max(1, int(n * top_pct))

        long_syms = f_sorted.tail(n_long).index
        short_syms = f_sorted.head(n_short).index

        long_ret = r_row[long_syms].mean()
        short_ret = r_row[short_syms].mean()

        daily_returns.append({"date": dt, "long_short": long_ret - short_ret})

    if not daily_returns:
        return pd.Series(dtype=float)

    return pd.DataFrame(daily_returns).set_index("date")["long_short"]


def compute_multi_factor_ls(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    weights: dict[str, float],
    top_pct: float = 0.2,
) -> pd.Series:
    """Compute long-short returns for weighted multi-factor combination."""
    # Combine factors into a single score
    common_dates = None
    for name, panel in panels.items():
        if common_dates is None:
            common_dates = set(panel.index)
        else:
            common_dates &= set(panel.index)

    if not common_dates:
        return pd.Series(dtype=float)

    common_dates = sorted(common_dates)
    common_dates_set = set(common_dates)

    # Build combined score
    combined = None
    for name, panel in panels.items():
        if name not in weights:
            continue
        norm = rank_normalize(panel)
        dates_in = [d for d in common_dates if d in norm.index]
        if not dates_in:
            continue

        w = weights[name]
        if combined is None:
            combined = norm.loc[dates_in] * w
        else:
            combined = combined.add(norm.loc[dates_in] * w, fill_value=0)

    if combined is None:
        return pd.Series(dtype=float)

    # Compute long-short on combined score
    return compute_long_short_returns(combined, returns_panel, top_pct)


def compute_performance(returns: pd.Series) -> dict[str, float]:
    """Compute performance metrics for a return series."""
    if len(returns) < 5:
        return {
            "total_return": 0,
            "annual_return": 0,
            "sharpe": 0,
            "max_dd": 0,
            "win_rate": 0,
            "n_days": len(returns),
        }

    total_ret = (1 + returns).prod() - 1
    n_days = len(returns)
    annual_factor = 252 / n_days
    if total_ret <= -1:
        annual_ret = -1.0
    else:
        annual_ret = (1 + total_ret) ** annual_factor - 1
    daily_std = returns.std()
    sharpe = (
        returns.mean() / daily_std * np.sqrt(252)
        if daily_std > 0 and not np.isnan(daily_std)
        else 0.0
    )
    sharpe = max(min(sharpe, 10.0), -10.0)  # clip absurd values

    # Max drawdown
    cum_ret = (1 + returns).cumprod()
    running_max = cum_ret.cummax()
    drawdown = (cum_ret - running_max) / running_max
    max_dd = drawdown.min()

    win_rate = (returns > 0).mean()

    return {
        "total_return": float(total_ret),
        "annual_return": float(annual_ret),
        "sharpe": float(sharpe),
        "max_dd": float(max_dd),
        "win_rate": float(win_rate),
        "n_days": n_days,
    }


def intra_family_ridge(
    panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    cat_map: dict[str, str],
) -> dict[str, pd.Series]:
    """Intra-family PCA + ridge for each category.

    For each category, combine factors via ridge regression against forward returns.
    Returns {category: combined_score_panel}.
    """
    # Group factors by category
    cat_factors: dict[str, list[str]] = defaultdict(list)
    for fname in panels:
        cat = cat_map.get(fname, "unknown")
        cat_factors[cat].append(fname)

    logger.info("  Intra-family categories: %d", len(cat_factors))

    # Precompute forward 1-day returns
    cumprod = (1 + returns_panel).cumprod()
    fwd_1 = cumprod.shift(-1) / cumprod - 1
    fwd_1 = fwd_1.iloc[:-1]

    family_scores: dict[str, pd.Series] = {}

    for cat, factors in cat_factors.items():
        if len(factors) < 2:
            continue

        # Align all panels
        common_dates = None
        for fname in factors:
            if common_dates is None:
                common_dates = set(panels[fname].index)
            else:
                common_dates &= set(panels[fname].index)

        if not common_dates:
            continue

        common_dates = sorted(common_dates)

        # Build multi-factor matrix and forward returns, split into train/test
        # Use first 80% as train, last 20% as test
        n_total = len(common_dates)
        n_train = int(n_total * 0.8)
        train_dates = common_dates[:n_train]
        test_dates = common_dates[n_train:]

        # Train: for each stock, build X (factor values) and y (forward returns)
        X_train_list = []
        y_train_list = []
        for dt in train_dates:
            if dt not in fwd_1.index:
                continue
            # Build a single row per stock-date
            stock_factors = {}
            for fname in factors:
                panel = panels[fname]
                if dt in panel.index:
                    f_row = panel.loc[dt].dropna()
                    for sym, val in f_row.items():
                        if sym not in stock_factors:
                            stock_factors[sym] = {}
                        stock_factors[sym][fname] = val

            fwd_row = fwd_1.loc[dt] if dt in fwd_1.index else pd.Series(dtype=float)

            for sym, f_vals in stock_factors.items():
                if sym not in fwd_row.index:
                    continue
                y_val = fwd_row[sym]
                if np.isnan(y_val):
                    continue
                x_vec = [f_vals.get(f, np.nan) for f in factors]
                if any(np.isnan(v) for v in x_vec):
                    continue
                X_train_list.append(x_vec)
                y_train_list.append(y_val)

        if len(X_train_list) < 100:
            logger.debug(
                "  Skip cat=%s: too few train samples (%d)", cat, len(X_train_list)
            )
            continue

        X_train = np.array(X_train_list)
        y_train = np.array(y_train_list)

        # PCA preprocess (if many factors)
        if X_train.shape[1] > 50:
            from analysis_v2.ml.platform.components.synthesis.intra_family import (
                _pca_preprocess,
            )

            X_train = _pca_preprocess(X_train, n_components=50)

        # Ridge regression
        from analysis_v2.ml.platform.components.synthesis.intra_family import (
            _ridge_predict,
        )

        # Use half as validation to find alpha
        val_split = len(X_train) // 2
        X_tr, y_tr = X_train[:val_split], y_train[:val_split]
        X_val, y_val = X_train[val_split:], y_train[val_split:]

        from sklearn.metrics import mean_squared_error

        best_alpha = RIDGE_ALPHA
        best_loss = float("inf")
        for alpha in [0.1, 0.5, 1.0, 5.0, 10.0]:
            try:
                pred = _ridge_predict(X_tr, y_tr, X_val, alpha=alpha)
                loss = mean_squared_error(y_val, pred)
                if loss < best_loss:
                    best_loss = loss
                    best_alpha = alpha
            except Exception:
                continue

        # Train on full train set
        full_pred = _ridge_predict(X_train, y_train, X_train, alpha=best_alpha)
        logger.info(
            "    cat=%s: %d factors, %d samples, alpha=%.1f, train_loss=%.6f",
            cat,
            len(factors),
            len(X_train),
            best_alpha,
            mean_squared_error(y_train, full_pred),
        )

        # Predict on test dates
        cat_score_data = {}
        for dt in test_dates:
            if dt not in fwd_1.index:
                continue
            stock_factors = {}
            for fname in factors:
                panel = panels[fname]
                if dt in panel.index:
                    f_row = panel.loc[dt].dropna()
                    for sym, val in f_row.items():
                        if sym not in stock_factors:
                            stock_factors[sym] = {}
                        stock_factors[sym][fname] = val

            X_test_list = []
            test_syms = []
            for sym, f_vals in stock_factors.items():
                x_vec = [f_vals.get(f, np.nan) for f in factors]
                if any(np.isnan(v) for v in x_vec):
                    continue
                X_test_list.append(x_vec)
                test_syms.append(sym)

            if not X_test_list:
                continue

            X_test = np.array(X_test_list)
            if X_train.shape[1] > 50:
                from analysis_v2.ml.platform.components.synthesis.intra_family import (
                    _pca_preprocess,
                )

                X_test = _pca_preprocess(X_test, n_components=50)

            try:
                pred = _ridge_predict(X_train, y_train, X_test, alpha=best_alpha)
                for sym, p in zip(test_syms, pred, strict=False):
                    cat_score_data[(dt.strftime("%Y-%m-%d"), sym)] = p
            except Exception:
                continue

        if cat_score_data:
            family_scores[cat] = pd.Series(cat_score_data, name=cat)

    return family_scores


def cross_family_ridge(
    family_scores: dict[str, pd.Series],
    returns_panel: pd.DataFrame,
) -> pd.Series:
    """Cross-family ridge: combine family scores into final alpha."""
    if not family_scores:
        logger.warning("  Cross-family: empty family_scores")
        return pd.Series(dtype=float)

    # Build S matrix (family scores)
    S = pd.DataFrame(family_scores)
    logger.info(
        "  Cross-family: %d families, S shape=%s, index_type=%s",
        len(family_scores),
        S.shape,
        type(S.index),
    )
    if S.empty:
        logger.warning("  Cross-family: S is empty")
        return pd.Series(dtype=float)
    if hasattr(S.index, "nlevels"):
        logger.info(
            "  Cross-family: index levels=%d, n_dates=%d",
            S.index.nlevels,
            len(S.index.get_level_values(0).unique()),
        )

    # Get forward returns
    cumprod = (1 + returns_panel).cumprod()
    fwd_1 = cumprod.shift(-1) / cumprod - 1
    fwd_1 = fwd_1.iloc[:-1]

    # Reshape S to match returns

    # Get all unique dates with family scores
    if not hasattr(S.index, "nlevels") or S.index.nlevels < 2:
        logger.warning(
            "  Cross-family: S.index is not a MultiIndex (nlevels=%s)",
            getattr(S.index, "nlevels", "N/A"),
        )
        # Try to work with simple index
        try:
            score_dates = (
                sorted(S.index.get_level_values(0).unique())
                if hasattr(S.index, "get_level_values")
                else sorted(S.index.unique())
            )
        except Exception:
            return pd.Series(dtype=float)
    else:
        score_dates = sorted(S.index.get_level_values(0).unique())
    if not score_dates:
        logger.warning("  Cross-family: no score_dates")
        return pd.Series(dtype=float)
    logger.info(
        "  Cross-family: %d score dates (%d train + %d test)",
        len(score_dates),
        int(len(score_dates) * 0.8),
        len(score_dates) - int(len(score_dates) * 0.8),
    )

    # Split train/test (last 20% as test)
    n_total = len(score_dates)
    n_train = int(n_total * 0.8)
    train_dates = set(score_dates[:n_train])
    test_dates = score_dates[n_train:]

    # Build training data
    X_train_list = []
    y_train_list = []

    for dt in score_dates[:n_train]:
        dt_scores = S.loc[dt] if dt in S.index else pd.DataFrame()
        if dt_scores.empty:
            continue
        for sym in dt_scores.index:
            if dt not in fwd_1.index or sym not in fwd_1.columns:
                continue
            y_val = fwd_1.loc[dt, sym]
            if np.isnan(y_val):
                continue
            x_vec = dt_scores.loc[sym].values
            if any(np.isnan(v) for v in x_vec):
                continue
            X_train_list.append(x_vec)
            y_train_list.append(y_val)

    if len(X_train_list) < 100:
        return pd.Series(dtype=float)

    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)

    from analysis_v2.ml.platform.components.synthesis.cross_family import _ridge_fit

    # Find best alpha
    n_features = X_train.shape[1]
    best_alpha = 1.0
    best_loss = float("inf")

    val_split = len(X_train) // 2
    for alpha in [0.1, 0.5, 1.0, 5.0, 10.0]:
        try:
            reg = float(alpha) * np.eye(n_features)
            beta = np.linalg.solve(
                X_train[:val_split].T @ X_train[:val_split] + reg,
                X_train[:val_split].T @ y_train[:val_split],
            )
            pred = X_train[val_split:] @ beta
            from sklearn.metrics import mean_squared_error

            loss = mean_squared_error(y_train[val_split:], pred)
            if loss < best_loss:
                best_loss = loss
                best_alpha = alpha
        except Exception:
            continue

    # Fit on full train
    beta = _ridge_fit(X_train, y_train, alpha=best_alpha)
    family_names = list(family_scores.keys())
    logger.info(
        "  Cross-family: %d families, %d train samples, alpha=%.1f",
        len(family_names),
        len(X_train),
        best_alpha,
    )

    # Predict on test dates
    alpha_values = {}
    for dt in test_dates:
        dt_scores = S.loc[dt].dropna()
        if dt_scores.empty:
            continue
        pred = dt_scores.values @ beta
        for sym, p in zip(dt_scores.index, pred, strict=False):
            alpha_values[
                (dt.strftime("%Y-%m-%d") if hasattr(dt, "strftime") else str(dt), sym)
            ] = p

    if not alpha_values:
        return pd.Series(dtype=float)

    return pd.Series(alpha_values)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--group",
        choices=["0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9", "all"],
        default="all",
    )
    parser.add_argument("--start", default=DATE_START)
    parser.add_argument("--end", default=DATE_END)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    s_dt, e_dt = pd.Timestamp(args.start), pd.Timestamp(args.end)

    # Auto-detect all dedup group files in the directory
    groups: dict[str, Path] = {}
    for f in sorted(DEDUP_DIR.iterdir()):
        if f.is_dir() or not f.name.endswith(".txt"):
            continue
        if f.name == "strict_t0.3.txt":
            groups["0.3"] = f
        elif f.name == "moderate_t0.5.txt":
            groups["0.5"] = f
        elif f.name == "mild_t0.7.txt":
            groups["0.7"] = f
        elif f.name.startswith("t") and f.name.endswith(".txt"):
            thr = f.name[1:-4]
            if thr.startswith("0"):
                groups[thr] = f
    groups = dict(sorted(groups.items(), key=lambda x: float(x[0])))
    logger.info("Detected %d dedup groups: %s", len(groups), list(groups.keys()))

    if args.group == "all":
        targets = list(groups.items())
    else:
        targets = [(args.group, groups[args.group])]

    # Load returns once
    logger.info("Loading daily returns ...")
    returns = load_daily_returns(args.start, args.end)
    logger.info("Daily returns: %s", str(returns.shape))
    # Use forward 1-day returns (factor t predicts return t→t+1)
    fwd_returns = returns.shift(-1).iloc[:-1]
    # Winsorize at ±20% to avoid data errors
    fwd_returns = fwd_returns.clip(-0.20, 0.20)

    all_results: dict[str, dict] = {}

    for group_name, factor_file in targets:
        logger.info("=" * 70)
        logger.info("Group: %s", group_name)

        if not factor_file.exists():
            continue

        factors = read_factor_list(factor_file)
        ic_df = load_ic_results(group_name)
        logger.info("  Factors: %d total, %d with IC results", len(factors), len(ic_df))

        if ic_df.empty:
            continue

        # Select top-N factors
        top_ew = (
            ic_df.head(TOP_N_EW)["factor"].tolist()
            if len(ic_df) >= TOP_N_EW
            else ic_df["factor"].tolist()
        )
        top_icw = ic_df.head(TOP_N_ICW) if len(ic_df) >= TOP_N_ICW else ic_df

        # Get categories for top factors
        cat_map = factor_category_map(set(top_ew + top_icw["factor"].tolist()))

        # Load panels for top factors
        all_top_factors = list(set(top_ew + top_icw["factor"].tolist()))
        logger.info("  Loading %d top factor panels ...", len(all_top_factors))
        panels = build_factor_cache(all_top_factors, s_dt, e_dt)
        logger.info("  Loaded %d panels", len(panels))

        if not panels:
            logger.warning("  No panels loaded, skipping")
            continue

        # ── Strategy 1: Single best factor ──
        best_factor = ic_df.iloc[0]["factor"]
        if best_factor in panels:
            logger.info("  Strategy 1: Single best (%s)", best_factor)
            s1_ret = compute_long_short_returns(panels[best_factor], fwd_returns)
            perf1 = compute_performance(s1_ret)
            all_results[f"{group_name}_single_best"] = {
                "name": f"Single({best_factor})",
                "performance": perf1,
                "returns": s1_ret,
            }
            logger.info(
                "    Sharpe: %.3f, AnnRet: %.2f%%, MaxDD: %.2f%%",
                perf1["sharpe"],
                perf1["annual_return"] * 100,
                perf1["max_dd"] * 100,
            )

        # ── Strategy 2: Top-N equal weight ──
        ew_panels = {f: panels[f] for f in panels if f in top_ew}
        if ew_panels:
            logger.info("  Strategy 2: Top-%d equal weight", len(ew_panels))
            ew_weights = {f: 1.0 / len(ew_panels) for f in ew_panels}
            s2_ret = compute_multi_factor_ls(ew_panels, fwd_returns, ew_weights)
            if not s2_ret.empty:
                perf2 = compute_performance(s2_ret)
                all_results[f"{group_name}_top_ew"] = {
                    "name": f"Top{len(ew_panels)}EW",
                    "performance": perf2,
                    "returns": s2_ret,
                }
                logger.info(
                    "    Sharpe: %.3f, AnnRet: %.2f%%, MaxDD: %.2f%%",
                    perf2["sharpe"],
                    perf2["annual_return"] * 100,
                    perf2["max_dd"] * 100,
                )

        # ── Strategy 3: IC-weighted ──
        icw_panels = {}
        icw_weights = {}
        for _, row in top_icw.iterrows():
            fname = row["factor"]
            ic_val = row.get("h1_mean_ic", 0)
            if fname in panels and not pd.isna(ic_val):
                icw_panels[fname] = panels[fname]
                icw_weights[fname] = abs(ic_val)

        if icw_panels:
            total_w = sum(icw_weights.values())
            if total_w > 0:
                icw_weights = {f: w / total_w for f, w in icw_weights.items()}
                logger.info("  Strategy 3: Top-%d IC-weighted", len(icw_panels))
                s3_ret = compute_multi_factor_ls(icw_panels, fwd_returns, icw_weights)
                if not s3_ret.empty:
                    perf3 = compute_performance(s3_ret)
                    all_results[f"{group_name}_icw"] = {
                        "name": f"ICW({len(icw_panels)})",
                        "performance": perf3,
                        "returns": s3_ret,
                    }
                    logger.info(
                        "    Sharpe: %.3f, AnnRet: %.2f%%, MaxDD: %.2f%%",
                        perf3["sharpe"],
                        perf3["annual_return"] * 100,
                        perf3["max_dd"] * 100,
                    )

        # ── Strategy 4: ml/v2-style intra-family + cross-family ridge ──
        logger.info("  Strategy 4: ml/v2-style ridge (intra-family + cross-family)")
        family_scores = intra_family_ridge(panels, returns, cat_map)
        if family_scores:
            alpha = cross_family_ridge(family_scores, returns)
            if not alpha.empty:
                # Convert alpha series to panel
                alpha_flat = alpha.reset_index()
                if alpha_flat.shape[1] >= 3:
                    alpha_flat.columns = ["date", "symbol", "alpha"]
                    alpha_flat["date"] = pd.to_datetime(alpha_flat["date"])
                    alpha_panel = alpha_flat.pivot_table(
                        index="date", columns="symbol", values="alpha", aggfunc="first"
                    )
                    alpha_panel = alpha_panel.sort_index()
                    s4_ret = compute_long_short_returns(alpha_panel, returns)
                    if not s4_ret.empty:
                        perf4 = compute_performance(s4_ret)
                        all_results[f"{group_name}_ml_v2"] = {
                            "name": "ml/v2-ridge",
                            "performance": perf4,
                            "returns": s4_ret,
                        }
                        logger.info(
                            "    Sharpe: %.3f, AnnRet: %.2f%%, MaxDD: %.2f%%",
                            perf4["sharpe"],
                            perf4["annual_return"] * 100,
                            perf4["max_dd"] * 100,
                        )

        gc.collect()

    # ── Final comparison ──
    save_results(all_results)


def save_results(all_results: dict):
    """Save comparison results and print table."""
    print("\n" + "=" * 80)
    print("STRATEGY COMPARISON")
    print("=" * 80)

    rows = []
    for key, data in all_results.items():
        perf = data["performance"]
        rows.append(
            {
                "strategy": key,
                "name": data["name"],
                "n_days": perf["n_days"],
                "total_return": f"{perf['total_return'] * 100:.2f}%",
                "annual_return": f"{perf['annual_return'] * 100:.2f}%",
                "sharpe": f"{perf['sharpe']:.3f}",
                "max_dd": f"{perf['max_dd'] * 100:.2f}%",
                "win_rate": f"{perf['win_rate'] * 100:.1f}%",
            }
        )

    if rows:
        df = pd.DataFrame(rows)
        print(df.to_string(index=False))
        print()

        # Save CSV
        csv_path = OUTPUT_DIR / "strategy_comparison.csv"
        df.to_csv(csv_path, index=False)
        logger.info("Saved: %s", csv_path)

        # Save detailed JSON with return series
        json_data = {}
        for key, data in all_results.items():
            perf = data["performance"]
            rets = data["returns"]
            ret_dict = rets.to_dict()
            # Convert Timestamp keys to string
            ret_dict_str = {str(k): v for k, v in ret_dict.items()}
            json_data[key] = {
                "name": data["name"],
                "performance": perf,
                "returns": ret_dict_str,
            }
        with open(OUTPUT_DIR / "strategy_comparison.json", "w") as f:
            json.dump(json_data, f, indent=2, default=str)


if __name__ == "__main__":
    import subprocess

    main()
