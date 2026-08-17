"""
Iterative Factor Group Discovery Pipeline v2 (Memory-Safe)

Uses DataLoader (not FactorCache) so we only load the factors we need.
6 phases: Intra-category dedup → Category composites → Cross-category dedup → IC eval → Backtest → ml/v2 comparison.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("group_discovery_v2")

START = "2025-01-01"
END = "2026-07-03"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"
MAX_FACTORS_PER_CATEGORY = 10
INTRACAT_THRESHOLD = 0.7
CROSSCAT_THRESHOLDS = [0.65, 0.7, 0.75, 0.8]
MIN_DATES = 20
MIN_STOCKS = 100


# ── paths ──────────────────────────────────────────────────────

FDIR = str(PROJECT_ROOT / "data_cache" / "factors")
MDIR = str(PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily")


# ══════════════════════════════════════════════════════════════════
#  Phase 0: Discover
# ══════════════════════════════════════════════════════════════════


def discover_factor_categories() -> dict[str, list[str]]:
    """Return {registry_category: [factor_name, ...]} for factors with viable cache data.

    Cross-references the registry categories (from list_available_factors)
    with the actual parquet cache (via FactorDiscovery) to filter out
    categories that have negligible data (e.g. alpha191 with only 30 dates × 1 stock).
    """
    from analysis_v2.evaluation.cli.discovery import FactorDiscovery

    from analysis_v2.cli_commands._shared import list_available_factors

    # 1. Registry: all 1254 factors with their named categories
    reg_df = list_available_factors()
    # 2. Cache: what's actually on disk with date coverage
    disc = FactorDiscovery(FDIR)
    disc.build_factor_index()
    cache_index = (
        disc._index
    )  # pd.DataFrame with factor_name, n_dates, n_stocks, category

    # 3. Build a mapping from factor_name → registry category
    name_to_regcat = dict(zip(reg_df["factor"], reg_df["category"], strict=False))

    # 4. For each cache-discovered factor, check if it has enough data
    viable_factors: set[str] = set()
    if cache_index is not None and not cache_index.empty:
        for _, row in cache_index.iterrows():
            if row["n_dates"] >= MIN_DATES:
                viable_factors.add(row["factor_name"])

    # 5. Group viable factors by registry category
    names_by_cat: dict[str, list[str]] = {}
    for fname in viable_factors:
        cat = name_to_regcat.get(fname, "other")
        names_by_cat.setdefault(cat, []).append(fname)

    # 6. Filter categories with enough factors
    names_by_cat = {k: v for k, v in names_by_cat.items() if len(v) >= 2}
    # Skip catch-all "other" category (unrelated factors, no meaning for intra-category dedup)
    if "other" in names_by_cat:
        logger.info(
            "Skipping catch-all other category (%d factors)", len(names_by_cat["other"])
        )
        del names_by_cat["other"]

    logger.info(
        "Discovered %d factors across %d categories (viable: %d factors)",
        len(viable_factors),
        len(names_by_cat),
        sum(len(v) for v in names_by_cat.values()),
    )
    for cat, factors in sorted(names_by_cat.items(), key=lambda x: -len(x[1])):
        logger.info("  %s: %d factors", cat, len(factors))

    return names_by_cat


# ══════════════════════════════════════════════════════════════════
#  IC computation
# ══════════════════════════════════════════════════════════════════


def _compute_rank_ic(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    min_stocks: int = 20,
) -> pd.Series | None:
    """Daily rank IC: spearmanr(factor, next-day-return) per cross-section."""
    common_dates = sorted(set(factor_panel.index) & set(returns_panel.index))
    if len(common_dates) < 10:
        return None
    ic_vals = {}
    for dt in common_dates:
        f_vals = factor_panel.loc[dt].dropna()
        r_vals = returns_panel.loc[dt]
        common = f_vals.index.intersection(r_vals.index)
        if len(common) < min_stocks:
            continue
        try:
            rho, _ = spearmanr(f_vals[common], r_vals[common])
            if np.isfinite(rho):
                ic_vals[dt] = rho
        except Exception:
            continue
    if len(ic_vals) < 10:
        return None
    return pd.Series(ic_vals).sort_index()


# ══════════════════════════════════════════════════════════════════
#  Dedup helpers
# ══════════════════════════════════════════════════════════════════


def dedup_by_correlation(
    factors_meta: list[dict],
    factor_ics: dict[str, pd.Series],
    threshold: float,
) -> tuple[list[dict], dict]:
    """Greedy dedup by IC time-series correlation.

    Args:
        factors_meta: list of {"name": str, "score": float} sorted desc by score
        factor_ics: {name: pd.Series(daily_ic)}
        threshold: correlation threshold (factors with |corr| > threshold removed)

    Returns:
        (selected_meta, removed_map)
    """
    selected, removed_map, kept_names = [], {}, set()
    for fm in factors_meta:
        name = fm["name"]
        if name in removed_map or name not in factor_ics:
            continue
        selected.append(fm)
        kept_names.add(name)
        ic_this = factor_ics[name]
        for fm2 in factors_meta:
            n2 = fm2["name"]
            if n2 in kept_names or n2 in removed_map or n2 not in factor_ics:
                continue
            common = ic_this.index.intersection(factor_ics[n2].index)
            if len(common) < 5:
                continue
            corr = ic_this[common].corr(factor_ics[n2][common])
            if np.isfinite(corr) and abs(corr) > threshold:
                removed_map[n2] = {
                    "correlated_with": name,
                    "correlation": round(float(corr), 4),
                }
    return selected, removed_map


# ══════════════════════════════════════════════════════════════════
#  Phase 1: Intra-category dedup
# ══════════════════════════════════════════════════════════════════


def intra_category_dedup(
    names_by_cat: dict[str, list[str]],
    start: str,
    end: str,
    threshold: float = 0.7,
    max_factors: int = 10,
) -> dict[str, list[str]]:
    """For each category: load factors, compute daily IC, greedily dedup.

    Uses DataLoader.load_factor_panels() to load only the factors we need.
    One category at a time, freeing memory between iterations.
    """
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)

    logger.info("Loading close panel for returns...")
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        logger.error("No close data loaded")
        return {}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()
    logger.info(
        "Returns panel: %d dates × %d stocks", len(returns), len(returns.columns)
    )

    results = {}  # cat -> [deduped factor names]
    t0 = time.time()

    for cat, factors in sorted(names_by_cat.items(), key=lambda x: -len(x[1])):
        factor_list = factors[:max_factors]
        logger.info(
            "[%s] Loading %d/%d factors...", cat, len(factor_list), len(factors)
        )

        # Load only these factors
        panels = loader.load_factor_panels(
            factor_list,
            start_date=start,
            end_date=end,
        )
        if not panels:
            logger.info("  [%s] No panels loaded, skipping", cat)
            continue

        # Compute IC for each factor
        factor_meta, factor_ics = [], {}
        for name, panel in panels.items():
            ic = _compute_rank_ic(panel, returns, min_stocks=MIN_STOCKS)
            if ic is not None and len(ic) > MIN_DATES:
                factor_ics[name] = ic
                factor_meta.append(
                    {
                        "name": name,
                        "score": abs(float(ic.mean())),
                    }
                )

        del panels
        gc.collect()

        if not factor_meta:
            logger.info("  [%s] No valid ICs", cat)
            continue

        factor_meta.sort(key=lambda x: x["score"], reverse=True)
        selected, removed = dedup_by_correlation(factor_meta, factor_ics, threshold)
        deduped = [s["name"] for s in selected]
        results[cat] = deduped
        logger.info(
            "  [%s] → %d kept / %d (IC=%.4f)",
            cat,
            len(deduped),
            len(factor_meta),
            factor_meta[0]["score"] if factor_meta else 0,
        )
        for r_name, r_info in sorted(
            removed.items(), key=lambda x: -abs(x[1]["correlation"])
        )[:3]:
            logger.info(
                "    removed: %s (r=%.3f with %s)",
                r_name,
                r_info["correlation"],
                r_info["correlated_with"],
            )

        del factor_meta, factor_ics, selected, removed
        gc.collect()

    elapsed = time.time() - t0
    logger.info("Phase 1 done: %d categories in %.1fs", len(results), elapsed)
    return results


# ══════════════════════════════════════════════════════════════════
#  Phase 2: Category composites (equal-weight z-score)
# ══════════════════════════════════════════════════════════════════


def build_category_composites(
    deduped_cats: dict[str, list[str]],
    start: str,
    end: str,
) -> dict[str, pd.Series]:
    """Build equal-weight z-score composite per category.

    Returns {category: pd.Series(date, stock_id → signal)} with a MultiIndex.
    """
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)

    composites: dict[str, pd.Series] = {}
    t0 = time.time()

    for cat, factors in deduped_cats.items():
        if len(factors) < 2:
            logger.info("  [%s] Skipping (only %d factor)", cat, len(factors))
            continue

        logger.info("[%s] Loading %d factors for composite...", cat, len(factors))
        panels = loader.load_factor_panels(factors, start_date=start, end_date=end)
        if len(panels) < 2:
            logger.info("  [%s] Not enough panels (%d)", cat, len(panels))
            continue

        # Align on common dates
        date_sets = [set(p.index) for p in panels.values()]
        common_dates = sorted(set.intersection(*date_sets))
        if len(common_dates) < 5:
            logger.info("  [%s] Only %d common dates", cat, len(common_dates))
            del panels
            gc.collect()
            continue

        date_series: dict[pd.Timestamp, pd.Series] = {}
        for dt in common_dates:
            z_vals = []
            for _name, panel in panels.items():
                if dt not in panel.index:
                    continue
                s = panel.loc[dt].dropna()
                if len(s) < MIN_STOCKS:
                    continue
                mu, std = s.mean(), s.std()
                if std < 1e-10:
                    continue
                z_vals.append((s - mu) / std)
            if z_vals:
                combined = sum(z_vals) / len(z_vals)
                date_series[dt] = combined

        if date_series:
            # Build MultiIndex Series (date, symbol)
            records = []
            for dt, ser in date_series.items():
                for sym, val in ser.items():
                    records.append({"date": dt, "symbol": sym, "signal": val})
            composite_df = pd.DataFrame(records)
            composite_s = composite_df.set_index(["date", "symbol"])["signal"]
            composites[cat] = composite_s
            logger.info(
                "  [%s] → %d dates, median %d stocks",
                cat,
                composite_s.groupby(level=0).size().count(),
                int(composite_s.groupby(level=0).size().median()),
            )
        else:
            logger.info("  [%s] No date_series built", cat)

        del panels, date_series
        gc.collect()

    elapsed = time.time() - t0
    logger.info("Phase 2 done: %d composites in %.1fs", len(composites), elapsed)
    return composites


# ══════════════════════════════════════════════════════════════════
#  Phase 3: Cross-category dedup
# ══════════════════════════════════════════════════════════════════


def cross_category_dedup(
    composites: dict[str, pd.Series],
    thresholds: list[float],
    start: str,
    end: str,
) -> dict[float, list[str]]:
    """Cross-category dedup at multiple thresholds using composite IC series.

    Returns {threshold: [kept_category_names]}.
    """
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        logger.error("No close data for cross-category dedup")
        return {}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    # Compute IC series for each composite
    composite_ics: dict[str, pd.Series] = {}
    for cat, comp_s in composites.items():
        dates = sorted(set(comp_s.index.get_level_values("date")) & set(returns.index))
        if len(dates) < MIN_DATES:
            continue
        ic_vals = {}
        for dt in dates:
            f_vals = comp_s.xs(dt, level="date").dropna()
            r_vals = returns.loc[dt]
            common = f_vals.index.intersection(r_vals.index)
            if len(common) < MIN_STOCKS:
                continue
            try:
                rho, _ = spearmanr(f_vals[common], r_vals[common])
                if np.isfinite(rho):
                    ic_vals[dt] = rho
            except Exception:
                continue
        if len(ic_vals) >= MIN_DATES:
            composite_ics[cat] = pd.Series(ic_vals).sort_index()

    logger.info("Composite IC series: %d/%d", len(composite_ics), len(composites))
    del returns
    gc.collect()

    groups: dict[float, list[str]] = {}
    for thresh in sorted(thresholds):
        metas = [
            {"name": cat, "score": abs(float(ic.mean()))}
            for cat, ic in composite_ics.items()
        ]
        metas.sort(key=lambda x: x["score"], reverse=True)

        selected, _removed = dedup_by_correlation(metas, composite_ics, threshold=thresh)
        kept = [s["name"] for s in selected]
        groups[thresh] = kept
        logger.info("  T=%.2f: %d kept / %d total", thresh, len(kept), len(metas))
        for s in selected:
            logger.info("    kept: %s (|IC|=%.4f)", s["name"], s["score"])

    return groups


# ══════════════════════════════════════════════════════════════════
#  Phase 4: IC evaluation
# ══════════════════════════════════════════════════════════════════


def evaluate_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
) -> dict:
    """Evaluate IC for each threshold group, using the full composite ensemble."""
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        return {}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    all_results: dict = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            all_results[str(thresh)] = {"error": "No valid composites"}
            continue

        # Find all dates where ALL composites have data
        date_sets = [set(c.index.get_level_values("date")) for c in valid.values()]
        all_dates = sorted(set.intersection(*date_sets))
        all_dates = [d for d in all_dates if d in returns.index]
        if len(all_dates) < 10:
            all_results[str(thresh)] = {"error": f"Only {len(all_dates)} common dates"}
            continue

        daily_ic = {}
        for dt in all_dates:
            vals = []
            for comp_s in valid.values():
                if dt not in comp_s.index.get_level_values("date"):
                    continue
                s = comp_s.xs(dt, level="date").dropna()
                if len(s) >= MIN_STOCKS:
                    vals.append(s)
            if not vals:
                continue
            combined = sum(vals) / len(vals)
            r = returns.loc[dt]
            common = combined.index.intersection(r.index)
            if len(common) < MIN_STOCKS:
                continue
            try:
                rho, _ = spearmanr(combined[common], r[common])
                if np.isfinite(rho):
                    daily_ic[dt] = rho
            except Exception:
                continue

        ic_series = pd.Series(daily_ic).sort_index()
        if len(ic_series) < 10:
            all_results[str(thresh)] = {"error": f"Only {len(ic_series)} IC obs"}
            continue

        mean_ic = float(ic_series.mean())
        std_ic = float(ic_series.std())
        ir = mean_ic / std_ic if std_ic > 0 else 0
        t_stat = mean_ic / (std_ic / np.sqrt(len(ic_series))) if std_ic > 0 else 0
        pos_ratio = float((ic_series > 0).mean())

        all_results[str(thresh)] = {
            "n_categories": len(valid),
            "n_dates": len(ic_series),
            "mean_ic": round(mean_ic, 5),
            "std_ic": round(std_ic, 5),
            "ir": round(ir, 4),
            "t_stat": round(t_stat, 3),
            "pos_ratio": round(pos_ratio, 4),
        }

    return all_results


# ══════════════════════════════════════════════════════════════════
#  Phase 5: Backtest
# ══════════════════════════════════════════════════════════════════


def backtest_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
) -> dict:
    """Long-short backtest for each threshold group (top/bottom decile)."""
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        return {}
    returns_daily = close.pct_change(fill_method=None).fillna(0)
    del close
    gc.collect()

    results = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            continue

        date_sets = [set(c.index.get_level_values("date")) for c in valid.values()]
        all_dates = sorted(set.intersection(*date_sets))
        date_idx = returns_daily.index
        all_dates = [
            d
            for d in all_dates
            if d in date_idx and date_idx.get_loc(d) + 1 < len(date_idx)
        ]
        if len(all_dates) < 20:
            continue

        daily_ls = []
        for dt in all_dates:
            vals = []
            for comp_s in valid.values():
                if dt not in comp_s.index.get_level_values("date"):
                    continue
                s = comp_s.xs(dt, level="date").dropna()
                if len(s) >= MIN_STOCKS:
                    vals.append(s)
            if not vals:
                continue
            combined = sum(vals) / len(vals)
            next_dt = date_idx[date_idx.get_loc(dt) + 1]
            next_ret = returns_daily.loc[next_dt]
            common = combined.index.intersection(next_ret.index)
            if len(common) < MIN_STOCKS:
                continue
            sig = combined[common]
            rets = next_ret[common]
            n = len(common)
            top_n = max(1, n // 10)
            sorted_sig = sig.sort_values(ascending=False)
            long_ret = float(rets[sorted_sig.head(top_n).index].mean())
            short_ret = float(rets[sorted_sig.tail(top_n).index].mean())
            daily_ls.append(
                {
                    "date": str(dt.date()),
                    "long": long_ret,
                    "short": short_ret,
                    "ls": long_ret - short_ret,
                }
            )

        if not daily_ls:
            continue

        ls_series = pd.Series({d["date"]: d["ls"] for d in daily_ls}).sort_index()
        total_ret = float((1 + ls_series).prod() - 1)
        n_years = max(len(ls_series) / 252, 1 / 252)
        ann_ret = (1 + total_ret) ** (1 / n_years) - 1
        vol = float(ls_series.std() * np.sqrt(252))
        sharpe = ann_ret / vol if vol > 0 else 0
        cum = (1 + ls_series).cumprod()
        peak = cum.expanding().max()
        dd = float(((cum - peak) / peak).min())
        win_rate = float((ls_series > 0).mean())

        results[str(thresh)] = {
            "n_categories": len(valid),
            "n_trading_days": len(ls_series),
            "total_return_ls": round(total_ret, 4),
            "annual_return": round(ann_ret, 4),
            "volatility": round(vol, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(dd, 4),
            "win_rate": round(win_rate, 4),
        }

    return results


# ══════════════════════════════════════════════════════════════════
#  Phase 6: ml/v2 cross-family comparison
# ══════════════════════════════════════════════════════════════════


def run_mlv2_comparison(
    composites: dict[str, pd.Series],
    start: str,
    end: str,
) -> dict:
    """Walk-forward ridge on category composite IC series, compare vs equal-weight."""
    from analysis_v2.evaluation.cli.loader import DataLoader

    loader = DataLoader(factor_dir=FDIR, market_dir=MDIR)
    close = loader.load_close_panel(start_date=start, end_date=end)
    if close.empty:
        return {"error": "No close data"}
    returns = close.pct_change(fill_method=None).shift(-1).dropna(how="all")
    del close
    gc.collect()

    # Compute IC series for each composite
    composite_ics: dict[str, pd.Series] = {}
    for cat, comp_s in composites.items():
        dates = sorted(set(comp_s.index.get_level_values("date")) & set(returns.index))
        if len(dates) < MIN_DATES:
            continue
        ic_vals = {}
        for dt in dates:
            f_vals = comp_s.xs(dt, level="date").dropna()
            r_vals = returns.loc[dt]
            common = f_vals.index.intersection(r_vals.index)
            if len(common) < MIN_STOCKS:
                continue
            try:
                rho, _ = spearmanr(f_vals[common], r_vals[common])
                if np.isfinite(rho):
                    ic_vals[dt] = rho
            except Exception:
                continue
        if len(ic_vals) >= MIN_DATES:
            composite_ics[cat] = pd.Series(ic_vals).sort_index()

    logger.info("ml/v2: %d composite IC series", len(composite_ics))
    del returns
    gc.collect()

    if len(composite_ics) < 2:
        return {"error": f"Only {len(composite_ics)} valid composite IC series"}

    ic_panel = pd.DataFrame(composite_ics).dropna(how="all")
    if len(ic_panel) < 20:
        return {"error": f"IC panel has only {len(ic_panel)} rows"}

    # Walk-forward: 60/40 split, train→inner validation for alpha selection
    split = int(len(ic_panel) * 0.6)
    train, test = ic_panel.iloc[:split], ic_panel.iloc[split:]
    train_target = train.mean(axis=1)
    test_target = test.mean(axis=1)

    # Use numpy ridge (no sklearn dependency)
    alpha_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    # Inner validation split (70/30 within train)
    inner_split = int(len(train) * 0.7)
    inner_train = train.iloc[:inner_split]
    inner_val = train.iloc[inner_split:]
    inner_y_tr = inner_train.mean(axis=1)
    inner_y_va = inner_val.mean(axis=1)

    best_alpha = alpha_grid[0]
    best_rho = -np.inf
    for alpha in alpha_grid:
        try:
            Xt = inner_train.fillna(0).values
            yt = inner_y_tr.fillna(0).values
            nf = Xt.shape[1]
            reg = float(alpha) * np.eye(nf)
            beta = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ yt)
            pred = inner_val.fillna(0).values @ beta
            rho, _ = spearmanr(pred, inner_y_va.fillna(0).values)
            if np.isfinite(rho) and rho > best_rho:
                best_rho = rho
                best_alpha = alpha
        except Exception:
            continue

    # Train final model
    X_train = train.fillna(0).values
    y_train = train_target.fillna(0).values
    nf = X_train.shape[1]
    beta = np.linalg.solve(
        X_train.T @ X_train + float(best_alpha) * np.eye(nf),
        X_train.T @ y_train,
    )

    X_test = test.fillna(0).values
    model_pred = X_test @ beta
    model_pred_s = pd.Series(model_pred, index=test.index)

    # Evaluate
    common = model_pred_s.index.intersection(test_target.index)
    actual_ic = test_target[common]
    pred_vals = model_pred_s[common]
    corr = float(actual_ic.corr(pred_vals))
    mse = float(((actual_ic - pred_vals) ** 2).mean())

    # Equal-weight benchmark
    eq_pred = test.mean(axis=1)
    eq_mean = float(eq_pred.mean())

    # Weights
    weights = dict(zip(ic_panel.columns, beta.round(4), strict=False))
    top_w = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)[:8]

    logger.info("  Best alpha: %.4f", best_alpha)
    logger.info(
        "  Test: model_IC=%.4f, eq_weight_IC=%.4f, corr=%.3f",
        float(pred_vals.mean()),
        eq_mean,
        corr,
    )
    logger.info("  Top weights: %s", dict(top_w))

    return {
        "model_ic_mean": round(float(pred_vals.mean()), 5),
        "benchmark_eq_ic": round(eq_mean, 5),
        "pred_vs_actual_corr": round(corr, 4),
        "mse": round(mse, 6),
        "best_alpha": best_alpha,
        "n_train": len(train),
        "n_test": len(test),
        "weights": dict(weights),
        "top_weights": dict(top_w),
    }


# ══════════════════════════════════════════════════════════════════
#  Helpers: save / print
# ══════════════════════════════════════════════════════════════════


def _save_json(data, path: Path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    logger.info("Saved: %s", path)


def _summary_section(title: str, items: list[str], indent: str = "  "):
    """Print a summary line to stderr."""
    sys.stderr.write(f"{indent}{title}\n")
    for line in items:
        sys.stderr.write(f"{indent}  {line}\n")


# ══════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    parser.add_argument("--intra-threshold", type=float, default=INTRACAT_THRESHOLD)
    parser.add_argument(
        "--cross-thresholds",
        type=float,
        nargs="+",
        default=CROSSCAT_THRESHOLDS,
    )
    parser.add_argument(
        "--skip-phases",
        type=int,
        nargs="*",
        default=[],
        help="Skip phase numbers (e.g. --skip-phases 5 6)",
    )
    args = parser.parse_args()

    start, end = args.start, args.end
    skip = set(args.skip_phases)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_BASE / f"group_discovery_{run_id}"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Group Discovery v2 | %s → %s", start, end)
    logger.info("Output: %s", out_dir)
    logger.info("Intra-category threshold: %.2f", args.intra_threshold)
    logger.info("Cross-category thresholds: %s", args.cross_thresholds)

    results_meta = {
        "run_id": run_id,
        "start": start,
        "end": end,
        "intra_threshold": args.intra_threshold,
        "cross_thresholds": list(args.cross_thresholds),
        "phases": {},
    }

    # ── Phase 0 ──────────────────────────────────────────────
    if 0 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 0: Factor discovery")
        names_by_cat = discover_factor_categories()
        _save_json(
            {k: v for k, v in sorted(names_by_cat.items(), key=lambda x: -len(x[1]))},
            out_dir / "phase0_categories.json",
        )
        results_meta["phases"]["0"] = {"n_categories": len(names_by_cat)}
    else:
        logger.info("PHASE 0: skipped")
        names_by_cat = {}

    if not names_by_cat and 0 not in skip:
        logger.error("No categories discovered")
        _save_json(results_meta, out_dir / "result.json")
        return

    # ── Phase 1 ──────────────────────────────────────────────
    if 1 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 1: Intra-category dedup")
        deduped_cats = intra_category_dedup(
            names_by_cat,
            start,
            end,
            threshold=args.intra_threshold,
            max_factors=MAX_FACTORS_PER_CATEGORY,
        )
        _save_json(deduped_cats, out_dir / "phase1_deduped_categories.json")
        results_meta["phases"]["1"] = {"n_categories_deduped": len(deduped_cats)}
    else:
        deduped_cats = {}

    if not deduped_cats and 1 not in skip:
        logger.error("No categories survived dedup")
        _save_json(results_meta, out_dir / "result.json")
        return

    # ── Phase 2 ──────────────────────────────────────────────
    if 2 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 2: Category composites")
        composites = build_category_composites(deduped_cats, start, end)
        comp_meta = {
            k: {
                "n_dates": int(v.groupby(level=0).size().count()),
                "median_stocks": int(v.groupby(level=0).size().median()),
            }
            for k, v in composites.items()
        }
        _save_json(comp_meta, out_dir / "phase2_composites.json")
        results_meta["phases"]["2"] = {"n_composites": len(composites)}
    else:
        composites = {}

    if not composites and 2 not in skip:
        logger.error("No composites built")
        _save_json(results_meta, out_dir / "result.json")
        return

    # ── Phase 3 ──────────────────────────────────────────────
    if 3 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 3: Cross-category dedup")
        groups = cross_category_dedup(
            composites,
            list(args.cross_thresholds),
            start,
            end,
        )
        _save_json(
            {str(k): v for k, v in groups.items()},
            out_dir / "phase3_groups.json",
        )
        results_meta["phases"]["3"] = {
            "n_thresholds": len(groups),
            "groups": {str(k): len(v) for k, v in groups.items()},
        }
    else:
        groups = {}

    if not groups and 3 not in skip:
        logger.error("No cross-category groups")
        _save_json(results_meta, out_dir / "result.json")
        return

    # ── Phase 4 ──────────────────────────────────────────────
    ic_results = {}
    if 4 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 4: IC evaluation")
        eval_start = (pd.Timestamp(start) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
        ic_results = evaluate_groups(composites, groups, eval_start, end)
        _save_json(ic_results, out_dir / "phase4_ic_eval.json")
        results_meta["phases"]["4"] = {"n_groups": len(ic_results)}
    else:
        logger.info("PHASE 4: skipped")

    # ── Phase 5 ──────────────────────────────────────────────
    bt_results = {}
    if 5 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 5: Backtest")
        bt_results = backtest_groups(composites, groups, start, end)
        _save_json(bt_results, out_dir / "phase5_backtest.json")
        results_meta["phases"]["5"] = {"n_groups": len(bt_results)}
    else:
        logger.info("PHASE 5: skipped")

    # ── Phase 6 ──────────────────────────────────────────────
    mlv2_results = {}
    if 6 not in skip:
        logger.info("=" * 60)
        logger.info("PHASE 6: ml/v2 cross-family comparison")
        mlv2_results = run_mlv2_comparison(composites, start, end)
        _save_json(mlv2_results, out_dir / "phase6_mlv2_comparison.json")
        results_meta["phases"]["6"] = {
            "model_ic": mlv2_results.get("model_ic_mean"),
            "bench_eq_ic": mlv2_results.get("benchmark_eq_ic"),
        }
    else:
        logger.info("PHASE 6: skipped")

    # ── Summary ──────────────────────────────────────────────
    lines = []
    if deduped_cats:
        lines.append(f"Categories processed: {len(deduped_cats)}")
    if composites:
        lines.append(f"Composites built: {len(composites)}")
    if groups:
        lines.append(f"Cross-category groups: {len(groups)} thresholds")

    if ic_results:
        lines.append("")
        lines.append("IC Evaluation (ranked by |IC|):")
        for th_str, ev in sorted(
            ic_results.items(),
            key=lambda x: abs(x[1].get("mean_ic", 0)),
            reverse=True,
        ):
            if "error" in ev:
                lines.append(f"  T={th_str}: {ev['error']}")
            else:
                lines.append(
                    f"  T={th_str}: IC={ev['mean_ic']:.5f}  IR={ev['ir']:.3f}  "
                    f"Pos={ev['pos_ratio']:.1%}  N={ev['n_dates']}"
                )

    if bt_results:
        lines.append("")
        lines.append("Backtest (ranked by Sharpe):")
        for th_str, bt in sorted(
            bt_results.items(),
            key=lambda x: abs(x[1].get("sharpe", 0)),
            reverse=True,
        ):
            if "error" in bt:
                lines.append(f"  T={th_str}: {bt['error']}")
            else:
                lines.append(
                    f"  T={th_str}: Sharpe={bt['sharpe']:.2f}  AnnRet="
                    f"{bt['annual_return']:.2%}  MaxDD={bt['max_drawdown']:.2%}  "
                    f"Win={bt['win_rate']:.1%}  N={bt['n_trading_days']}"
                )

    if mlv2_results and "error" not in mlv2_results:
        lines.append("")
        lines.append("ml/v2 Cross-Family Comparison:")
        lines.append(f"  Ridge model IC (test):   {mlv2_results['model_ic_mean']:.5f}")
        lines.append(
            f"  Equal-weight IC (test):  {mlv2_results['benchmark_eq_ic']:.5f}"
        )
        lines.append(
            f"  Pred vs Actual corr:     {mlv2_results['pred_vs_actual_corr']:.4f}"
        )
        lines.append(f"  Best alpha:              {mlv2_results['best_alpha']}")
        if mlv2_results.get("top_weights"):
            lines.append(f"  Top weights: {dict(mlv2_results['top_weights'])}")
    elif mlv2_results:
        lines.append("")
        lines.append(f"ml/v2: {mlv2_results.get('error', 'Unknown error')}")

    summary = "\n".join(lines)
    _save_json(results_meta, out_dir / "result.json")

    # Print summary to stderr
    print(file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print("  GROUP DISCOVERY v2 - RESULTS", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print(f"  Output: {out_dir}", file=sys.stderr)
    print(
        f"  Config: {start} → {end}, intra_T={args.intra_threshold}, "
        f"cross_Ts={list(args.cross_thresholds)}",
        file=sys.stderr,
    )
    for line in lines:
        print(f"  {line}", file=sys.stderr)
    print("=" * 70, file=sys.stderr)

    # Write manifest
    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": run_id,
                "command": " ".join(sys.argv),
                "start": start,
                "end": end,
                "exit_code": 0,
            },
            f,
            indent=2,
        )

    logger.info("All done → %s", out_dir)


if __name__ == "__main__":
    main()
