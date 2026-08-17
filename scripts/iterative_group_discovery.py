"""
Iterative Factor Group Discovery Pipeline (Memory-Optimized)
Phase 1-6: Intra-category dedup → Category composites → Cross-category dedup → IC eval → Backtest → ml/v2 comparison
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("group_discovery")

START = "2025-01-01"
END = "2026-07-03"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_CATEGORIES = [
    "alpha191",
    "financial",
    "alpha101",
    "qlib",
    "quality",
    "technical",
    "guosheng",
    "macro",
    "volume",
    "momentum",
    "ai_gen",
    "industry",
    "gs_quant",
    "signal",
    "news",
    "barra",
    "sentiment",
    "risk_factors",
    "expression",
    "valuation",
    "volatility",
    "fund_flow",
    "growth",
    "return_derived",
    "price_volume",
]

from scipy.stats import spearmanr


def load_factor_names() -> dict[str, list[str]]:
    """Load factor names grouped by category via direct API."""
    from analysis_v2.cli_commands._shared import list_available_factors

    df = list_available_factors()
    names_by_cat = {}
    for _, row in df.iterrows():
        names_by_cat.setdefault(row["category"], []).append(row["factor"])
    logger.info("Loaded %d factors across %d categories", len(df), len(names_by_cat))
    return names_by_cat


def compute_rank_ic_safe(
    factor_panel: pd.DataFrame, returns_panel: pd.DataFrame, min_stocks: int = 20
) -> pd.Series | None:
    """Compute daily rank IC between factor panel and returns."""
    common_dates = sorted(set(factor_panel.index) & set(returns_panel.index))
    if len(common_dates) < 10:
        return None
    ic_vals = {}
    for dt in common_dates:
        f = factor_panel.loc[dt].dropna()
        r = returns_panel.loc[dt]
        common = f.index.intersection(r.index)
        if len(common) < min_stocks:
            continue
        try:
            rho, _ = spearmanr(f[common], r[common])
            if np.isfinite(rho):
                ic_vals[dt] = rho
        except Exception:
            continue
    if len(ic_vals) < 10:
        return None
    return pd.Series(ic_vals).sort_index()


def dedup_by_correlation(
    factors_meta: list[dict], factor_ics: dict[str, pd.Series], threshold: float
) -> tuple[list[dict], dict]:
    """Greedy dedup by IC time-series correlation."""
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


def intra_category_dedup(
    names_by_cat: dict[str, list[str]],
    start: str,
    end: str,
    threshold: float = 0.5,
    max_factors: int = 12,
) -> dict[str, list[str]]:
    """For each category: load factors one-by-one, compute IC, dedup by correlation."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    logger.info("Loading close prices...")
    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        logger.error("No close data")
        return {}
    returns_raw = close.shift(-1) / close - 1  # forward 1-day return

    results = {}
    t0 = time.time()

    for cat in TOP_CATEGORIES:
        factors = names_by_cat.get(cat, [])
        if not factors:
            continue
        factors = factors[:max_factors]
        logger.info("[%s] Processing %d factors...", cat, len(factors))

        factor_meta, factor_ics = [], {}
        for name in factors:
            try:
                panel = cache.get(name, start, end, ohlcv_fallback=False)
                if panel is None or panel.empty:
                    continue
                # Align with returns
                common_dates = sorted(set(panel.index) & set(returns_raw.index))
                if len(common_dates) < 20:
                    continue
                # Use returns_raw aligned to this factor's dates
                returns = returns_raw.loc[common_dates]
                ic = compute_rank_ic_safe(panel, returns)
                if ic is not None and len(ic) > 10:
                    factor_ics[name] = ic
                    factor_meta.append(
                        {"name": name, "composite_score": abs(float(ic.mean()))}
                    )
            except Exception as e:
                logger.debug("  Error for %s: %s", name, e)
                continue
            finally:
                # Clean up to prevent memory buildup
                if "panel" in dir():
                    del panel

        if not factor_meta:
            logger.info("  [%s] No valid ICs", cat)
            continue

        factor_meta.sort(key=lambda x: x["composite_score"], reverse=True)
        selected, removed = dedup_by_correlation(factor_meta, factor_ics, threshold)
        deduped = [s["name"] for s in selected]
        results[cat] = deduped
        logger.info(
            "  [%s] → %d kept / %d total (removed %d) best IC=%.4f",
            cat,
            len(deduped),
            len(factor_meta),
            len(removed),
            factor_meta[0]["composite_score"],
        )
        if removed:
            top_r = sorted(removed.items(), key=lambda x: -abs(x[1]["correlation"]))[:3]
            for n, info in top_r:
                logger.info("    removed: %s (r=%.3f)", n, info["correlation"])

        # Force cleanup
        del factor_meta, factor_ics, selected, removed
        gc.collect()

    elapsed = time.time() - t0
    logger.info("Intra-category dedup: %d categories in %.1fs", len(results), elapsed)
    return results


def build_category_composites(
    deduped_cats: dict[str, list[str]], start: str, end: str
) -> dict[str, pd.Series]:
    """Build equal-weight z-score composites per category."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    composites = {}
    t0 = time.time()

    for cat, factors in deduped_cats.items():
        if not factors:
            continue
        logger.info("[%s] Building composite from %d factors...", cat, len(factors))

        # Load all factors at once (small set now)
        panels = {}
        for name in factors:
            try:
                panel = cache.get(name, start, end, ohlcv_fallback=False)
                if panel is not None and not panel.empty:
                    panels[name] = panel
            except Exception:
                continue

        if len(panels) < 2:
            continue

        common_dates = sorted(
            set.intersection(*[set(p.index) for p in panels.values()])
        )
        if len(common_dates) < 5:
            continue

        date_series = {}
        for dt in common_dates:
            vals = []
            for name, panel in panels.items():
                if dt not in panel.index:
                    continue
                s = panel.loc[dt].dropna()
                if len(s) < 10:
                    continue
                mu, std = s.mean(), s.std()
                if std < 1e-10:
                    continue
                vals.append((s - mu) / std)
            if vals:
                combined = sum(vals) / len(vals)
                date_series[dt] = combined

        if date_series:
            result = pd.concat(date_series).sort_index()
            result.index.names = ["date", "symbol"]
            composites[cat] = result
            logger.info(
                "  → %s: %d dates, median %d stocks",
                cat,
                len(date_series),
                int(result.groupby(level=0).size().median()),
            )

        # Cleanup
        del panels, date_series
        gc.collect()

    elapsed = time.time() - t0
    logger.info("Composites built: %d in %.1fs", len(composites), elapsed)
    return composites


def evaluate_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
) -> dict:
    """Evaluate IC for each threshold group."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        return {}
    returns = close.shift(-1) / close - 1

    all_results = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            all_results[str(thresh)] = {"error": "No valid composites"}
            continue

        all_dates = sorted(
            set.intersection(
                *[set(c.index.get_level_values("date")) for c in valid.values()]
            )
        )
        all_dates = [d for d in all_dates if d in returns.index]
        if len(all_dates) < 10:
            all_results[str(thresh)] = {"error": f"Only {len(all_dates)} common dates"}
            continue

        daily_ic = {}
        for dt in all_dates:
            vals = []
            for comp in valid.values():
                if dt not in comp.index.get_level_values("date"):
                    continue
                s = comp.xs(dt, level="date").dropna()
                if len(s) >= 10:
                    vals.append(s)
            if not vals:
                continue
            combined = sum(vals) / len(vals)
            r = returns.loc[dt]
            common = combined.index.intersection(r.index)
            if len(common) < 10:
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


def backtest_groups(
    composites: dict[str, pd.Series],
    groups: dict[float, list[str]],
    start: str,
    end: str,
    top_n: int = 3,
) -> dict:
    """Long-short backtest for top groups."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        return {}

    returns_daily = close.pct_change().fillna(0)

    results = {}
    for thresh, kept_cats in sorted(groups.items()):
        valid = {c: composites[c] for c in kept_cats if c in composites}
        if not valid:
            continue

        all_dates = sorted(
            set.intersection(
                *[set(c.index.get_level_values("date")) for c in valid.values()]
            )
        )
        # Need returns for the next day too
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
            for comp in valid.values():
                if dt not in comp.index.get_level_values("date"):
                    continue
                s = comp.xs(dt, level="date").dropna()
                if len(s) >= 10:
                    vals.append(s)
            if not vals:
                continue
            combined = sum(vals) / len(vals)
            next_dt = date_idx[date_idx.get_loc(dt) + 1]
            next_ret = returns_daily.loc[next_dt]
            common = combined.index.intersection(next_ret.index)
            if len(common) < 10:
                continue
            sig = combined[common]
            rets = next_ret[common]
            n = len(common)
            top_n_stocks = max(1, n // 10)
            sorted_sig = sig.sort_values(ascending=False)
            long_ret = rets[sorted_sig.head(top_n_stocks).index].mean()
            short_ret = rets[sorted_sig.tail(top_n_stocks).index].mean()
            daily_ls.append(
                {
                    "date": dt,
                    "long": float(long_ret),
                    "short": float(short_ret),
                    "ls": float(long_ret - short_ret),
                }
            )

        if not daily_ls:
            continue

        ls_series = pd.Series({d["date"]: d["ls"] for d in daily_ls}).sort_index()
        long_series = pd.Series({d["date"]: d["long"] for d in daily_ls}).sort_index()

        total_ret = float((1 + ls_series).prod() - 1)
        n_years = len(ls_series) / 252
        ann_ret = (1 + total_ret) ** (1 / n_years) - 1 if n_years > 0 else 0
        vol = float(ls_series.std() * np.sqrt(252))
        sharpe = ann_ret / vol if vol > 0 else 0
        cum = (1 + ls_series).cumprod()
        peak = cum.expanding().max()
        dd = ((cum - peak) / peak).min()
        win_rate = float((ls_series > 0).mean())

        results[str(thresh)] = {
            "n_categories": len(valid),
            "n_trading_days": len(ls_series),
            "total_return_ls": round(total_ret, 4),
            "annual_return": round(ann_ret, 4),
            "volatility": round(vol, 4),
            "sharpe": round(sharpe, 3),
            "max_drawdown": round(float(dd), 4),
            "win_rate": round(win_rate, 4),
        }

    return results


def run_mlv2_comparison(composites: dict[str, pd.Series], start: str, end: str) -> dict:
    """Build ml/v2-style comparison using ridge on category composites."""
    logger.info("=" * 60)
    logger.info("PHASE 6: ml/v2 cross-family comparison")

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        return {"error": "No close data"}
    returns_raw = close.shift(-1) / close - 1

    # Compute IC series for each composite
    composite_ics = {}
    for cat, comp in composites.items():
        dates = sorted(
            set(comp.index.get_level_values("date")) & set(returns_raw.index)
        )
        if len(dates) < 20:
            continue
        ic_vals = {}
        for dt in dates:
            f = comp.xs(dt, level="date").dropna()
            r = returns_raw.loc[dt]
            common = f.index.intersection(r.index)
            if len(common) < 20:
                continue
            try:
                rho, _ = spearmanr(f[common], r[common])
                if np.isfinite(rho):
                    ic_vals[dt] = rho
            except Exception:
                continue
        if len(ic_vals) >= 20:
            composite_ics[cat] = pd.Series(ic_vals).sort_index()

    logger.info("  Composite IC series: %d/%d", len(composite_ics), len(composites))
    if len(composite_ics) < 2:
        return {"error": f"Only {len(composite_ics)} valid composite IC series"}

    ic_panel = pd.DataFrame({cat: composite_ics[cat] for cat in composite_ics})
    ic_panel = ic_panel.dropna(how="all")
    if len(ic_panel) < 20:
        return {"error": f"IC panel has only {len(ic_panel)} rows"}

    # Walk-forward: train/test split
    split = int(len(ic_panel) * 0.6)
    train, test = ic_panel.iloc[:split], ic_panel.iloc[split:]
    train_target = train.mean(axis=1)
    test_target = test.mean(axis=1)

    # Ridge regression on IC panel (numpy implementation)
    from numpy.linalg import solve

    alpha_grid = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]

    # Inner validation split
    inner_split = int(len(train) * 0.7)
    inner_train = train.iloc[:inner_split]
    inner_val = train.iloc[inner_split:]
    inner_y_train = inner_train.mean(axis=1)
    inner_y_val = inner_val.mean(axis=1)

    best_alpha = alpha_grid[0]
    best_rho = -np.inf
    for alpha in alpha_grid:
        try:
            X = inner_train.fillna(0).values
            y = inner_y_train.fillna(0).values
            nf = X.shape[1]
            reg = float(alpha) * np.eye(nf)
            beta = solve(X.T @ X + reg, X.T @ y)

            pred = inner_val.fillna(0).values @ beta
            rho, _ = spearmanr(pred, inner_y_val.fillna(0).values)
            if np.isfinite(rho) and rho > best_rho:
                best_rho = rho
                best_alpha = alpha
        except Exception:
            continue

    # Train final model with best alpha
    X_train = train.fillna(0).values
    y_train = train_target.fillna(0).values
    nf = X_train.shape[1]
    reg = float(best_alpha) * np.eye(nf)
    beta = solve(X_train.T @ X_train + reg, X_train.T @ y_train)

    # Test
    X_test = test.fillna(0).values
    pred = X_test @ beta
    pred_series = pd.Series(pred, index=test.index)

    # Evaluate
    common = pred_series.index.intersection(test_target.index)
    actual_ic = test_target[common]
    pred_vals = pred_series[common]
    corr = float(actual_ic.corr(pred_vals))
    mse = float(((actual_ic - pred_vals) ** 2).mean())

    # Equal-weight benchmark
    eq_pred = test.mean(axis=1)
    eq_mean = float(eq_pred.mean())

    # Model weights
    weights = dict(zip(ic_panel.columns, beta.round(4), strict=False))
    top_w = sorted(weights.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

    logger.info("  Best alpha: %.4f", best_alpha)
    logger.info(
        "  Test: model_IC=%.4f, equal_weight_IC=%.4f, corr=%.3f",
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
    }

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        return {"error": "No close data"}
    returns_raw = close.shift(-1) / close - 1

    results = {}

    # Build returns series aligned with composites
    # For each composite, compute its daily IC series and store
    composite_ics = {}
    for cat, comp in composites.items():
        dates = sorted(
            set(comp.index.get_level_values("date")) & set(returns_raw.index)
        )
        if len(dates) < 20:
            continue
        ic_vals = {}
        for dt in dates:
            f = comp.xs(dt, level="date").dropna()
            r = returns_raw.loc[dt]
            common = f.index.intersection(r.index)
            if len(common) < 20:
                continue
            try:
                rho, _ = spearmanr(f[common], r[common])
                if np.isfinite(rho):
                    ic_vals[dt] = rho
            except Exception:
                continue
        if len(ic_vals) >= 20:
            composite_ics[cat] = pd.Series(ic_vals).sort_index()

    logger.info("  Composite IC series: %d/%d", len(composite_ics), len(composites))

    if len(composite_ics) < 2:
        return {"error": f"Only {len(composite_ics)} valid composite IC series"}

    # Cross-family ridge on IC series
    from analysis_v2.ml.platform.components.synthesis.cross_family import (
        CrossFamilyModel,
    )

    # Build panel of IC series
    ic_panel = pd.DataFrame({cat: composite_ics[cat] for cat in composite_ics})
    ic_panel = ic_panel.dropna(how="all")
    if len(ic_panel) < 20:
        return {"error": f"IC panel has only {len(ic_panel)} rows"}

    # Use next-period's IC (or a simple shift) as target
    # This is a simplified version: use same-period IC and let ridge find optimal weights
    # The "returns" for cross-family are the IC of a simple equal-weight composite
    eq_ic = ic_panel.mean(axis=1)

    # Walk-forward: use first 60% for training, rest for testing
    split = int(len(ic_panel) * 0.6)
    train_ic = ic_panel.iloc[:split]
    test_ic = ic_panel.iloc[split:]
    train_target = eq_ic.iloc[:split]
    test_target = eq_ic.iloc[split:]

    model = CrossFamilyModel(
        alpha_reg_grid=[0.01, 0.1, 1.0, 10.0],
        max_single_family_weight=0.5,
        allow_negative=True,
    )

    try:
        # Select hyperparams using time-based validation
        best_alpha, best_l1 = model.select_hyperparams(train_ic, train_target)
        logger.info("  Best params: alpha=%.4f, l1=%.2f", best_alpha, best_l1)

        model.fit(train_ic, train_target, best_alpha, best_l1)
        family_weights = model.current_beta
        logger.info(
            "  Family weights: %s",
            dict(family_weights.round(4)) if family_weights is not None else "None",
        )

        # Predict test IC
        pred_ic = model.predict(test_ic)

        # Evaluate
        common = pred_ic.index.intersection(test_target.index)
        if len(common) > 10:
            actual_ic = test_target[common]
            pred_vals = pred_ic[common]
            corr = float(actual_ic.corr(pred_vals))
            mse = float(((actual_ic - pred_vals) ** 2).mean())
            # The pred_ic IS the combined prediction, its mean is the expected IC
            pred_mean = float(pred_vals.mean())
            logger.info(
                "  Test: model_IC=%.4f, benchmark_IC=%.4f, corr=%.3f, MSE=%.6f",
                pred_mean,
                float(actual_ic.mean()),
                corr,
                mse,
            )

            # Equal-weight benchmark
            eq_pred = test_ic.mean(axis=1)
            eq_mean = float(eq_pred.mean())
            logger.info("  Equal-weight benchmark IC: %.4f", eq_mean)

            results = {
                "model_ic_mean": round(pred_mean, 5),
                "benchmark_eq_ic": round(eq_mean, 5),
                "benchmark_actual_ic": round(float(actual_ic.mean()), 5),
                "pred_vs_actual_corr": round(corr, 4),
                "mse": round(mse, 6),
                "n_train": len(train_ic),
                "n_test": len(test_ic),
                "weights": dict(family_weights.round(4))
                if family_weights is not None
                else {},
            }
    except Exception as e:
        logger.error("  Cross-family model error: %s", e)
        results = {"error": str(e)}

    return results


def cross_category_dedup(
    composites: dict[str, pd.Series], thresholds: list[float], start: str, end: str
) -> dict[float, list[str]]:
    """Cross-category dedup at multiple thresholds using composite IC."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()

    ohlcv = cache.load_market_panel(start, end, columns=["close"])
    close = ohlcv.get("close", pd.DataFrame())
    if close.empty:
        return {}
    returns = close.shift(-1) / close - 1

    # Compute IC for each composite
    composite_ics = {}
    for cat, comp in composites.items():
        dates = sorted(set(comp.index.get_level_values("date")) & set(returns.index))
        if len(dates) < 10:
            continue
        ic_vals = {}
        for dt in dates:
            f = comp.xs(dt, level="date").dropna()
            r = returns.loc[dt]
            common = f.index.intersection(r.index)
            if len(common) < 10:
                continue
            try:
                rho, _ = spearmanr(f[common], r[common])
                if np.isfinite(rho):
                    ic_vals[dt] = rho
            except Exception:
                continue
        if len(ic_vals) >= 10:
            composite_ics[cat] = pd.Series(ic_vals).sort_index()

    logger.info("Composite IC series: %d/%d", len(composite_ics), len(composites))

    groups = {}
    for thresh in thresholds:
        metas = [
            {"name": cat, "composite_score": abs(float(ic.mean()))}
            for cat, ic in composite_ics.items()
        ]
        metas.sort(key=lambda x: x["composite_score"], reverse=True)

        selected, removed = dedup_by_correlation(metas, composite_ics, threshold=thresh)
        kept = [s["name"] for s in selected]
        groups[thresh] = kept
        logger.info(
            "  Threshold %.1f: %d kept / %d (removed %d)",
            thresh,
            len(kept),
            len(metas),
            len(removed),
        )
        for s in selected:
            logger.info("    kept: %s (IC=%.4f)", s["name"], s["composite_score"])

    return groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=END)
    args = parser.parse_args()

    start, end = args.start, args.end
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_DIR / f"group_discovery_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 0: Load factor names
    logger.info("=" * 60)
    logger.info("PHASE 0: Loading factor names")
    names_by_cat = load_factor_names()

    # Phase 1: Intra-category dedup
    logger.info("=" * 60)
    logger.info("PHASE 1: Intra-category dedup (loading one factor at a time)")
    deduped_cats = intra_category_dedup(
        names_by_cat, start, end, threshold=0.5, max_factors=12
    )

    with open(output_dir / "deduped_categories.json", "w") as f:
        json.dump(deduped_cats, f, indent=2, ensure_ascii=False)
    logger.info("Saved: %s", output_dir / "deduped_categories.json")

    if not deduped_cats:
        logger.error("No categories survived dedup")
        return

    # Phase 2: Category composites
    logger.info("=" * 60)
    logger.info("PHASE 2: Category composites")
    composites = build_category_composites(deduped_cats, start, end)

    comp_meta = {
        k: {
            "dates": int(v.groupby(level=0).size().count()),
            "stocks": int(v.groupby(level=0).size().median()),
        }
        for k, v in composites.items()
    }
    with open(output_dir / "composite_meta.json", "w") as f:
        json.dump(comp_meta, f, indent=2, ensure_ascii=False)

    if not composites:
        logger.error("No composites built")
        return

    # Phase 3: Cross-category dedup
    logger.info("=" * 60)
    logger.info("PHASE 3: Cross-category dedup")
    thresholds = [0.5, 0.6, 0.7, 0.8]
    groups = cross_category_dedup(composites, thresholds, start, end)

    with open(output_dir / "groups.json", "w") as f:
        json.dump({str(k): v for k, v in groups.items()}, f, indent=2)

    if not groups:
        logger.error("No cross-category groups")
        return

    # Phase 4: IC evaluation
    logger.info("=" * 60)
    logger.info("PHASE 4: IC evaluation")
    eval_start = (pd.Timestamp(start) - pd.Timedelta(days=90)).strftime("%Y-%m-%d")
    ic_results = evaluate_groups(composites, groups, eval_start, end)

    with open(output_dir / "ic_evaluation.json", "w") as f:
        json.dump(ic_results, f, indent=2)

    for thresh_str, ev in sorted(
        ic_results.items(), key=lambda x: abs(x[1].get("mean_ic", 0)), reverse=True
    ):
        if "error" in ev:
            logger.info("[%s] ERROR: %s", thresh_str, ev["error"])
        else:
            logger.info(
                "[%s] IC=%.5f  IR=%.3f  Pos=%.1f%%  N=%d",
                thresh_str,
                ev["mean_ic"],
                ev["ir"],
                ev["pos_ratio"] * 100,
                ev["n_dates"],
            )

    # Phase 5: Backtest
    logger.info("=" * 60)
    logger.info("PHASE 5: Backtesting top groups")
    bt_results = backtest_groups(composites, groups, start, end, top_n=3)

    with open(output_dir / "backtest_results.json", "w") as f:
        json.dump(bt_results, f, indent=2)

    for thresh_str, bt in sorted(
        bt_results.items(), key=lambda x: abs(x[1].get("sharpe", 0)), reverse=True
    ):
        if "error" in bt:
            logger.info("[%s] ERROR: %s", thresh_str, bt["error"])
        else:
            logger.info(
                "[%s] Sharpe=%.2f  AnnRet=%.2f%%  MaxDD=%.2f%%  Win=%.1f%%  N=%d",
                thresh_str,
                bt["sharpe"],
                bt["annual_return"] * 100,
                bt["max_drawdown"] * 100,
                bt["win_rate"] * 100,
                bt["n_trading_days"],
            )

    # Phase 6: ml/v2 comparison
    mlv2_results = run_mlv2_comparison(composites, start, end)

    with open(output_dir / "mlv2_comparison.json", "w") as f:
        json.dump(mlv2_results, f, indent=2)

    if mlv2_results and "error" not in mlv2_results:
        logger.info(
            "PHASE 6: ml/v2: Model IC=%.4f, Bench Eq IC=%.4f",
            mlv2_results["model_ic_mean"],
            mlv2_results["benchmark_eq_ic"],
        )
    elif mlv2_results:
        logger.info("PHASE 6: ml/v2 ERROR: %s", mlv2_results["error"])

    # Summary
    print("\n" + "=" * 70, file=sys.stderr)
    print("  ITERATIVE FACTOR GROUP DISCOVERY - RESULTS", file=sys.stderr)
    print("=" * 70, file=sys.stderr)
    print(f"  Output: {output_dir}", file=sys.stderr)
    print(f"  Categories processed: {len(deduped_cats)}", file=sys.stderr)
    print(f"  Composites built: {len(composites)}", file=sys.stderr)
    print(f"  Cross-category groups: {len(groups)} thresholds", file=sys.stderr)
    print(file=sys.stderr)

    print("  ── IC Evaluation (ranked by |IC|) ──", file=sys.stderr)
    for thresh_str, ev in sorted(
        ic_results.items(), key=lambda x: abs(x[1].get("mean_ic", 0)), reverse=True
    ):
        if "error" in ev:
            print(f"    T={thresh_str}: {ev['error']}", file=sys.stderr)
        else:
            print(
                f"    T={thresh_str}: IC={ev['mean_ic']:.5f}  IR={ev['ir']:.3f}  "
                f"Pos={ev['pos_ratio']:.1%}  N={ev['n_dates']}",
                file=sys.stderr,
            )

    print(file=sys.stderr)
    print("  ── Backtest (ranked by Sharpe) ──", file=sys.stderr)
    for thresh_str, bt in sorted(
        bt_results.items(), key=lambda x: abs(x[1].get("sharpe", 0)), reverse=True
    ):
        if "error" in bt:
            print(f"    T={thresh_str}: {bt['error']}", file=sys.stderr)
        else:
            print(
                f"    T={thresh_str}: Sharpe={bt['sharpe']:.2f}  AnnRet={bt['annual_return']:.2%}  "
                f"MaxDD={bt['max_drawdown']:.2%}  Win={bt['win_rate']:.1%}  N={bt['n_trading_days']}",
                file=sys.stderr,
            )

    print(file=sys.stderr)
    if mlv2_results and "error" not in mlv2_results:
        print("  ── ml/v2 Cross-Family Comparison ──", file=sys.stderr)
        print(
            f"    Model IC (test): {mlv2_results['model_ic_mean']:.5f}", file=sys.stderr
        )
        print(
            f"    Equal-weight IC: {mlv2_results['benchmark_eq_ic']:.5f}",
            file=sys.stderr,
        )
        print(
            f"    Prediction vs Actual correlation: {mlv2_results.get('pred_vs_actual_corr', 'N/A')}",
            file=sys.stderr,
        )
        if mlv2_results.get("weights"):
            top_w = sorted(mlv2_results["weights"].items(), key=lambda x: -abs(x[1]))[
                :5
            ]
            print(f"    Top family weights: {dict(top_w)}", file=sys.stderr)
    elif mlv2_results:
        print(
            f"  ── ml/v2 Cross-Family: {mlv2_results.get('error', 'Unknown error')}",
            file=sys.stderr,
        )

    print("=" * 70, file=sys.stderr)

    # Manifest
    with open(output_dir / "manifest.json", "w") as f:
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

    logger.info("All done → %s", output_dir)


if __name__ == "__main__":
    main()
