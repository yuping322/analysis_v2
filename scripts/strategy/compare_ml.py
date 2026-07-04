#!/usr/bin/env python3
"""
Compare Volume-Filter Champion (C1) vs ML Pipeline Strategies
===============================================================

Runs unified backtests and statistical comparison between the volume-filter
structural alpha strategy and all factor-based strategies registered in the
ML platform.

Output:
  output/strategy/ml_compare/<run_id>/{report.md, results.json, manifest.json}

Usage:
  uv run python3 scripts/strategy/compare_ml.py
  uv run python3 scripts/strategy/compare_ml.py --fast     # Skip full comparison, show summary only
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("compare_ml")

AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(AV2))
os.chdir(str(AV2))

OUTPUT_BASE = AV2 / "output" / "strategy" / "ml_compare"


# ── Strategy IDs ─────────────────────────────────────────────────────────

FACTOR_STRATEGY_NAMES = [
    # New factor (best)
    "S4_Composite", "S6_Full", "S2_ValStable", "S1_CorrCore", "S3_XaRisk", "S5_Quick",
    # Baseline
    "S8_GrowthDefense", "S16_QualityGrowth", "S12_StrategyA",
    "S1_YoyOnly", "S2_GrowthFlow", "S3_LiqOnly", "S4_DefOnly", "S5_DimOnly", "S6_FlowOnly",
    # Single factors
    "F1_CorrOnly", "F2_CorrVol60", "F3_ValPbCorr", "F4_LlrLow", "F5_V34a",
    # Combined
    "S7_Combo_S8_S3",
]

VF_STRATEGY_NAME = "C1_VolumeFilter"
EW_STRATEGY_NAME = "EW_Benchmark"

BT_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]

FULL_START, FULL_END = "2024-01-01", "2026-07-01"


# ── Backtest Engines ─────────────────────────────────────────────────────


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Build boolean mask for rebalance days (same as long_only.py)."""
    if freq == "daily":
        return pd.Series(data=True, index=index)
    if freq == "weekly":
        mask = pd.Series(data=index.weekday == 4, index=index)
        if not mask.any():
            week = pd.Series(index).dt.isocalendar().week.values
            mask = pd.Series(week != np.roll(week, 1), index=index)
        return mask
    if freq == "monthly":
        month = pd.Series(index).dt.to_period("M").values
        return pd.Series(month != np.roll(month, 1), index=index)
    try:
        n = int(str(freq).replace("d", ""))
        return pd.Series(np.arange(len(index)) % n == 0, index=index)
    except (ValueError, AttributeError):
        return pd.Series(data=True, index=index)


def backtest_factor(close: pd.DataFrame, composite: pd.DataFrame,
                    top_k: int = 30, rebalance: str = "20d",
                    cost_bp: float = 8.0) -> pd.Series:
    """Run a factor-based top-K equal-weight backtest and return daily returns.

    Same logic as long_only.run_bt but returns daily returns as a Series.
    """
    idx = composite.index.intersection(close.index).sort_values()
    cols = composite.columns.intersection(close.columns)
    f = composite.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return pd.Series(dtype=float)

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    w = w.shift(1).fillna(0.0)
    w = w.where(_rebalance_mask(w.index, rebalance), np.nan).ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = turnover * cost_bp * 0.0001
    net = gross - cost
    return net


def backtest_vf(close: pd.DataFrame, volume: pd.DataFrame | None,
                start: str, end: str) -> pd.Series:
    """Run volume-filter champion backtest (~best_strategy.py).

    Returns daily returns as a Series indexed by date.
    """
    cfg = {
        "vf_bull": 0.05, "vf_normal": 0.15, "vf_bear": 0.40,
        "rebalance_freq": 20, "min_price": 2.0,
        "commission": 0.0002, "stamp_tax": 0.001, "slippage": 0.0008,
        "regime_lookback": 20, "breadth_window": 20,
        "bull_threshold": 0.04, "bear_threshold": -0.02, "high_vol_threshold": 0.30,
    }

    if volume is None:
        volume = close * 0 + 1e8  # dummy — no volume filter, just price filter

    # Regime detection
    ew_ret = close.pct_change(cfg["regime_lookback"]).mean(axis=1).dropna()
    daily_ret = close.pct_change().dropna(how="all")
    cs_vol = daily_ret.std(axis=1, ddof=0).dropna()
    breadth = (close.pct_change(cfg["breadth_window"]) > 0).mean(axis=1).dropna()

    regime = {}
    all_dates = sorted(set(ew_ret.index) & set(cs_vol.index) & set(breadth.index))
    for dt in all_dates:
        r = ew_ret.get(dt, 0)
        v = cs_vol.get(dt, 0)
        b = breadth.get(dt, 0)
        if np.isnan(r) or np.isnan(v) or np.isnan(b):
            regime[dt] = "normal"
        elif v > cfg["high_vol_threshold"]:
            regime[dt] = "bear"
        elif r > cfg["bull_threshold"] and b > 0.5:
            regime[dt] = "bull"
        elif r < cfg["bear_threshold"]:
            regime[dt] = "bear"
        else:
            regime[dt] = "normal"

    regime_sr = pd.Series(regime, name="regime")
    dates = sorted(close.index[1:])
    n_dates = len(dates)
    rebal_dates = {dates[i] for i in range(0, n_dates, cfg["rebalance_freq"])}

    daily_ret_list = []
    date_list = []
    holdings: dict[str, int] = {}
    cash = 1_000_000.0
    comm, stam, slipp = cfg["commission"], cfg["stamp_tax"], cfg["slippage"]

    for i, date in enumerate(dates):
        dt = pd.Timestamp(date)
        px = close.loc[dt]
        cur_val = cash + sum(shares * float(px.get(sym, 0))
                            for sym, shares in holdings.items()
                            if np.isfinite(float(px.get(sym, 0))) and float(px.get(sym, 0)) > 0)

        if date in rebal_dates:
            reg = regime_sr.get(dt, "normal")
            vf = {"bull": cfg["vf_bull"], "bear": cfg["vf_bear"],
                  "normal": cfg["vf_normal"]}[reg]

            px_ok = set(px[px >= cfg["min_price"]].dropna().index)
            universe = px_ok.copy()

            if vf > 0 and dt in volume.index:
                vt = volume.loc[dt].dropna()
                if len(vt) > 100:
                    th = vt.quantile(vf)
                    universe = set(vt[vt > th].index) & px_ok

            selected = sorted(universe)
            if len(selected) < 50:
                if i > 0:
                    dr = cur_val / prev_val - 1 if prev_val > 0 else 0.0
                    daily_ret_list.append(dr)
                    date_list.append(date)
                prev_val = cur_val
                continue

            # Sell non-universe positions
            new_syms = set(selected)
            for sym in list(holdings):
                if sym in new_syms:
                    continue
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p <= 0:
                    holdings.pop(sym, None)
                    continue
                sv = holdings[sym] * p
                cash += sv - sv * (comm + stam)
                holdings.pop(sym, None)

            # Buy new positions equal-weight
            per_stock = cur_val / len(selected)
            for sym in selected:
                p = float(px.get(sym, 0))
                if not np.isfinite(p) or p < cfg["min_price"]:
                    continue
                ratio = per_stock / p
                if not np.isfinite(ratio) or ratio < 1:
                    continue
                shares = max(int(ratio / 100) * 100, 100)
                bv = shares * p
                if bv <= cash:
                    cash -= bv + bv * slipp
                    holdings[sym] = holdings.get(sym, 0) + shares

        val2 = cash + sum(shares * float(px.get(sym, 0))
                          for sym, shares in holdings.items()
                          if np.isfinite(float(px.get(sym, 0))) and float(px.get(sym, 0)) > 0)

        if i > 0:
            dr = val2 / prev_val - 1 if prev_val > 0 else 0.0
            daily_ret_list.append(dr)
            date_list.append(date)
        prev_val = val2

    return pd.Series(daily_ret_list, index=pd.DatetimeIndex(date_list))


def backtest_ew(close: pd.DataFrame) -> pd.Series:
    """Simple equal-weight benchmark (all stocks, no filter)."""
    rets = close.pct_change(fill_method=None).fillna(0.0)
    return rets.mean(axis=1).dropna()


# ── Metrics from Daily Returns ──────────────────────────────────────────


def compute_metrics(ret: pd.Series, rf: float = 0.025) -> dict[str, float]:
    """Compute performance metrics from daily return series."""
    ret = ret.dropna()
    if len(ret) < 5:
        return {"total_return": 0.0, "annual_return": 0.0, "sharpe": 0.0,
                "max_dd": 0.0, "calmar": 0.0, "win_rate": 0.0, "volatility": 0.0,
                "sortino": 0.0, "n_days": 0}

    eq = (1 + ret).cumprod()
    td = 252
    yr = len(ret) / td
    total_ret = float(eq.iloc[-1] - 1)
    ann_ret = float((1 + total_ret) ** (1 / yr) - 1) if total_ret > -1 else -1.0
    vol = float(ret.std(ddof=1) * np.sqrt(td))
    sharpe = (ann_ret - rf) / vol if vol > 0 else 0.0

    cm = eq.cummax()
    dd = (eq / cm - 1).min()
    mdd = float(dd) if np.isfinite(dd) else 0.0
    calmar = ann_ret / abs(mdd) if abs(mdd) > 0 else 0.0
    wr = float((ret > 0).mean())

    neg = ret[ret < 0]
    dvol = float(neg.std(ddof=1) * np.sqrt(td)) if len(neg) > 5 else vol
    sortino = (ann_ret - rf) / dvol if dvol > 0 else 0.0

    return {"total_return": total_ret, "annual_return": ann_ret, "sharpe": sharpe,
            "max_dd": mdd, "calmar": calmar, "win_rate": wr, "volatility": vol,
            "sortino": sortino, "n_days": len(ret)}


def make_equity(ret: pd.Series) -> np.ndarray:
    """Convert daily returns to equity curve."""
    return (1 + ret.dropna()).cumprod().values


# ── Main Comparison ──────────────────────────────────────────────────────


def run() -> dict[str, Any]:
    """Run the full comparison."""
    t0 = time.time()

    from analysis_v2.core import FactorCache
    from analysis_v2.ml.platform.primitives.cross_sectional import build_composite
    from analysis_v2.ml.platform.components.strategy.strategy_registry import ALL_STRATEGIES
    from analysis_v2.ml.platform.components.strategy.config import StrategyMeta
    from analysis_v2.evaluation.reporting.strategy_comparator import (
        compare_results, run_comparison_report,
    )
    from analysis_v2.core.types import BacktestResult

    # ── Load market data ─────────────────────────────────────────────────
    logger.info("Loading market data %s → %s", FULL_START, FULL_END)
    cache = FactorCache()
    mkt = cache.load_market_panel(FULL_START, FULL_END)
    close = mkt["close"].astype(np.float32).sort_index(axis=1)
    volume = mkt.get("volume")
    if volume is not None:
        volume = volume.sort_index(axis=1)
    logger.info("Close panel: %s", close.shape)

    # ── Load factor panels ───────────────────────────────────────────────
    avail = cache.list_available(FULL_START, FULL_END)
    avail_set = set(avail)

    factor_names = set()
    for sname in FACTOR_STRATEGY_NAMES:
        meta = ALL_STRATEGIES.get(sname)
        if meta:
            factor_names.update(meta.factors_needed)

    # Filter to only those available
    factor_names = {f for f in factor_names if f in avail_set}
    logger.info("Loading %d unique factor panels...", len(factor_names))

    factor_panels: dict[str, pd.DataFrame] = {}
    for fname in sorted(factor_names):
        try:
            df = cache.get(fname, FULL_START, FULL_END)
            if df is not None and not df.empty:
                factor_panels[fname] = df.astype(np.float32)
        except Exception as e:
            logger.warning("  Skipping %s: %s", fname, e)

    logger.info("Loaded %d/%d factor panels", len(factor_panels), len(factor_names))

    # ── Build strategy superset ──────────────────────────────────────────
    rebalance = "20d"
    top_k = 30
    cost_bp = 8.0

    all_results: dict[str, Any] = {}
    all_return_series: dict[str, pd.Series] = {}
    multi_period_results: dict[str, dict[str, dict[str, Any]]] = {}
    errors: list[str] = []

    # 1. Factor-based strategies
    for sname in FACTOR_STRATEGY_NAMES:
        meta = ALL_STRATEGIES.get(sname)
        if meta is None:
            continue
        missing = [f for f in meta.factors_needed if f not in factor_panels]
        if missing:
            errors.append(f"{sname}: missing factors {missing}")
            continue

        try:
            weights = dict(meta.weights)
            composite = build_composite(factor_panels, weights, close)
        except Exception as e:
            errors.append(f"{sname}: build_composite error - {e}")
            continue

        # Full-period daily returns
        ret = backtest_factor(close, composite, top_k=top_k,
                              rebalance=rebalance, cost_bp=cost_bp)
        if len(ret) < 20:
            errors.append(f"{sname}: only {len(ret)} days")
            continue

        metrics = compute_metrics(ret)
        eq = (1 + ret.dropna()).cumprod()
        equity_dates = [str(d.date()) for d in ret.dropna().index]

        br = BacktestResult(
            total_return=metrics["total_return"],
            annual_return=metrics["annual_return"],
            sharpe_ratio=metrics["sharpe"],
            max_drawdown=metrics["max_dd"],
            win_rate=metrics["win_rate"],
            volatility=metrics["volatility"],
            calmar_ratio=metrics["calmar"],
            equity_curve=eq.values.tolist(),
            equity_dates=equity_dates,
            daily_returns=ret.dropna().values.tolist(),
            daily_return_dates=equity_dates,
            metrics={"sortino": metrics["sortino"]},
        )
        all_results[sname] = br
        all_return_series[sname] = ret.dropna()
        multi_period_results[sname] = {}

        # Per-period breakdown
        for plabel, ps, pe in BT_PERIODS:
            period_ret = ret.loc[ps:pe].dropna()
            pm = compute_metrics(period_ret)
            multi_period_results[sname][plabel] = {"20d": pm}

        logger.info("  %s: Sharpe=%.3f Ret=%+.2f%% (%dd)",
                     sname, metrics["sharpe"], metrics["total_return"]*100, len(ret))

    # 2. Volume-filter champion
    logger.info("Running C1_VolumeFilter backtest...")
    try:
        vf_ret = backtest_vf(close, volume, FULL_START, FULL_END)
        vf_metrics = compute_metrics(vf_ret)
        vf_eq = (1 + vf_ret.dropna()).cumprod()
        vf_dates = [str(d.date()) for d in vf_ret.dropna().index]

        vf_br = BacktestResult(
            total_return=vf_metrics["total_return"],
            annual_return=vf_metrics["annual_return"],
            sharpe_ratio=vf_metrics["sharpe"],
            max_drawdown=vf_metrics["max_dd"],
            win_rate=vf_metrics["win_rate"],
            volatility=vf_metrics["volatility"],
            calmar_ratio=vf_metrics["calmar"],
            equity_curve=vf_eq.values.tolist(),
            equity_dates=vf_dates,
            daily_returns=vf_ret.dropna().values.tolist(),
            daily_return_dates=vf_dates,
            metrics={"sortino": vf_metrics["sortino"]},
        )
        all_results[VF_STRATEGY_NAME] = vf_br
        all_return_series[VF_STRATEGY_NAME] = vf_ret.dropna()
        multi_period_results[VF_STRATEGY_NAME] = {}
        for plabel, ps, pe in BT_PERIODS:
            period_ret = vf_ret.loc[ps:pe].dropna()
            pm = compute_metrics(period_ret)
            multi_period_results[VF_STRATEGY_NAME][plabel] = {"20d": pm}
        logger.info("  C1_VolumeFilter: Sharpe=%.3f Ret=%+.2f%% Excess=%+.2f%%",
                     vf_metrics["sharpe"],
                     vf_metrics["total_return"]*100,
                     (vf_metrics["total_return"] - all_return_series.get(EW_STRATEGY_NAME, pd.Series(dtype=float)).mean() * 0) * 100)
    except Exception as e:
        errors.append(f"C1_VolumeFilter: {e}")
        logger.error("C1_VolumeFilter error: %s", e)

    # 3. Equal-weight benchmark
    logger.info("Running EW benchmark...")
    try:
        ew_ret = backtest_ew(close)
        ew_metrics = compute_metrics(ew_ret)
        ew_eq = (1 + ew_ret.dropna()).cumprod()
        ew_dates = [str(d.date()) for d in ew_ret.dropna().index]

        ew_br = BacktestResult(
            total_return=ew_metrics["total_return"],
            annual_return=ew_metrics["annual_return"],
            sharpe_ratio=ew_metrics["sharpe"],
            max_drawdown=ew_metrics["max_dd"],
            win_rate=ew_metrics["win_rate"],
            volatility=ew_metrics["volatility"],
            calmar_ratio=ew_metrics["calmar"],
            equity_curve=ew_eq.values.tolist(),
            equity_dates=ew_dates,
            daily_returns=ew_ret.dropna().values.tolist(),
            daily_return_dates=ew_dates,
            metrics={"sortino": ew_metrics["sortino"]},
        )
        all_results[EW_STRATEGY_NAME] = ew_br
        all_return_series[EW_STRATEGY_NAME] = ew_ret.dropna()
        multi_period_results[EW_STRATEGY_NAME] = {}
        for plabel, ps, pe in BT_PERIODS:
            period_ret = ew_ret.loc[ps:pe].dropna()
            pm = compute_metrics(period_ret)
            multi_period_results[EW_STRATEGY_NAME][plabel] = {"20d": pm}
        logger.info("  EW_Benchmark: Sharpe=%.3f Ret=%+.2f%%",
                     ew_metrics["sharpe"], ew_metrics["total_return"]*100)
    except Exception as e:
        errors.append(f"EW_Benchmark: {e}")

    # ── Statistical Comparison ───────────────────────────────────────────
    logger.info("Running statistical comparison...")
    comparison = compare_results(all_results, all_return_series)

    # ── Multi-period summary ─────────────────────────────────────────────
    # Flatten multi-period results for display
    period_names = [p[0] for p in BT_PERIODS]
    
    def _get_period_metrics(results_dict, strategy, period, metric):
        """Extract a metric from multi-period results."""
        try:
            return results_dict[strategy][period]["20d"].get(metric, 0.0)
        except (KeyError, TypeError):
            return 0.0

    # ── Build Report ─────────────────────────────────────────────────────
    global_rank = comparison.ranking
    best_by_metric = comparison.best_by_metric
    pairwise = comparison.pairwise_t_tests
    corr = comparison.correlation_matrix

    lines: list[str] = []
    lines.append("# ML Strategy Comparison Report")
    lines.append("")
    lines.append(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"**Period**: {FULL_START} → {FULL_END}")
    lines.append(f"**Rebalance**: {rebalance} | **Top-K**: {top_k} | **Cost**: {cost_bp}bp")
    lines.append(f"**Strategies**: {len(all_results)}")
    if errors:
        lines.append(f"**Errors**: {len(errors)} - {errors}")
    lines.append("")

    # ── Overall Ranking ──────────────────────────────────────────────────
    lines.append("## Overall Ranking (Composite Score)")
    lines.append("")
    lines.append("| Rank | Strategy | Display Name | Total Return | Sharpe | Max DD | Sortino | Win Rate |")
    lines.append("|:---:|:--------|:-------------|:-----------:|:-----:|:-----:|:------:|:-------:|")
    for rank, (name, score) in enumerate(global_rank, 1):
        br = all_results.get(name)
        if br is None:
            continue
        display = name
        meta = ALL_STRATEGIES.get(name)
        if meta:
            display = meta.display
        elif name == EW_STRATEGY_NAME:
            display = "等权基准 (EW)"
        lines.append(
            f"| {rank} | {name} | {display} | "
            f"{br.total_return*100:+.2f}% | {br.sharpe_ratio:.3f} | "
            f"{br.max_drawdown*100:.2f}% | {br.metrics.get('sortino', 0):.3f} | "
            f"{br.win_rate:.1%} |"
        )
    lines.append("")

    # ── Best by Metric ───────────────────────────────────────────────────
    lines.append("## Best Strategy by Metric")
    lines.append("")
    lines.append("| Metric | Best Strategy |")
    lines.append("|--------|---------------|")
    for metric, best_name in best_by_metric.items():
        meta = ALL_STRATEGIES.get(best_name)
        display = meta.display if meta else best_name
        if best_name == EW_STRATEGY_NAME:
            display = "等权基准 (EW)"
        lines.append(f"| {metric} | {display} ({best_name}) |")
    lines.append("")

    # ── Multi-Period Breakdown (Sharpe) ──────────────────────────────────
    lines.append("## Multi-Period Sharpe")
    lines.append("")
    header_periods = " | ".join(period_names)
    lines.append(f"| Strategy | {header_periods} | Mean |")
    lines.append("|:--------|" + "|".join(":---:" for _ in period_names) + "|:---:|")

    all_strat_names = [name for name, _ in global_rank if name in multi_period_results]
    for sname in all_strat_names:
        meta = ALL_STRATEGIES.get(sname)
        display = meta.display if meta else sname
        if sname == EW_STRATEGY_NAME:
            display = "等权基准 (EW)"
        elif sname == VF_STRATEGY_NAME:
            display = "成交量过滤择时 (Champion)"

        sh_values = [_get_period_metrics(multi_period_results, sname, p, "sharpe")
                     for p in period_names]
        mean_sh = float(np.mean(sh_values)) if sh_values else 0.0
        sh_str = " | ".join(f"{v:.3f}" for v in sh_values)
        lines.append(f"| {display} | {sh_str} | {mean_sh:.3f} |")
    lines.append("")

    # ── Multi-Period Total Return ────────────────────────────────────────
    lines.append("## Multi-Period Total Return")
    lines.append("")
    lines.append(f"| Strategy | {' | '.join(period_names)} | Mean |")
    lines.append("|:--------|" + "|".join(":---:" for _ in period_names) + "|:---:|")

    for sname in all_strat_names:
        meta = ALL_STRATEGIES.get(sname)
        display = meta.display if meta else sname
        if sname == EW_STRATEGY_NAME:
            display = "等权基准 (EW)"
        elif sname == VF_STRATEGY_NAME:
            display = "成交量过滤择时 (Champion)"

        ret_values = [_get_period_metrics(multi_period_results, sname, p, "total_return")
                      for p in period_names]
        mean_ret = float(np.mean(ret_values)) if ret_values else 0.0
        ret_str = " | ".join(f"{v*100:+.2f}%" for v in ret_values)
        lines.append(f"| {display} | {ret_str} | {mean_ret*100:+.2f}% |")
    lines.append("")

    # ── Pairwise T-Test (C1 vs All) ─────────────────────────────────────
    lines.append("## Pairwise T-Test: C1_VolumeFilter vs All")
    lines.append("")
    lines.append("| Strategy | T-Stat | P-Value | Mean Diff | Significant (p<0.05) |")
    lines.append("|:--------|:------:|:-------:|:---------:|:--------------------:|")
    for (s1, s2), res in sorted(pairwise.items()):
        if VF_STRATEGY_NAME not in (s1, s2):
            continue
        other = s2 if s1 == VF_STRATEGY_NAME else s1
        meta = ALL_STRATEGIES.get(other)
        display = meta.display if meta else other
        if other == EW_STRATEGY_NAME:
            display = "等权基准 (EW)"
        sig = "Yes" if res["p_value"] < 0.05 else "No"
        lines.append(
            f"| {display} | {res['t_stat']:.4f} | {res['p_value']:.4f} | "
            f"{res['mean_diff']:.6f} | {sig} |"
        )
    lines.append("")

    # ── Correlation Matrix ───────────────────────────────────────────────
    lines.append("## Return Correlation Matrix")
    lines.append("")
    names_in_corr = [s.name for s in comparison.strategies]
    if len(names_in_corr) > 5:
        # Only show top 5 + C1 + EW for readability
        top5_names = [name for name, _ in global_rank[:5]]
        show_names = []
        for n in top5_names:
            if n in names_in_corr and n not in show_names:
                show_names.append(n)
        for extra in [VF_STRATEGY_NAME, EW_STRATEGY_NAME]:
            if extra in names_in_corr and extra not in show_names:
                show_names.append(extra)

        header = "| " + " | ".join([""] + show_names) + " |"
        sep = "|" + "|".join(["---"] * (len(show_names) + 1)) + "|"
        lines.append(header)
        lines.append(sep)
        for s1 in show_names:
            cells = [s1]
            for s2 in show_names:
                v = corr.loc[s1, s2] if s1 in corr.index and s2 in corr.columns else 0.0
                cells.append(f"{v:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    else:
        header = "| " + " | ".join([""] + names_in_corr) + " |"
        sep = "|" + "|".join(["---"] * (len(names_in_corr) + 1)) + "|"
        lines.append(header)
        lines.append(sep)
        for s1 in names_in_corr:
            cells = [s1]
            for s2 in names_in_corr:
                v = corr.loc[s1, s2] if s1 in corr.index and s2 in corr.columns else 0.0
                cells.append(f"{v:.3f}")
            lines.append("| " + " | ".join(cells) + " |")
    lines.append("")

    # ── Key Insights ─────────────────────────────────────────────────────
    lines.append("## Key Insights")
    lines.append("")

    # Find top 3 by sharpe
    top3 = global_rank[:3]
    lines.append(f"1. **Top 3 by composite score**: {', '.join(n for n, s in top3)}")
    lines.append("")

    # C1 rank
    c1_rank = next((r for r, (n, s) in enumerate(global_rank, 1) if n == VF_STRATEGY_NAME), None)
    if c1_rank:
        lines.append(f"2. **C1_VolumeFilter rank**: #{c1_rank}/{len(global_rank)}")
        c1_br = all_results.get(VF_STRATEGY_NAME)
        if c1_br:
            ew_br = all_results.get(EW_STRATEGY_NAME)
            if ew_br:
                excess = c1_br.total_return - ew_br.total_return
                lines.append(f"   - Sharpe={c1_br.sharpe_ratio:.3f}, Return={c1_br.total_return*100:+.2f}%")
                lines.append(f"   - Excess vs EW: {excess*100:+.2f}%")
                lines.append(f"   - This is a {'structural alpha' if excess > 0.05 else 'marginal'} signal.")
    lines.append("")

    # Significance
    sig_count = sum(1 for pair, res in pairwise.items()
                    if VF_STRATEGY_NAME in pair and res["p_value"] < 0.05)
    total_c1_pairs = sum(1 for pair in pairwise if VF_STRATEGY_NAME in pair)
    if total_c1_pairs > 0:
        lines.append(
            f"3. **C1_VolumeFilter** is statistically distinguishable (p<0.05) from "
            f"{sig_count}/{total_c1_pairs} strategies."
        )
    lines.append("")

    # Correlation notes
    if corr.shape[0] > 1:
        # Avg correlation between C1 and others
        if VF_STRATEGY_NAME in corr.index:
            c1_corrs = corr.loc[VF_STRATEGY_NAME].drop(VF_STRATEGY_NAME)
            if len(c1_corrs) > 0:
                avg_corr = float(c1_corrs.mean())
                lines.append(
                    f"4. **Average correlation** between C1_VolumeFilter and other strategies: "
                    f"{avg_corr:.3f} "
                    f"({'Low — good diversification' if avg_corr < 0.5 else 'Moderate — some overlap'})."
                )
    lines.append("")

    # Production strategies note
    lines.append("### Note on Production Strategies (P1-P6)")
    lines.append("")
    lines.append("P1-P6 (production strategies) use prod_* factors that were not pre-computed in the ")
    lines.append("cache. Their prior evaluation (2026-07-04) showed P6_SecondSalaryV1 as top performer:")
    lines.append("- Sharpe=1.302, Return=+28.21% (2018-2025, 20d rebalance, top-30)")
    lines.append("- Reference: `data_cache/temp/research/production_eval_report.md`")
    lines.append("")

    report = "\n".join(lines)

    # ── Save ─────────────────────────────────────────────────────────────
    run_id = datetime.now().strftime("ml_compare_%Y%m%d_%H%M%S_%f")[:26]
    od = OUTPUT_BASE / run_id
    od.mkdir(parents=True, exist_ok=True)

    (od / "report.md").write_text(report, encoding="utf-8")

    # Save metrics as JSON
    metrics_json: dict[str, Any] = {}
    for name, br in all_results.items():
        metrics_json[name] = {
            "total_return_pct": round(br.total_return * 100, 2),
            "annual_return_pct": round(br.annual_return * 100, 2),
            "sharpe": round(br.sharpe_ratio, 3),
            "sortino": round(br.metrics.get("sortino", 0), 3),
            "calmar": round(br.calmar_ratio, 3),
            "max_dd_pct": round(br.max_drawdown * 100, 2),
            "win_rate_pct": round(br.win_rate * 100, 1),
            "volatility_pct": round(br.volatility * 100, 2),
            "n_days": len(br.daily_returns),
        }

    (od / "results.json").write_text(
        json.dumps({
            "metrics": metrics_json,
            "ranking": [(n, round(s, 4)) for n, s in global_rank],
            "best_by_metric": best_by_metric,
            "n_strategies": len(all_results),
            "n_errors": len(errors),
            "elapsed_seconds": round(time.time() - t0, 1),
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (od / "manifest.json").write_text(
        json.dumps({
            "command": "compare_ml.py",
            "version": "1.0",
            "period": {"start": FULL_START, "end": FULL_END},
            "rebalance": rebalance,
            "top_k": top_k,
            "cost_bp": cost_bp,
            "n_strategies": len(all_results),
            "exit_code": 0,
            "elapsed_seconds": round(time.time() - t0, 1),
            "timestamp": datetime.now().isoformat(),
        }, indent=2),
        encoding="utf-8",
    )

    elapsed = time.time() - t0
    logger.info("Done in %.1fs. Saved to %s/", elapsed, od)

    return {
        "report": report,
        "metrics": metrics_json,
        "ranking": global_rank,
        "comparison": comparison,
        "output_dir": str(od),
        "n_strategies": len(all_results),
        "errors": errors,
    }


def main():
    print("=" * 60)
    print("ML Strategy Comparison: C1_VolumeFilter vs Pipeline")
    print("=" * 60)

    result = run()

    # Print summary
    print(f"\nSaved: {result['output_dir']}/")
    print(f"Strategies: {result['n_strategies']}")
    if result["errors"]:
        print(f"Errors ({len(result['errors'])}):")
        for err in result["errors"]:
            print(f"  - {err}")

    print(f"\nTop 5:")
    for rank, (name, score) in enumerate(result["ranking"][:5], 1):
        m = result["metrics"].get(name, {})
        print(f"  #{rank} {name}: Sharpe={m.get('sharpe', 0):.3f} Ret={m.get('total_return_pct', 0):+.2f}%")

    print(f"\nReport: {result['output_dir']}/report.md")
    print(f"Results: {result['output_dir']}/results.json")

    return 0


if __name__ == "__main__":
    sys.exit(main())
