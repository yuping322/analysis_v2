"""Webcli (JQ) vs Production Strategy Comparison.

Compares all mappable JQ strategies against production strategies using
real 2024-2026 data. Outputs a comprehensive comparison table.

Usage:
    uv run python3 scripts/compare_webcli_vs_production.py
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.ml.platform.primitives.cross_sectional import safe_rank, build_composite
from analysis_v2.ml.platform.components.backtest.long_only import run_bt
from analysis_v2.ml.platform.components.strategy.jq_strategies import JQ_WEIGHT_STRATEGIES
from analysis_v2.ml.platform.components.strategy.strategy_registry import (
    ALL_STRATEGIES,
    BASELINE_STRATEGIES,
    NEW_FACTOR_STRATEGIES,
    SINGLE_FACTOR_STRATEGIES,
    COMBINED_STRATEGIES,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

OUTPUT_DIR = Path("data_cache/temp/research/webcli_comparison_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ───────────────────────────────────────────────────────────
PERIOD = ("2024-01-01", "2026-06-30")
BT_CONFIG = dict(top_k=30, rebalance="20d", cost_bp=0.8, min_stocks=200)

# ── JQ Abstract Factor → Real Data Mapping ──────────────────────────────
# 'computed': compute from OHLCV panels
# 'computed_vol': compute from volume/amount panels
# 'meta_*': compute from valuation meta panel
# other: direct FactorCache factor name

JQ_FACTOR_MAP: Dict[str, str] = {
    # OHLCV-derived (from close pct_change)
    "mom5": "computed_mom5",
    "mom10": "computed_mom10",
    "mom20": "computed_mom20",
    "mom60": "computed_mom60",
    "mom": "computed_mom20",
    "momentum": "computed_mom20",
    "mom_20d": "computed_mom20",
    "mom_5d": "computed_mom5",
    "mom_60d": "computed_mom60",
    "mom_log": "computed_mom_log",
    "reversal": "computed_rev10",
    "rev_5d": "computed_rev5",
    "rev_20d": "computed_rev20",
    "rev_1d": "computed_rev1",
    "log_return_1": "computed_ret1",
    "log_return_5": "computed_ret5",
    # Volume-derived
    "davol": "computed_davol",
    "cv_stable": "computed_cv_stable",
    "tvstd": "computed_tvstd",
    # Meta-derived
    "small_cap": "meta_small_cap",
    "value": "meta_value",
    "pb": "meta_value",
    "value_pb": "meta_value",
    "ep": "meta_ep",
    # Cache factors
    "atr": "atr_14",
    "low_vol": "neg_atr_14",
    "low_vol_long": "neg_atr_6",
    "pv_corr": "corr_c10_amt20",
    "quality": "dim_quality",
    "profit": "defense_profitability",
    "growth": "yoy_eps_q",
    "dividend": "dividend_yield_ratio",
    "money_flow": "raw_money_flow_large_net_inflow_lag0",
    "flow": "raw_money_flow_large_net_inflow_lag0",
    "flow_20": "money_flow_20",
    "north_flow": "raw_money_flow_large_net_inflow_lag0",
    "ema": "ema_12",
    "tech_break": "fifty_two_week_close_rank",
    "amount": "amount_ratio",
    "low_amount": "neg_amount_ratio",
    "liquidity": "liquidity_amihud",
    "pv_bivar": "corr_c10_vol60",
    "vol_decay": "garman_klass_vol_20",
}

# Production factors to load
PROD_FACTORS = [
    "corr_c10_amt20",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
    "dim_quality",
    "defense_profitability",
    "flow_net_mom_20",
    "liquidity_amihud",
    "llr_low_corr_amt",
    "v34a_simple",
    "val_pb_corr_only",
    "corr_c10_only",
    "corr_c10_vol60",
    "yoy_eps_q",
    "dividend_yield_ratio",
    "atr_6",
    "atr_14",
    "amount_ratio",
    "ema_12",
    "fifty_two_week_close_rank",
    "garman_klass_vol_20",
    "raw_money_flow_large_net_inflow_lag0",
    "money_flow_20",
]

# ── Data Loading ────────────────────────────────────────────────────────


def load_all_data(
    start: str, end: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Load all data: OHLCV, cache factors, meta panel."""
    cache = FactorCache()

    # 1. OHLCV panels
    mc = cache.load_market_panel(start, end)
    close = mc["close"].sort_index()
    volume = mc["volume"].sort_index()
    amount = mc["amount"].sort_index()
    logger.info(f"OHLCV loaded: close={close.shape}")

    # 2. Cache factors
    cache_factors: Dict[str, pd.DataFrame] = {}
    for fn in PROD_FACTORS:
        try:
            fp = cache.get(fn, start, end)
            if fp is not None and not fp.empty:
                cache_factors[fn] = fp.sort_index()
        except Exception:
            pass
    logger.info(f"Cache factors loaded: {len(cache_factors)}")

    # 3. Meta panel (valuation)
    meta = cache.load_meta_panel("stock_valuation", start, end)
    val_dates = sorted(meta.keys())
    pe_wide = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    pb_wide = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    mc_wide = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for d in val_dates:
        df = meta[d]
        for _, row in df.iterrows():
            sym = str(row["symbol"]).lower()
            if sym in pe_wide.columns:
                pe_wide.loc[d, sym] = row.get("pe_ratio", np.nan)
                pb_wide.loc[d, sym] = row.get("pb_ratio", np.nan)
                mc_wide.loc[d, sym] = row.get("market_cap", np.nan)
    for panel in [pe_wide, pb_wide, mc_wide]:
        panel.replace(0, np.nan, inplace=True)
        panel.ffill(inplace=True)
        panel.replace(0, np.nan, inplace=True)

    return close, volume, amount, cache_factors, pe_wide, pb_wide, mc_wide


# ── Computed Factors ────────────────────────────────────────────────────


def compute_all_factors(
    close: pd.DataFrame,
    volume: pd.DataFrame,
    amount: pd.DataFrame,
    cache_factors: Dict[str, pd.DataFrame],
    pe_wide: pd.DataFrame,
    pb_wide: pd.DataFrame,
    mc_wide: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """Compute all factors needed by JQ and production strategies."""
    pool: Dict[str, pd.DataFrame] = {}

    # 1. Add cache factors as-is
    for name, fp in cache_factors.items():
        pool[name] = fp

    # 2. OHLCV-derived (close → returns)
    pool["computed_mom5"] = close.pct_change(5)
    pool["computed_mom10"] = close.pct_change(10)
    pool["computed_mom20"] = close.pct_change(20)
    pool["computed_mom60"] = close.pct_change(60)
    pool["computed_mom_log"] = np.log(close / close.shift(20))
    pool["computed_rev10"] = -close.pct_change(10)
    pool["computed_rev5"] = -close.pct_change(5)
    pool["computed_rev20"] = -close.pct_change(20)
    pool["computed_rev1"] = -close.pct_change(1)
    pool["computed_ret1"] = close.pct_change(1)
    pool["computed_ret5"] = close.pct_change(5)

    # 3. Volume-derived
    vol_ma20 = volume.rolling(20, min_periods=5).mean()
    pool["computed_davol"] = volume / vol_ma20.replace(0, np.nan)
    vol_std20 = volume.rolling(20, min_periods=5).std()
    pool["computed_cv_stable"] = -(
        vol_std20 / vol_ma20.replace(0, np.nan)
    )  # negated: high = stable
    pool["computed_tvstd"] = -amount.rolling(10, min_periods=5).std()  # negated

    # 4. Meta-derived
    pool["meta_small_cap"] = -safe_rank(mc_wide.replace(0, np.nan))
    pool["meta_value"] = -safe_rank(pb_wide.replace(0, np.nan))
    pool["meta_ep"] = safe_rank(1.0 / pe_wide.replace(0, np.nan).clip(lower=0.1))

    # 5. Negated versions
    if "atr_14" in pool:
        pool["neg_atr_14"] = -pool["atr_14"]
    if "atr_6" in pool:
        pool["neg_atr_6"] = -pool["atr_6"]
    if "amount_ratio" in pool:
        pool["neg_amount_ratio"] = -pool["amount_ratio"]

    return pool


# ── Strategy Runner ─────────────────────────────────────────────────────


def is_jq_strategy_mappable(
    meta: Any, factor_pool: Dict[str, pd.DataFrame]
) -> bool:
    """Check if all factors for a JQ strategy are available."""
    for abstract in meta.factors_needed:
        mapped = JQ_FACTOR_MAP.get(abstract)
        if mapped is None:
            return False
        if mapped not in factor_pool:
            return False
        if factor_pool[mapped].empty:
            return False
    return True


def find_common_universe(
    meta: Any,
    factor_pool: Dict[str, pd.DataFrame],
    close: pd.DataFrame,
) -> pd.Index:
    """Find common stock universe for a strategy's factors."""
    cols = set(close.columns)
    for abstract in meta.factors_needed:
        mapped = JQ_FACTOR_MAP.get(abstract)
        if mapped and mapped in factor_pool:
            cols = cols.intersection(factor_pool[mapped].columns)
    return pd.Index(sorted(cols))


def run_strategy(
    sname: str,
    meta: Any,
    factor_pool: Dict[str, pd.DataFrame],
    close: pd.DataFrame,
    common_cols: pd.Index,
    bt_config: dict,
) -> Optional[dict]:
    """Run a single strategy backtest."""
    factors_dict = {}
    weights_dict = {}

    for abstract, weight in meta.weights.items():
        mapped = JQ_FACTOR_MAP.get(abstract, abstract)
        if mapped in factor_pool:
            fp = factor_pool[mapped]
            # Reindex to common universe
            fp_reindexed = fp.reindex(columns=common_cols, index=close.index)
            factors_dict[abstract] = fp_reindexed
            weights_dict[abstract] = weight

    if not factors_dict:
        return None

    # Build composite
    comp = build_composite(
        factors_dict, weights_dict, close.reindex(columns=common_cols)
    ).fillna(0.5)

    if comp.empty or comp.isna().all().all():
        return None

    # Run backtest
    c_slice = close.reindex(columns=common_cols, index=comp.index)
    result = run_bt(c_slice, comp, **bt_config)

    return {
        "strategy": sname,
        "display": meta.display,
        "group": getattr(meta, "group", "jq"),
        "ann_return": result.annual_return,
        "total_return": result.total_return,
        "sharpe": result.sharpe_ratio,
        "max_dd": result.max_drawdown,
        "calmar": result.calmar_ratio,
        "win_rate": result.win_rate,
        "avg_names": result.avg_names,
        "n_days": result.n_days,
        "total_cost": result.total_cost,
        "n_factors": len(meta.factors_needed),
    }


# ── Main ────────────────────────────────────────────────────────────────


def run_production_strategy(
    sname: str,
    meta: Any,
    factor_pool: Dict[str, pd.DataFrame],
    close: pd.DataFrame,
    bt_config: dict,
) -> Optional[dict]:
    """Run a production strategy using the registered weights and factors."""
    # Get common universe for its factor names
    available_cols = set(close.columns)
    factors_dict = {}
    weights_dict = {}

    for fname, weight in meta.weights.items():
        if fname in factor_pool:
            fp = factor_pool[fname]
            if fp is not None and not fp.empty:
                available_cols = available_cols.intersection(fp.columns)
                factors_dict[fname] = fp
                weights_dict[fname] = weight

    if len(available_cols) < 100 or len(factors_dict) < 1:
        return None

    common_cols = pd.Index(sorted(available_cols))

    # Build composite
    comp = build_composite(
        factors_dict,
        weights_dict,
        close.reindex(columns=common_cols),
    ).fillna(0.5)

    if comp.empty:
        return None

    c_slice = close.reindex(columns=common_cols, index=comp.index)
    result = run_bt(c_slice, comp, **bt_config)

    return {
        "strategy": sname,
        "display": meta.display,
        "group": meta.group,
        "ann_return": result.annual_return,
        "total_return": result.total_return,
        "sharpe": result.sharpe_ratio,
        "max_dd": result.max_drawdown,
        "calmar": result.calmar_ratio,
        "win_rate": result.win_rate,
        "avg_names": result.avg_names,
        "n_days": result.n_days,
        "total_cost": result.total_cost,
        "n_factors": len(meta.weights),
    }


def format_pct(v: float) -> str:
    return f"{v * 100:+.2f}%"


def format_float(v: float) -> str:
    return f"{v:.4f}"


def print_comparison_table(results: List[dict]) -> str:
    """Print and return a comparison table."""
    if not results:
        print("No results!")
        return ""

    df = pd.DataFrame(results)

    # Sort by Sharpe
    df = df.sort_values("sharpe", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df) + 1)

    # Build markdown
    lines = [
        "# Webcli vs Production Strategy Comparison",
        f"**Period**: {PERIOD[0]} to {PERIOD[1]}",
        f"**Config**: top_k={BT_CONFIG['top_k']}, rebalance={BT_CONFIG['rebalance']}, cost={BT_CONFIG['cost_bp']}bp",
        f"**Total strategies**: {len(results)} ({sum(1 for r in results if r['group'].startswith('jq'))} JQ + {sum(1 for r in results if not r['group'].startswith('jq'))} production)",
        "",
        "| Rank | Strategy | Group | AnnReturn | TotalReturn | Sharpe | MaxDD | Calmar | WinRate | N_Factors |",
        "|:---:|:---|:---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]

    for _, row in df.iterrows():
        lines.append(
            f"| {int(row['rank'])} | **{row['display']}** | {row['group']} "
            f"| {format_pct(row['ann_return'])} | {format_pct(row['total_return'])} "
            f"| {format_float(row['sharpe'])} | {format_pct(row['max_dd'])} "
            f"| {format_float(row['calmar'])} | {format_pct(row['win_rate'])} "
            f"| {int(row['n_factors'])} |"
        )

    lines.append("")

    # Per-group summary
    for group in df["group"].unique():
        gdf = df[df["group"] == group]
        lines.append(f"\n### {group} group ({len(gdf)} strategies)")
        lines.append(
            f"Avg Sharpe: {gdf['sharpe'].mean():.4f}, "
            f"Avg AnnReturn: {gdf['ann_return'].mean()*100:.2f}%, "
            f"Avg MaxDD: {gdf['max_dd'].mean()*100:.2f}%"
        )
        best = gdf.loc[gdf["sharpe"].idxmax()]
        lines.append(f"Best: **{best['display']}** (Sharpe {best['sharpe']:.4f}, "
                      f"Ann {best['ann_return']*100:.2f}%, DD {best['max_dd']*100:.2f}%)")

    # Top 10
    lines.append("\n## Top 10 by Sharpe")
    for i in range(min(10, len(df))):
        r = df.iloc[i]
        lines.append(
            f"{i + 1}. **{r['display']}** — Sharpe {r['sharpe']:.4f}, "
            f"Ann {r['ann_return']*100:.2f}%, DD {r['max_dd']*100:.2f}%"
        )

    lines.append("")
    text = "\n".join(lines)
    print(text)
    return text


def main():
    t0 = time.time()
    logger.info("Loading data...")

    close, volume, amount, cache_factors, pe_wide, pb_wide, mc_wide = load_all_data(
        *PERIOD
    )

    # Compute all factors
    factor_pool = compute_all_factors(
        close, volume, amount, cache_factors, pe_wide, pb_wide, mc_wide
    )
    logger.info(f"Factor pool: {len(factor_pool)} factors ({time.time()-t0:.1f}s)")

    # ── Run production strategies ──
    results: List[dict] = []
    prod_groups = {
        "baseline": BASELINE_STRATEGIES,
        "new_factor": NEW_FACTOR_STRATEGIES,
        "single": SINGLE_FACTOR_STRATEGIES,
        "combined": COMBINED_STRATEGIES,
    }

    for group_name, strategies in prod_groups.items():
        for sname, meta in strategies.items():
            r = run_production_strategy(
                sname, meta, factor_pool, close, BT_CONFIG
            )
            if r:
                results.append(r)
                logger.info(
                    f"  Prod {sname}: Ann={r['ann_return']*100:.2f}%, "
                    f"Sharpe={r['sharpe']:.4f}, DD={r['max_dd']*100:.2f}%"
                )

    # ── Run JQ strategies ──
    mappable = []
    unmappable = []
    for sname, meta in JQ_WEIGHT_STRATEGIES.items():
        if is_jq_strategy_mappable(meta, factor_pool):
            mappable.append((sname, meta))
        else:
            unmappable.append(sname)

    logger.info(
        f"JQ strategies: {len(mappable)} mappable, {len(unmappable)} unmappable"
    )

    for sname, meta in mappable:
        common_cols = find_common_universe(meta, factor_pool, close)
        if len(common_cols) < 100:
            logger.info(f"  Skip {sname}: only {len(common_cols)} common stocks")
            continue

        r = run_strategy(sname, meta, factor_pool, close, common_cols, BT_CONFIG)
        if r:
            results.append(r)
            logger.info(
                f"  JQ {sname}: Ann={r['ann_return']*100:.2f}%, "
                f"Sharpe={r['sharpe']:.4f}, DD={r['max_dd']*100:.2f}%"
            )

    # ── Output ──
    logger.info(f"Total results: {len(results)} ({time.time()-t0:.1f}s)")

    report = print_comparison_table(results)

    # Save JSON
    json_path = OUTPUT_DIR / "results.json"
    json.dump(
        results,
        open(json_path, "w"),
        indent=2,
        default=lambda x: float(x) if isinstance(x, (np.floating,)) else x,
    )

    # Save MD
    md_path = OUTPUT_DIR / "comparison_report.md"
    md_path.write_text(report)

    # Save skipped
    skip_path = OUTPUT_DIR / "skipped_strategies.txt"
    skip_path.write_text(
        "# Skipped JQ strategies (unmappable factors)\n"
        + "\n".join(f"- {s}" for s in sorted(unmappable))
    )

    print(f"\nResults saved to {OUTPUT_DIR}/")
    print(f"  - results.json")
    print(f"  - comparison_report.md")
    print(f"  - skipped_strategies.txt")


if __name__ == "__main__":
    main()
