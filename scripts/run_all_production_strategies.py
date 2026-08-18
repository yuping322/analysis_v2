"""
Run all production strategies backtest (P1-P15, C1-C7, E1, F1-F4).
Usage:
    uv run python3 scripts/run_all_production_strategies.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("run_prod")

# ── Load weights directly, avoiding import cycles ─────────────────────
# weights.py is a standalone file with no dependency on the strategy package
import importlib

weights_mod = importlib.import_module("analysis_v2.strategies.production.weights")
ALL_PRODUCTION = weights_mod.ALL_PRODUCTION

# Pre-load factor modules so FactorRegistry can find prod_*/cpv_*/team_* factors
from analysis_v2.evaluation.unified import FactorEval

import analysis_v2.factors.jk2bt
import analysis_v2.factors.production  # noqa: F401
from analysis_v2.core import FactorCache

NAME_FIX = {
    "f_score": "F_SCORE",
    "tata": "TATA",
    "etf_r2_momentum_20d": "etf_r2_momentum",
}
META_FIELDS = {"__volume_filter__", "__regime_filter__"}
FUSION_STRATEGIES = {
    "F1_ICWeighted": {
        "corr_c10_amt20": 1,
        "val_pb_amt_corr": 1,
        "xa_qvix500_mom10_amt_corr": 1,
        "llr_low_corr_amt": 1,
        "prod_vwap_vol_combo": 1,
        "prod_pv_anomaly_std": 1,
        "prod_close_rank_std": 1,
        "prod_amp_vol_std": 1,
    },
    "F2_IRWeighted": {
        "corr_c10_amt20": 1,
        "val_pb_amt_corr": 1,
        "xa_qvix500_mom10_amt_corr": 1,
        "llr_low_corr_amt": 1,
        "prod_vwap_vol_combo": 1,
        "prod_pv_anomaly_std": 1,
        "prod_close_rank_std": 1,
        "prod_amp_vol_std": 1,
    },
    "F3_RiskParity": {
        "corr_c10_amt20": 1,
        "val_pb_amt_corr": 1,
        "xa_qvix500_mom10_amt_corr": 1,
        "llr_low_corr_amt": 1,
        "prod_vwap_vol_combo": 1,
    },
    "F4_RollingIC": {
        "corr_c10_amt20": 1,
        "val_pb_amt_corr": 1,
        "xa_qvix500_mom10_amt_corr": 1,
        "llr_low_corr_amt": 1,
        "prod_vwap_vol_combo": 1,
        "prod_pv_anomaly_std": 1,
        "prod_close_rank_std": 1,
        "prod_amp_vol_std": 1,
    },
}


def resolve(name: str) -> str | None:
    if name in META_FIELDS:
        return None
    return NAME_FIX.get(name, name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument(
        "--output", default="data_cache/temp/research/prod_strategies_backtest"
    )
    args = parser.parse_args()
    start, end = args.start, args.end
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ── Collect all entries ──────────────────────────────────────────
    all_entries = []
    for e in ALL_PRODUCTION:
        all_entries.append(e)
    for name, weights in FUSION_STRATEGIES.items():
        all_entries.append(
            type(
                "E",
                (),
                {
                    "name": name,
                    "display": name,
                    "group": "fusion",
                    "weights": weights,
                    "description": "",
                    "holding_periods": None,
                },
            )()
        )

    # ── Load all factor panels ────────────────────────────────────────
    all_names = set()
    for e in all_entries:
        for raw in e.weights:
            r = resolve(raw)
            if r:
                all_names.add(r)

    logger.info(
        "Loading %d unique factor panels (%s ~ %s)...", len(all_names), start, end
    )
    cache = FactorCache()
    factor_panels = {}
    for fname in sorted(all_names):
        try:
            panel = cache.get(fname, start, end)
            if panel is not None and not panel.empty:
                factor_panels[fname] = panel
            else:
                logger.warning("  ⚠️  %s: empty", fname)
        except Exception as e:
            logger.warning("  ⚠️  %s: %s", fname, e)
    logger.info(
        "Loaded %d/%d panels (%.0fs)",
        len(factor_panels),
        len(all_names),
        time.time() - t0,
    )

    # ── Returns ──────────────────────────────────────────────────────
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv.get("close")
    if close is None:
        logger.error("No close price")
        return 1
    returns = close.pct_change(fill_method=None)
    logger.info(
        "Returns: %d x %d (%.0fs)", returns.shape[0], returns.shape[1], time.time() - t0
    )

    # ── Evaluate each strategy ────────────────────────────────────────
    eval_ = FactorEval()
    results = []

    for entry in all_entries:
        real = [(f, w) for f, w in entry.weights.items() if resolve(f) is not None]
        if not real:
            continue
        composite = None
        total_w = sum(abs(w) for _, w in real)
        missing = []
        for raw_name, weight in real:
            resolved = resolve(raw_name)
            panel = factor_panels.get(resolved)
            if panel is None or panel.empty:
                missing.append(resolved)
                continue
            ranked = panel.rank(axis=1, pct=True)
            w = weight / total_w
            weighted = ranked * w
            if composite is None:
                composite = weighted.copy()
            else:
                cd_ = composite.index.intersection(weighted.index)
                cc_ = composite.columns.intersection(weighted.columns)
                composite = composite.loc[cd_, cc_]
                weighted = weighted.loc[cd_, cc_]
                composite = composite.add(weighted, fill_value=0)

        if composite is None or composite.empty:
            logger.warning("  ⚠️  %s: signal empty (miss: %s)", entry.name, missing)
            continue

        cd_ = composite.index.intersection(returns.index)
        cc_ = composite.columns.intersection(returns.columns)
        if len(cd_) < 10:
            logger.warning("  ⚠️  %s: too few dates (%d)", entry.name, len(cd_))
            continue
        composite = composite.loc[cd_, cc_]
        ret = returns.loc[cd_, cc_]

        ls = eval_.long_short(composite, ret)
        ic = eval_.ic(composite, ret)

        sharpe = float(np.sqrt(252) * ls.mean() / ls.std()) if ls.std() > 0 else 0.0
        total_ret = float((1 + ls).prod() - 1)
        mdd = float(((1 + ls) / (1 + ls).cummax() - 1).min())
        ic_mean = float(ic.mean())
        ic_ir = float(ic_mean / ic.std()) if ic.std() > 0 else 0.0
        ic_pos = float((ic > 0).mean())

        results.append(
            {
                "strategy": entry.name,
                "group": entry.group,
                "n_factors": len(real),
                "missing": missing,
                "sharpe": sharpe,
                "total_return": total_ret,
                "max_drawdown": mdd,
                "ic_mean": ic_mean,
                "ic_ir": ic_ir,
                "ic_positive_ratio": ic_pos,
                "n_dates": len(cd_),
                "n_symbols": len(cc_),
            }
        )
        logger.info(
            "  %-30s Sharpe=%.2f Ret=%.1f%% MDD=%.1f%% IC=%.4f",
            entry.name,
            sharpe,
            total_ret * 100,
            mdd * 100,
            ic_mean,
        )

    if not results:
        logger.error("No results")
        return 1

    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    print("\n" + "=" * 130)
    print(
        f"Backtest ({start} ~ {end}) — {len(df)} strategies ({time.time() - t0:.0f}s)"
    )
    print("=" * 130)
    print(
        f"{'Name':<30} {'Group':<10} {'Sharpe':>7} {'Return':>9} {'MDD':>9} {'IC':>8} {'IC_IR':>7} {'Fac':>4} {'Dates':>6}"
    )
    print("-" * 130)
    for _, r in df.iterrows():
        print(
            f"{r['strategy']:<30} {r['group']:<10} {r['sharpe']:>7.2f} "
            f"{r['total_return'] * 100:>7.1f}% {r['max_drawdown'] * 100:>7.1f}% "
            f"{r['ic_mean']:>8.4f} {r['ic_ir']:>7.3f} {r['n_factors']:>4d} {r['n_dates']:>6d}"
        )

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(output_dir / "results.md", "w") as f:
        f.write(f"# Backtest ({start} ~ {end})\n\n")
        cols = [
            "strategy",
            "group",
            "sharpe",
            "total_return",
            "max_drawdown",
            "ic_mean",
            "ic_ir",
            "ic_positive_ratio",
            "n_factors",
            "n_dates",
        ]
        f.write(df[cols].to_string(index=False))
    print(f"\nResults: {output_dir / 'results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
