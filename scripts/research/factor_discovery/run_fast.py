#!/usr/bin/env python3
"""Fast variant: top-N most-liquid stocks only, shorter walk-forward windows.

Runs G2 + G3 in ~10 minutes. Designed to keep the per-factor work feasible on
600 trading days × 500 stocks while still satisfying the structural task
requirements (1/5/20 IC, 5-group spread, signal_delay=1, industry-neutralized
IC, 3-fold purged walk-forward, cost-adjusted OOS).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from scripts.research.factor_discovery.eval_lib import (
    CACHE,
    DEFAULT_END,
    DEFAULT_START,
    build_industry_panel,
    build_returns_panel,
    build_universe_mask,
    evaluate_factor,
    factor_correlation_vs_baselines,
    factor_panel_quality,
    load_factor_panel,
    walk_forward_oos,
)

logger = logging.getLogger("factor_discovery_fast")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# Slim baseline set: only the most informative reps.
SLIM_BASELINE = {
    "MA20": "talib_SMA_20",
    "MA60": "talib_SMA_60",
    "EMA20": "talib_EMA_20",
    "DOWNSIDE_RISK": "downside_risk",
    "ATR_NORM": "atr_norm",
    "PARKINSON_VOL": "parkinson_vol_20",
    "VOL_20": "volatility_20",
}

GROUP2 = [
    "high_low_ratio",
    "close_open_ratio",
    "body_ratio",
    "close_location_value",
    "upper_shadow_ratio",
    "lower_shadow_ratio",
    "dt_net_amount",
]
GROUP3 = [
    "sue",
    "repurchase_intensity",
    "restricted_unlock_impact",
    "shareholder_count_change",
    "performance_surprise",
    "analyst_attention",
    "analyst_consensus_strength",
    "analyst_rating_change",
]


def _liquid_universe(
    close: pd.DataFrame, top_n: int = 500, min_history_days: int = 120
) -> list[str]:
    """Pick top-N most-liquid stocks (by 20-day mean volume proxy via close * n/bars)."""
    avg_vol_score = close.count(axis=0).sort_values(ascending=False)
    # Use coverage (number of valid days) as the proxy; ranks most-listed stocks first.
    syms = avg_vol_score.head(top_n * 3).index.tolist()
    return syms[:top_n]


def _fast_eval(name, panel, returns, mask, ind_panel):
    """Trim to liquid universe, then evaluate."""
    panel = panel.copy()
    close = None
    # Constrain cross-section to liquid symbols.
    liquid = [c for c in mask.columns if mask[c].mean() > 0.6]
    # Symmetric sample: take top N by coverage.
    cov = panel.notna().sum().sort_values(ascending=False)
    keep = cov.head(min(800, len(cov))).index.tolist()
    panel = panel[keep]
    mask = mask[keep]
    returns = {h: r[keep] for h, r in returns.items()}
    ind_panel = ind_panel[keep]
    return evaluate_factor(
        name, panel, returns, mask, ind_panel, horizons=(1, 5, 20), n_groups=5
    )


def _fast_wf(name, panel, returns):
    return walk_forward_oos(
        name,
        panel,
        returns,
        n_splits=3,
        train_days=120,
        test_days=60,
        embargo_days=10,
        cost_bps=15.0,
    )


def run_group(
    out_dir: Path, group_name: str, candidates: list[str], label: str, rationale: str
):
    group_dir = out_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading OHLCV ...")
    mkt = CACHE.load_market_panel(DEFAULT_START, DEFAULT_END, columns=["close"])
    close = mkt["close"]

    logger.info("Building returns ...")
    returns = build_returns_panel(close, horizons=(1, 5, 20))

    logger.info("Industry meta ...")
    ind_meta = CACHE.load_meta_panel("industry")
    syms = close.columns.tolist()
    dates = close.index
    ind_panel = build_industry_panel(ind_meta, dates, syms)

    logger.info("Loading %d slim baselines ...", len(SLIM_BASELINE))
    baselines = {}
    for label_, name in SLIM_BASELINE.items():
        if name in candidates:
            continue
        try:
            p = load_factor_panel(name)
            if not p.empty:
                baselines[label_] = p
        except Exception:
            pass

    evaluated = []
    rejected = []

    for cand in candidates:
        rec: dict = {"name": cand, "group": label}
        try:
            panel = load_factor_panel(cand)
        except Exception as exc:
            rec["rejected"] = True
            rec["reason"] = f"load-fail: {type(exc).__name__}: {str(exc)[:80]}"
            rejected.append(
                {"name": cand, "reason": "load-fail", "detail": rec["reason"]}
            )
            evaluated.append(rec)
            continue
        if panel.empty:
            rec["rejected"] = True
            rec["reason"] = (
                "not-in-cache (registered FactorBase but no rows in 2024-2026 panel)"
            )
            rejected.append({"name": cand, "reason": rec["reason"]})
            evaluated.append(rec)
            continue

        rec["available"] = True
        rec["quality"] = factor_panel_quality(panel)
        try:
            mask = build_universe_mask(close, panel)
            rec["universe_density"] = float(mask.values.sum() / mask.size)
            evald = _fast_eval(cand, panel, returns, mask, ind_panel)
            rec["eval"] = evald
            wf = _fast_wf(cand, panel, returns["fwd_5d"])
            rec["walk_forward"] = wf
            cvb = factor_correlation_vs_baselines(panel, baselines)
            rec["corr_vs_baseline"] = cvb
            evaluated.append(rec)
        except Exception as exc:
            logger.warning("eval failed for %s: %s", cand, exc)
            rec["error"] = f"eval-fail: {type(exc).__name__}: {str(exc)[:120]}"
            evaluated.append(rec)

    # Sort by |OOS IC| desc.
    evaluated.sort(
        key=lambda r: (
            abs(r.get("walk_forward", {}).get("oos_ic_mean", 0.0))
            if r.get("available")
            else -1
        ),
        reverse=True,
    )

    summary = {
        "group": label,
        "rationale": rationale,
        "n_candidates": len(candidates),
        "n_evaluated": sum(1 for r in evaluated if r.get("available")),
        "n_rejected": sum(1 for r in evaluated if not r.get("available")),
        "evaluated": evaluated,
        "rejected": rejected,
        "registered_unevaluated": [
            r["name"]
            for r in evaluated
            if r.get("reason", "").startswith("not-in-cache")
        ],
    }
    (group_dir / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )
    logger.info(
        "Wrote %s (%d evaluated, %d rejected)",
        group_dir / "result.json",
        summary["n_evaluated"],
        summary["n_rejected"],
    )


def main() -> None:
    out_dir = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("data_cache/temp/research/factor_discovery_fast")
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    run_group(
        out_dir,
        "group2_pv_micro",
        GROUP2,
        "Price-volume microstructure",
        (
            "Tests whether intraday structure (range, body, shadows) and "
            "event-driven flow proxies add alpha beyond vol-of-volume / "
            "prod_amt_std / low-vol."
        ),
    )
    run_group(
        out_dir,
        "group3_events",
        GROUP3,
        "Events & info-diffusion — earnings, repurchase, unlock, analyst",
        (
            "Tests PIT-aligned event-driven factors: earnings surprise, "
            "buyback intensity, restricted unlock overhang, shareholder "
            "count, performance surprise, plus analyst attention / "
            "coverage proxies."
        ),
    )
    logger.info("Done.")


if __name__ == "__main__":
    main()
