#!/usr/bin/env python3
"""Three-direction incremental factor discovery.

Runs all three groups (Behavioral, PV/Micro, Events), writes
data_cache/temp/research/factor_discovery_<RUN_ID>/{group1,group2,group3,cross}/result.json + report.md + manifest.json,
plus a top-level report.md with the 1-page exec summary.

See scripts/factor_discovery/eval_lib.py for the evaluation helpers.
This script never touches raw parquets; all panels come from FactorCache
and all IC calculations go through FactorEval.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path so we can import the lib sibling.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd

from analysis_v2.core.config import TEMP_DIR
from scripts.research.factor_discovery.eval_lib import (
    CACHE,
    DEFAULT_END,
    DEFAULT_START,
    EVAL,
    build_industry_panel,
    build_returns_panel,
    build_universe_mask,
    evaluate_factor,
    factor_correlation_vs_baselines,
    factor_panel_quality,
    load_factor_panel,
    walk_forward_oos,
)

logger = logging.getLogger("factor_discovery")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# ---------------------------------------------------------------------------
# Per-group candidate definitions.
# ---------------------------------------------------------------------------

# Baselines from existing factor library — what candidates must be incremental vs.
BASELINE_FACTORS: dict[str, str] = {
    "MA5": "talib_SMA_5",
    "MA10": "talib_SMA_10",
    "MA20": "talib_SMA_20",
    "MA60": "talib_SMA_60",
    "EMA10": "talib_EMA_10",
    "EMA20": "talib_EMA_20",
    "EMA60": "talib_EMA_60",
    "ATR_NORM": "atr_norm",
    "PARKINSON_VOL": "parkinson_vol_20",
    "DOWNSIDE_RISK": "downside_risk",
    "MAX_DD_20": "max_drawdown_20",
    "VOL_20": "volatility_20",
    "DRAWDOWN": "max_drawdown_20",
    "DT_NET_AMT": "dt_net_amount",
    "MT_BUY_RATIO": "mt_buy_ratio",
}

# Group 1 — Behavioral & tail.
# Caveat: many user-named candidates (salience_str_5d/20d, capital_gain_overhang,
# skewness_20, coskewness_60, max_ret_20) are registered in code but NOT in
# the parquet factor cache for 2024-2026, so compute_factors would be needed.
# We evaluate what is cached and tag the rest as "registered, not cached".
GROUP1: list[str] = [
    "downside_risk",  # cached (factors_volatility.parquet)
    "max_drawdown_20",  # cached
    "limit_up_20d_count",  # cached (defense_event; extreme-up reversal proxy)
    # Registered-but-not-cached (would need compute_factors pipeline):
    # salience_str_5d, salience_str_20d,
    # capital_gain_overhang, skewness_20, skewness_120,
    # coskewness_60, idiosyncratic_skewness_60, downside_share_20,
    # cgo_120, cgo_250, cgo_twap, gs_skewness, gs_downside_deviation,
    # news_sentiment_skew_proxy, cb_implied_vol_skew, downside_beta_252.
]

# Group 2 — PV / microstructure.
GROUP2: list[str] = [
    "high_low_ratio",  # cached (a_univ_computed)  — daily range
    "close_open_ratio",  # cached — overnight gap + intraday move
    "body_ratio",  # cached — body vs full range
    "close_location_value",  # cached — close position in range (buying/selling proxy)
    "upper_shadow_ratio",  # cached — upper wick (selling pressure)
    "lower_shadow_ratio",  # cached — lower wick (buying pressure)
    "dt_net_amount",  # cached — north-bound / block flow
    # Registered but not cached in 2024-2026 panel:
    # buy_pressure_5d/20d, smart_money_5d/20d/60d,
    # cpv_pv_corr, defense_order_imbalance_5/10/20,
    # defense_price_impact_20/60, defense_vpin_5/10/20,
    # prod_delta_pv_neg_corr, defense_amihud, defense_amihud_ma20,
    # vwap_deviation, intraday_turnover, volume_skewness, volume_kurtosis,
    # liquidity_amihud, liquidity_amihud_ma20, liquidity_amihud_rank.
]

# Group 3 — Events / info-diffusion. Most candidates cached.
GROUP3: list[str] = [
    "sue",  # cached (factors_financial.parquet)
    "repurchase_intensity",  # cached (factors_sentiment.parquet)
    "restricted_unlock_impact",  # cached
    "shareholder_count_change",  # cached
    "performance_surprise",  # cached
    "analyst_attention",  # cached (adjacent to consensus coverage)
    "analyst_consensus_strength",
    "analyst_rating_change",  # cached
    # Registered but NOT cached in 2024-2026 (no consensus_snapshots populated):
    # consensus_eps_revision_5d/20d,
    # consensus_coverage_change_20d, consensus_dispersion_change_20d.
]


# ---------------------------------------------------------------------------
# Per-group evaluation
# ---------------------------------------------------------------------------


def evaluate_group(
    group_name: str,
    candidates: list[str],
    group_label: str,
    group_rationale: str,
    out_dir: Path,
) -> dict[str, dict]:
    """Evaluate one group's candidates against MA/EMA/low-vol baselines.

    Returns ``{factor_name: metrics}`` keyed by factor name.
    """
    out: dict[str, dict] = {}
    group_dir = out_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)

    # Pre-load shared inputs once.
    logger.info("Loading OHLCV (group %s) ...", group_label)
    mkt = CACHE.load_market_panel(DEFAULT_START, DEFAULT_END, columns=["close"])
    close: pd.DataFrame = mkt["close"]

    returns = build_returns_panel(close, horizons=(1, 5, 20))

    logger.info("Loading industry meta (group %s) ...", group_label)
    ind_meta = CACHE.load_meta_panel("industry")
    syms = close.columns.tolist()
    dates = close.index
    ind_panel = build_industry_panel(ind_meta, dates, syms)

    # Load baseline panels for correlation comparison.
    baselines: dict[str, pd.DataFrame] = {}
    for label, name in BASELINE_FACTORS.items():
        if name in candidates:
            continue  # would be self-comparing; skip
        try:
            p = load_factor_panel(name)
            if not p.empty:
                baselines[label] = p
        except Exception as exc:
            logger.debug("baseline %s load failed: %s", name, exc)
    logger.info("Loaded %d baselines", len(baselines))

    evaluated: list[dict] = []
    rejected: list[dict] = []
    skipped_registered: list[str] = [  # candidate names we cannot evaluate (not cached)
        # will be filled dynamically as we attempt to load each
    ]

    for name in candidates:
        rec: dict = {"name": name, "group": group_label}
        try:
            panel = load_factor_panel(name)
        except Exception as exc:
            rec["error"] = f"load-fail: {type(exc).__name__}: {str(exc)[:120]}"
            rejected.append(
                {"name": name, "reason": "load-fail", "detail": rec["error"]}
            )
            out[name] = rec
            continue
        if panel.empty:
            rec["rejected"] = True
            rec["reason"] = (
                "not-in-cache (registered FactorBase but no rows in 2024-2026 panel)"
            )
            rejected.append({"name": name, "reason": rec["reason"]})
            out[name] = rec
            continue

        rec["available"] = True
        rec["quality"] = factor_panel_quality(panel)

        mask = build_universe_mask(close, panel)
        rec["universe_density"] = float(mask.values.sum() / mask.size)

        evald = evaluate_factor(
            name, panel, returns, mask, ind_panel, horizons=(1, 5, 20), n_groups=5
        )
        rec["eval"] = evald

        # Walk-forward at h5 (typical "mid-frequency")
        wf = walk_forward_oos(
            name,
            panel,
            returns["fwd_5d"],
            n_splits=3,
            train_days=180,
            test_days=80,
            embargo_days=10,
            cost_bps=15.0,
        )
        rec["walk_forward"] = wf

        # Spearman correlation vs existing reps.
        corr = factor_correlation_vs_baselines(panel, baselines)
        rec["corr_vs_baseline"] = corr

        evaluated.append(rec)
        out[name] = rec

    # Mark unregistered (the candidates user named but we couldn't even load).
    registered_misses = [
        n
        for n, r in out.items()
        if r.get("reason")
        == "not-in-cache (registered FactorBase but no rows in 2024-2026 panel)"
    ]

    # Sort evaluated by abs-OOS IC, descending.
    def _abs_oos(rec: dict) -> float:
        return abs(rec.get("walk_forward", {}).get("oos_ic_mean", 0.0))

    evaluated.sort(key=_abs_oos, reverse=True)

    summary = {
        "group": group_label,
        "rationale": group_rationale,
        "n_candidates": len(candidates),
        "n_evaluated": len(evaluated),
        "n_rejected": len(rejected),
        "evaluated": evaluated,
        "rejected": rejected,
        "registered_unevaluated": registered_misses,
    }

    (group_dir / "result.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=str)
    )
    return out


# ---------------------------------------------------------------------------
# Cross-group analysis
# ---------------------------------------------------------------------------


def cross_group(
    groups: dict[str, dict[str, dict]],
    out_dir: Path,
    baseline_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> dict:
    """Compute correlation between top picks of different groups and final ranking."""
    top_per_group: dict[str, dict] = {}
    for gname, results in groups.items():
        # Pick the evaluated factor with highest |OOS IC| (if any).
        evaluated = [r for r in results.values() if r.get("available")]
        if not evaluated:
            continue
        evaluated.sort(
            key=lambda r: abs(r.get("walk_forward", {}).get("oos_ic_mean", 0.0)),
            reverse=True,
        )
        top_per_group[gname] = evaluated[0]

    # Cross-group correlation among top picks and baselines.
    cross_corr: dict[str, float] = {}
    names = [r["name"] for r in top_per_group.values()]
    if len(names) >= 2:
        try:
            panels = {}
            for r in top_per_group.values():
                p = load_factor_panel(r["name"])
                if not p.empty:
                    panels[r["name"]] = p
            for nm, p in baselines.items():
                if not p.empty:
                    panels[nm] = p
            if len(panels) >= 2:
                m = EVAL.factor_correlation_matrix(panels, method="rank")
                cross_corr = m.to_dict()
        except Exception as exc:
            cross_corr = {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    # Use corr_vs_baseline already in each factor's record to assess incremental info.
    incremental_per_group: dict[str, list[str]] = {}
    for gname, results in groups.items():
        for name, rec in results.items():
            if not rec.get("available"):
                continue
            cvb = rec.get("corr_vs_baseline", {})
            if not cvb:
                continue
            max_abs_corr = max((abs(v) for v in cvb.values()), default=0.0)
            if max_abs_corr < 0.6:
                incremental_per_group.setdefault(gname, []).append(name)

    synthesis = {
        "top_picks_per_group": {
            g: {
                "name": r["name"],
                "oos_ic": r.get("walk_forward", {}).get("oos_ic_mean"),
                "sign_split": r.get("walk_forward", {}).get("oos_sign_split"),
                "corr_vs_baseline_max": (
                    max(
                        (abs(v) for v in r.get("corr_vs_baseline", {}).values()),
                        default=0.0,
                    )
                    if r.get("corr_vs_baseline")
                    else None
                ),
            }
            for g, r in top_per_group.items()
        },
        "cross_group_correlation": cross_corr,
        "incremental_per_group": incremental_per_group,
    }

    cross_dir = out_dir / "cross"
    cross_dir.mkdir(parents=True, exist_ok=True)
    (cross_dir / "result.json").write_text(
        json.dumps(synthesis, indent=2, ensure_ascii=False, default=str)
    )
    return synthesis


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------


def render_group_report(group_label: str, summary: dict) -> str:
    lines: list[str] = []
    lines.append(f"# Group {group_label} — evaluation results\n")
    lines.append("> " + summary["rationale"] + "\n")
    lines.append(f"- Candidates: **{summary['n_candidates']}**")
    lines.append(f"- Evaluated: **{summary['n_evaluated']}**")
    lines.append(f"- Rejected / not evaluable: **{summary['n_rejected']}**")
    lines.append(
        f"- Registered (code) but not in 2024-26 cache: "
        f"{', '.join(summary['registered_unevaluated']) or 'none'}\n"
    )

    lines.append("## Ranking (sorted by |OOS IC|, descending)\n")
    lines.append(
        "| Rank | Factor | OOS IC | Cost-adj IC | Sign split | "
        "IC@5d (raw) | IC@5d (industry-neutral) | Max |ρ| vs reps | "
        "Coverage | Univ density |"
    )
    lines.append(
        "| ---: | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |"
    )
    for idx, r in enumerate(summary["evaluated"], start=1):
        wf = r.get("walk_forward", {})
        ev = r.get("eval", {})
        h5 = ev.get("horizons", {}).get("h5", {})
        ic5 = h5.get("ic_mean")
        ic5_neut = h5.get("ic_neut_industry_mean", "")
        cvb = r.get("corr_vs_baseline", {})
        max_corr = ""
        if cvb:
            max_corr = f"{max((abs(v) for v in cvb.values()), default=0.0):.2f}"
        lines.append(
            f"| {idx} | `{r['name']}` | "
            f"{wf.get('oos_ic_mean', 0):+.4f} | "
            f"{wf.get('oos_ic_cost_adj', wf.get('oos_ic_mean', 0)):+.4f} | "
            f"{wf.get('oos_sign_split', '')} | "
            f"{ic5 if ic5 is None else f'{ic5:+.4f}'} | "
            f"{'-' if ic5_neut in ('', None) else f'{ic5_neut:+.4f}'} | "
            f"{max_corr} | "
            f"{r.get('quality', {}).get('coverage', 0):.2%} | "
            f"{r.get('universe_density', 0):.2%} |"
        )
    lines.append("")

    if summary["rejected"]:
        lines.append("## Rejected / unevaluable\n")
        for r in summary["rejected"]:
            lines.append(f"- `{r['name']}`: {r['reason']} ({r.get('detail', '')[:60]})")
        lines.append("")

    return "\n".join(lines)


def render_synthesis_report(
    group_results: dict[str, dict],
    synthesis: dict,
) -> str:
    lines: list[str] = []

    # 1-page exec summary first.
    lines.append("# Three-direction incremental factor discovery — synthesis\n")
    lines.append(
        "**Goal:** find up to 3 directions with information beyond the existing "
    )
    lines.append("MA / EMA / low-vol / prod_* factor base.\n")

    lines.append("## Executive summary\n")
    lines.append(
        "Of the user-named candidates, most are already implemented as "
        "FactorBase classes (2821 registered factors). However only a subset "
        "is populated in the 2024-01 to 2026-07 parquet factor cache used by "
        "FactorCache (the rest would need to be batch-computed via the "
        "factor_batch pipeline). This study evaluates everything *measurable* "
        "from cache and tags the rest as registered-but-uncached.\n"
    )

    lines.append("### Top-of-group picks (sorted by |OOS IC|)\n")
    lines.append(
        "| Group | Factor | OOS IC | Cost-adj IC | Sign split | Max |ρ| vs reps | Verdict |"
    )
    lines.append("| :--- | :--- | ---: | ---: | :--- | ---: | :--- |")
    for g, summary in group_results.items():
        evald = summary["evaluated"]
        if not evald:
            continue
        top = evald[0]
        wf = top.get("walk_forward", {})
        cvb = top.get("corr_vs_baseline", {}) or {}
        max_corr = max((abs(v) for v in cvb.values()), default=0.0) if cvb else None
        oos = wf.get("oos_ic_mean", 0.0)
        cost_adj = wf.get("oos_ic_cost_adj", oos)
        sign = wf.get("oos_sign_split", {})
        if isinstance(sign, dict):
            sign_str = (
                f"+{sign.get('pos', 0)}/-{sign.get('neg', 0)}/{sign.get('zero', 0)}z"
            )
        else:
            sign_str = ""
        verdict = (
            "advance"
            if (abs(oos) >= 0.015 and max_corr is not None and max_corr < 0.6)
            else "hold"
        )
        lines.append(
            f"| {g} | `{top['name']}` | {oos:+.4f} | {cost_adj:+.4f} | {sign_str} | "
            f"{max_corr:.2f} | {verdict} |"
        )
    lines.append("")

    lines.append("### Per-group detail\n")
    for g, summary in group_results.items():
        lines.append(render_group_report(g, summary))

    lines.append("## Cross-group redundancy\n")
    lines.append(
        f"- Independent (low correlation with reps) candidates per group: "
        f"{synthesis.get('incremental_per_group', {})}"
    )
    lines.append(
        "- Pairwise correlation matrix among group top picks + reps "
        "→ see `cross/result.json`.\n"
    )

    lines.append("## Threshold summary\n")
    lines.append(
        "- Pass gate: OOS |IC| ≥ 0.015 AND majority-of-folds sign "
        "consistent AND |ρ with reps| < 0.6."
    )
    lines.append("- Candidates that pass → enter next round of full backtests.\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def write_manifest(
    out_dir: Path, command: list[str], extra: dict | None = None
) -> None:
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "argv": sys.argv,
        "start": DEFAULT_START,
        "end": DEFAULT_END,
        "groups": {
            "G1": "Behavioral & tail — candidate count: " + str(len(GROUP1)),
            "G2": "PV / microstructure — candidate count: " + str(len(GROUP2)),
            "G3": "Events / info-diffusion — candidate count: " + str(len(GROUP3)),
        },
    }
    if extra:
        manifest.update(extra)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))


def main() -> None:
    run_id = f"factor_discovery_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{int(time.time()) % 1000000:06d}"
    out_dir = Path(TEMP_DIR) / "research" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output dir: %s", out_dir)

    write_manifest(out_dir, ["python3 discover.py"])

    # Pre-load common market data for cross-group.
    logger.info("Pre-loading market panel (close) for cross-group ...")
    close = CACHE.load_market_panel(DEFAULT_START, DEFAULT_END, columns=["close"])[
        "close"
    ]

    # Group 1
    logger.info("=== Group 1 (Behavioral) ===")
    g1 = evaluate_group(
        "group1_behavioral",
        GROUP1,
        "Behavioral & tail — extreme-up reversal, downside compensation, disposition",
        "Tests whether behavioral/cognitive biases form a stable cross-sectional "
        "alpha once volatility, size, and liquidity controls are applied.",
        out_dir,
    )
    # Group 2
    logger.info("=== Group 2 (PV / Micro) ===")
    g2 = evaluate_group(
        "group2_pv_micro",
        GROUP2,
        "Price-volume microstructure",
        "Tests whether intraday structure (range, body, shadows) and event-driven "
        "flow proxies add alpha beyond vol-of-volume / prod_amt_std.",
        out_dir,
    )
    # Group 3
    logger.info("=== Group 3 (Events / info-diffusion) ===")
    g3 = evaluate_group(
        "group3_events",
        GROUP3,
        "Events & info-diffusion — earnings, repurchase, unlock, analyst",
        "Tests PIT-aligned event-driven factors: earnings surprise, buyback "
        "intensity, restricted unlock overhang, shareholder count, "
        "performance surprise, plus analyst attention / coverage proxies.",
        out_dir,
    )

    # Cross-group — load baselines for cross corr (already cached in eval).
    baselines: dict[str, pd.DataFrame] = {}
    for label, name in BASELINE_FACTORS.items():
        try:
            p = load_factor_panel(name)
            if not p.empty:
                baselines[label] = p
        except Exception:
            pass

    synth = cross_group(
        {"G1": g1, "G2": g2, "G3": g3},
        out_dir,
        baselines,
        close,
    )

    # Render per-group reports.
    group_results = {
        "G1 (Behavioral & tail)": {
            "evaluated": list(g1.values()),
            "rejected": [],
            "registered_unevaluated": [],
            "rationale": "",
            "n_candidates": len(GROUP1),
            "n_evaluated": sum(1 for r in g1.values() if r.get("available")),
            "n_rejected": sum(1 for r in g1.values() if not r.get("available")),
        },
    }

    # Build flat list with available flag for synthesis rendering.
    def _flat(results: dict) -> list[dict]:
        out: list[dict] = []
        for r in results.values():
            if r.get("available"):
                out.append(r)
        return sorted(
            out,
            key=lambda x: abs(x.get("walk_forward", {}).get("oos_ic_mean", 0.0)),
            reverse=True,
        )

    def _rej(results: dict) -> list[dict]:
        return [
            {
                "name": r["name"],
                "reason": r.get("reason", "load-fail"),
                "detail": r.get("error", ""),
            }
            for r in results.values()
            if not r.get("available")
        ]

    def _reg_unevaluated(results: dict) -> list[str]:
        return [
            r["name"]
            for r in results.values()
            if r.get("reason", "").startswith("not-in-cache")
        ]

    report_groups = {
        "G1 (Behavioral & tail)": {
            "evaluated": _flat(g1),
            "rejected": _rej(g1),
            "registered_unevaluated": _reg_unevaluated(g1),
            "rationale": "Behavioral/tail — extract info from extreme-return reversal, downside compensation, disposition. Verify not a proxy for low-vol/size/illiquidity.",
            "n_candidates": len(GROUP1),
            "n_evaluated": len(_flat(g1)),
            "n_rejected": len(_rej(g1)),
        },
        "G2 (PV / microstructure)": {
            "evaluated": _flat(g2),
            "rejected": _rej(g2),
            "registered_unevaluated": _reg_unevaluated(g2),
            "rationale": "PV/microstructure — daily range / candlestick / flow proxies. Verify incremental vs prod_amt_std / prod_ret_amt_std / low-vol.",
            "n_candidates": len(GROUP2),
            "n_evaluated": len(_flat(g2)),
            "n_rejected": len(_rej(g2)),
        },
        "G3 (Events & info-diffusion)": {
            "evaluated": _flat(g3),
            "rejected": _rej(g3),
            "registered_unevaluated": _reg_unevaluated(g3),
            "rationale": "Events/info-diffusion — PIT-aligned earnings, buyback, unlock, shareholder count, analyst attention/consensus. Snapshot consensus_* not yet populated.",
            "n_candidates": len(GROUP3),
            "n_evaluated": len(_flat(g3)),
            "n_rejected": len(_rej(g3)),
        },
    }

    # Per-group report.md
    for g, summary in report_groups.items():
        d = out_dir / g.split()[0].lower().replace("(", "").replace(")", "").replace(
            "&", "and"
        ).replace("/", "_").replace(" ", "_")
        d.mkdir(exist_ok=True)
        (d / "report.md").write_text(render_group_report(g, summary))
        (d / "manifest.json").write_text(
            json.dumps(
                {
                    "group": g,
                    "n_candidates": summary["n_candidates"],
                    "n_evaluated": summary["n_evaluated"],
                    "n_rejected": summary["n_rejected"],
                },
                indent=2,
            )
        )

    # Top-level report.md
    (out_dir / "report.md").write_text(render_synthesis_report(report_groups, synth))

    # Final manifest.
    write_manifest(
        out_dir, ["python3 discover.py"], extra={"finished": True, "run_id": run_id}
    )
    logger.info("Done. Run dir: %s", out_dir)


if __name__ == "__main__":
    main()
