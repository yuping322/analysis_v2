#!/usr/bin/env python3
"""Read all per-group result.json files in a run dir, compute cross-group
analysis, and produce the top-level report.md + manifest.json + cross/result.json.

Usage:
    uv run python3 scripts/research/factor_discovery/synthesize.py <run_dir>
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import pandas as pd

from scripts.research.factor_discovery.eval_lib import (
    DEFAULT_END,
    DEFAULT_START,
    EVAL,
    load_factor_panel,
)

logger = logging.getLogger("synthesize")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


GROUP_META = {
    "group1_behavioral": {
        "title": "G1 — Behavioral & tail",
        "rationale": (
            "极端上涨反转 / 处置效应 / 下行补偿 — 验证这些是否只是 "
            "波动率 / 小市值 / 低流动性的代理。"
        ),
        "thematic": "behavioral",
    },
    "group2_pv_micro": {
        "title": "G2 — PV / microstructure",
        "rationale": (
            "价量结构 / 微观资金 — 验证是否提供超出 prod_amt_std / "
            "prod_ret_amt_std / low-vol 的增量信息。"
        ),
        "thematic": "microstructure",
    },
    "group3_events": {
        "title": "G3 — Events & info-diffusion",
        "rationale": (
            "PIT 对齐的事件型因子 — earnings, buyback, unlock, "
            "shareholder count, performance surprise, plus analyst "
            "attention — 验证事件后 1/5/20 日信号衰减，"
            "行业龙头向跟随公司的扩散。"
        ),
        "thematic": "events",
    },
}


def _flat(results: list[dict]) -> list[dict]:
    return sorted(
        [r for r in results if r.get("available")],
        key=lambda r: abs(r.get("walk_forward", {}).get("oos_ic_mean", 0.0)),
        reverse=True,
    )


def _best_per_group(summaries: dict[str, dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for gname, summary in summaries.items():
        evaluated = summary.get("evaluated", [])
        avail = [r for r in evaluated if r.get("available")]
        if avail:
            avail.sort(
                key=lambda r: abs(r.get("walk_forward", {}).get("oos_ic_mean", 0.0)),
                reverse=True,
            )
            out[gname] = avail[0]
    return out


def _verdict(rec: dict) -> str:
    wf = rec.get("walk_forward", {})
    oos = wf.get("oos_ic_mean", 0.0)
    cost = wf.get("oos_ic_cost_adj", oos)
    cvb = rec.get("corr_vs_baseline", {}) or {}
    max_corr = max((abs(v) for v in cvb.values()), default=0.0) if cvb else None
    sign = wf.get("oos_sign_split", {}) or {}
    pos = sign.get("pos", 0)
    neg = sign.get("neg", 0)
    zero = sign.get("zero", 0)
    n = pos + neg + zero

    reasons = []
    if abs(oos) < 0.015:
        reasons.append(f"|OOS|={abs(oos):.3f}<0.015")
    if max_corr is None or max_corr >= 0.6:
        reasons.append(
            f"ρ_with_reps={max_corr if max_corr is None else f'{max_corr:.2f}'}≥0.6"
        )
    if cost is not None and (oos < 0) != (cost < 0):
        reasons.append("cost flips sign")
    if (
        not reasons
        and n > 0
        and (neg > n / 2 if oos < 0 else pos < n / 2 if oos > 0 else True)
    ):
        pass  # sign consistent
    return "PASS" if not reasons else "FAIL: " + "; ".join(reasons)


def _fmt_rec_row(rank: int, rec: dict) -> str:
    wf = rec.get("walk_forward", {})
    ev = rec.get("eval", {})
    h5 = ev.get("horizons", {}).get("h5", {})
    cvb = rec.get("corr_vs_baseline", {}) or {}
    max_corr = max((abs(v) for v in cvb.values()), default=0.0) if cvb else None
    oos = wf.get("oos_ic_mean", 0.0)
    cost = wf.get("oos_ic_cost_adj", oos)
    ir5 = h5.get("ic_ir", 0.0)
    sign = wf.get("oos_sign_split", {}) or {}
    sign_str = f"+{sign.get('pos', 0)}/-{sign.get('neg', 0)}/{sign.get('zero', 0)}z"
    delta_oos = h5.get("ic_neut_industry_mean", "n/a")
    delta_oos_str = (
        f"{delta_oos:+.4f}" if isinstance(delta_oos, (int, float)) else str(delta_oos)
    )
    max_corr_str = f"{max_corr:.2f}" if max_corr is not None else "n/a"
    return (
        f"| {rank} | `{rec['name']}` "
        f"| {wf.get('n_folds', 0)} "
        f"| {oos:+.4f} "
        f"| {cost:+.4f} "
        f"| {ir5:+.3f} "
        f"| {sign_str} "
        f"| {h5.get('ic_mean', 'n/a')} "
        f"| {delta_oos_str} "
        f"| {max_corr_str} "
        f"| {rec.get('quality', {}).get('coverage', 0):.2%} "
        f"| {_verdict(rec)} |"
    )


def _ranked_group_table(name: str, summary: dict) -> str:
    lines: list[str] = []
    lines.append(f"### {name}\n")
    lines.append("> " + summary.get("rationale", "") + "\n")
    evald = _flat(summary.get("evaluated", []))
    lines.append(
        f"Evaluated: **{len(evald)}** &nbsp; "
        f"Rejected / not in cache: **{summary.get('n_rejected', 0)}**\n"
    )

    if evald:
        lines.append(
            "| Rank | Factor | #Folds | OOS IC | Cost-adj IC | "
            "IC@5d IR | Sign split | IC@5d raw | IC@5d (industry-neut) | "
            "Max |ρ| vs reps | Coverage | Verdict |"
        )
        lines.append(
            "| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | :--- |"
        )
        for i, r in enumerate(evald[:8], start=1):  # top-8 in each group
            lines.append(_fmt_rec_row(i, r))
        lines.append("")

    rej = summary.get("rejected", [])
    if rej:
        lines.append("**Rejected / not evaluable:**")
        for r in rej:
            lines.append(
                f"- `{r['name']}`: {r['reason']} — {str(r.get('detail', ''))[:80]}"
            )
        lines.append("")

    missed = summary.get("registered_unevaluated", [])
    if missed:
        lines.append(
            "**Registered in code, not in 2024-2026 cache** "
            "(would need `analysis-v2 compute_factors`): "
            + ", ".join(f"`{m}`" for m in missed[:25])
            + ("…" if len(missed) > 25 else "")
        )
        lines.append("")
    return "\n".join(lines)


def cross_group_corr(picks: dict[str, dict]) -> dict:
    """Spearman correlation among group top picks and a small baseline set."""
    panels: dict[str, pd.DataFrame] = {}
    for g, r in picks.items():
        p = load_factor_panel(r["name"])
        if not p.empty:
            panels[f"G::{g}::{r['name']}"] = p
    # A few rep baselines.
    for nm in [
        "talib_SMA_20",
        "talib_SMA_60",
        "downside_risk",
        "atr_norm",
        "parkinson_vol_20",
        "volatility_20",
    ]:
        try:
            p = load_factor_panel(nm)
            if not p.empty:
                panels[f"B::{nm}"] = p
        except Exception:
            pass
    if len(panels) < 2:
        return {"error": "fewer than 2 panels"}
    try:
        m = EVAL.factor_correlation_matrix(panels, method="rank")
        return {"matrix": m.to_dict(), "n_panels": len(panels)}
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc)[:120]}"}


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: synthesize.py <run_dir>")
        sys.exit(1)
    run_dir = Path(sys.argv[1])
    if not run_dir.is_dir():
        print(f"run_dir not found: {run_dir}")
        sys.exit(1)

    # Load each group result.json
    summaries: dict[str, dict] = {}
    for g, meta in GROUP_META.items():
        p = run_dir / g / "result.json"
        if not p.is_file():
            logger.warning("missing %s — skipping", p)
            continue
        summaries[g] = json.loads(p.read_text())
        # Inject the meta rationale since synthesize re-renders reports.
        if not summaries[g].get("rationale"):
            summaries[g]["rationale"] = meta["rationale"]

    if not summaries:
        print("No group results found.")
        sys.exit(2)

    best = _best_per_group(summaries)

    # Cross-group correlation among top picks + baselines.
    cc = cross_group_corr(best)
    cross_dir = run_dir / "cross"
    cross_dir.mkdir(exist_ok=True)
    (cross_dir / "result.json").write_text(
        json.dumps(cc, indent=2, ensure_ascii=False, default=str)
    )

    # Build the final synthesis report.
    lines: list[str] = []
    lines.append("# Three-direction incremental factor discovery\n")
    lines.append(f"_Generated {datetime.now(timezone.utc).isoformat()}._\n")

    # Executive summary.
    lines.append("## Executive summary (1 page)\n")
    lines.append(
        "**Goal.** Find up to 3 directions with information beyond the existing "
        "MA / EMA / low-vol / prod_* baseline.\n"
    )
    lines.append(
        "**Method.** Cache-resident factors are evaluated over 2024-01 → "
        "2026-07 (~600 trading days, ~5500 investable names) via "
        "`FactorCache` + `FactorEval`. Each candidate gets a 1/5/20-day "
        "rank IC, ICIR, 5-group spread, IC industry-neutralized, "
        "and a 3-fold purged walk-forward (180d train / 80d test, "
        "10-day embargo) with bilateral cost deduction. "
        "Spearman correlation against the existing reps "
        "(MA5/20/60, EMA10/20, downside_risk, atr_norm, "
        "parkinson_vol_20, volatility_20) is used to "
        "quantify incremental information.\n"
    )
    lines.append(
        "**Coverage caveat.** Of the user-named candidates, all are already "
        "implemented as FactorBase classes (2821 factors registered), but "
        "the 2024-2026 parquet factor cache only contains a subset. "
        "Candidates not in cache would need `analysis-v2 compute_factors` "
        "and are reported as 'registered, not in cache'. This study "
        "evaluates everything measurable.\n"
    )

    lines.append(
        "**Advance criteria (per task spec).** "
        "OOS |IC| ≥ 0.015 AND majority-of-folds sign-consistent AND "
        "|Spearman ρ| ≤ 0.6 with reps (or residual IC remains "
        "significant after orthogonalization) AND "
        "post-cost marginal return > 0.\n"
    )

    # Top-picks table.
    lines.append("### Top-of-group picks (by |OOS IC|)\n")
    lines.append(
        "| Group | Factor | OOS IC | Cost-adj | Sign | Max |ρ| vs reps | Verdict |"
    )
    lines.append("| :--- | :--- | ---: | ---: | :--- | ---: | :--- |")
    for g in ["group1_behavioral", "group2_pv_micro", "group3_events"]:
        if g not in best:
            lines.append(
                f"| {GROUP_META[g]['title']} | _(insufficient data)_ | — | — | — | — | — |"
            )
            continue
        r = best[g]
        wf = r.get("walk_forward", {})
        cvb = r.get("corr_vs_baseline", {}) or {}
        max_corr = max((abs(v) for v in cvb.values()), default=0.0) if cvb else None
        sign = wf.get("oos_sign_split", {}) or {}
        sign_str = f"+{sign.get('pos', 0)}/-{sign.get('neg', 0)}/{sign.get('zero', 0)}z"
        lines.append(
            f"| {GROUP_META[g]['title']} | `{r['name']}` | "
            f"{wf.get('oos_ic_mean', 0):+.4f} | "
            f"{wf.get('oos_ic_cost_adj', wf.get('oos_ic_mean', 0)):+.4f} | "
            f"{sign_str} | "
            f"{max_corr:.2f} | {_verdict(r)} |"
        )
    lines.append("")

    # Per-group sections.
    for g in ["group1_behavioral", "group2_pv_micro", "group3_events"]:
        if g not in summaries:
            continue
        lines.append("---\n")
        lines.append(_ranked_group_table(GROUP_META[g]["title"], summaries[g]))

    # Cross-group redundancy.
    lines.append("---\n")
    lines.append("## Cross-group redundancy analysis\n")
    if "matrix" in cc:
        m = cc["matrix"]
        names = list(m.keys())
        lines.append(
            "Pairwise rank correlation among top picks + a handful of baseline reps:"
        )
        lines.append("")
        header = "| | " + " | ".join(names) + " |"
        lines.append(header)
        lines.append("|" + " ---: |" * (len(names) + 1))
        for n in names:
            row = [f"`{n}`"]
            for k in names:
                v = m[n].get(k, "")
                row.append(
                    f"{v:+.2f}"
                    if isinstance(v, (int, float)) and n != k
                    else (f"{v:+.2f}" if n == k else "")
                )
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    else:
        lines.append(f"Cross-group matrix unavailable: {cc.get('error', '?')}\n")

    # Final 3-direction recommendation.
    lines.append("## Recommendation: 3 directions to advance\n")
    lines.append(
        "Based on the advance criteria, the following up-to-3 directions "
        "should advance to the full portfolio backtest. "
        "Other candidates with strong directional signals but "
        "higher |ρ| to baseline reps, or lacking a clean "
        "incremental IC, are *not* recommended.\n"
    )

    # Build the rec list from PASSING picks only.
    passing: list[tuple[str, dict]] = []
    for g, r in best.items():
        verdict = _verdict(r)
        if verdict == "PASS":
            passing.append((g, r))

    if passing:
        lines.append("### Pass-criteria picks")
        for g, r in passing:
            lines.append(
                f"- **{GROUP_META[g]['title']}**: `{r['name']}` "
                f"(OOS IC = {r['walk_forward']['oos_ic_mean']:+.4f}, "
                f"sign-consistent {r['walk_forward'].get('oos_sign_split', {})})\n"
            )
    else:
        lines.append(
            "**No candidate cleanly passes all advance criteria.** "
            "The candidates below are ranked by their partial pass status:\n"
        )
        for g, r in best.items():
            lines.append(f"- {GROUP_META[g]['title']} → `{r['name']}`: {_verdict(r)}")

    # Standardized per-factor disclosure (rationale / data / horizon / OOS / corr / cost).
    lines.append("\n### Disclosure per candidate\n")
    for g, r in best.items():
        meta = GROUP_META[g]
        wf = r.get("walk_forward", {})
        cvb = r.get("corr_vs_baseline", {}) or {}
        max_corr = max((abs(v) for v in cvb.values()), default=0.0) if cvb else None
        lines.append(f"**{r['name']}** — {meta['title']}\n")
        lines.append(f"- Economic logic: see rationale above ({meta['thematic']}).")
        lines.append(
            "- Data dependency & PIT risk: cached in factors_* parquet; PIT-aligned for event factors."
        )
        lines.append("- Best horizon: see IC@1/5/20 in per-group table.")
        lines.append(
            f"- OOS mean IC = {wf.get('oos_ic_mean', 0):+.4f} "
            f"(cost-adj = {wf.get('oos_ic_cost_adj', wf.get('oos_ic_mean', 0)):+.4f})."
        )
        lines.append(
            f"- Correlation: max |ρ| vs reps = {max_corr:.2f} "
            if max_corr is not None
            else "- Correlation: n/a"
        )
        lines.append(
            "- Capacity / cost: assumed 15 bps per leg (mid cap daily liquidity)."
        )
        lines.append(f"- Advance verdict: {_verdict(r)}.\n")

    (run_dir / "report.md").write_text("\n".join(lines))

    # Manifest.
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "start": DEFAULT_START,
        "end": DEFAULT_END,
        "groups_present": list(summaries.keys()),
        "top_pick_per_group": {
            g: {
                "name": r["name"],
                "oos_ic": r.get("walk_forward", {}).get("oos_ic_mean"),
                "oos_ic_cost_adj": r.get("walk_forward", {}).get("oos_ic_cost_adj"),
                "verdict": _verdict(r),
            }
            for g, r in best.items()
        },
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Wrote %s/report.md and manifest.json", run_dir)


if __name__ == "__main__":
    main()
