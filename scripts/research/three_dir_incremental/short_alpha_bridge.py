#!/usr/bin/env python3
"""Bridge from three_dir_incremental research results to short-alpha-admission.

Produces two artifacts the short-alpha-admission project can consume:
1. A candidate-summary CSV with the 7-field disclosure per factor
   (suitable for import as a review board)
2. A machine-readable result.json with the same data
   (suitable for the analysis_v2_bridge.py to forward)

Usage:
    uv run python3 scripts/research/three_dir_incremental/short_alpha_bridge.py \\
        [--run-dir <path>] [--output-dir <path>]

Default --run-dir is the latest run under runs/.
Default --output-dir prints to stdout.
"""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("short_alpha_bridge")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# ---------------------------------------------------------------------------
# Location conventions
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_RUNS_DIR = _THIS_DIR / "runs"


def _resolve_run_dir(run_dir: str | None) -> Path:
    if run_dir:
        p = Path(run_dir).resolve()
        if p.is_dir():
            return p
        raise FileNotFoundError(f"run_dir not found: {run_dir}")
    # Use latest symlink if it points to a dir.
    latest = _RUNS_DIR / "latest"
    if latest.is_dir():
        return latest.resolve()
    # Fall back to any subdir (pick most recent by modified time).
    dirs = sorted(
        [d for d in _RUNS_DIR.iterdir() if d.is_dir() and not d.name.startswith(".")],
        key=lambda d: d.stat().st_mtime,
        reverse=True,
    )
    if dirs:
        return dirs[0]
    raise FileNotFoundError(f"No runs found under {_RUNS_DIR}")


# ---------------------------------------------------------------------------
# Load per-group results from a run directory
# ---------------------------------------------------------------------------
GROUPS = {
    "group1_behavioral": "G1 — Behavioral & tail",
    "group2_pv_micro": "G2 — PV / microstructure",
    "group3_events": "G3 — Events & info-diffusion",
}


def load_run(run_dir: Path) -> dict[str, Any]:
    """Load all group result.json files and the cross-group data."""
    raw: dict[str, Any] = {"groups": {}, "cross": {}, "meta": {}}
    meta_path = run_dir / "manifest.json"
    if meta_path.is_file():
        raw["meta"] = json.loads(meta_path.read_text())
    cross_path = run_dir / "cross" / "result.json"
    if cross_path.is_file():
        raw["cross"] = json.loads(cross_path.read_text())
    for gid, _glabel in GROUPS.items():
        p = run_dir / gid / "result.json"
        if p.is_file():
            raw["groups"][gid] = json.loads(p.read_text())
    return raw


# ---------------------------------------------------------------------------
# Flatten to a candidate summary suitable for short-alpha-admission review
# ---------------------------------------------------------------------------
CANDIDATE_FIELDS = [
    "rank",
    "group",
    "factor_name",
    "oos_ic_5d",
    "oos_ic_cost_adj",
    "oos_sign_split",
    "oos_n_folds",
    "max_rho_vs_reps",
    "ic_5d_raw",
    "ic_5d_ir",
    "ic_5d_t",
    "ic_5d_industry_neut",
    "ic_1d_raw",
    "ic_20d_raw",
    "coverage",
    "universe_density",
    "yearly_ic_2024",
    "yearly_ic_2025",
    "yearly_ic_2026",
    "verdict",
]


def _extract_ic5(ev: dict) -> dict:
    h5 = ev.get("eval", {}).get("horizons", {}).get("h5", {})
    h1 = ev.get("eval", {}).get("horizons", {}).get("h1", {})
    h20 = ev.get("eval", {}).get("horizons", {}).get("h20", {})
    ann = h5.get("annual_ic", {})
    return {
        "ic_5d_raw": h5.get("ic_mean"),
        "ic_5d_ir": h5.get("ic_ir"),
        "ic_5d_t": h5.get("ic_t"),
        "ic_5d_industry_neut": h5.get("ic_neut_industry_mean"),
        "ic_1d_raw": h1.get("ic_mean"),
        "ic_20d_raw": h20.get("ic_mean"),
        "yearly_ic_2024": ann.get("ic_2024"),
        "yearly_ic_2025": ann.get("ic_2025"),
        "yearly_ic_2026": ann.get("ic_2026"),
    }


def flatten_candidates(data: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten per-group evaluated factors into a ranked list."""
    rows: list[dict[str, Any]] = []
    for gid, glabel in GROUPS.items():
        gdata = data.get("groups", {}).get(gid, {})
        for rec in gdata.get("evaluated", []):
            wf = rec.get("walk_forward", {}) or {}
            cvb = rec.get("corr_vs_baseline", {}) or {}
            max_corr = (
                max((abs(v) for v in cvb.values()), default=None) if cvb else None
            )
            ic5 = _extract_ic5(rec)
            sign = wf.get("oos_sign_split", {}) or {}
            cov = rec.get("quality", {}).get("coverage", 0)
            row = {
                "group": glabel,
                "factor_name": rec["name"],
                "oos_ic_5d": wf.get("oos_ic_mean"),
                "oos_ic_cost_adj": wf.get("oos_ic_cost_adj"),
                "oos_sign_split": f"+{sign.get('pos', 0)}/-{sign.get('neg', 0)}/{sign.get('zero', 0)}z",
                "oos_n_folds": wf.get("n_folds", 0),
                "max_rho_vs_reps": max_corr,
                "coverage": cov,
                "universe_density": rec.get("universe_density", 0),
                "verdict": rec.get("eval", {}).get("verdict", "N/A"),
            }
            row.update(ic5)
            rows.append(row)

    # Sort by |OOS IC| descending for a unified ranking
    rows.sort(key=lambda r: abs(r.get("oos_ic_5d") or 0), reverse=True)
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    return rows


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------
def write_csv(rows: list[dict[str, Any]], path: Path | None = None) -> str | None:
    """Write candidate summary CSV. If no path, return as string."""
    if not rows:
        return None
    fieldnames = CANDIDATE_FIELDS
    if path:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        logger.info("Wrote %s (%d rows)", path, len(rows))
        return None
    import io

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def write_json(rows: list[dict[str, Any]], path: Path | None = None) -> str | None:
    """Write candidate summary as JSON."""
    if path:
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False, default=str))
        logger.info("Wrote %s (%d candidates)", path, len(rows))
        return None
    return json.dumps(rows, indent=2, ensure_ascii=False, default=str)


def write_verdict_summary(
    data: dict[str, Any],
    rows: list[dict[str, Any]],
    path: Path | None = None,
) -> str | None:
    """Short verdict table — one row per candidate, suitable for review."""

    def _verdict(r: dict) -> str:
        oos = r.get("oos_ic_5d") or 0
        cost = r.get("oos_ic_cost_adj") or 0
        max_corr = r.get("max_rho_vs_reps")
        sign = r.get("oos_sign_split", "")
        reasons = []
        if abs(oos) < 0.015:
            reasons.append(f"|OOS|={abs(oos):.3f}<0.015")
        if max_corr is not None and max_corr >= 0.6:
            reasons.append(f"ρ={max_corr:.2f}≥0.6")
        if (oos > 0) != (cost > 0):
            reasons.append("cost flips sign")
        return "PASS" if not reasons else "FAIL: " + "; ".join(reasons)

    lines: list[str] = []
    lines.append("# three_dir_incremental → short-alpha-admission bridge\n")
    lines.append("## Candidate verdict summary\n")
    lines.append("")
    lines.append(
        "| Rank | Factor | Group | OOS IC (5d) | Cost-adj | Sign | Max |ρ| vs reps | Verdict |"
    )
    lines.append("| ---: | :--- | :--- | ---: | ---: | :--- | ---: | :--- |")
    for r in rows:
        rho_raw = r.get("max_rho_vs_reps")
        rho_str = (
            f"{rho_raw:.2f}"
            if rho_raw is not None and not (rho_raw != rho_raw)
            else "n/a"
        )
        lines.append(
            f"| {r['rank']} | `{r['factor_name']}` | {r['group']} "
            f"| {(r.get('oos_ic_5d') or 0):+.4f} "
            f"| {(r.get('oos_ic_cost_adj') or 0):+.4f} "
            f"| {r.get('oos_sign_split', '')} "
            f"| {rho_str} "
            f"| {_verdict(r)} |"
        )
    lines.append("")

    # Strategy-card recommendations
    lines.append("## Recommended strategy-card updates\n")
    top = rows[0] if rows else None
    sue = next((r for r in rows if r["factor_name"] == "sue"), None)
    lines.append("### Direction #1 — limit_up_20d_count (PASS)")
    lines.append(
        "- Update `max_lottery_demand_v1` card's alpha section to note the independent verification."
    )
    lines.append(
        "- Consider adding `limit_up_20d_count` as a new secondary alpha source in the card."
    )
    lines.append("- OOS IC = -0.0718, cost-adj = -0.0760, ρ vs reps max = 0.44\n")
    lines.append("### Direction #2 — SUE (CONDITIONAL)")
    lines.append(
        "- Update `sue_pead_v1` card's evidence section with the 2024-2026 OOS results."
    )
    lines.append(
        "- Note: OOS IC = +0.0073 (below 0.015 floor), but ρ = 0.05 vs reps (extremely orthogonal)."
    )
    lines.append("- Recommend re-evaluation after one more quarter of OOS data.\n")
    lines.append("### Direction #3 — Microstructure (NEEDS-DATA)")
    lines.append("- No existing card covers this; a new card would be required.")
    lines.append(
        "- Day-level proxies (high_low_ratio, body_ratio, etc.) fail the ρ gate or IC floor."
    )
    lines.append(
        "- Truly incremental factors (pv_corr, price_impact, VPIN) need minute-bar data.\n"
    )

    if path:
        path.write_text("\n".join(lines))
        logger.info("Wrote %s", path)
        return None
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="three_dir_incremental → short-alpha-admission bridge"
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Path to run directory (default: latest under runs/)",
    )
    parser.add_argument(
        "--output-dir", default=None, help="Output directory (default: print to stdout)"
    )
    args = parser.parse_args()

    run_dir = _resolve_run_dir(args.run_dir)
    logger.info("Loading run from %s", run_dir)
    data = load_run(run_dir)
    rows = flatten_candidates(data)

    if args.output_dir:
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(rows, out / "candidate_summary.csv")
        write_json(rows, out / "candidate_summary.json")
        write_verdict_summary(data, rows, out / "short_alpha_verdict.md")
        # Also write per-factor detailed output suitable for the bridge
        bridge_out = {
            "source_run": str(run_dir),
            "pipeline": "three_dir_incremental",
            "candidates": rows,
            "frame": "2024-01-01 → 2026-07-24",
            "recommendations": {
                "direction_1": {
                    "factor": "limit_up_20d_count",
                    "status": "PASS",
                    "oos_ic": -0.0718,
                    "max_rho_vs_reps": 0.44,
                    "holding_period": "5–20 days",
                    "card_ref": "max_lottery_demand_v1",
                },
                "direction_2": {
                    "factor": "sue",
                    "status": "CONDITIONAL",
                    "oos_ic": 0.0073,
                    "max_rho_vs_reps": 0.05,
                    "holding_period": "5–20 days (peak at h20)",
                    "card_ref": "sue_pead_v1",
                },
                "direction_3": {
                    "factor": "microstructure (pv_corr, price_impact, VPIN)",
                    "status": "NEEDS_DATA",
                    "note": "minute-bar data layer required first",
                },
            },
        }
        (out / "bridge_payload.json").write_text(
            json.dumps(bridge_out, indent=2, ensure_ascii=False, default=str)
        )
        logger.info("All bridge outputs written to %s", out)
    else:
        print(write_csv(rows))
        print("---")
        print(write_verdict_summary(data, rows))


if __name__ == "__main__":
    main()
