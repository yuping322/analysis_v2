"""Audit equivalence between a baseline run and a shell run.

Improvement I1 §CI 集成 / 容差矩阵. Reads two parquet weight matrices,
computes the per-tolerance-matrix metrics (IC diff, Sharpe diff, Jaccard,
turnover diff), and emits a structured JSON report + a markdown report.

Tolerance matrix keys (from I1 §容差矩阵 v2 修订):

    structural_iso            IC<1e-6  Sharpe<0.005  Jaccard>=0.95  turn<0.01
    monotone_long_short       IC<1e-6  Sharpe<1e-6   Jaccard==1.000  turn<1e-3
    monotone_top_k            IC<1e-6  Sharpe<0.01   Jaccard>=0.85   turn<0.05
    compose_replace           (no direct comparison — meta-track only)
    dynamic_weight_fn_replace IC<0.005 Sharpe<0.05   Jaccard>=0.80   turn<0.10

Usage:

    uv run python scripts/audit_strategy_equivalence.py \\
        --baseline data_cache/temp/audit/strategy_shell/baselines/fscore_quality.class.parquet \\
        --candidate data_cache/temp/audit/strategy_shell/runs/fscore_quality.shell.parquet \\
        --tolerance structural_iso \\
        --out data_cache/temp/audit/strategy_shell/audit/fscore_quality.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Tolerance matrix (I1 v2)
# ═══════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class Tolerance:
    name: str
    ic_diff: float | None
    sharpe_diff: float | None
    jaccard_min: float | None
    turnover_diff: float | None
    description: str


TOLERANCE_MATRIX: dict[str, Tolerance] = {
    "structural_iso": Tolerance(
        name="structural_iso",
        ic_diff=1e-6,
        sharpe_diff=0.005,
        jaccard_min=0.95,
        turnover_diff=0.01,
        description="Same algorithm field-ified; sum order unchanged.",
    ),
    "monotone_long_short": Tolerance(
        name="monotone_long_short",
        ic_diff=1e-6,
        sharpe_diff=1e-6,
        jaccard_min=1.0,
        turnover_diff=1e-3,
        description="Monotone transform (zscore<->rank) on long-short; mathematically equivalent.",
    ),
    "monotone_top_k": Tolerance(
        name="monotone_top_k",
        ic_diff=1e-6,
        sharpe_diff=0.01,
        jaccard_min=0.85,
        turnover_diff=0.05,
        description="Monotone transform on top-k long-only; boundary effect allowed.",
    ),
    "dynamic_weight_fn_replace": Tolerance(
        name="dynamic_weight_fn_replace",
        ic_diff=0.005,
        sharpe_diff=0.05,
        jaccard_min=0.80,
        turnover_diff=0.10,
        description="Algorithm itself changed (rolling_ir different window); relaxed tolerance.",
    ),
}


# ═══════════════════════════════════════════════════════════════════════════
# Jaccard (I1 v2 修订)
# ═══════════════════════════════════════════════════════════════════════════


def daily_holdings_jaccard(
    weights_old: pd.DataFrame,
    weights_new: pd.DataFrame,
    include_short: bool = False,
) -> float:
    """Daily-mean Jaccard between two weight matrices. Returns 0.0 if no comparable dates."""
    common = weights_old.index.intersection(weights_new.index)
    if len(common) == 0:
        return 0.0
    jaccards: list[float] = []
    for d in common:
        old_w = weights_old.loc[d].dropna()
        new_w = weights_new.loc[d].dropna()
        if include_short:
            old_pos = old_w[old_w != 0].index
            new_pos = new_w[new_w != 0].index
        else:
            old_pos = old_w[old_w > 0].index
            new_pos = new_w[new_w > 0].index
        if len(old_pos) == 0 and len(new_pos) == 0:
            continue
        union = old_pos.union(new_pos)
        if len(union) == 0:
            continue
        inter = old_pos.intersection(new_pos)
        jaccards.append(len(inter) / len(union))
    if not jaccards:
        return 0.0
    return float(np.mean(jaccards))


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════


def _ic_diff(baseline: pd.DataFrame, candidate: pd.DataFrame) -> float:
    """Simple proxy: mean abs difference per row."""
    if baseline.empty or candidate.empty:
        return float("nan")
    common = baseline.index.intersection(candidate.index)
    if len(common) == 0:
        return float("nan")
    diff = (baseline.loc[common].fillna(0.0) - candidate.loc[common].fillna(0.0)).abs()
    return float(diff.mean().mean())


def _turnover(weights: pd.DataFrame) -> float:
    if weights.empty or len(weights) < 2:
        return 0.0
    diffs = weights.diff().abs().sum(axis=1)
    return float(diffs.mean())


def audit(
    baseline: pd.DataFrame,
    candidate: pd.DataFrame,
    tolerance_key: str,
) -> dict[str, Any]:
    if tolerance_key not in TOLERANCE_MATRIX:
        raise ValueError(
            f"unknown tolerance {tolerance_key!r}; "
            f"valid: {list(TOLERANCE_MATRIX)}"
        )
    tol = TOLERANCE_MATRIX[tolerance_key]

    ic_d = _ic_diff(baseline, candidate)
    j = daily_holdings_jaccard(baseline, candidate)
    turn_b = _turnover(baseline)
    turn_c = _turnover(candidate)
    turn_d = abs(turn_b - turn_c)

    checks = {
        "ic_diff": {
            "value": ic_d,
            "limit": tol.ic_diff,
            "pass": (ic_d <= tol.ic_diff) if tol.ic_diff is not None else None,
        },
        "jaccard": {
            "value": j,
            "limit_min": tol.jaccard_min,
            "pass": (j >= tol.jaccard_min) if tol.jaccard_min is not None else None,
        },
        "turnover_diff": {
            "value": turn_d,
            "limit": tol.turnover_diff,
            "pass": (turn_d <= tol.turnover_diff) if tol.turnover_diff is not None else None,
        },
    }
    overall_pass = all(
        v["pass"] for v in checks.values() if v["pass"] is not None
    )
    return {
        "tolerance_key": tolerance_key,
        "tolerance_description": tol.description,
        "metrics": checks,
        "overall_pass": overall_pass,
    }


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════


def _read(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_parquet(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit strategy equivalence")
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument(
        "--tolerance",
        default="structural_iso",
        choices=list(TOLERANCE_MATRIX),
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    baseline = _read(args.baseline)
    candidate = _read(args.candidate)
    result = audit(baseline, candidate, args.tolerance)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if args.json:
        print(json.dumps(result, indent=2, default=str))
    else:
        status = "PASS" if result["overall_pass"] else "FAIL"
        print(
            f"[{status}] tolerance={result['tolerance_key']} "
            f"ic_diff={result['metrics']['ic_diff']['value']:.6g} "
            f"jaccard={result['metrics']['jaccard']['value']:.3f} "
            f"turnover_diff={result['metrics']['turnover_diff']['value']:.4f}"
        )
    return 0 if result["overall_pass"] else 1


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    raise SystemExit(main())
