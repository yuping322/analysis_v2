"""P3 v1.1 sweep - test the 4 known deviation causes from v1.0.

Per docs/research/cascade_lr_v1_1_20260724.md, this runs 7 variants and
emits a comparison table; if any variant beats v1.0 on the 3 judgment
metrics (test AUC > 0.5, gap < 0.2, train AUC drop < 0.05) it freezes
as v1.1.

Outputs:
    data_cache/temp/evaluation/regime_gate_ammo/<run_id>/p3_v1_1_sweep.json
    data_cache/temp/evaluation/regime_gate_ammo/<run_id>/p3_v1_1_sweep_report.md

Optionally (if a variant wins):
    data_cache/calibration/cascade_lr_v1.1.json
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    CALIBRATION_DIR,
    DEFAULT_END,
    DEFAULT_START,
    Manifest,
    ensure_run_dir,
    git_sha,
    make_run_id,
    write_json,
    write_text,
)
from p3_cascade_lr import build_features

logger = logging.getLogger(__name__)


@dataclass
class VariantResult:
    name: str
    penalty: str
    C: float
    target_horizon: int
    train_end: str
    solver: str
    lever: str
    n_features_active: int
    n_train: int
    n_test: int
    train_auc: float
    test_auc: float
    train_test_gap: float
    passed_primary: bool
    passed_secondary: bool
    passed_guardrail: bool
    overall_pass: bool
    notes: str = ""


def _make_target(feats: pd.DataFrame, horizon: int) -> pd.Series:
    """Forward binary target: 1 if forward N-day cum return > 0, NaN at tail."""
    csi = feats["csi1000_ret_5d"] / 5.0  # per-day rate from 5d cumret
    fwd = csi.rolling(horizon).sum().shift(-horizon)
    return (fwd > 0).astype(float)


def _fit_one(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    penalty: str,
    C: float,
    solver: str,
) -> tuple[LogisticRegression, float, float, int]:
    """Fit one model and return (model, train_auc, test_auc, n_active_features)."""
    model = LogisticRegression(
        penalty=penalty,
        C=C,
        max_iter=5000,
        solver=solver,
        random_state=42,
    )
    model.fit(X_train.values, y_train.values)
    train_auc = float(roc_auc_score(y_train, model.predict_proba(X_train.values)[:, 1]))
    test_auc = (
        float(roc_auc_score(y_test, model.predict_proba(X_test.values)[:, 1]))
        if len(X_test) >= 20
        else float("nan")
    )
    n_active = int((np.abs(model.coef_[0]) > 1e-6).sum())
    return model, train_auc, test_auc, n_active


# (name, penalty, C, target_horizon, train_end, solver, lever)
VARIANTS = [
    ("v1.0", "l2", 1.0, 20, "2024-12-31", "lbfgs", "baseline (read-only)"),
    ("v1.1a", "l2", 0.1, 20, "2024-12-31", "lbfgs", "stronger L2"),
    ("v1.1b", "l2", 0.01, 20, "2024-12-31", "lbfgs", "much stronger L2"),
    ("v1.1c", "l1", 0.5, 20, "2024-12-31", "saga", "L1 feature selection"),
    ("v1.1d", "l2", 1.0, 5, "2024-12-31", "lbfgs", "shorter target horizon"),
    ("v1.1e", "l2", 1.0, 20, "2022-12-31", "lbfgs", "shorter training window"),
    ("v1.1f", "l1", 0.5, 5, "2022-12-31", "saga", "1+2+3 combined"),
]


def _judge(
    train_auc: float,
    test_auc: float,
    train_target: float = 0.82,
    v1_train: float = 0.698,
    v1_test: float = 0.405,
) -> tuple[bool, bool, bool, bool]:
    """Apply 3-rule judgment per plan §3.

    Primary: test > 0.5. Secondary: gap < 0.2. Guardrail: train drop < 0.05.
    Overall = primary AND secondary AND guardrail.
    """
    gap = abs(train_auc - test_auc)
    train_drop = v1_train - train_auc
    passed_primary = test_auc > 0.5
    passed_secondary = gap < 0.2
    passed_guardrail = train_drop < 0.05
    return (
        passed_primary,
        passed_secondary,
        passed_guardrail,
        (passed_primary and passed_secondary and passed_guardrail),
    )


def main(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    run_id: str | None = None,
    write_outputs: bool = True,
    freeze_winner: bool = True,
) -> dict:
    run_id = run_id or make_run_id("p3v11")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p3_cascade_lr_v1_1",
        phase="P3v1.1",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )

    # 1. Build the feature matrix once (the slow part).
    logger.info("[P3v1.1] building features %s -> %s", start, end)
    feats = build_features(start, end)
    feature_cols = [c for c in feats.columns if not c.startswith("__")]
    n_features_total = len(feature_cols)
    logger.info("[P3v1.1] %d features built", n_features_total)

    # 2. Sweep
    results: list[VariantResult] = []
    best: VariantResult | None = None
    best_model = None

    for name, penalty, C, horizon, train_end, solver, lever in VARIANTS:
        # target by horizon
        tgt = _make_target(feats, horizon)
        work = feats[feature_cols].copy()
        work["__target__"] = tgt

        train_mask = work.index <= train_end
        test_mask = work.index > train_end
        X_train = work.loc[train_mask, feature_cols].dropna()
        y_train = work.loc[X_train.index, "__target__"].dropna()
        X_test = work.loc[test_mask, feature_cols].dropna()
        y_test = work.loc[X_test.index, "__target__"].dropna()
        X_train, y_train = X_train.align(y_train, axis=0, join="inner")
        X_test, y_test = X_test.align(y_test, axis=0, join="inner")

        model, train_auc, test_auc, n_active = _fit_one(
            X_train,
            y_train,
            X_test,
            y_test,
            penalty,
            C,
            solver,
        )
        passed_primary, passed_secondary, passed_guardrail, overall = _judge(
            train_auc,
            test_auc,
        )
        gap = abs(train_auc - test_auc)
        train_drop = 0.698 - train_auc  # vs v1.0 baseline

        notes = []
        if n_active < n_features_total:
            notes.append(
                f"L1 dropped {n_features_total - n_active}/{n_features_total} features"
            )
        if not np.isnan(test_auc) and test_auc < 0.5:
            notes.append(f"test AUC {test_auc:.3f} below random")

        r = VariantResult(
            name=name,
            penalty=penalty,
            C=C,
            target_horizon=horizon,
            train_end=train_end,
            solver=solver,
            lever=lever,
            n_features_active=n_active,
            n_train=len(X_train),
            n_test=len(X_test),
            train_auc=round(train_auc, 4),
            test_auc=round(test_auc, 4),
            train_test_gap=round(gap, 4),
            passed_primary=passed_primary,
            passed_secondary=passed_secondary,
            passed_guardrail=passed_guardrail,
            overall_pass=overall,
            notes="; ".join(notes),
        )
        results.append(r)
        logger.info(
            "[P3v1.1] %s train=%.3f test=%.3f gap=%.3f pass=%s",
            name,
            train_auc,
            test_auc,
            gap,
            overall,
        )

        # v1.0 is read-only; never picks it as winner
        if name != "v1.0" and overall:
            if best is None or (
                (test_auc > best.test_auc)
                or (test_auc == best.test_auc and gap < best.train_test_gap)
            ):
                best = r
                best_model = model

    sweep_payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "feature_count_total": n_features_total,
        "feature_order": feature_cols,
        "v1_0_baseline": {
            "train_auc": 0.698,
            "test_auc": 0.405,
            "train_test_gap": 0.293,
        },
        "results": [asdict(r) for r in results],
        "winner": best.name if best else None,
        "winner_passes_primary": best is not None,
    }

    if write_outputs and run_dir:
        write_json(run_dir / "p3_v1_1_sweep.json", sweep_payload)
        write_text(
            run_dir / "p3_v1_1_sweep_report.md",
            _render_report(sweep_payload),
        )
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        logger.info("[P3v1.1] sweep -> %s", run_dir)

    # 3. Freeze winner if any
    if freeze_winner and best is not None and best_model is not None and write_outputs:
        cal_path = CALIBRATION_DIR / "cascade_lr_v1.1.json"
        cal_path.parent.mkdir(parents=True, exist_ok=True)
        cal_artifact = _build_calibration_artifact(
            best,
            best_model,
            feature_cols,
        )
        write_json(cal_path, cal_artifact)
        logger.info("[P3v1.1] FROZEN v1.1 -> %s", cal_path)
        sweep_payload["v1_1_frozen_path"] = str(cal_path)

    return sweep_payload


def _build_calibration_artifact(
    best: VariantResult,
    model: LogisticRegression,
    feature_cols: list[str],
) -> dict:
    return {
        "status": "FROZEN",
        "version": "v1.1",
        "supersedes": "v1.0 (data_cache/calibration/cascade_lr_v1.json)",
        "model_type": "LogisticRegression",
        "feature_order": feature_cols,
        "coefficients": {
            name: float(coef) for name, coef in zip(feature_cols, model.coef_[0], strict=False)
        },
        "intercept": float(model.intercept_[0]),
        "training_window": {"end": best.train_end},
        "target_definition": (
            f"forward {best.target_horizon}-day CSI1000 equal-weight "
            f"return > 0 (binary)"
        ),
        "regularization": {
            "penalty": best.penalty,
            "C": best.C,
            "solver": best.solver,
        },
        "n_features_active": best.n_features_active,
        "n_train": best.n_train,
        "n_test": best.n_test,
        "auc": {
            "train": best.train_auc,
            "test": best.test_auc,
            "train_test_gap": best.train_test_gap,
        },
        "improvement_vs_v1_0": {
            "test_auc_delta": round(best.test_auc - 0.405, 4),
            "gap_delta": round(0.293 - best.train_test_gap, 4),
            "train_auc_delta": round(best.train_auc - 0.698, 4),
        },
        "git_sha": git_sha(),
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "notes": (
            "Frozen via on-policy sweep over the 4 known deviation causes "
            "of v1.0. Per plan §5 of cascade_lr_v1_1 plan, downstream must "
            "treat v1.1 with the same OOS scrutiny as v1.0 — sweep selection "
            "is itself a tuning choice. Not deployed to short-alpha-admission."
        ),
    }


def _render_report(p: dict) -> str:
    lines = [
        "# P3 v1.1 - Cascade LR Sweep",
        "",
        f"_Generated: {p['generated_at']}_",
        f"_Git SHA: `{p['git_sha']}`_",
        "",
        "## v1.0 baseline (read-only)",
        f"- Train AUC: {p['v1_0_baseline']['train_auc']}",
        f"- Test AUC: {p['v1_0_baseline']['test_auc']}",
        f"- Train-test gap: {p['v1_0_baseline']['train_test_gap']}",
        "",
        "## Judgment rules (per plan §3)",
        "1. **Primary**: test AUC > 0.5",
        "2. **Secondary**: train-test gap < 0.2",
        "3. **Guardrail**: train AUC drop vs v1.0 < 0.05",
        "4. Overall = primary AND secondary AND guardrail",
        "",
        "## Sweep results",
        "",
        "| Variant | Penalty | C | Horizon | Train end | Active feats | Train | Test | Gap | Prim | Sec | Guard | Overall | Lever |",
        "|---------|---------|---|---------|-----------|--------------|-------|------|-----|------|-----|-------|---------|-------|",
    ]
    for r in p["results"]:
        ck = lambda b: "PASS" if b else "FAIL"  # noqa: E731
        lines.append(
            f"| {r['name']} | {r['penalty']} | {r['C']} | {r['target_horizon']}d "
            f"| {r['train_end']} | {r['n_features_active']}/{p['feature_count_total']} "
            f"| {r['train_auc']:.3f} | {r['test_auc']:.3f} | {r['train_test_gap']:.3f} "
            f"| {ck(r['passed_primary'])} | {ck(r['passed_secondary'])} "
            f"| {ck(r['passed_guardrail'])} | **{ck(r['overall_pass'])}** "
            f"| {r['lever']} |"
        )
    lines.append("")
    lines.append("## Winner")
    lines.append("")
    if p["winner"]:
        lines.append(f"- **Winner**: `{p['winner']}` (frozen as v1.1)")
        lines.append(
            "- Calibration artifact: `data_cache/calibration/cascade_lr_v1.1.json`"
        )
    else:
        lines.append("- **No variant passes all 3 rules** → v1.1 NOT frozen.")
        lines.append("- v1.0 (`cascade_lr_v1.json`) remains canonical.")
        lines.append(
            "- This sweep result is recorded as evidence for v1.2 / "
            "upstream target definition work."
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )
    p = argparse.ArgumentParser()
    p.add_argument("--start", default=DEFAULT_START)
    p.add_argument("--end", default=DEFAULT_END)
    p.add_argument("--run-id", default=None)
    p.add_argument(
        "--no-freeze",
        action="store_true",
        help="Run sweep but skip writing cascade_lr_v1.1.json",
    )
    args = p.parse_args()
    main(
        start=args.start,
        end=args.end,
        run_id=args.run_id,
        freeze_winner=not args.no_freeze,
    )
