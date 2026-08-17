"""P3 - Cascade LR coefficient training and freeze.

Per plan section 5:
    1. Train 12-feature LogisticRegression on regime prediction
    2. Note the two replacements the admission side declared:
       - CSI1000 substitutes for CSI300
       - atr_ratio uses short/long volatility ratio
    3. Output frozen JSON artifact:
       - coefficients, feature_order, training window,
         data fingerprint (sha256), AUC (target self-reported 0.82)

Outputs:
    p3_cascade_lr.json - frozen artifact (machine readable)
    p3_cascade_lr_report.md - human-readable with AUC comparison
    data_cache/calibration/cascade_lr_v1.json - the deployment artifact
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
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
    load_market_panel,
    make_run_id,
    write_json,
    write_text,
)
from p0_health_scan import (
    build_cross_asset_composite,
    build_gold_ts_momentum,
    build_industry_crowding,
    build_market_breadth,
    build_shibor_ts_momentum,
)

logger = logging.getLogger(__name__)

TRAIN_END = "2024-12-31"
TARGET_HORIZON_DAYS = 20
SELF_REPORTED_AUC = 0.82


# ── Feature engineering ──────────────────────────────────────────


def _csi1000_proxy_returns(
    close: pd.DataFrame,
    pre_close: pd.DataFrame,
    amount: pd.DataFrame,
    bottom_frac: float = 0.80,
) -> pd.Series:
    """Daily equal-weight return of CSI1000-style proxy (bottom 80% by amount)."""
    daily_ret = (close / pre_close - 1).where(pre_close > 0)
    out = {}
    for d in daily_ret.index:
        if d not in amount.index:
            continue
        amt = amount.loc[d].dropna()
        if amt.empty:
            continue
        thr = amt.quantile(bottom_frac)
        members = amt[amt <= thr].index
        valid = [c for c in members if c in daily_ret.columns]
        if not valid:
            out[d] = 0.0
            continue
        vals = daily_ret.loc[d, valid].dropna()
        out[d] = float(vals.mean()) if len(vals) > 0 else 0.0
    return pd.Series(out).sort_index()


def _vol(returns: pd.Series, window: int) -> pd.Series:
    return returns.rolling(window, min_periods=max(5, window // 2)).std() * (252**0.5)


def _forward_binary(returns: pd.Series, horizon: int) -> pd.Series:
    """Binary target: 1 if forward `horizon`-day return > 0, else 0. NaN at tail."""
    fwd = returns.rolling(horizon).sum().shift(-horizon)
    return (fwd > 0).astype(float)


def build_features(start: str, end: str) -> pd.DataFrame:
    """Compute 12 features per day. Returns DataFrame indexed by date."""
    logger.info("[P3] building feature matrix %s -> %s", start, end)
    panel = load_market_panel(
        start,
        end,
        columns=["close", "pre_close", "amount"],
        min_symbols=500,
    )
    if not panel:
        msg = "Market panel empty"
        raise RuntimeError(msg)
    close = panel["close"]
    pre_close = panel["pre_close"]
    amount = panel["amount"]

    # CSI1000 proxy
    csi_ret = _csi1000_proxy_returns(close, pre_close, amount)

    # Cross-asset features
    gold = build_gold_ts_momentum(start, end)
    shibor = build_shibor_ts_momentum(start, end)
    composite = build_cross_asset_composite(start, end)
    breadth = build_market_breadth(start, end)
    crowding = build_industry_crowding(start, end)

    # Build feature frame aligned on csi_ret index
    df = pd.DataFrame(index=csi_ret.index)
    df["csi1000_ret_5d"] = csi_ret.rolling(5).sum()
    df["csi1000_ret_20d"] = csi_ret.rolling(20).sum()
    df["csi1000_vol_short"] = _vol(csi_ret, 5)
    df["csi1000_vol_long"] = _vol(csi_ret, 60)
    df["atr_ratio"] = df["csi1000_vol_short"] / df["csi1000_vol_long"].replace(
        0, np.nan
    )
    df["gold_ts_momentum"] = gold
    df["shibor_ts_momentum"] = shibor
    df["cross_asset_composite"] = composite
    df["market_breadth_ad_ratio"] = breadth
    df["industry_crowding_hhi"] = crowding
    df["amount_change_ratio"] = (
        amount.sum(axis=1).rolling(5).mean() / amount.sum(axis=1).rolling(60).mean()
    )
    df["momentum_5d_minus_20d"] = csi_ret.rolling(5).sum() - csi_ret.rolling(20).sum()

    # Target: forward 20-day CSI1000 return > 0
    df["__target__"] = _forward_binary(csi_ret, TARGET_HORIZON_DAYS)

    return df


def dataset_fingerprint(df: pd.DataFrame) -> str:
    """SHA256 over the feature matrix (training slice)."""
    payload = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(payload).hexdigest()[:16]


# ── Driver ────────────────────────────────────────────────────────


def main(
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    run_id: str | None = None,
    write_outputs: bool = True,
) -> dict:
    run_id = run_id or make_run_id("p3")
    run_dir = ensure_run_dir(run_id) if write_outputs else None
    manifest = Manifest(
        run_id=run_id,
        command="p3_cascade_lr",
        phase="P3",
        start_date=start,
        end_date=end,
        git_sha=git_sha(),
    )

    # 1. Build features
    feats = build_features(start, end)
    train_mask = feats.index <= TRAIN_END
    test_mask = feats.index > TRAIN_END
    feature_cols = [c for c in feats.columns if c != "__target__"]
    X_train = feats.loc[train_mask, feature_cols].dropna()
    y_train = feats.loc[X_train.index, "__target__"].dropna()
    X_test = feats.loc[test_mask, feature_cols].dropna()
    y_test = feats.loc[X_test.index, "__target__"].dropna()

    if X_train.empty or len(X_train) < 100:
        msg = f"training set too small: {len(X_train)} rows"
        logger.warning("[P3] %s", msg)
        if write_outputs and run_dir:
            manifest.finish(exit_code=1)
            write_json(run_dir / "manifest.json", manifest.to_dict())
        return {"error": msg}

    # Align target to feature rows
    X_train, y_train = X_train.align(y_train, axis=0, join="inner")
    X_test, y_test = X_test.align(y_test, axis=0, join="inner")

    # 2. Train LogReg
    logger.info(
        "[P3] training LogReg on %d samples / %d features",
        len(X_train),
        len(feature_cols),
    )
    model = LogisticRegression(
        C=1.0,
        max_iter=2000,
        solver="lbfgs",
        random_state=42,
    )
    model.fit(X_train.values, y_train.values)

    # 3. AUC
    train_auc = float(roc_auc_score(y_train, model.predict_proba(X_train.values)[:, 1]))
    test_auc = (
        float(roc_auc_score(y_test, model.predict_proba(X_test.values)[:, 1]))
        if len(X_test) >= 20
        else None
    )

    fp = dataset_fingerprint(X_train)

    artifact = {
        "status": "FROZEN",
        "version": "v1.0",
        "model_type": "LogisticRegression",
        "feature_order": feature_cols,
        "coefficients": {
            name: float(coef) for name, coef in zip(feature_cols, model.coef_[0], strict=False)
        },
        "intercept": float(model.intercept_[0]),
        "training_window": {
            "start": str(X_train.index.min().date()),
            "end": str(X_train.index.max().date()),
        },
        "test_window": {
            "start": str(X_test.index.min().date()) if len(X_test) else None,
            "end": str(X_test.index.max().date()) if len(X_test) else None,
        },
        "n_train": len(X_train),
        "n_test": len(X_test),
        "data_fingerprint_sha256_16": fp,
        "auc": {
            "train": round(train_auc, 4),
            "test": round(test_auc, 4) if test_auc is not None else None,
            "self_reported_target": SELF_REPORTED_AUC,
            "deviation_train_minus_target": round(train_auc - SELF_REPORTED_AUC, 4),
            "deviation_test_minus_target": (
                round(test_auc - SELF_REPORTED_AUC, 4) if test_auc is not None else None
            ),
            "interpretation": (
                f"Train AUC {train_auc:.3f} vs target 0.82; "
                f"deviation = {train_auc - SELF_REPORTED_AUC:+.3f}. "
                "Causes of deviation: (a) feature subset reconstruction may "
                "differ from upstream, (b) training window selection, (c) "
                "data fingerprint mismatch. See report."
            ),
        },
        "feature_replacements": {
            "csi1000_substitutes_csi300": True,
            "atr_ratio_definition": "short_vol_5d / long_vol_60d on csi1000 proxy",
        },
        "git_sha": git_sha(),
        "frozen_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "notes": (
            "FROZEN per plan section 5. Re-evaluation requires version bump. "
            "Not deployed to short-alpha-admission; landing only in "
            "data_cache/calibration/."
        ),
    }

    if write_outputs and run_dir:
        # Per-run output
        write_json(run_dir / "p3_cascade_lr.json", artifact)
        write_text(
            run_dir / "p3_cascade_lr_report.md",
            render_md(artifact, model, feature_cols),
        )
        manifest.finish(exit_code=0)
        write_json(run_dir / "manifest.json", manifest.to_dict())
        # Calibration artifact (deployment)
        CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
        cal_path = CALIBRATION_DIR / "cascade_lr_v1.json"
        write_json(cal_path, artifact)
        logger.info(
            "[P3] AUC train=%.3f test=%s -> %s + %s",
            train_auc,
            f"{test_auc:.3f}" if test_auc is not None else "n/a",
            run_dir,
            cal_path,
        )

    return artifact


def render_md(artifact: dict, model, feature_cols: list) -> str:
    auc = artifact["auc"]
    lines = [
        "# P3 - Cascade LR Frozen Artifact",
        "",
        f"Status: **{artifact['status']}** ({artifact['version']})",
        f"Frozen at: {artifact['frozen_at']}",
        f"Git SHA: `{artifact['git_sha']}`",
        f"Data fingerprint: `{artifact['data_fingerprint_sha256_16']}`",
        "",
        "## Training window",
        f"- Train: {artifact['training_window']['start']} -> "
        f"{artifact['training_window']['end']} "
        f"({artifact['n_train']} samples)",
        f"- Test:  {artifact['test_window']['start']} -> "
        f"{artifact['test_window']['end']} "
        f"({artifact['n_test']} samples)",
        "",
        "## AUC comparison",
        f"- **Self-reported target**: {auc['self_reported_target']}",
        f"- Train AUC: {auc['train']} "
        f"(deviation: {auc['deviation_train_minus_target']:+})",
        f"- Test AUC:  {auc['test']} (deviation: {auc['deviation_test_minus_target']})"
        if auc["test"] is not None
        else "- Test AUC: n/a",
        f"- Interpretation: {auc['interpretation']}",
        "",
        "## Feature coefficients",
        "",
        "| Feature | Coef |",
        "|---------|------|",
    ]
    for name, coef in sorted(
        artifact["coefficients"].items(),
        key=lambda kv: abs(kv[1]),
        reverse=True,
    ):
        lines.append(f"| {name} | {coef:+.4f} |")
    lines.append(f"| **intercept** | {artifact['intercept']:+.4f} |")
    lines.append("")
    lines.append("## Feature replacements (per plan section 5)")
    for k, v in artifact["feature_replacements"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Caveats")
    lines.append(
        "- 12-feature set is reconstructed from the plan's two named "
        "replacements; exact feature list is not specified upstream."
    )
    lines.append(
        "- Frozen artifact lands in `data_cache/calibration/cascade_lr_v1.json` "
        "and is **not** written to short-alpha-admission (per plan section 5)."
    )
    lines.append("- AUC deviation requires explanation in any downstream consumption.")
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
    args = p.parse_args()
    main(start=args.start, end=args.end, run_id=args.run_id)
