#!/usr/bin/env python3
"""
Phase A+B: Money Flow Features + Regime Forward Prediction (1d/3d)

Hypotheses:
  1. Money flow aggregates predict market-level regime transitions
  2. Adding money flow features improves regime prediction accuracy
  3. Money flow stock-level aggregate factors have IC at short horizons

Output: data_cache/temp/research/phase_ab_mf_regime_<timestamp>/
"""

from __future__ import annotations

import json
import logging
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("phase_ab")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
REGIME_DIR = PROJECT_ROOT / "data_cache" / "temp" / "research" / "phase0_q3"
OUTPUT_BASE = PROJECT_ROOT / "data_cache" / "temp" / "research"

REGIME_ORDER = ["QUIET", "HIGH_VOL", "TRENDING_UP", "TRENDING_DOWN"]


def _run_id() -> str:
    return f"phase_ab_mf_regime_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex()}"


def load_money_flow_aggregates() -> pd.DataFrame:
    """Load all money_flow partitions, aggregate to market level per day."""
    logger.info("Loading money_flow data (1571 partitions)...")
    t0 = time.time()
    mf_dir = DATA_DIR / "money_flow"
    rows = []
    files = sorted(os.listdir(str(mf_dir)))
    for i, fname in enumerate(files):
        date_str = fname.split("=")[1]
        p = os.path.join(str(mf_dir), fname)
        for sf in os.listdir(p):
            df = pd.read_parquet(os.path.join(p, sf))
            big = df["super_large_net_inflow"].fillna(0) + df[
                "large_net_inflow"
            ].fillna(0)
            small = df["medium_net_inflow"].fillna(0) + df["small_net_inflow"].fillna(0)
            rows.append(
                {
                    "date": pd.Timestamp(date_str),
                    "total_net": df["net_inflow"].sum(),
                    "big_net": big.sum(),
                    "small_net": small.sum(),
                    "big_ratio": big.sum() / max(df["net_inflow"].abs().sum(), 1),
                    "n_pos": (big > 0).sum(),
                    "n_neg": (big < 0).sum(),
                    "net_std": df["net_inflow"].std(),
                }
            )
        if (i + 1) % 400 == 0:
            logger.info(f"  {i + 1}/{len(files)} ({time.time() - t0:.0f}s)")
    result = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    # Rolling features
    for w in [3, 5, 10, 20]:
        result[f"big_net_ma{w}"] = result["big_net"].rolling(w).mean()
        result[f"total_net_ma{w}"] = result["total_net"].rolling(w).mean()
        result[f"big_ratio_ma{w}"] = result["big_ratio"].rolling(w).mean()
        result[f"n_diff_ma{w}"] = (result["n_pos"] - result["n_neg"]).rolling(w).mean()
    result["big_small_div"] = (
        result["big_net"].abs() > result["small_net"].abs()
    ).astype(int)
    logger.info(f"money_flow: {len(result)} days in {time.time() - t0:.0f}s")
    return result


def load_premium_aggregates() -> pd.DataFrame:
    """Load premium data."""
    p = DATA_DIR / "premium"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(str(p))
    df["date"] = pd.to_datetime(df["date"])
    df = df[["date", "premium", "premium_bps", "n_up"]].copy()
    for w in [3, 5, 10]:
        df[f"prem_ma{w}"] = df["premium"].rolling(w).mean()
        df[f"prem_std{w}"] = df["premium"].rolling(w).std()
    logger.info(f"Premium: {len(df)} days")
    return df


def load_regime_data() -> pd.DataFrame:
    """Load regime data + enriched features."""
    basic = pd.read_csv(REGIME_DIR / "csi300_regime_data.csv")
    enriched = pd.read_csv(REGIME_DIR / "csi300_with_transitions.csv")
    basic["date"] = pd.to_datetime(basic["date"])
    enriched["date"] = pd.to_datetime(enriched["date"])
    extra = [c for c in enriched.columns if c not in basic.columns]
    df = basic.merge(enriched[["date", *extra]], on="date", how="left")
    df = df[df["regime"].notna() & (df["regime"] != "N/A")].copy()
    df["regime_id"] = df["regime"].map({r: i for i, r in enumerate(REGIME_ORDER)})
    logger.info(f"Regime: {len(df)} days")
    return df


def run_prediction(df, feature_cols, target_col="future_regime_1d", label="1d"):
    """Walk-forward LightGBM regime prediction."""
    clean = df.dropna(subset=[*feature_cols, target_col]).copy()
    logger.info(f"  {label}: {len(clean)} valid days, {len(feature_cols)} features")
    if len(clean) < 200:
        return {"error": f"Only {len(clean)} days"}
    n = len(clean)
    all_true, all_pred, all_current = [], [], []
    n_init, step = 400, 20
    for end in range(n_init, n, step):
        train = clean.iloc[:end]
        test = clean.iloc[end : min(end + step, n)]
        if len(test) < 5:
            continue
        Xtr = train[feature_cols].values.astype(np.float32)
        ytr = train[target_col].values.astype(np.int32)
        Xte = test[feature_cols].values.astype(np.float32)
        if np.isnan(Xtr).any() or np.isnan(Xte).any():
            continue
        m = lgb.LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            num_leaves=16,
            class_weight="balanced",
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            random_state=42,
            verbosity=-1,
        )
        m.fit(Xtr, ytr)
        all_true.extend(test[target_col].tolist())
        all_pred.extend(m.predict(Xte).tolist())
        all_current.extend(test["regime_id"].tolist())
    if not all_true:
        return {"error": "No predictions"}
    y_true = np.array(all_true)
    y_pred = np.array(all_pred)
    cur = np.array(all_current)
    ma = accuracy_score(y_true, y_pred)
    pa = accuracy_score(y_true, cur)
    imp = ma - pa
    return {
        "label": label,
        "n": len(y_true),
        "model_acc": ma,
        "persistence": pa,
        "improvement": imp,
    }


def run():
    rid = _run_id()
    od = OUTPUT_BASE / rid
    od.mkdir(parents=True, exist_ok=True)
    results = {"run_id": rid, "timestamp": datetime.now().isoformat()}

    # Load
    regime = load_regime_data()
    mf = load_money_flow_aggregates()
    prem = load_premium_aggregates()

    # Merge all into feat_df
    feat = regime[["date", "regime_id"]].copy()
    base_cols = [
        "ret_5d",
        "ret_10d",
        "ret_20d",
        "ret_60d",
        "vol_5d",
        "vol_10d",
        "vol_20d",
        "vol_60d",
        "skew_20d",
        "kurt_20d",
        "atr_ratio",
        "price_position",
    ]
    for c in base_cols:
        if c in regime.columns:
            feat[c] = regime[c]
    # Money flow
    if not mf.empty:
        cols = [c for c in mf.columns if c != "date"]
        # Only use the most recent 20 cols (rolling features, not raw)
        feat = feat.merge(mf[["date", *cols]], on="date", how="left")
    # Premium
    if not prem.empty:
        cols = [c for c in prem.columns if c != "date"]
        feat = feat.merge(prem[["date", *cols]], on="date", how="left")

    # Forward regime labels
    for h in [1, 3]:
        feat[f"future_{h}d"] = feat["regime_id"].shift(-h)

    feat = feat.sort_values("date").reset_index(drop=True)
    logger.info(f"Feature DataFrame: {len(feat)} rows, {len(feat.columns)} cols")

    # Define feature sets
    all_feats = [
        c
        for c in feat.columns
        if c not in ("date", "regime_id", "future_1d", "future_3d")
    ]
    basic_feats = [c for c in base_cols if c in feat.columns]
    mf_feats = [
        c
        for c in all_feats
        if any(k in c for k in ("big_", "total_", "n_", "net_", "small_", "big_small"))
    ]
    prem_feats = [c for c in all_feats if "prem" in c or "premium" in c]

    sets = {
        "base_only": basic_feats,
        "base+mf": [c for c in basic_feats + mf_feats if c in feat.columns],
        "mf_only": [c for c in mf_feats if c in feat.columns],
    }
    if prem_feats:
        sets["base+prem"] = [c for c in basic_feats + prem_feats if c in feat.columns]
        sets["all"] = [
            c for c in basic_feats + mf_feats + prem_feats if c in feat.columns
        ]

    # Run predictions
    preds = {}
    for name, fcols in sets.items():
        if len(fcols) < 2:
            continue
        for h, hl in [(1, "1d"), (3, "3d")]:
            target = f"future_{h}d"
            if target not in feat.columns:
                continue
            key = f"{name}@{hl}"
            preds[key] = run_prediction(feat, fcols, target, hl)
    results["predictions"] = preds

    # Money flow IC against CSI300 returns
    regime_returns = regime[["date", "return"]].dropna()
    ic_data = (
        regime_returns.merge(mf, on="date", how="inner")
        .sort_values("date")
        .reset_index(drop=True)
    )
    for h in [1, 3, 5, 10]:
        ic_data[f"fwd{h}d"] = ic_data["return"].shift(-h)
    ic_rows = []
    mf_feature_names = [
        c
        for c in ic_data.columns
        if c not in ("date", "return") and not c.startswith("fwd")
    ]
    for feat_name in mf_feature_names:
        for h in [1, 3, 5, 10]:
            v = ic_data[[feat_name, f"fwd{h}d"]].dropna()
            if len(v) >= 30:
                ic_val = v[feat_name].corr(v[f"fwd{h}d"])
                ic_rows.append(
                    {
                        "feature": feat_name,
                        "horizon": f"{h}d",
                        "ic": ic_val,
                        "n": len(v),
                    }
                )
    ic_df = pd.DataFrame(ic_rows)
    ic_df.to_csv(od / "money_flow_ic.csv", index=False)
    results["ics"] = {
        k: v
        for k, v in sorted(
            [(f"h{r['horizon']}_{r['feature']}", r["ic"]) for _, r in ic_df.iterrows()],
            key=lambda x: abs(x[1]),
            reverse=True,
        )[:20]
    }

    # Summary
    summary = {}
    for k, v in preds.items():
        if "error" not in v:
            summary[k] = {
                kk: v[kk]
                for kk in ("model_acc", "persistence", "improvement")
                if kk in v
            }
    results["summary"] = summary

    # Save
    with open(od / "result.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    # Report
    lines = [
        "# Phase A+B: Money Flow + Regime Prediction Report",
        f"> Run: {rid}",
        f"> Time: {results['timestamp']}",
        "",
        "## Regime Prediction",
        "",
        "| Set | Horizon | Model Acc | Persistence | Improvement |",
        "|---|---|---|---|---|",
    ]
    for k, v in sorted(preds.items()):
        if "error" not in v:
            lines.append(
                f"| {k} | {v['label']} | {v['model_acc']:.4f} | {v['persistence']:.4f} | {v['improvement']:+.4f} |"
            )
    lines.append("")
    lines.append("## Money Flow IC (top 10 by |IC|)", "")
    top_ic = sorted(ic_rows, key=lambda r: abs(r["ic"]), reverse=True)[:10]
    for r in top_ic:
        lines.append(
            f"- {r['feature']} @ {r['horizon']}: IC={r['ic']:.4f} (n={r['n']})"
        )
    lines.append("")
    with open(od / "report.md", "w") as f:
        f.write("\n".join(lines))
    # Manifest
    with open(od / "manifest.json", "w") as f:
        json.dump(
            {
                "run_id": rid,
                "script": "phase_ab",
                "timestamp": datetime.now().isoformat(),
                "exit_code": 0,
            },
            f,
            indent=2,
        )
    logger.info(f"Saved to {od}")
    print(json.dumps(summary, indent=2, default=str))
    return results


if __name__ == "__main__":
    run()
