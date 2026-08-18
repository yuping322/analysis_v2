#!/usr/bin/env python3
"""Ensemble LightGBM + XGBoost + optimized long-short weighting"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from analysis_v2.core.config import ML_DATA_DIR
from analysis_v2.core.ic_core import cross_sectional_ic_long

FACTORS_DIR = ML_DATA_DIR / "factors"


def load_panel(start: str, end: str) -> tuple[pd.DataFrame, list[str]]:
    files = sorted(FACTORS_DIR.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start.replace("-", "")
        <= f.stem.replace("factors_", "")
        <= end.replace("-", "")
        and f.stat().st_size > 1000
    ]

    if not files:
        raise FileNotFoundError(
            f"No factor files found in {FACTORS_DIR} for {start} ~ {end}"
        )

    # Use first file's columns as standard schema to avoid schema-mismatch pollution
    std_cols = set(pd.read_csv(files[0], nrows=0).columns.tolist())
    factor_cols = [
        c
        for c in std_cols
        if c
        not in {
            "instrument",
            "trade_date",
            "close",
            "volume",
            "is_suspended",
            "is_st",
            "is_limit",
            "risk_flag",
            "future_return_1d",
            "future_return_3d",
            "future_return_5d",
            "future_return_10d",
            "open",
            "high",
            "low",
            "amount",
        }
    ]

    dfs = []
    for f in files:
        try:
            cols_to_load = list(
                std_cols & set(pd.read_csv(f, nrows=0).columns.tolist())
            )
            df = pd.read_csv(f, usecols=cols_to_load, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("Skip %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info("Panel: %s, %d factor cols", panel.shape, len(factor_cols))
    return panel, factor_cols


def preprocess(df: pd.DataFrame, factor_cols: list[str]) -> pd.DataFrame:
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    df = df[mask].copy()
    for col in factor_cols:
        if col in df.columns:
            df[col] = df.groupby("trade_date")[col].transform(
                lambda s: s.fillna(s.median()).rank(pct=True) - 0.5
            )
    df["label"] = df.groupby("trade_date")["future_return_1d"].transform(
        lambda s: s.rank(pct=True) - 0.5
    )
    return df.dropna(subset=["label"])


def walk_forward_predict(clean, features, make_model, max_val_days=63):
    all_dates = sorted(clean["trade_date"].unique())
    mid_idx = None
    for i, d in enumerate(all_dates):
        if d >= pd.Timestamp("2025-06-01") and i >= 200:
            mid_idx = i
            break
    if mid_idx is None:
        return None

    folds = []
    while mid_idx < len(all_dates) - 20:
        train_dates = all_dates[:mid_idx]
        val_end = min(mid_idx + max_val_days, len(all_dates))
        val_dates = all_dates[mid_idx:val_end]

        train_df = clean[clean["trade_date"].isin(train_dates)]
        val_df = clean[clean["trade_date"].isin(val_dates)]

        if len(train_df) < 5000 or len(val_df) < 500:
            mid_idx = val_end
            continue

        model = make_model()
        model.fit(train_df[features].fillna(0).values, train_df["label"].values)
        y_pred = model.predict(val_df[features].fillna(0).values)

        val_pred = val_df[["trade_date", "instrument", "label"]].copy()
        val_pred["y_pred"] = y_pred
        folds.append(val_pred)

        mid_idx = val_end
    return pd.concat(folds, ignore_index=True) if folds else None


def compute_metrics(oos_all, clean):
    """Backtest with multiple weighting schemes"""
    # Merge actual returns
    rt = clean[["trade_date", "instrument", "future_return_1d"]].rename(
        columns={"future_return_1d": "ret"}
    )
    m = oos_all.merge(rt, on=["trade_date", "instrument"], how="left").dropna(
        subset=["y_pred", "ret"]
    )

    results = {}

    for name, group_fn in [
        (
            "top30_bottom30_ew",
            lambda g: (
                (g.iloc[:n].mean() - g.iloc[-n:].mean()) / 2
                if (n := max(1, int(len(g) * 0.3))) > 0
                else 0
            ),
        ),
        (
            "top10_bottom10_ew",
            lambda g: (
                (g.iloc[:n].mean() - g.iloc[-n:].mean()) / 2
                if (n := max(1, int(len(g) * 0.1))) > 0
                else 0
            ),
        ),
        (
            "rank_weighted_ls",
            lambda g: (
                (((w := np.linspace(1, 0, len(g))) * g.values).sum() / w.sum() * 0.5)
                if len(g) > 1
                else 0
            ),
        ),
    ]:
        daily_pnl = []
        for date, grp in m.groupby("trade_date", sort=True):
            grp = grp.sort_values("y_pred", ascending=False)
            ret_series = grp["ret"].values
            pnl = group_fn(grp["ret"]) if callable(group_fn) else group_fn(ret_series)
            daily_pnl.append({"date": date, "pnl": pnl})

        bt = pd.DataFrame(daily_pnl)
        bt = bt.dropna(subset=["pnl"])
        if len(bt) < 10:
            continue

        pl = bt["pnl"].values
        total = float(pl.sum())
        n = len(pl)
        ann = float((1 + total) ** (252 / n) - 1) if n > 0 else 0
        sharpe = float(pl.mean() / pl.std() * np.sqrt(252)) if pl.std() > 0 else 0
        dd = float((pd.Series(pl).cumsum() - pd.Series(pl).cumsum().cummax()).min())
        win = float((pl > 0).mean())

        results[name] = {"ann": ann, "sharpe": sharpe, "dd": dd, "win": win, "n": n}
        logger.info(
            "  %s: Ann=%+.2f%% Sharpe=%.2f DD=%.2f%% Win=%.0f%% (n=%d)",
            name,
            ann * 100,
            sharpe,
            dd * 100,
            win * 100,
            n,
        )

    # Daily IC
    ic_s = cross_sectional_ic_long(
        m, factor_col="y_pred", label_col="ret", date_col="trade_date", min_stocks=5
    ).dropna()
    if len(ic_s) > 5:
        ic_mean = float(ic_s.mean())
        ic_ir = float(ic_s.mean() / (ic_s.std() + 1e-8))
        logger.info("  Daily IC: %.4f  ICIR: %.4f", ic_mean, ic_ir)
        results["ic"] = {"ic_mean": ic_mean, "ic_ir": ic_ir}

    return results, bt


def main():
    t0 = time.time()

    # 1. Load data
    logger.info("Loading daily factors 2024-01-01 ~ 2026-04-30")
    panel, raw_factor_cols = load_panel("2024-01-01", "2026-04-30")
    logger.info("Features: %d", len(raw_factor_cols))

    # 2. Preprocess
    logger.info("Preprocessing...")
    clean = preprocess(panel, raw_factor_cols)
    features = [c for c in raw_factor_cols if c in clean.columns]
    logger.info("Clean: %s, features=%d", clean.shape, len(features))

    # 3. Train model
    logger.info("\n=== Training Models ===")

    # Model 1: LightGBM
    import lightgbm as lgb

    preds_lgb = walk_forward_predict(
        clean,
        features,
        lambda: lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=32,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        ),
    )
    logger.info(
        "LightGBM OOS: %s", preds_lgb.shape if preds_lgb is not None else "FAILED"
    )

    # Model 2: XGBoost
    import xgboost as xgb

    preds_xgb = walk_forward_predict(
        clean,
        features,
        lambda: xgb.XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            verbosity=0,
            n_jobs=-1,
        ),
    )
    logger.info(
        "XGBoost OOS: %s", preds_xgb.shape if preds_xgb is not None else "FAILED"
    )

    # 4. Ensemble
    logger.info("\n=== Ensemble Results ===")

    all_results = {}
    all_bts = {}

    for name, preds in [("LightGBM", preds_lgb), ("XGBoost", preds_xgb)]:
        if preds is not None:
            logger.info("\n--- %s ---", name)
            res, bt = compute_metrics(preds, clean)
            all_results[name] = res
            all_bts[name] = bt

    if preds_lgb is not None and preds_xgb is not None:
        # Ensemble: average predictions
        cols = ["trade_date", "instrument", "label"]
        ensemble = preds_lgb[cols].copy()
        ensemble["y_pred"] = (preds_lgb["y_pred"] + preds_xgb["y_pred"]) / 2
        logger.info("\n--- ENSEMBLE (LightGBM + XGBoost avg) ---")
        res_ens, bt_ens = compute_metrics(ensemble, clean)
        all_results["Ensemble"] = res_ens
        all_bts["Ensemble"] = bt_ens

    # 5. Print summary table
    print("\n" + "=" * 100)
    print("SUMMARY — ALL MODELS & WEIGHTING SCHEMES")
    print("=" * 100)
    header = (
        f"{'Model':<20} {'Scheme':<30} {'Ann%':>8} {'Sharpe':>8} {'DD%':>8} {'Win':>6}"
    )
    print(header)
    print("-" * 100)
    for model_name, res in all_results.items():
        for scheme_key in [
            "top30_bottom30_ew",
            "top10_bottom10_ew",
            "rank_weighted_ls",
        ]:
            if scheme_key in res:
                r = res[scheme_key]
                print(
                    f"{model_name:<20} {scheme_key:<30} {r['ann'] * 100:>+7.2f}% {r['sharpe']:>7.2f} {r['dd'] * 100:>7.1f}% {r['win'] * 100:>5.0f}%"
                )
        if "ic" in res:
            print(
                f"{model_name:<20} {'Daily IC':<30} {res['ic']['ic_mean']:>+7.4f}   ICIR={res['ic']['ic_ir']:.4f}"
            )
    print("-" * 100)

    # Save best daily PnL
    out = Path("data_cache/temp/ml_ensemble")
    out.mkdir(parents=True, exist_ok=True)
    for name, bt in all_bts.items():
        bt.to_csv(out / f"pnl_{name.lower().replace(' ', '_')}.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": k,
                "scheme": sk,
                "ann_return": res[sk]["ann"],
                "sharpe": res[sk]["sharpe"],
                "max_dd": res[sk]["dd"],
                "win_rate": res[sk]["win"],
            }
            for k, res in all_results.items()
            for sk in ["top30_bottom30_ew", "top10_bottom10_ew", "rank_weighted_ls"]
            if sk in res
        ]
    ).to_csv(out / "summary.csv", index=False)

    logger.info("Saved to %s/", out)
    print(f"\nTime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
