#!/usr/bin/env python3
"""日频 LightGBM 因子 — walk-forward 训练 + OOS 多空回测"""

from __future__ import annotations

import argparse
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

# ── 数据加载 ──


def load_panel(start: str, end: str) -> pd.DataFrame:
    """加载日频因子面板"""
    start_c, end_c = start.replace("-", ""), end.replace("-", "")
    files = sorted(FACTORS_DIR.rglob("factors_*.csv"))
    files = [
        f
        for f in files
        if start_c <= f.stem.replace("factors_", "") <= end_c
        and f.stat().st_size > 1000
    ]

    if not files:
        raise FileNotFoundError(f"No daily files found in {FACTORS_DIR}")

    # 先读一个文件确定列
    header = pd.read_csv(files[0], nrows=0).columns.tolist()
    factor_cols = [
        c
        for c in header
        if c
        not in (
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
        )
    ]
    logger.info("Found %d factor columns in daily data", len(factor_cols))

    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
        except Exception as e:
            logger.warning("Skip %s: %s", f.name, e)

    panel = pd.concat(dfs, ignore_index=True)
    panel["trade_date"] = pd.to_datetime(panel["trade_date"])
    panel = panel.sort_values(["trade_date", "instrument"]).reset_index(drop=True)
    logger.info(
        "Panel: %s, %d trading days, %d stocks",
        panel.shape,
        panel["trade_date"].nunique(),
        panel["instrument"].nunique(),
    )
    return panel, factor_cols


def preprocess(df: pd.DataFrame, factor_cols: list[str]):
    """Filter untradable, cross-sectional rank standardization"""
    mask = (df["is_suspended"] == 0) & (df["is_st"] == 0) & (df["is_limit"] == 0)
    df = df[mask].copy()

    # Cross-sectional rank standardize features
    for col in factor_cols:
        if col in df.columns:
            df[col] = df.groupby("trade_date")[col].transform(
                lambda s: s.fillna(s.median()).rank(pct=True) - 0.5
            )

    # Label: future_return_1d rank
    df["label"] = df.groupby("trade_date")["future_return_1d"].transform(
        lambda s: s.rank(pct=True) - 0.5
    )
    return df.dropna(subset=["label"])


def long_short_bt(pl: pd.Series, name: str = "strategy"):
    """Compute long-short metrics from PnL series"""
    pl = pl.dropna()
    if len(pl) < 10:
        return None
    total = float(pl.sum())
    n = len(pl)
    ann = float((1 + total) ** (252 / n) - 1) if n > 0 else 0
    sharpe = float(pl.mean() / pl.std() * np.sqrt(252)) if pl.std() > 0 else 0
    dd = float((pl.cumsum() - pl.cumsum().cummax()).min())
    win = float((pl > 0).mean())
    return {
        "name": name,
        "ann_return": ann,
        "sharpe": sharpe,
        "max_dd": dd,
        "win_rate": win,
        "trades": n,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--mid", default="2025-06-01", help="train/OOS split")
    p.add_argument("--end", default="2026-04-30")
    p.add_argument("--model", default="lightgbm", choices=["lightgbm", "xgboost"])
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.03)
    p.add_argument(
        "--walk-forward",
        action="store_true",
        default=True,
        help="Use walk-forward instead of single train/test split",
    )
    p.add_argument("--output", default="data_cache/temp/ml_factor_daily")
    a = p.parse_args()
    t0 = time.time()

    # 1. Load data
    logger.info("Loading daily factors %s ~ %s", a.start, a.end)
    panel, factor_cols = load_panel(a.start, a.end)

    # 2. Preprocess
    logger.info("Preprocessing (filter + rank standardize)...")
    clean = preprocess(panel, factor_cols)
    logger.info(
        "Clean panel: %s, tradable days=%d", clean.shape, clean["trade_date"].nunique()
    )

    # Drop cols not needed for training
    drop_cols = {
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
        "label",
    }
    features = [c for c in factor_cols if c in clean.columns]
    logger.info("Training features: %d", len(features))

    # 3. Walk-forward training + OOS prediction
    all_dates = sorted(clean["trade_date"].unique())
    mid_date = pd.Timestamp(a.mid)

    if a.walk_forward:
        from sklearn.ensemble import GradientBoostingRegressor

        def make_model():
            if a.model == "xgboost":
                import xgboost as xgb

                return xgb.XGBRegressor(
                    n_estimators=a.n_estimators,
                    learning_rate=a.lr,
                    max_depth=a.max_depth,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbosity=0,
                    n_jobs=-1,
                )
            try:
                import lightgbm as lgb

                return lgb.LGBMRegressor(
                    n_estimators=a.n_estimators,
                    learning_rate=a.lr,
                    max_depth=a.max_depth,
                    num_leaves=min(2**a.max_depth, 64),
                    min_child_samples=20,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    random_state=42,
                    verbose=-1,
                    n_jobs=-1,
                )
            except ImportError:
                return GradientBoostingRegressor(
                    n_estimators=min(a.n_estimators, 200),
                    learning_rate=a.lr,
                    max_depth=a.max_depth,
                    min_samples_leaf=20,
                    subsample=0.8,
                    random_state=42,
                )

        model_name = {"xgboost": "XGBoost", "lightgbm": "LightGBM"}.get(
            a.model, "LightGBM"
        )
        logger.info("=== Walk-Forward Training (%s) ===", model_name)
    else:
        # Single train/test split
        model_cls = None
        model_name = "Ridge"

    oos_preds = []  # list of (date, instrument, y_pred)

    if a.walk_forward:
        # Walk-forward: start from initial 12 months, expand by 3 months each fold
        train_months = 12
        step_months = 3
        min_train_days = 200  # ~9 months of trading days
        max_val_days = 63  # ~3 months of trading days

        fold = 0
        train_end_idx = None
        for i, d in enumerate(all_dates):
            if d >= mid_date and i >= min_train_days:
                train_end_idx = i
                break

        if train_end_idx is None:
            logger.error("Not enough data before %s", a.mid)
            return

        # Accumulate feature importances across folds
        fi_accum = np.zeros(len(features), dtype=float)
        fi_folds = 0

        while train_end_idx < len(all_dates) - 20:
            train_dates = all_dates[:train_end_idx]
            val_start = train_end_idx
            val_end = min(train_end_idx + max_val_days, len(all_dates))
            val_dates = all_dates[val_start:val_end]

            train_df = clean[clean["trade_date"].isin(train_dates)]
            val_df = clean[clean["trade_date"].isin(val_dates)]

            X_tr = train_df[features].fillna(0).values
            y_tr = train_df["label"].values
            X_val = val_df[features].fillna(0).values

            if len(X_tr) < 5000 or len(X_val) < 500:
                train_end_idx = val_end
                continue

            model = make_model()
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_val)

            # Accumulate feature importance
            if hasattr(model, "feature_importances_"):
                fi_accum += np.array(model.feature_importances_, dtype=float)
                fi_folds += 1

            # Store OOS predictions
            val_pred = val_df[["trade_date", "instrument", "label"]].copy()
            val_pred["y_pred"] = y_pred
            oos_preds.append(val_pred)

            # Per-fold IC
            daily_ic = cross_sectional_ic_long(
                val_pred,
                factor_col="y_pred",
                label_col="label",
                date_col="trade_date",
                min_stocks=5,
            )
            ic = float(daily_ic.dropna().mean()) if len(daily_ic.dropna()) > 0 else 0

            logger.info(
                "  Fold %d: IC=%.4f train=%s~%s(%dd) val=%s~%s(%dd)",
                fold,
                ic,
                train_dates[0].date(),
                train_dates[-1].date(),
                len(train_dates),
                val_dates[0].date(),
                val_dates[-1].date(),
                len(val_dates),
            )

            train_end_idx = val_end
            fold += 1

        logger.info("Total folds: %d", len(oos_preds))
    else:
        # Simple Ridge baseline
        from sklearn.linear_model import Ridge

        train_dates = [d for d in all_dates if d < mid_date]
        test_dates = [d for d in all_dates if d >= mid_date]

        train_df = clean[clean["trade_date"].isin(train_dates)]
        test_df = clean[clean["trade_date"].isin(test_dates)]

        model = Ridge(alpha=1.0, random_state=42)
        model.fit(train_df[features].fillna(0).values, train_df["label"].values)
        y_pred = model.predict(test_df[features].fillna(0).values)

        test_pred = test_df[["trade_date", "instrument"]].copy()
        test_pred["y_pred"] = y_pred
        oos_preds.append(test_pred)

    # 4. Combine all OOS predictions
    oos_all = pd.concat(oos_preds, ignore_index=True).sort_values(
        ["trade_date", "instrument"]
    )
    logger.info(
        "\nOOS predictions: %s (%s ~ %s, %d days)",
        oos_all.shape,
        oos_all["trade_date"].min().date(),
        oos_all["trade_date"].max().date(),
        oos_all["trade_date"].nunique(),
    )

    # 5. Long-short backtest on OOS predictions
    logger.info("\n=== Long-Short Backtest (OOS) ===")

    # Merge with actual returns
    oos_all["trade_date_str"] = oos_all["trade_date"].dt.strftime("%Y-%m-%d")
    rt = clean[["trade_date", "instrument", "future_return_1d"]].copy()
    rt.columns = ["trade_date", "instrument", "ret"]
    oos_bt = oos_all.merge(rt, on=["trade_date", "instrument"], how="left")

    # Daily long-short: top 30% vs bottom 30%
    daily_pnl = []
    for date, grp in oos_bt.groupby("trade_date"):
        grp = grp.dropna(subset=["y_pred", "ret"])
        if len(grp) < 20:
            continue
        grp = grp.sort_values("y_pred", ascending=False)
        n = len(grp)
        n_long = max(1, int(n * 0.3))
        long_ret = grp["ret"].iloc[:n_long].mean()
        short_ret = grp["ret"].iloc[-n_long:].mean()
        pnl = (long_ret - short_ret) / 2
        daily_pnl.append({"date": date, "pnl": pnl})

    bt_df = pd.DataFrame(daily_pnl)
    if len(bt_df) < 10:
        logger.error("Not enough backtest days")
        return

    cumsum = bt_df["pnl"].cumsum()
    total = float(bt_df["pnl"].sum())
    n = len(bt_df)
    ann = float((1 + total) ** (252 / n) - 1) if n > 0 else 0
    sharpe = (
        float(bt_df["pnl"].mean() / bt_df["pnl"].std() * np.sqrt(252))
        if bt_df["pnl"].std() > 0
        else 0
    )
    dd = float((cumsum - cumsum.cummax()).min())
    win = float((bt_df["pnl"] > 0).mean())

    logger.info("  Long-Short (top30/bottom30, EW):")
    logger.info("  Ann Return: %+.2f%%", ann * 100)
    logger.info("  Sharpe:     %.2f", sharpe)
    logger.info("  Max DD:     %.2f%%", dd * 100)
    logger.info("  Win Rate:   %.0f%%", win * 100)
    logger.info("  Trading Days: %d", n)

    # Also compute daily IC
    daily_ic_all = cross_sectional_ic_long(
        oos_bt.dropna(subset=["y_pred", "ret"]),
        factor_col="y_pred",
        label_col="ret",
        date_col="trade_date",
        min_stocks=5,
    )
    ic_mean = float(daily_ic_all.mean())
    ic_ir = float(ic_mean / (daily_ic_all.std() + 1e-8))
    logger.info("  Daily IC:   %.4f", ic_mean)
    logger.info("  Daily ICIR: %.4f", ic_ir)

    # 6. Monthly aggregation (easier to read)
    bt_df["month"] = bt_df["date"].dt.to_period("M")
    monthly = bt_df.groupby("month")["pnl"].sum()
    m_ann = (
        float((1 + monthly.sum()) ** (12 / len(monthly)) - 1) if len(monthly) > 0 else 0
    )
    m_sharpe = (
        float(monthly.mean() / monthly.std() * np.sqrt(12)) if monthly.std() > 0 else 0
    )
    m_win = float((monthly > 0).mean())

    logger.info("\n  Monthly aggregation:")
    logger.info("  Ann Return (monthly): %+.2f%%", m_ann * 100)
    logger.info("  Sharpe (monthly):     %.2f", m_sharpe)
    logger.info("  Win Rate (monthly):   %.0f%%", m_win * 100)

    # 7. Summary
    print("\n" + "=" * 80)
    print(f"DAILY {model_name} FACTOR — WALK-FORWARD OOS RESULTS")
    print("=" * 80)
    print(
        f"  Model:       {model_name} (n_est={a.n_estimators}, depth={a.max_depth}, lr={a.lr})"
    )
    print(
        f"  Period:      {oos_all['trade_date'].min().date()} ~ {oos_all['trade_date'].max().date()}"
    )
    print(f"  Features:    {len(features)}")
    print(f"  Folds:       {len(oos_preds)}")
    print(f"  Daily IC:    {ic_mean:+.4f} (ICIR={ic_ir:.4f})")
    print(f"  Ann Return:  {ann * 100:+.2f}%")
    print(f"  Sharpe:      {sharpe:.2f}")
    print(f"  Max DD:      {dd * 100:.1f}%")
    print(f"  Win Rate:    {win * 100:.0f}%")
    print(f"  Monthly Win: {m_win * 100:.0f}%")

    # 8. Save
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    oos_all.to_parquet(out / "oos_predictions.parquet")
    bt_df.to_csv(out / "daily_pnl.csv", index=False)
    pd.DataFrame(
        [
            {
                "model": model_name,
                "n_estimators": a.n_estimators,
                "max_depth": a.max_depth,
                "n_features": len(features),
                "n_folds": len(oos_preds),
                "ann_return": ann,
                "sharpe": sharpe,
                "max_dd": dd,
                "win_rate": win,
                "daily_ic": ic_mean,
                "daily_icir": ic_ir,
                "monthly_win": m_win,
            }
        ]
    ).to_csv(out / "summary.csv", index=False)
    logger.info("Saved to %s/", out)

    # Top 20 feature importance (averaged across all folds)
    if a.walk_forward and fi_folds > 0:
        try:
            fi_avg = fi_accum / fi_folds
            fi = pd.DataFrame({"feature": features, "importance": fi_avg})
            fi = fi.sort_values("importance", ascending=False).head(20)
            fi.to_csv(out / "feature_importance.csv", index=False)
            logger.info("\nTop 20 features (avg across %d folds):", fi_folds)
            for _, r in fi.iterrows():
                logger.info("  %s: %.0f", r["feature"], r["importance"])
        except Exception as e:
            logger.warning("Feature importance failed: %s", e)

    print(f"\nTime: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    sys.exit(main())
