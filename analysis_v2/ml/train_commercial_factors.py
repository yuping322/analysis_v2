"""使用已对齐的商业因子训练 LightGBM 模型

数据流：
1. 加载 parquet 因子（含我们修复对齐的因子）
2. 加载商业 forward_return_1d 作为目标
3. 训练 LightGBM 模型
4. 评估 IC、Rank IC 等指标
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    pass
from sklearn.ensemble import GradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FACTORS_DIR = PROJECT_ROOT / "data_cache" / "factors"
COMMERCIAL_DIR = PROJECT_ROOT / "data_cache" / "ml_data" / "factors"


def load_factors_and_returns(dates: list[str]) -> pd.DataFrame:
    """Load computed factors + forward returns for multiple dates."""
    rows = []
    for date in dates:
        factor_file = FACTORS_DIR / date[:4] / date / "factors.parquet"
        comm_file = COMMERCIAL_DIR / date[:4] / f"factors_{date.replace('-', '')}.csv"

        if not factor_file.exists():
            continue
        if not comm_file.exists():
            continue

        df = pd.read_parquet(factor_file)
        comm = pd.read_csv(comm_file)
        comm["symbol"] = (
            comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
        )

        merged = df.merge(
            comm[["symbol", "future_return_1d"]], on="symbol", how="inner"
        )
        merged["date"] = date
        rows.append(merged)

    if not rows:
        print(f"WARNING: No factor data found for any of {dates}")
        return pd.DataFrame()

    return pd.concat(rows, ignore_index=True)


def train_model(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "future_return_1d",
    model_type: str = "lgb",
) -> dict:
    """Train model and return evaluation metrics."""
    from sklearn.metrics import mean_squared_error

    dates = sorted(df["date"].unique())
    print(f"Dates: {dates[0]} → {dates[-1]} ({len(dates)} days)")
    print(f"Samples: {len(df)}, Features: {len(feature_cols)}")

    n_train = max(1, int(len(dates) * 0.6))
    n_val = max(1, int(len(dates) * 0.2))
    train_dates = dates[:n_train]
    val_dates = dates[n_train : n_train + n_val]
    test_dates = dates[n_train + n_val :]

    train = df[df["date"].isin(train_dates)].dropna(subset=feature_cols + [target_col])
    val = df[df["date"].isin(val_dates)].dropna(subset=feature_cols + [target_col])
    test = df[df["date"].isin(test_dates)].dropna(subset=feature_cols + [target_col])

    print(f"Train: {len(train)} ({train_dates[0]}→{train_dates[-1]})")
    print(f"Val:   {len(val)} ({val_dates[0]}→{val_dates[-1]})")
    print(f"Test:  {len(test)} ({test_dates[0]}→{test_dates[-1]})")

    X_train = train[feature_cols].values
    y_train = train[target_col].values
    X_val = val[feature_cols].values
    y_val = val[target_col].values
    X_test = test[feature_cols].values
    y_test = test[target_col].values

    if model_type == "lgb" and LIGHTGBM_AVAILABLE:
        model = lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="l2",
            callbacks=[lgb.early_stopping(50)],
        )
    else:
        model = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=50,
            subsample=0.7,
            max_features=0.7,
            random_state=42,
        )
        model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    results = {}
    for name, y_true, y_pred in [
        ("train", y_train, train_pred),
        ("val", y_val, val_pred),
        ("test", y_test, test_pred),
    ]:
        ic = np.corrcoef(y_true, y_pred)[0, 1]
        rank_ic = spearmanr(y_true, y_pred)[0]
        mse = mean_squared_error(y_true, y_pred)
        results[name] = {
            "IC": round(ic, 4),
            "RankIC": round(rank_ic, 4),
            "MSE": round(mse, 6),
        }

    if hasattr(model, "feature_importances_"):
        imp = pd.DataFrame(
            {"feature": feature_cols, "importance": model.feature_importances_}
        )
        imp = imp.sort_values("importance", ascending=False)
        results["feature_importance"] = imp

    results["model"] = model
    results["feature_cols"] = feature_cols
    return results


def run_quick_demo():
    """Run a quick ML demo with existing factor data."""
    warnings.filterwarnings("ignore")

    print("=" * 70)
    print("Factor ML Demo — LightGBM (Cross-sectional)")
    print("=" * 70)

    # Use our latest computed factors (2026-03-04 with fixes)
    latest_date = "2026-03-04"
    factor_file = FACTORS_DIR / latest_date[:4] / latest_date / "factors.parquet"
    comm_file = (
        COMMERCIAL_DIR / latest_date[:4] / f"factors_{latest_date.replace('-', '')}.csv"
    )

    if not factor_file.exists() or not comm_file.exists():
        print(f"Data not found for {latest_date}")
        return

    df = pd.read_parquet(factor_file)
    comm = pd.read_csv(comm_file)
    comm["symbol"] = (
        comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    )

    merged = df.merge(comm[["symbol", "future_return_1d"]], on="symbol", how="inner")
    print(f"Samples: {len(merged)}, Date: {latest_date}")

    # High-confidence factors (corr > 0.99 with commercial)
    high_conf_factors = [
        "MAC5",
        "MAC10",
        "MAC20",
        "MAC60",
        "MAC120",
        "BIAS5",
        "BIAS10",
        "BIAS20",
        "BIAS60",
        "ROC6",
        "ROC12",
        "ROC20",
        "ROC60",
        "ROC120",
        "CCI10",
        "CCI15",
        "CCI20",
        "CCI88",
        "Variance20",
        "Variance60",
        "Variance120",
        "Skewness20",
        "Skewness60",
        "Skewness120",
        "Kurtosis20",
        "VOL5",
        "VOL10",
        "VOL20",
        "VOL60",
        "VOL120",
        "DAVOL5",
        "DAVOL10",
        "DAVOL20",
        "EMAC10",
        "EMAC12",
        "EMAC20",
        "EMAC26",
        "EMAC60",
        "EMAC120",
        "TRIX5",
        "TRIX10",
        "PSY",
        "TVMA6",
        "TVMA20",
        "TVSTD6",
        "TVSTD20",
        "money_flow_20",
        "turnover_volatility",
        "EMA5",
        "bull_power",
        "bear_power",
        "BBIC",
        "Rank1M",
        "fifty_two_week_close_rank",
    ]
    available_features = [c for c in high_conf_factors if c in merged.columns]
    print(f"Features: {len(available_features)} high-confidence factors")

    # Also try ALL factors (including the imperfect ones)
    all_factor_cols = [
        c
        for c in merged.columns
        if c not in ("date", "symbol", "instrument", "trade_date", "future_return_1d")
        and merged[c].dtype in ("float64", "int64", "float32")
    ]
    print(f"All factors: {len(all_factor_cols)}")

    from scipy.stats import spearmanr
    from sklearn.model_selection import train_test_split

    for feature_set_name, feature_cols in [
        ("High-Conf (52)", available_features),
        ("All Factors", all_factor_cols),
    ]:
        if len(feature_cols) < 3:
            continue
        data = merged.dropna(subset=feature_cols + ["future_return_1d"])
        if len(data) < 50:
            print(f"\n  {feature_set_name}: insufficient data ({len(data)} samples)")
            continue

        X = data[feature_cols].values
        y = data["future_return_1d"].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        if LIGHTGBM_AVAILABLE:
            model = lgb.LGBMRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                num_leaves=31,
                min_child_samples=20,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
        else:
            model = GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                min_samples_leaf=20,
                subsample=0.7,
                max_features=0.7,
                random_state=42,
            )
        model.fit(X_train, y_train)
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        train_ic = np.corrcoef(y_train, train_pred)[0, 1]
        test_ic = np.corrcoef(y_test, test_pred)[0, 1]
        train_rank_ic = spearmanr(y_train, train_pred)[0]
        test_rank_ic = spearmanr(y_test, test_pred)[0]

        print(f"\n  {feature_set_name}:")
        print(f"    Train: IC={train_ic:.4f} RankIC={train_rank_ic:.4f}")
        print(f"    Test:  IC={test_ic:.4f} RankIC={test_rank_ic:.4f}")

        if hasattr(model, "feature_importances_"):
            imp = pd.DataFrame(
                {"feature": feature_cols, "importance": model.feature_importances_}
            )
            imp = imp.sort_values("importance", ascending=False)
            print(f"    Top 5 features: {imp.head(5)['feature'].tolist()}")

    print(f"\n{'=' * 70}")
    print("Note: Cross-sectional on single date. For time-series, run:")
    print("  analysis-v2 factor eval compare 2026-03-01..2026-03-07 --no-compare")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    run_quick_demo()
