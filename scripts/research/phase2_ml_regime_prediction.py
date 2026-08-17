#!/usr/bin/env python3
"""
Phase 2: ML Regime Prediction for PureAlpha+RO Strategy.

Approach:
  1. Compute 20+ features from stock_daily + index_daily + stock_valuation:
     - Breadth: advance/decline ratio, % stocks above MA(5/10/20/60)
     - Volatility: index rolling vol, cross-sectional dispersion
     - Momentum: index returns (5/10/20/60d), % stocks with positive momentum
     - Rel Strength: small/large cap spread, sector rotation
     - Volume: volume ratio, breadth-weighted volume
  2. Label: future 5-day / 10-day / 20-day forward HS300 return (regression)
     - Also future max drawdown (for risk avoidance)
  3. LightGBM regression → predict continuous risk score
  4. Predicted risk → exposure modulation [MIN_EX, 1.0]
  5. 8-window walkforward validation (same as v6.1)
  6. Compare: ML-based overlay vs v6.1 handcrafted vs PureAlpha baseline

Target: OOS Sharpe > 0.876 (v6.1 handcrafted benchmark)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

DATA_START = "2020-04-01"
DATA_END = "2026-06-30"

WINDOWS = [
    {
        "name": "w1_2022crash",
        "train": ("2020-06-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-12-31"),
    },
    {
        "name": "w2_2022bear",
        "train": ("2021-01-01", "2022-06-30"),
        "test": ("2022-07-01", "2023-06-30"),
    },
    {
        "name": "w3_2023bottom",
        "train": ("2021-06-01", "2022-12-31"),
        "test": ("2023-01-01", "2023-12-31"),
    },
    {
        "name": "w4_2024recovery",
        "train": ("2022-01-01", "2023-06-30"),
        "test": ("2023-07-01", "2024-06-30"),
    },
    {
        "name": "w5_2024rally",
        "train": ("2022-06-01", "2023-12-31"),
        "test": ("2024-01-01", "2024-12-31"),
    },
    {
        "name": "w6_2025",
        "train": ("2023-01-01", "2024-06-30"),
        "test": ("2024-07-01", "2025-06-30"),
    },
    {
        "name": "w7_2025_2026",
        "train": ("2023-06-01", "2024-12-31"),
        "test": ("2025-01-01", "2025-12-31"),
    },
    {
        "name": "w8_2026",
        "train": ("2024-01-01", "2025-06-30"),
        "test": ("2025-07-01", "2026-06-30"),
    },
]

COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP
REGIME_COST = ETF_COST * 0.5
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
MIN_EX = 0.30
RO_FREQ = 3

N_ESTIMATORS = 200
LEARNING_RATE = 0.05
NUM_LEAVES = 16

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/phase2_ml_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}


def compute_features() -> tuple[pd.DataFrame, pd.Series, pd.Series, dict]:
    """Compute ML feature matrix + HS300 close/returns + feature metadata."""
    print("\n[1/5] Computing ML features (20+ features)...")
    ft = time.time()

    hs300 = (
        C.execute(f"""
        SELECT date, close, volume, amount
        FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '{DATA_START}' AND date <= '{DATA_END}'
        ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )
    hs300_close = hs300["close"].astype(float)
    hs300_ret = hs300_close.pct_change()

    breadths = (
        C.execute(f"""
        SELECT date,
               COUNT(*) FILTER (WHERE change_pct > 0) as adv,
               COUNT(*) FILTER (WHERE change_pct < 0) as dec,
               AVG(change_pct) as avg_ret,
               STDDEV(change_pct) as xsec_vol,
               COUNT(*) as total
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
          AND change_pct IS NOT NULL
        GROUP BY date HAVING total > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    ma_features = (
        C.execute(f"""
        WITH prices AS (
            SELECT symbol, date, close
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
        ), mas AS (
            SELECT symbol, date, close,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 4  PRECEDING AND CURRENT ROW) as ma5,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 9  PRECEDING AND CURRENT ROW) as ma10,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) as ma20,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) as ma60
            FROM prices
        )
        SELECT date,
               COUNT(*) FILTER (WHERE close > ma5) as above_ma5,
               COUNT(*) FILTER (WHERE close > ma10) as above_ma10,
               COUNT(*) FILTER (WHERE close > ma20) as above_ma20,
               COUNT(*) FILTER (WHERE close > ma60) as above_ma60,
               COUNT(*) as total_ma
        FROM mas WHERE ma20 IS NOT NULL
        GROUP BY date HAVING total_ma > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    pos_ret = (
        C.execute(f"""
        WITH rets AS (
            SELECT symbol, date, close,
                   close / NULLIF(LAG(close, 5)  OVER (PARTITION BY symbol ORDER BY date), 0) - 1 as ret_5d,
                   close / NULLIF(LAG(close, 20) OVER (PARTITION BY symbol ORDER BY date), 0) - 1 as ret_20d
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
        )
        SELECT date,
               COUNT(*) FILTER (WHERE ret_5d > 0) as pos_ret_5d,
               COUNT(*) FILTER (WHERE ret_20d > 0) as pos_ret_20d,
               COUNT(*) FILTER (WHERE ret_5d IS NOT NULL) as total_ret_5d,
               COUNT(*) FILTER (WHERE ret_20d IS NOT NULL) as total_ret_20d
        FROM rets GROUP BY date HAVING total_ret_5d > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    val_features = (
        C.execute(f"""
        SELECT date,
               COUNT(*) as n_stocks,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pe_ratio) as pe_median,
               PERCENTILE_CONT(0.1) WITHIN GROUP (ORDER BY pe_ratio) as pe_p10,
               PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY pe_ratio) as pe_p90,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pb_ratio) as pb_median
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
          AND pe_ratio > 0 AND pb_ratio > 0
        GROUP BY date ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    features = pd.DataFrame(index=hs300_close.index)

    # V6.1 base signals
    features["price_pos"] = (
        1.0
        - (hs300_close - hs300_close.rolling(60, min_periods=20).min())
        / (
            hs300_close.rolling(60, min_periods=20).max()
            - hs300_close.rolling(60, min_periods=20).min()
            + 1e-10
        )
    ).clip(0, 1)
    ret = np.log(hs300_close / hs300_close.shift(1))
    sv = ret.rolling(5, min_periods=3).std() * np.sqrt(250)
    lv = ret.rolling(20, min_periods=10).std() * np.sqrt(250)
    vol_ratio = sv / (lv + 1e-10)
    vol_mu = vol_ratio.rolling(120, min_periods=60).mean()
    vol_sigma = vol_ratio.rolling(120, min_periods=60).std(ddof=0)
    features["vol_z"] = ((vol_ratio - vol_mu) / (vol_sigma + 1e-10)).clip(-3, 3)
    sr = hs300_close.pct_change(5)
    lr = hs300_close.pct_change(20)
    mom_decay_raw = (-(sr - lr)).clip(0.0, None)
    mom_mu = mom_decay_raw.rolling(120, min_periods=60).mean()
    mom_sigma = mom_decay_raw.rolling(120, min_periods=60).std(ddof=0)
    features["mom_z"] = ((mom_decay_raw - mom_mu) / (mom_sigma + 1e-10)).clip(-3, 3)
    features["composite_v61"] = (
        0.5 * features["price_pos"]
        + 0.3 * (0.3 + 0.2 * features["vol_z"]).clip(0, 1)
        + 0.2 * (0.3 + 0.2 * features["mom_z"]).clip(0, 1)
    ).clip(0, 1)

    # Breadth features
    features["adv_dec_ratio"] = breadths["adv"] / breadths["dec"].clip(lower=1)
    features["adv_ratio"] = breadths["adv"] / breadths["total"]
    features["dec_ratio"] = breadths["dec"] / breadths["total"]
    features["xsec_vol"] = breadths["xsec_vol"]
    features["avg_ret"] = breadths["avg_ret"]

    # MA cross features
    for w in [5, 10, 20, 60]:
        features[f"above_ma{w}_pct"] = (
            ma_features[f"above_ma{w}"] / ma_features["total_ma"]
        )

    # Positive return % features
    features["pos_ret_5d_pct"] = pos_ret["pos_ret_5d"] / pos_ret["total_ret_5d"]
    features["pos_ret_20d_pct"] = pos_ret["pos_ret_20d"] / pos_ret["total_ret_20d"]

    # Index momentum
    for d in [5, 10, 20, 60]:
        features[f"idx_mom_{d}d"] = hs300_close.pct_change(d)

    # Index volatility
    for d in [5, 10, 20, 60]:
        features[f"idx_vol_{d}d"] = ret.rolling(
            d, min_periods=max(3, d // 2)
        ).std() * np.sqrt(250)

    # Volume ratio
    hs300_vol_ratio = (
        hs300["volume"] / hs300["volume"].rolling(20, min_periods=10).mean()
    )
    features["vol_ratio"] = hs300_vol_ratio

    # Valuation features
    features["pe_p10_to_median"] = val_features["pe_p10"] / val_features["pe_median"]
    features["pe_p90_to_median"] = val_features["pe_p90"] / val_features["pe_median"]

    # Rolling z-score normalization for breadths
    for col in ["above_ma20_pct", "adv_dec_ratio", "xsec_vol"]:
        mu = features[col].rolling(60, min_periods=20).mean()
        sigma = features[col].rolling(60, min_periods=20).std(ddof=0)
        features[f"{col}_z"] = ((features[col] - mu) / (sigma + 1e-10)).clip(-3, 3)

    # Labels: forward returns + forward drawdown
    for d in [5, 10, 20]:
        features[f"fwd_ret_{d}d"] = hs300_close.shift(-d) / hs300_close - 1
    future_low = hs300_close.rolling(20, min_periods=5).min().shift(-20)
    features["fwd_drawdown_20d"] = (future_low / hs300_close - 1).clip(-1, 0)

    meta = {
        "n_features": len([c for c in features.columns if not c.startswith("fwd_")]),
        "n_dates": len(features.dropna(subset=["fwd_drawdown_20d"])),
        "feature_names": [c for c in features.columns if not c.startswith("fwd_")],
    }
    print(
        f"  Features: {meta['n_features']}, dates: {meta['n_dates']}, {time.time() - ft:.1f}s"
    )
    return features, hs300_close, hs300_ret, meta


class MLRegimePredictor:
    """LightGBM-based regime risk predictor."""

    def __init__(self, feature_cols: list[str], target_col: str = "fwd_drawdown_20d"):
        self.feature_cols = [
            c for c in feature_cols if not c.startswith("fwd_") and c != "composite_v61"
        ]
        self.target_col = target_col
        self.model = None
        self.scaler = StandardScaler()
        self.feature_importance = None

    def train(self, df: pd.DataFrame, train_start: str, train_end: str):
        mask = (df.index >= train_start) & (df.index <= train_end)
        train_df = df[mask].dropna(subset=[*self.feature_cols, self.target_col])
        X = train_df[self.feature_cols].values
        y = train_df[self.target_col].values
        if len(X) < 60:
            print(f"    WARNING: Insufficient training data ({len(X)} days)")
            return
        X_scaled = self.scaler.fit_transform(X)
        self.model = lgb.LGBMRegressor(
            n_estimators=N_ESTIMATORS,
            learning_rate=LEARNING_RATE,
            num_leaves=NUM_LEAVES,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.01,
            reg_lambda=0.01,
            random_state=42,
            verbose=-1,
        )
        self.model.fit(X_scaled, y)
        self.feature_importance = dict(
            zip(self.feature_cols, self.model.feature_importances_, strict=False)
        )

    def predict_risk(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        if self.model is None:
            return 0.5
        try:
            row = df.loc[date]
            X = row[self.feature_cols].values.reshape(1, -1)
            if np.any(np.isnan(X)):
                return 0.5
            X_scaled = self.scaler.transform(X)
            pred = float(self.model.predict(X_scaled)[0])
            return np.clip((-pred) * 5, 0, 1)
        except (KeyError, ValueError):
            return 0.5

    def get_exposure(
        self, risk: float, ex_low: float = 0.35, ex_high: float = 0.70
    ) -> float:
        if risk <= ex_low:
            return 1.0
        if risk >= ex_high:
            return MIN_EX
        return 1.0 - (1.0 - MIN_EX) * (risk - ex_low) / (ex_high - ex_low + 1e-10)


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    if len(nav) < 5:
        return {}
    rets = nav.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ann_ret = (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = (1 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    mw = float((monthly > 0).mean())
    r = {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(mw, 4),
    }
    if bench is not None:
        br = bench.pct_change().dropna()
        ix = rets.index.intersection(br.index)
        ex = rets.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        r["ir"] = round(ir, 4)
        r["bench_ann"] = round(
            (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(br)) - 1, 4
        )
    return r


def load_etf_data(start, end):
    cs = ", ".join(repr(c) for c in ETF_CODES)
    df = (
        C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({cs}) AND date>='{start}' AND date<='{end}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"  ETFs: {close.shape}")
    return close


def load_stock_data(symbols, start, end):
    sym_str = ", ".join(repr(s) for s in symbols)
    df = (
        C.execute(f"""SELECT symbol, date, close, pe_ratio, pb_ratio, market_cap, dv_ratio, turnover_ratio
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True) sd
        LEFT JOIN read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True) sv
            USING (symbol, date)
        WHERE sd.symbol IN ({sym_str}) AND sd.date>='{start}' AND sd.date<='{end}'
    """)
        .fetchdf()
        .drop_duplicates(["date", "symbol"])
    )
    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    val = {}
    for col in ["pe_ratio", "pb_ratio", "market_cap", "dv_ratio", "turnover_ratio"]:
        v = df.pivot(index="date", columns="symbol", values=col).sort_index()
        val[col] = v.astype(float)
    print(f"  Stocks close: {close.shape}, val: {len(val)} panels")
    return close, val


def run_alpha_backtest(stock_close, alpha_scores, top_n=20):
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]
        if pos:
            dr = 0.0
            for item, w in pos:
                if (
                    item in stock_close.columns
                    and today in stock_close.index
                    and yd in stock_close.index
                ):
                    pr = stock_close.loc[today, item] / stock_close.loc[yd, item] - 1
                    dr += w * pr if np.isfinite(pr) else 0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal:
            valid = sorted(set(stock_close.columns) & set(alpha_scores.columns))
            if len(valid) >= 5:
                ts = alpha_scores.loc[yd, valid].dropna()
                if len(ts) > 0:
                    top = ts.sort_values(ascending=False).head(top_n).index.tolist()
                    if pos:
                        nav.iloc[i] *= 1 - STOCK_COST
                    pos = [(s, 1 / len(top)) for s in top]
                else:
                    pos = []
            else:
                pos = []
    return nav


def apply_regime_overlay(base_nav: pd.Series, exposures: pd.Series) -> pd.Series:
    dates = base_nav.index.tolist()
    base_returns = base_nav.pct_change().fillna(0)
    overlay_nav = pd.Series(1.0, index=dates)
    rebal_counter = 0
    last_exposure = 1.0
    for i, today in enumerate(dates):
        if i == 0:
            continue
        exp = float(exposures.reindex([today]).fillna(1.0).iloc[0])
        daily_ret = float(base_returns.iloc[i])
        effective_ret = exp * daily_ret
        rebal_counter += 1
        apply_cost = False
        if rebal_counter >= RO_FREQ:
            rebal_counter = 0
            if abs(exp - last_exposure) > 0.01:
                apply_cost = True
                last_exposure = exp
        if apply_cost:
            effective_ret -= REGIME_COST
        overlay_nav.iloc[i] = overlay_nav.iloc[i - 1] * (1 + effective_ret)
    return overlay_nav


def main():
    print("=" * 66)
    print("  PHASE 2: ML REGIME PREDICTION — WALKFORWARD VALIDATION")
    print("=" * 66)
    print(
        f"\nML Config: estimators={N_ESTIMATORS}, lr={LEARNING_RATE}, leaves={NUM_LEAVES}"
    )

    # [1] Compute features
    features, hs300_close, _hs300_ret, meta = compute_features()
    feature_cols = meta["feature_names"]

    # [2] Load ETF + Stock data
    print("\n[2/5] Loading ETF & Stock data...")
    etf_close = load_etf_data(DATA_START, DATA_END)
    hs300_pool = (
        C.execute("""
        SELECT DISTINCT symbol FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date >= '2020-06-01' AND date <= '2020-07-01' AND market_cap > 0
    """)
        .fetchdf()["symbol"]
        .str.upper()
        .tolist()
    )
    stock_close, stock_val = load_stock_data(hs300_pool[:500], DATA_START, DATA_END)

    # [3] Alpha scores
    print("\n[3/5] Computing alpha scores...")
    alpha_config = OrderedDict([("value_multi", 1.0)])
    val_s = pd.DataFrame(0.0, index=stock_close.index, columns=stock_close.columns)
    nc = 0
    for col, w in [("pb_ratio", 0.35), ("pe_ratio", 0.35), ("turnover_ratio", 0.30)]:
        if col in stock_val:
            inv = 1.0 / (stock_val[col].replace(0, np.nan).abs() + 1e-10)
            val_s += inv.rank(axis=1, pct=True).fillna(0) * w
            nc += w
    alpha_scores = val_s / max(nc, 0.01)
    print(f"  Alpha scores: {alpha_scores.shape}")

    # [4] Walkforward
    print("\n[4/5] Running walkforward windows...\n")
    all_results = {}
    predictors = {}
    all_navs = {}

    for w_idx, w in enumerate(WINDOWS):
        ts, te = w["train"]
        vs, ve = w["test"]
        name = w["name"]
        print(f"  [{w_idx + 1}/8] {name}")

        # PureAlpha baseline
        pa_full = run_alpha_backtest(
            stock_close.loc[DATA_START:ve], alpha_scores.loc[DATA_START:ve], BROAD_TOP_N
        )
        if vs in pa_full.index:
            pa_oos = pa_full.loc[vs:ve]
        else:
            pa_oos = pa_full.loc[pa_full.index[pa_full.index >= vs][0] : ve]
        pa_metrics = compute_metrics(pa_oos, hs300_close.loc[vs:ve])
        all_results[f"{name}_PureAlpha_OOS"] = pa_metrics
        all_navs[f"{name}_PureAlpha_OOS"] = pa_oos
        print(f"    PureAlpha: Sharpe={pa_metrics.get('sharpe', 0):.4f}")

        # RO v6.1 handcrafted baseline
        v61_exposure = features.loc[vs:ve, "composite_v61"]
        train_comp = features.loc[ts:te, "composite_v61"].dropna()
        if len(train_comp) > 60:
            ex_low = float(np.percentile(train_comp, 35))
            ex_high = float(np.percentile(train_comp, 80))
        else:
            ex_low, ex_high = 0.35, 0.70
        exp_v61 = pd.Series(1.0, index=v61_exposure.index)
        low_mask = v61_exposure <= ex_low
        exp_v61[low_mask] = 1.0
        high_mask = v61_exposure >= ex_high
        exp_v61[high_mask] = MIN_EX
        mid_mask = ~low_mask & ~high_mask
        exp_v61[mid_mask] = 1.0 - (1.0 - MIN_EX) * (v61_exposure[mid_mask] - ex_low) / (
            ex_high - ex_low + 1e-10
        )
        ro_v61_nav = apply_regime_overlay(pa_oos, exp_v61)
        ro_v61_metrics = compute_metrics(ro_v61_nav, hs300_close.loc[vs:ve])
        all_results[f"{name}_RO_v61_OOS"] = ro_v61_metrics
        all_navs[f"{name}_RO_v61_OOS"] = ro_v61_nav
        print(f"    RO_v61:   Sharpe={ro_v61_metrics.get('sharpe', 0):.4f}")

        # RO ML
        train_features = features.loc[ts:te].dropna(
            subset=[c for c in feature_cols if not c.startswith("fwd_")]
            + ["fwd_drawdown_20d"]
        )
        if len(train_features) < 60:
            print("    RO_ML:    SKIP (insufficient data)")
            continue
        predictor = MLRegimePredictor(feature_cols)
        predictor.train(features, ts, te)
        predictors[name] = predictor
        test_dates = [d for d in features.loc[vs:ve].index if d in features.index]
        ml_risks = []
        for d in test_dates:
            risk = predictor.predict_risk(features, d)
            exp = predictor.get_exposure(risk, ex_low, ex_high)
            ml_risks.append(exp)
        ml_exposure = pd.Series(ml_risks, index=test_dates)
        ro_ml_nav = apply_regime_overlay(pa_oos, ml_exposure)
        ro_ml_metrics = compute_metrics(ro_ml_nav, hs300_close.loc[vs:ve])
        all_results[f"{name}_RO_ML_OOS"] = ro_ml_metrics
        all_navs[f"{name}_RO_ML_OOS"] = ro_ml_nav
        print(f"    RO_ML:    Sharpe={ro_ml_metrics.get('sharpe', 0):.4f}")
        if predictor.feature_importance:
            top_f = sorted(predictor.feature_importance.items(), key=lambda x: -x[1])[
                :5
            ]
            print(f"    Features: {', '.join(f'{n}({v:.0f})' for n, v in top_f)}")

    # [5] Aggregate
    print("\n" + "=" * 66)
    print("  RESULTS")
    print("=" * 66)
    strategies = {}
    for k, v in all_results.items():
        name = k.replace(f"{k.split('_')[0]}_{k.split('_')[1]}_", "").replace(
            "_OOS", ""
        )
        if name not in strategies:
            strategies[name] = []
        strategies[name].append(v)

    print(
        f"\n{'Strategy':20s} {'AvgOOSShp':>10s} {'StdShp':>8s} {'AnnRet%':>8s} {'Calmar':>8s} {'MinShp':>8s} {'MaxShp':>8s}"
    )
    print("-" * 72)
    for sname in sorted(strategies.keys()):
        shs = [m.get("sharpe", 0) for m in strategies[sname]]
        rets = [m.get("ann_ret", 0) for m in strategies[sname]]
        cals = [m.get("calmar", 0) for m in strategies[sname]]
        mn, mx = min(shs), max(shs)
        avg_sh = np.mean(shs)
        std_sh = np.std(shs)
        avg_ret = np.mean(rets) * 100
        avg_cal = np.mean(cals) if cals else 0
        print(
            f"{sname:20s} {avg_sh:10.4f} {std_sh:8.4f} {avg_ret:8.2f} {avg_cal:8.4f} {mn:8.4f} {mx:8.4f}"
        )

    result = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_strategies": len(strategies),
            "ml_config": {
                "n_estimators": N_ESTIMATORS,
                "learning_rate": LEARNING_RATE,
                "num_leaves": NUM_LEAVES,
            },
        },
        "per_window": {k: v for k, v in all_results.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(result, open(OUT / "result.json", "w"), indent=2)
    print(f"\nTotal time: {result['elapsed_s']:.0f}s")
    print(f"Saved: {OUT}")
    return result


if __name__ == "__main__":
    result = main()
    if result:
        print("\nDone.")
    else:
        print("\nFAILED.")
        sys.exit(1)
