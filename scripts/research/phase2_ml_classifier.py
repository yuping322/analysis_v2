#!/usr/bin/env python3
"""
Phase 2: ML Regime Classification — 5-class LightGBM vs v6.1 Handcrafted.

Compares 3 strategies in 8-window walkforward:
1. PureAlpha (baseline) — monthly rebalance stock selection
2. PureAlpha + RO v6.1 — handcrafted composite risk signal
3. PureAlpha + RO ML   — LightGBM 5-class classifier, probability-modulated

Output:
  data_cache/temp/research/phase2_classifier_<ts>/
    ├── result.json            # Per-window + aggregate metrics
    ├── navs/                  # Daily NAV CSVs per window+strategy
    └── comparison_report.txt  # Human-readable summary
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════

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

# Cost structure
COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005
ETF_COST = COMM * 2 + SLIP_E * 2  # 20bps
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP  # 35bps
REGIME_COST = ETF_COST * 0.5  # 10bps per regime rebalance

# Alpha config
BROAD_TOP_N = 20
RO_FREQ = 3  # Regime overlay rebalance frequency (days)
MIN_EX = 0.30  # Minimum exposure

# ML config
N_ESTIMATORS = 200
LEARNING_RATE = 0.05
NUM_LEAVES = 16
CLASS_WEIGHTS = {0: 0.3, 1: 0.6, 2: 0.8, 3: 1.0, 4: 1.0}
CONFIDENCE_THRESHOLD = 0.25  # Only trade when model confidence > 25%

# ETF universe
ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300",
    "510050.SH": "上证50",
    "510500.SH": "中证500",
    "512100.SH": "中证1000",
    "159915.SZ": "创业板",
    "588000.SH": "科创50",
}

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/phase2_classifier_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "navs").mkdir(exist_ok=True)
C = duckdb.connect()
t0 = time.time()


# ═══════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════


def load_hs300() -> pd.Series:
    """Load HS300 index close (single-column Series indexed by date)."""
    df = C.execute(f"""
        SELECT date, close
        FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date >= '{DATA_START}' AND date <= '{DATA_END}'
        ORDER BY date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].astype(float)


def load_pit_lookup() -> tuple[dict, list[str]]:
    """Load PIT HS300 constituent lookup."""
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    lu: dict = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        lu[dt] = set(pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist())
    syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    return lu, syms


def get_pit_stocks(dt, pit_lookup, close_cols):
    """Get HS300 constituents valid on date dt."""
    dt = pd.Timestamp(dt)
    avail = sorted(k for k in pit_lookup if k <= dt)
    return pit_lookup[avail[-1]] & close_cols if avail else close_cols


def load_stock_data(symbols, start, end):
    """Load stock close + valuation panels for given symbols."""
    ss = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )

    dfv = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date,
               pb_ratio, pe_ratio, ps_ratio, pcf_ratio, peg_ratio,
               dv_ratio, turnover_ratio, market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    valuation = {}
    for col in [
        "pb_ratio",
        "pe_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "dv_ratio",
        "turnover_ratio",
        "market_cap",
    ]:
        val = (
            dfv.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
        valuation[col] = val
    return close, valuation


# ═══════════════════════════════════════════════════════════════
# Feature Computation
# ═══════════════════════════════════════════════════════════════


def compute_features(hs300_close: pd.Series) -> pd.DataFrame:
    """Compute 22 ML features from HS300 + breadth data.

    Returns DataFrame indexed by date with columns:
      - price_pos, vol_z, mom_z, composite_v61 (v6.1 baseline signals)
      - adv_dec_ratio, adv_ratio, dec_ratio, xsec_vol, avg_ret (breadth)
      - above_ma5_pct through above_ma60_pct (MA cross breadth)
      - pos_ret_5d_pct, pos_ret_20d_pct (positive momentum breadth)
      - idx_mom_5d through idx_mom_60d (index momentum)
      - idx_vol_5d through idx_vol_60d (index volatility)
      - vol_ratio (index volume ratio)
      - pe_p10_to_median, pe_p90_to_median (valuation dispersion)
    """
    print("[FEATURES] Computing...")
    ft = time.time()

    # ── Market breadth ──
    breadths = (
        C.execute(f"""
        SELECT date,
               COUNT(*) FILTER (WHERE change_pct > 0)  AS adv,
               COUNT(*) FILTER (WHERE change_pct < 0)  AS dec,
               AVG(change_pct)  AS avg_ret,
               STDDEV(change_pct) AS xsec_vol,
               COUNT(*) AS total
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
          AND change_pct IS NOT NULL
        GROUP BY date HAVING total > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    # ── MA cross breadth ──
    ma_features = (
        C.execute(f"""
        WITH prices AS (
            SELECT symbol, date, close
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
        ), mas AS (
            SELECT symbol, date, close,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 4  PRECEDING AND CURRENT ROW) AS ma5,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 9  PRECEDING AND CURRENT ROW) AS ma10,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW) AS ma20,
                   AVG(close) OVER (PARTITION BY symbol ORDER BY date ROWS BETWEEN 59 PRECEDING AND CURRENT ROW) AS ma60
            FROM prices
        )
        SELECT date,
               COUNT(*) FILTER (WHERE close > ma5)  AS above_ma5,
               COUNT(*) FILTER (WHERE close > ma10) AS above_ma10,
               COUNT(*) FILTER (WHERE close > ma20) AS above_ma20,
               COUNT(*) FILTER (WHERE close > ma60) AS above_ma60,
               COUNT(*) AS total_ma
        FROM mas WHERE ma20 IS NOT NULL
        GROUP BY date HAVING total_ma > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    # ── Positive return breadth ──
    pos_ret = (
        C.execute(f"""
        WITH rets AS (
            SELECT symbol, date, close,
                   close / NULLIF(LAG(close, 5)  OVER (PARTITION BY symbol ORDER BY date), 0) - 1 AS ret_5d,
                   close / NULLIF(LAG(close, 20) OVER (PARTITION BY symbol ORDER BY date), 0) - 1 AS ret_20d
            FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
            WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
        )
        SELECT date,
               COUNT(*) FILTER (WHERE ret_5d > 0)  AS pos_ret_5d,
               COUNT(*) FILTER (WHERE ret_20d > 0) AS pos_ret_20d,
               COUNT(*) FILTER (WHERE ret_5d IS NOT NULL)  AS total_ret_5d,
               COUNT(*) FILTER (WHERE ret_20d IS NOT NULL) AS total_ret_20d
        FROM rets GROUP BY date HAVING total_ret_5d > 500 ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    # ── HS300 data ──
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
    hs300_vol = hs300["volume"].astype(float)
    ret = np.log(hs300_close / hs300_close.shift(1))

    # ── Valuation dispersion ──
    val_features = (
        C.execute(f"""
        SELECT date,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pe_ratio) AS pe_median,
               PERCENTILE_CONT(0.1) WITHIN GROUP (ORDER BY pe_ratio) AS pe_p10,
               PERCENTILE_CONT(0.9) WITHIN GROUP (ORDER BY pe_ratio) AS pe_p90,
               PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY pb_ratio) AS pb_median
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE date >= '{DATA_START}' AND date <= '{DATA_END}'
          AND pe_ratio > 0 AND pb_ratio > 0
        GROUP BY date ORDER BY date
    """)
        .fetchdf()
        .set_index("date")
    )

    # ── Build feature DataFrame ──
    features = pd.DataFrame(index=hs300_close.index)

    # 1-3: v6.1 baseline signals
    # Price position
    low = hs300_close.rolling(60, min_periods=20).min()
    high = hs300_close.rolling(60, min_periods=20).max()
    features["price_pos"] = (1.0 - (hs300_close - low) / (high - low + 1e-10)).clip(
        0, 1
    )
    # Vol z-score
    sv = ret.rolling(5, min_periods=3).std() * np.sqrt(250)
    lv = ret.rolling(20, min_periods=10).std() * np.sqrt(250)
    vol_ratio = sv / (lv + 1e-10)
    vol_mu = vol_ratio.rolling(120, min_periods=60).mean()
    vol_sigma = vol_ratio.rolling(120, min_periods=60).std(ddof=0)
    features["vol_z"] = ((vol_ratio - vol_mu) / (vol_sigma + 1e-10)).clip(-3, 3)
    # Mom z-score
    sr = hs300_close.pct_change(5)
    lr = hs300_close.pct_change(20)
    mom_decay_raw = (-(sr - lr)).clip(0.0, None)
    mom_mu = mom_decay_raw.rolling(120, min_periods=60).mean()
    mom_sigma = mom_decay_raw.rolling(120, min_periods=60).std(ddof=0)
    features["mom_z"] = ((mom_decay_raw - mom_mu) / (mom_sigma + 1e-10)).clip(-3, 3)
    # v6.1 composite
    v61_z = (
        0.5 * features["price_pos"]
        + 0.3 * (0.3 + 0.2 * features["vol_z"]).clip(0, 1)
        + 0.2 * (0.3 + 0.2 * features["mom_z"]).clip(0, 1)
    )
    features["composite_v61"] = v61_z.clip(0, 1)

    # 4-8: Breadth
    features["adv_dec_ratio"] = breadths["adv"] / breadths["dec"].clip(lower=1)
    features["adv_ratio"] = breadths["adv"] / breadths["total"]
    features["dec_ratio"] = breadths["dec"] / breadths["total"]
    features["xsec_vol"] = breadths["xsec_vol"]
    features["avg_ret"] = breadths["avg_ret"]

    # 9-12: MA cross breadth
    for _w, name in [(5, "ma5"), (10, "ma10"), (20, "ma20"), (60, "ma60")]:
        features[f"above_{name}_pct"] = (
            ma_features[f"above_{name}"] / ma_features["total_ma"]
        )

    # 13-14: Positive return pct
    features["pos_ret_5d_pct"] = pos_ret["pos_ret_5d"] / pos_ret["total_ret_5d"]
    features["pos_ret_20d_pct"] = pos_ret["pos_ret_20d"] / pos_ret["total_ret_20d"]

    # 15-18: Index momentum
    for d in [5, 10, 20, 60]:
        features[f"idx_mom_{d}d"] = hs300_close.pct_change(d)

    # 19-22: Index volatility
    for d in [5, 10, 20, 60]:
        features[f"idx_vol_{d}d"] = ret.rolling(
            d, min_periods=max(3, d // 2)
        ).std() * np.sqrt(250)

    # 23: Volume ratio
    features["vol_ratio"] = hs300_vol / hs300_vol.rolling(20, min_periods=10).mean()

    # 24-25: Valuation
    features["pe_p10_to_median"] = val_features["pe_p10"] / val_features["pe_median"]
    features["pe_p90_to_median"] = val_features["pe_p90"] / val_features["pe_median"]

    # ── Labels ──
    features["fwd_5d"] = hs300_close.shift(-5) / hs300_close - 1

    # 5-class label from fwd_5d
    def _label_5class(x):
        if pd.isna(x):
            return -1
        if x < -0.03:
            return 0  # severe bear
        if x < -0.01:
            return 1  # mild bear
        if x < 0.01:
            return 2  # neutral
        if x < 0.03:
            return 3  # mild bull
        return 4  # strong bull

    features["label_5class"] = features["fwd_5d"].apply(_label_5class)

    # Z-score normalize key breadth features
    for col in ["adv_dec_ratio", "xsec_vol", "above_ma20_pct"]:
        mu = features[col].rolling(60, min_periods=20).mean()
        sigma = features[col].rolling(60, min_periods=20).std(ddof=0)
        features[f"{col}_z"] = ((features[col] - mu) / (sigma + 1e-10)).clip(-3, 3)

    n_feats = len(
        [
            c
            for c in features.columns
            if not c.startswith("fwd_") and c != "label_5class"
        ]
    )
    n_dates = int(features["label_5class"].notna().sum())
    print(f"  {n_feats} features, {n_dates} labeled dates, {time.time() - ft:.1f}s")
    return features


# ═══════════════════════════════════════════════════════════════
# ML Regime Classifier
# ═══════════════════════════════════════════════════════════════


class MLRegimeClassifier:
    """LightGBM multiclass regime classifier with probability modulation."""

    def __init__(self, feature_cols: list[str]):
        self.feature_cols = [
            c
            for c in feature_cols
            if c != "composite_v61" and not c.startswith("fwd_") and c != "label_5class"
        ]
        self.model: lgb.LGBMClassifier | None = None
        self.scaler = StandardScaler()
        self.feature_importance: dict[str, float] = {}

    def train(self, df: pd.DataFrame, train_start: str, train_end: str):
        """Train multiclass classifier on walkforward window."""
        mask = (df.index >= train_start) & (df.index <= train_end)
        train_df = df[mask].dropna(subset=[*self.feature_cols, "label_5class"])
        # Filter invalid labels
        train_df = train_df[train_df["label_5class"] >= 0]
        X = train_df[self.feature_cols].values
        y = train_df["label_5class"].values.astype(int)

        if len(X) < 60 or len(set(y)) < 2:
            print("    ML: SKIP (insufficient data or classes)")
            return

        # Check class balance
        class_counts = pd.Series(y).value_counts().sort_index()
        if class_counts.min() < 5:
            print(f"    ML: SKIP (class imbalance: {dict(class_counts)})")
            return

        X_scaled = self.scaler.fit_transform(X)
        self.model = lgb.LGBMClassifier(
            n_estimators=N_ESTIMATORS,
            learning_rate=LEARNING_RATE,
            num_leaves=NUM_LEAVES,
            min_child_samples=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.01,
            reg_lambda=0.01,
            class_weight="balanced",
            random_state=42,
            verbose=-1,
        )
        self.model.fit(X_scaled, y)
        self.feature_importance = dict(
            zip(self.feature_cols, self.model.feature_importances_, strict=False)
        )

    def predict_exposure(self, df: pd.DataFrame, date: pd.Timestamp) -> float:
        """
        Predict exposure from class probabilities.

        Returns continuous exposure weighted by class probabilities.
        If confidence (max prob) < CONFIDENCE_THRESHOLD, falls back to 1.0.
        """
        if self.model is None:
            return 1.0
        try:
            row = df.loc[date]
            X = row[self.feature_cols].values.reshape(1, -1)
            if np.any(np.isnan(X)):
                return 1.0
            X_scaled = self.scaler.transform(X)
            probs = self.model.predict_proba(X_scaled)[0]
            max_prob = probs.max()
            if max_prob < CONFIDENCE_THRESHOLD:
                return 1.0  # Low confidence → no overlay
            # Weighted exposure from all class probabilities
            exposure = sum(p * CLASS_WEIGHTS.get(i, 1.0) for i, p in enumerate(probs))
            return float(np.clip(exposure, MIN_EX, 1.0))
        except (KeyError, ValueError):
            return 1.0


# ═══════════════════════════════════════════════════════════════
# Alpha Scoring
# ═══════════════════════════════════════════════════════════════


def compute_alpha_scores(stock_close, volume, valuation, config) -> pd.DataFrame:
    """PureAlpha: multi-factor scoring (7 factors).

    Factors:
      - quality (25%): low PE + high DV + low PEG
      - value_multi (20%): low PB + low PE + low PS
      - turnover_mom (15%): 20d turnover increase
      - mom20 (15%): 20-day momentum
      - short_rev_5d (10%): 5-day reversal
      - lowvol_20d (10%): low 20-day vol
      - size (5%): small cap
    """
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "quality":
            val_s = pd.DataFrame(
                0.0, index=stock_close.index, columns=stock_close.columns
            )
            nc = 0
            if valuation and "pe_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.4
                nc += 0.4
            if valuation and "dv_ratio" in valuation:
                val_s += (
                    valuation["dv_ratio"].fillna(0).rank(axis=1, pct=True).fillna(0)
                    * 0.3
                )
                nc += 0.3
            if valuation and "peg_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["peg_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.3
                nc += 0.3
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "value_multi":
            val_s = pd.DataFrame(
                0.0, index=stock_close.index, columns=stock_close.columns
            )
            nc = 0
            if valuation:
                for col, w in [
                    ("pb_ratio", 0.35),
                    ("pe_ratio", 0.35),
                    ("ps_ratio", 0.30),
                ]:
                    if col in valuation:
                        val_s += (
                            1.0 / (valuation[col].replace(0, np.nan).abs() + 1e-10)
                        ).rank(axis=1, pct=True).fillna(0) * w
                        nc += w
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "turnover_mom":
            if valuation and "turnover_ratio" in valuation:
                result[factor] = (
                    valuation["turnover_ratio"] / valuation["turnover_ratio"].shift(20)
                    - 1
                ).clip(-5, 10)
            else:
                continue
        elif factor == "short_rev_5d":
            result[factor] = -(stock_close / stock_close.shift(5) - 1)
        elif factor == "size":
            if valuation and "market_cap" in valuation:
                result[factor] = 1.0 / (
                    valuation["market_cap"].abs().replace(0, np.nan) + 1e-10
                )
            else:
                continue
        elif factor == "mom20":
            result[factor] = (stock_close / stock_close.shift(20) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            result[factor] = np.log(stock_close / stock_close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        else:
            continue

    score = pd.DataFrame(0.0, index=stock_close.index, columns=stock_close.columns)
    for factor, w in config.items():
        if factor in result:
            fv = result[factor]
            if factor == "lowvol_20d":
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


def run_purealpha(stock_close, pit_lookup, alpha_scores, top_n=20):
    """Monthly rebalanced pure stock selection backtest."""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos: list[tuple[str, float]] = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]
        # Daily return from current positions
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

        # Rebalance at month end
        if today in rebal:
            hs300 = get_pit_stocks(yd, pit_lookup, set(stock_close.columns))
            valid = sorted(hs300 & set(stock_close.columns) & set(alpha_scores.columns))
            if len(valid) >= 5:
                ts = alpha_scores.loc[yd, valid].dropna()
                if len(ts) > 0:
                    top = ts.sort_values(ascending=False).head(top_n).index.tolist()
                    if pos:
                        nav.iloc[i] *= 1 - STOCK_COST
                    pos = [(s, 1.0 / len(top)) for s in top]
                else:
                    pos = []
            else:
                pos = []
    return nav


# ═══════════════════════════════════════════════════════════════
# Regime Overlay
# ═══════════════════════════════════════════════════════════════


def apply_regime_overlay(base_nav: pd.Series, exposures: pd.Series) -> pd.Series:
    """Apply regime overlay to base NAV with 3-day rebalance cost."""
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

        # Cost on rebalance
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


def compute_ro_v61_exposures(
    hs300_close: pd.Series,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> pd.Series:
    """Compute v6.1 regime overlay exposures for a window."""
    ret = np.log(hs300_close / hs300_close.shift(1))

    # Price position
    low = hs300_close.rolling(60, min_periods=20).min()
    high = hs300_close.rolling(60, min_periods=20).max()
    price_pos = (1.0 - (hs300_close - low) / (high - low + 1e-10)).clip(0, 1)

    # Vol z-score
    sv = ret.rolling(5, min_periods=3).std() * np.sqrt(250)
    lv = ret.rolling(20, min_periods=10).std() * np.sqrt(250)
    vr = sv / (lv + 1e-10)
    vm = vr.rolling(120, min_periods=60).mean()
    vs = vr.rolling(120, min_periods=60).std(ddof=0)
    vol_z = ((vr - vm) / (vs + 1e-10)).clip(-3, 3)
    vol_risk = (0.3 + 0.2 * vol_z).clip(0, 1)

    # Mom z-score
    sr = hs300_close.pct_change(5)
    lr = hs300_close.pct_change(20)
    mdr = (-(sr - lr)).clip(0.0, None)
    mm = mdr.rolling(120, min_periods=60).mean()
    ms = mdr.rolling(120, min_periods=60).std(ddof=0)
    mom_z = ((mdr - mm) / (ms + 1e-10)).clip(-3, 3)
    mom_risk = (0.3 + 0.2 * mom_z).clip(0, 1)

    composite = (0.5 * price_pos + 0.3 * vol_risk + 0.2 * mom_risk).clip(0, 1)

    # Calibrate thresholds from training data
    train_comp = composite.loc[train_start:train_end].dropna()
    if len(train_comp) > 60:
        ex_low = float(np.percentile(train_comp, 35))
        ex_high = float(np.percentile(train_comp, 80))
    else:
        ex_low, ex_high = 0.35, 0.70

    # Compute exposures
    test_composite = composite.loc[test_start:test_end]
    exp = pd.Series(1.0, index=test_composite.index)
    low_mask = test_composite <= ex_low
    exp[low_mask] = 1.0
    high_mask = test_composite >= ex_high
    exp[high_mask] = MIN_EX
    mid_mask = ~low_mask & ~high_mask
    exp[mid_mask] = 1.0 - (1.0 - MIN_EX) * (test_composite[mid_mask] - ex_low) / (
        ex_high - ex_low + 1e-10
    )
    return exp


# ═══════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute performance metrics from NAV series."""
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


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("  PHASE 2: ML CLASSIFIER — 5-class vs v6.1 Walkforward")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print("  Strategies: PureAlpha, PA+RO_v61, PA+RO_ML_5class")
    print(
        f"  ML Config: estimators={N_ESTIMATORS}, lr={LEARNING_RATE}, "
        f"leaves={NUM_LEAVES}"
    )
    print("  ML Target: 5-class from fwd_5d (<-3%, -3~-1%, -1~1%, 1~3%, >3%)")
    print(f"  Confidence threshold: {CONFIDENCE_THRESHOLD}")
    print()

    # ── Step 1: Load Data ──
    print("[1/6] Loading data...")
    hs300_close_full = load_hs300()
    pit_lookup, hs300_syms = load_pit_lookup()
    stock_close_full, stock_val_full = load_stock_data(hs300_syms, DATA_START, DATA_END)
    print(f"  HS300: {len(hs300_close_full)} trading days")
    print(f"  Stocks: {stock_close_full.shape}")
    print(f"  PIT: {len(pit_lookup)} snapshots, {len(hs300_syms)} symbols")

    # ── Step 2: Pre-compute Features ──
    print("\n[2/6] Computing ML features (full period)...")
    features = compute_features(hs300_close_full)
    feature_cols = [
        c for c in features.columns if not c.startswith("fwd_") and c != "label_5class"
    ]

    # ── Step 3: Pre-compute PureAlpha (full period) ──
    print("\n[3/6] Computing PureAlpha NAV (full period)...")
    alpha_config = {
        "quality": 0.25,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "mom20": 0.15,
        "short_rev_5d": 0.10,
        "lowvol_20d": 0.10,
        "size": 0.05,
    }
    alpha_scores = compute_alpha_scores(
        stock_close_full, None, stock_val_full, alpha_config
    )
    pa_full_nav = run_purealpha(stock_close_full, pit_lookup, alpha_scores, BROAD_TOP_N)
    print(f"  PureAlpha NAV: {len(pa_full_nav)} days, final={pa_full_nav.iloc[-1]:.4f}")

    # ── Step 4: Walkforward ──
    print("\n[4/6] Running 8-window walkforward...")
    strategies = ["PureAlpha", "PA+RO_v61", "PA+RO_ML"]
    all_navs: dict[str, pd.Series] = {}
    all_results: dict[str, dict] = {}
    ml_metrics: dict[str, dict] = {}  # Per-window ML diagnostic

    for wi, win in enumerate(WINDOWS):
        ts, te = win["train"]
        vs, ve = win["test"]
        wn = win["name"]
        print(f"\n  [{wi + 1}/8] {wn} ({ts}→{te} | {vs}→{ve})")

        # ── PureAlpha (slice from full-period NAV) ──
        pa_is = pa_full_nav.loc[ts:te]
        pa_oos = pa_full_nav.loc[vs:ve]
        bench_is = hs300_close_full.loc[ts:te]
        bench_oos = hs300_close_full.loc[vs:ve]
        m_is = compute_metrics(pa_is, bench_is)
        m_oos = compute_metrics(pa_oos, bench_oos)
        all_results[f"{wn}_PureAlpha_IS"] = m_is
        all_results[f"{wn}_PureAlpha_OOS"] = m_oos
        all_navs[f"{wn}_PureAlpha_OOS"] = pa_oos
        print(
            f"    PA  IS: Sharpe={m_is.get('sharpe', 0):.3f}  "
            f"OOS: Sharpe={m_oos.get('sharpe', 0):.3f}"
        )

        # ── RO v6.1 ──
        v61_exp = compute_ro_v61_exposures(hs300_close_full, ts, te, vs, ve)
        ro_v61_nav = apply_regime_overlay(pa_oos, v61_exp)
        m_ro = compute_metrics(ro_v61_nav, bench_oos)
        all_results[f"{wn}_PA+RO_v61_OOS"] = m_ro
        all_navs[f"{wn}_PA+RO_v61_OOS"] = ro_v61_nav
        print(
            f"    RO61 OOS: Sharpe={m_ro.get('sharpe', 0):.3f}  "
            f"AnnRet={m_ro.get('ann_ret', 0) * 100:+.1f}%"
        )

        # ── RO ML classifier ──
        clf = MLRegimeClassifier(feature_cols)
        clf.train(features, ts, te)

        if clf.model is not None:
            # Predict exposures for test period
            test_dates = [d for d in features.loc[vs:ve].index if d in features.index]
            ml_exp = pd.Series(1.0, index=test_dates)
            for d in test_dates:
                ml_exp[d] = clf.predict_exposure(features, d)
            ro_ml_nav = apply_regime_overlay(pa_oos, ml_exp)
            m_ml = compute_metrics(ro_ml_nav, bench_oos)
            all_results[f"{wn}_PA+RO_ML_OOS"] = m_ml
            all_navs[f"{wn}_PA+RO_ML_OOS"] = ro_ml_nav

            # ML diagnostics
            y_true_full = features.loc[vs:ve, "label_5class"]
            y_pred_full = pd.Series(index=features.loc[vs:ve].index, dtype=float)
            for d in features.loc[vs:ve].index:
                if d in features.index:
                    try:
                        row = features.loc[d]
                        X = row[feature_cols].values.reshape(1, -1)
                        if not np.any(np.isnan(X)):
                            Xs = clf.scaler.transform(X)
                            y_pred_full[d] = int(clf.model.predict(Xs)[0])
                    except (ValueError, KeyError):
                        pass
            valid = y_true_full.notna() & y_pred_full.notna()
            prec = 0.0
            if valid.sum() > 10:
                prec = (y_true_full[valid] == y_pred_full[valid]).mean()
                # Precision per class
                class_prec = {}
                for c in range(5):
                    mask = y_pred_full[valid] == c
                    if mask.sum() > 0:
                        cp = (y_true_full[valid][mask] == c).mean()
                        class_prec[f"class_{c}"] = round(float(cp), 3)
                ml_metrics[wn] = {
                    "accuracy": round(float(prec), 3),
                    "class_precision": class_prec,
                    "n_test": int(valid.sum()),
                }

            # Top features
            if clf.feature_importance:
                top_f = sorted(clf.feature_importance.items(), key=lambda x: -x[1])[:8]
                print(
                    f"    ML   OOS: Sharpe={m_ml.get('sharpe', 0):.3f}  "
                    f"AnnRet={m_ml.get('ann_ret', 0) * 100:+.1f}%  "
                    f"Acc={prec:.2f}"
                )
                print(f"    Top feats: {', '.join(f'{n}({v:.0f})' for n, v in top_f)}")
            else:
                print(
                    f"    ML   OOS: Sharpe={m_ml.get('sharpe', 0):.3f}  "
                    f"AnnRet={m_ml.get('ann_ret', 0) * 100:+.1f}%"
                )
        else:
            print("    ML   OOS: SKIP (insufficient data)")
            # Fall back to PureAlpha
            all_results[f"{wn}_PA+RO_ML_OOS"] = m_oos.copy()
            all_navs[f"{wn}_PA+RO_ML_OOS"] = pa_oos.copy()
            ml_metrics[wn] = {"accuracy": 0, "class_precision": {}, "n_test": 0}

    # ── Step 5: Aggregate ──
    print("\n[5/6] Aggregating results...")
    aggregate = {}
    for label in strategies:
        oos_shs, oos_anns, oos_cals = [], [], []
        oos_vols, total = [], 0
        for win in WINDOWS:
            oosk = f"{win['name']}_{label}_OOS"
            if oosk in all_results:
                m = all_results[oosk]
                oos_shs.append(m.get("sharpe", 0))
                oos_anns.append(m.get("ann_ret", 0))
                oos_cals.append(m.get("calmar", 0))
                oos_vols.append(m.get("ann_vol", 0))
                total += 1
        if total > 0:
            pw = sum(1 for s in oos_shs if s > 0)
            aggregate[label] = {
                "n_windows": total,
                "avg_oos_sharpe": round(float(np.mean(oos_shs)), 4),
                "std_oos_sharpe": round(float(np.std(oos_shs)), 4),
                "min_oos_sharpe": round(float(min(oos_shs)), 4),
                "max_oos_sharpe": round(float(max(oos_shs)), 4),
                "avg_oos_annret": round(float(np.mean(oos_anns)), 4),
                "avg_oos_vol": round(float(np.mean(oos_vols)), 4),
                "avg_oos_calmar": round(float(np.mean(oos_cals)), 4),
                "oos_sharpe_win_rate": round(pw / total, 3),
                "per_window_sharpes": {
                    w["name"]: all_results.get(f"{w['name']}_{label}_OOS", {}).get(
                        "sharpe", 0
                    )
                    for w in WINDOWS
                },
            }

    # ── Step 6: Report ──
    print("\n[6/6] Results summary")
    print("=" * 100)
    print(
        f"{'Strategy':<20} {'AvgShp':>8} {'StdShp':>8} {'MinShp':>8} "
        f"{'MaxShp':>8} {'AnnRet%':>8} {'Vol%':>8} {'Calmar':>8} {'Win%':>6}"
    )
    print("-" * 84)
    for label in strategies:
        if label not in aggregate:
            continue
        a = aggregate[label]
        print(
            f"{label:<20} {a['avg_oos_sharpe']:>+7.3f}  "
            f"{a['std_oos_sharpe']:>6.3f}  {a['min_oos_sharpe']:>+6.3f}  "
            f"{a['max_oos_sharpe']:>+6.3f}  "
            f"{a['avg_oos_annret'] * 100:>+6.1f}%  "
            f"{a['avg_oos_vol'] * 100:>5.1f}%  "
            f"{a['avg_oos_calmar']:>7.3f}  "
            f"{a['oos_sharpe_win_rate']:>5.0%}"
        )

    print(f"\n{'─' * 100}")
    print(f"{'Per-Window OOS Sharpe':^100}")
    print(f"{'─' * 100}")
    hdr = f"{'Window':<16}"
    for w in WINDOWS:
        hdr += f" {w['name']:>14}"
    print(hdr)
    print("-" * 100)
    for label in strategies:
        if label not in aggregate:
            continue
        row = f"{label:<16}"
        for win in WINDOWS:
            shp = aggregate[label]["per_window_sharpes"].get(win["name"], 0)
            row += f" {shp:>+13.3f}"
        print(row)

    # ── ML diagnostics ──
    if ml_metrics:
        print(f"\n{'─' * 100}")
        print(f"{'ML Classifier Diagnostics':^100}")
        print(f"{'─' * 100}")
        print(
            f"{'Window':<16} {'Accuracy':>10} {'N_test':>8} {'Top class precision':>30}"
        )
        for wn, m in sorted(ml_metrics.items()):
            top_cp = ""
            if m["class_precision"]:
                best_c = max(m["class_precision"].items(), key=lambda x: x[1])
                top_cp = f"{best_c[0]}={best_c[1]:.2f}"
            print(f"{wn:<16} {m['accuracy']:>10.2f} {m['n_test']:>8} {top_cp:>30}")

    # ── Save ──
    result = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_strategies": len(strategies),
            "ml_config": {
                "n_estimators": N_ESTIMATORS,
                "learning_rate": LEARNING_RATE,
                "num_leaves": NUM_LEAVES,
                "class_weights": CLASS_WEIGHTS,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
            },
            "costs": {
                "stock_bps": int(STOCK_COST * 10000),
                "etf_bps": int(ETF_COST * 10000),
                "regime_bps": int(REGIME_COST * 10000),
                "regime_rebalance_days": RO_FREQ,
            },
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
        "ml_diagnostics": ml_metrics,
        "elapsed_s": round(time.time() - t0, 1),
    }
    json.dump(result, open(OUT / "result.json", "w"), indent=2, default=str)

    # Save NAVs
    for name, nav in all_navs.items():
        nav.to_csv(OUT / "navs" / f"{name}.csv")

    print(f"\nTotal time: {result['elapsed_s']:.0f}s")
    print(f"Saved: {OUT}")
    print("Done.")
    return result


if __name__ == "__main__":
    r = main()
    if not r:
        print("FAILED.")
        sys.exit(1)
