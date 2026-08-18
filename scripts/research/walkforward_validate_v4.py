#!/usr/bin/env python3
"""
Walk-Forward Validation v4 — Multi-Window Rolling Walk-Forward.

Critical improvement over v3: replaces a single train/test split with 8 sliding
walk-forward windows, testing the strategy across MULTIPLE market regimes
(2022 crash, 2022-2023 bear, 2023 bottom, 2024 recovery, 2024 rally, 2025, 2026).

This answers: is the strategy robust across regimes, or is it 2024-2026 luck?

Strategies tested:
  - PB_v6_simple  (single-factor Beta: risk_mom20)
  - Enhanced Beta  (multi-factor Beta)
  - Pure Alpha     (direct HS300 stock selection)
  - Full Beta+Alpha (multi-layer)

Aggregates across windows: average Sharpe, win rate, consistency scores.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

DATA_START = "2020-04-01"
DATA_END = "2026-06-30"

# 8 walk-forward windows covering different market regimes
# Each: ~18 months train, ~12 months test (sliding by ~6 months)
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

# Costs
COMM = 0.0005  # Commission per side
SLIP_S = 0.001  # Stock slippage per side
SLIP_E = 0.0005  # ETF slippage per side
STAMP = 0.0005  # A-stock stamp duty (sell only)
ETF_COST = COMM * 2 + SLIP_E * 2  # 2bps ETF round-trip
STOCK_COST = COMM * 2 + SLIP_S * 2 + STAMP  # 14bps + stamp

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v4_{TS}")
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
    "512880.SH": "证券",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "512690.SH": "酒",
    "159928.SZ": "消费",
    "512010.SH": "医药",
    "512170.SH": "医疗",
    "512760.SH": "芯片",
    "512480.SH": "半导体",
    "515700.SH": "新能源车",
    "515030.SH": "新能源车2",
    "515050.SH": "通信",
    "159980.SZ": "有色",
    "518880.SH": "黄金",
    "513100.SH": "纳指",
    "513500.SH": "标普500",
    "513050.SH": "中概互联网",
    "513180.SH": "恒生科技",
    "511010.SH": "国债",
    "511220.SH": "城投债",
    "511880.SH": "货币",
}

ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物",
    "512170.SH": "医药生物",
    "512690.SH": "食品饮料",
    "512760.SH": "电子",
    "512480.SH": "电子",
    "512880.SH": "非银金融",
    "512800.SH": "银行",
    "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车",
    "515030.SH": "汽车",
    "515050.SH": "通信",
    "159980.SZ": "有色金属",
}
BROAD_ETFS = {
    "510300.SH",
    "510050.SH",
    "510500.SH",
    "512100.SH",
    "159915.SZ",
    "588000.SH",
}
FIXED_INCOME = {"511010.SH", "511220.SH", "511880.SH"}

# ═══════════════════════════════════════════════════════════════════════════════
# Factor Computation (reused from v3)
# ═══════════════════════════════════════════════════════════════════════════════


def _risk_mom(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return (np.exp(s * 250) - 1) * r2
    except np.linalg.LinAlgError:
        return np.nan


def _r2(arr: np.ndarray) -> float:
    if len(arr) < 5:
        return np.nan
    y = np.log(arr + 1e-10)
    x = np.arange(len(y))
    try:
        s, i = np.polyfit(x, y, 1)
        p = s * x + i
        ss_res = np.sum((y - p) ** 2)
        ss_tot = max(np.sum((y - np.mean(y)) ** 2), 1e-10)
        return 1 - ss_res / ss_tot
    except np.linalg.LinAlgError:
        return np.nan


def _volume_ratio(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    if len(arr) < 15:
        return np.nan
    deltas = np.diff(arr)
    gains = np.maximum(deltas, 0)
    losses = -np.minimum(deltas, 0)
    avg_g = np.mean(gains[-14:])
    avg_l = np.mean(losses[-14:])
    if avg_l == 0:
        return 100.0
    rs = avg_g / avg_l
    return 100.0 - 100.0 / (1.0 + rs)


def compute_beta_scores(close, volume, config, hs300_close=None):
    """Pre-compute beta factor scores. Returns (composite_score, {factor_name: df})."""
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = close / close.shift(20) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom60":
            fv = close / close.shift(60) - 1
            fv = fv.clip(-1, 10)
        elif factor == "mom10":
            fv = close / close.shift(10) - 1
            fv = fv.clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            fv = vol
        elif factor == "r2_20d":
            fv = close.rolling(20, min_periods=5).apply(_r2, raw=True)
        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue
        elif factor == "rsi_14":
            fv = close.rolling(20, min_periods=16).apply(_rsi, raw=True)
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                etf_ret = close / close.shift(20) - 1
                bench_ret = hs300_close / hs300_close.shift(20) - 1
                fv = etf_ret.sub(bench_ret, axis=0)
            else:
                continue
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    # Composite score (weighted sum)
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score, result


def compute_alpha_scores(close, volume, valuation, config):
    """Pre-compute alpha factor scores. Returns (composite_score, {factor_name: df})."""
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "quality":
            val_scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            n_components = 0
            if valuation and "pe_ratio" in valuation:
                ey = 1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
                val_scores += ey.rank(axis=1, pct=True).fillna(0) * 0.4
                n_components += 0.4
            if valuation and "dv_ratio" in valuation:
                dy = valuation["dv_ratio"].fillna(0)
                val_scores += dy.rank(axis=1, pct=True).fillna(0) * 0.3
                n_components += 0.3
            if valuation and "peg_ratio" in valuation:
                peg = valuation["peg_ratio"].replace(0, np.nan).abs()
                peg_inv = 1.0 / (peg + 1e-10)
                val_scores += peg_inv.rank(axis=1, pct=True).fillna(0) * 0.3
                n_components += 0.3
            result[factor] = val_scores / max(n_components, 0.01)
        elif factor == "value_multi":
            val_scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            n_components = 0
            if valuation:
                for col, w in [
                    ("pb_ratio", 0.35),
                    ("pe_ratio", 0.35),
                    ("ps_ratio", 0.30),
                ]:
                    if col in valuation:
                        inv = 1.0 / (valuation[col].replace(0, np.nan).abs() + 1e-10)
                        val_scores += inv.rank(axis=1, pct=True).fillna(0) * w
                        n_components += w
            result[factor] = val_scores / max(n_components, 0.01)
        elif factor == "turnover_mom":
            if valuation and "turnover_ratio" in valuation:
                tr = valuation["turnover_ratio"]
                result[factor] = (tr / tr.shift(20) - 1).clip(-5, 10)
            else:
                continue
        elif factor == "short_rev_5d":
            result[factor] = -(close / close.shift(5) - 1)
        elif factor == "size":
            if valuation and "market_cap" in valuation:
                mc = valuation["market_cap"].abs().replace(0, np.nan)
                result[factor] = 1.0 / (mc + 1e-10)
            else:
                continue
        elif factor == "mom20":
            result[factor] = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            vol = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
            result[factor] = vol
        elif factor == "lowvol_60d":
            vol = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)
            result[factor] = vol
        elif factor == "volume_20d":
            if volume is not None:
                result[factor] = volume.rolling(20, min_periods=5).apply(
                    _volume_ratio, raw=True
                )
            else:
                continue
        elif factor == "pb_inv":
            if valuation and "pb_ratio" in valuation:
                result[factor] = 1.0 / (
                    valuation["pb_ratio"].replace(0, np.nan).abs() + 1e-10
                )
            else:
                continue
        else:
            continue

    # Composite score
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            fv = result[factor]
            if factor in ("lowvol_20d", "lowvol_60d"):
                r = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
                score += (1 - r) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score, result


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════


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
    monthly_win = float((monthly > 0).mean())
    result = {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(monthly_win, 4),
    }
    if bench is not None:
        brets = bench.pct_change().dropna()
        ix = rets.index.intersection(brets.index)
        ex = rets.loc[ix] - brets.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(brets)) - 1
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(bench_ann, 4)
    year_rets = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            year_rets[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    result["year_ret"] = year_rets
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# PIT Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def build_pit_lookup(pit_df: pd.DataFrame) -> dict:
    pit_lookup = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        sub = pit_df[pit_df["trade_date"] == dt]
        pit_lookup[dt] = set(sub["symbol"].str.upper().tolist())
    return pit_lookup


def get_pit_stocks(dt, pit_lookup, close_cols):
    if pit_lookup is None:
        return close_cols
    dt = pd.Timestamp(dt)
    available = sorted(k for k in pit_lookup if k <= dt)
    if not available:
        return close_cols
    return pit_lookup[available[-1]] & close_cols


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engines
# ═══════════════════════════════════════════════════════════════════════════════


def run_beta_backtest(etf_close, etf_volume, beta_scores, hs300_close=None):
    """Pure Beta backtest (ETF rotation). Uses pre-computed scores."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in etf_close.index and yesterday in etf_close.index:
                    p_ret = (
                        etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1
                    )
                    dret += weight * p_ret if np.isfinite(p_ret) else 0.0
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today in rebal_dates:
            top = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            if top:
                w = 1.0 / len(top)
                if positions:
                    nav.iloc[i] *= 1 - ETF_COST
                positions = [(e, w) for e in top]
    return nav


def run_alpha_backtest(
    stock_close, stock_volume, stock_valuation, pit_lookup, alpha_scores, top_n=20
):
    """Pure Alpha backtest (direct HS300 stock selection). Pre-computed scores."""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if (
                    item in stock_close.columns
                    and today in stock_close.index
                    and yesterday in stock_close.index
                ):
                    try:
                        p_ret = (
                            stock_close.loc[today, item]
                            / stock_close.loc[yesterday, item]
                            - 1
                        )
                        dret += weight * p_ret if np.isfinite(p_ret) else 0.0
                    except (KeyError, ValueError):
                        pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today in rebal_dates:
            hs300_now = get_pit_stocks(yesterday, pit_lookup, set(stock_close.columns))
            valid = sorted(
                hs300_now & set(stock_close.columns) & set(alpha_scores.columns)
            )
            if len(valid) >= 5:
                tscores = alpha_scores.loc[yesterday, valid].dropna()
                if len(tscores) > 0:
                    top = (
                        tscores.sort_values(ascending=False).head(top_n).index.tolist()
                    )
                    w = 1.0 / len(top)
                    if positions:
                        nav.iloc[i] *= 1 - STOCK_COST
                    positions = [(s, w) for s in top]
                else:
                    positions = []
            else:
                positions = []
    return nav


def run_ba_backtest(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    stock_valuation,
    pit_lookup,
    hs300_industry,
    beta_scores,
    alpha_scores,
    hs300_close=None,
):
    """Full Beta+Alpha backtest. Uses pre-computed scores."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in etf_close.columns:
                    if today in etf_close.index and yesterday in etf_close.index:
                        p_ret = (
                            etf_close.loc[today, item] / etf_close.loc[yesterday, item]
                            - 1
                        )
                        dret += weight * p_ret if np.isfinite(p_ret) else 0.0
                elif item in stock_close.columns:
                    try:
                        p_ret = (
                            stock_close.loc[today, item]
                            / stock_close.loc[yesterday, item]
                            - 1
                        )
                        dret += weight * p_ret if np.isfinite(p_ret) else 0.0
                    except (KeyError, ValueError):
                        pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today in rebal_dates:
            hs300_now = get_pit_stocks(yesterday, pit_lookup, set(stock_close.columns))
            top_etfs = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0

            current_is_stock = False
            new_pos = []
            for e in top_etfs:
                mapping = ETF2IND.get(e, "__e__")
                if e in BROAD_ETFS or mapping == "__b__":
                    candidates = sorted(hs300_now & set(stock_close.columns))
                    if alpha_scores is not None and len(candidates) >= 5:
                        valid = [c for c in candidates if c in alpha_scores.columns]
                        if valid:
                            tscores = alpha_scores.loc[yesterday, valid].dropna()
                            if len(tscores) > 0:
                                top = (
                                    tscores.sort_values(ascending=False)
                                    .head(BROAD_TOP_N)
                                    .index.tolist()
                                )
                                sw = etf_w / len(top)
                                for s in top:
                                    new_pos.append((s, sw))
                                current_is_stock = True
                            else:
                                new_pos.append((e, etf_w))
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))
                elif isinstance(mapping, list):
                    if alpha_scores is None:
                        new_pos.append((e, etf_w))
                        continue
                    candidates = [
                        s
                        for s, ind in hs300_industry.items()
                        if ind in mapping
                        and s in hs300_now
                        and s in stock_close.columns
                    ]
                    if len(candidates) >= 3:
                        valid = [c for c in candidates if c in alpha_scores.columns]
                        if valid:
                            tscores = alpha_scores.loc[yesterday, valid].dropna()
                            if len(tscores) > 0:
                                top = (
                                    tscores.sort_values(ascending=False)
                                    .head(ALPHA_TOP_N)
                                    .index.tolist()
                                )
                                sw = etf_w / len(top)
                                for s in top:
                                    new_pos.append((s, sw))
                                current_is_stock = True
                            else:
                                new_pos.append((e, etf_w))
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))
                elif isinstance(mapping, str) and mapping in hs300_industry.values():
                    if alpha_scores is None:
                        new_pos.append((e, etf_w))
                        continue
                    candidates = [
                        s
                        for s, ind in hs300_industry.items()
                        if ind == mapping
                        and s in hs300_now
                        and s in stock_close.columns
                    ]
                    if len(candidates) >= 3:
                        valid = [c for c in candidates if c in alpha_scores.columns]
                        if valid:
                            tscores = alpha_scores.loc[yesterday, valid].dropna()
                            if len(tscores) > 0:
                                top = (
                                    tscores.sort_values(ascending=False)
                                    .head(ALPHA_TOP_N)
                                    .index.tolist()
                                )
                                sw = etf_w / len(top)
                                for s in top:
                                    new_pos.append((s, sw))
                                current_is_stock = True
                            else:
                                new_pos.append((e, etf_w))
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))
                else:
                    new_pos.append((e, etf_w))

            if new_pos:
                cost = STOCK_COST if current_is_stock else ETF_COST
                if positions:
                    nav.iloc[i] *= 1 - cost
                positions = new_pos
    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_etf_data(start, end):
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    df = df.drop_duplicates(["date", "symbol"])
    close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    volume = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"  ETFs: {close.shape}")
    return close, volume


def load_stock_data(symbols, start, end):
    """Load close/volume/valuation only for given symbols."""
    sym_str = ", ".join(repr(s.upper()) for s in symbols)

    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    print(f"  Stock close: {close.shape}")

    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    volume = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"  Stock volume: {volume.shape}")

    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date,
        pb_ratio, pe_ratio, ps_ratio, pcf_ratio, peg_ratio,
        dv_ratio, turnover_ratio, market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{start}' AND date <= '{end}'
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
        v = (
            df.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
        valuation[col] = v
    print(f"  Stock val: {len(valuation)} panels")
    return close, volume, valuation


def load_pit_and_industry():
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pit_lookup = build_pit_lookup(pit_df)
    hs300_syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
    print(f"  PIT: {len(pit_lookup)} snapshots, {len(hs300_syms)} unique symbols")

    ind_path = Path("data_cache/temp/hs300_industry.parquet")
    hs300_industry = {}
    if ind_path.exists():
        ind_df = pd.read_parquet(ind_path)
        col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
        hs300_industry = {
            k: v for k, v in zip(ind_df["symbol"], ind_df[col], strict=False) if pd.notna(v)
        }
        print(f"  Industry: {len(hs300_industry)} stocks mapped")
    return pit_lookup, hs300_syms, hs300_industry


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def slice_panel(p, period_start, period_end):
    """Slice a date-indexed DataFrame (or Series) to [period_start, period_end]."""
    return p.loc[period_start:period_end]


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("WALK-FORWARD VALIDATION v4 — Multi-Window Rolling Walk-Forward")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    for w in WINDOWS:
        ts, te = w["train"]
        vs, ve = w["test"]
        print(f"    {w['name']:20s}: Train {ts}→{te}, Test {vs}→{ve}")
    print()

    # ── Step 1: Load data once ──
    print("[1/6] Loading data...")
    etf_close_full, etf_volume_full = load_etf_data(DATA_START, DATA_END)
    pit_lookup, hs300_syms, hs300_industry = load_pit_and_industry()
    hs300_close_full = etf_close_full.get("510300.SH")
    stock_close_full, stock_volume_full, stock_val_full = load_stock_data(
        hs300_syms, DATA_START, DATA_END
    )
    print(f"  Total dates: {len(etf_close_full)}")

    # ── Step 2: Pre-compute Beta factor scores ──
    print("\n[2/6] Computing Beta factor scores (full range)...")
    beta_simple = {"risk_mom20": 1.0}
    beta_enhanced_v1 = {
        "mom20": 0.20,
        "mom60": 0.10,
        "rel_strength": 0.20,
        "rsi_14": 0.15,
        "lowvol_20d": 0.15,
        "volume_20d": 0.10,
        "mom10": 0.10,
    }
    beta_scores_simple, _ = compute_beta_scores(
        etf_close_full, etf_volume_full, beta_simple, hs300_close_full
    )
    beta_scores_enhanced, _ = compute_beta_scores(
        etf_close_full, etf_volume_full, beta_enhanced_v1, hs300_close_full
    )
    print(f"  Beta simple: {beta_scores_simple.shape}")
    print(f"  Beta enhanced: {beta_scores_enhanced.shape}")

    # ── Step 3: Pre-compute Alpha factor scores ──
    print("\n[3/6] Computing Alpha factor scores (full range)...")
    alpha_enhanced_v2 = {
        "quality": 0.25,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "mom20": 0.15,
        "short_rev_5d": 0.10,
        "lowvol_20d": 0.10,
        "size": 0.05,
    }
    alpha_scores_v2, _ = compute_alpha_scores(
        stock_close_full, stock_volume_full, stock_val_full, alpha_enhanced_v2
    )
    print(f"  Alpha v2: {alpha_scores_v2.shape}")

    # ── Step 4: Run walk-forward windows ──
    print("\n[4/6] Running walk-forward windows...")
    all_results = {}

    for wi, win in enumerate(WINDOWS):
        wn = win["name"]
        ts, te = win["train"]
        vs, ve = win["test"]
        print(f"\n  [{wi + 1}/{len(WINDOWS)}] {wn}")
        print(f"    Train: {ts} → {te}  |  Test: {vs} → {ve}")

        # Slice data
        ef_train = slice_panel(etf_close_full, ts, te)
        ef_test = slice_panel(etf_close_full, vs, ve)
        ev_train = slice_panel(etf_volume_full, ts, te)
        ev_test = slice_panel(etf_volume_full, vs, ve)
        sc_train = slice_panel(stock_close_full, ts, te)
        sc_test = slice_panel(stock_close_full, vs, ve)
        sv_train = slice_panel(stock_volume_full, ts, te)
        sv_test = slice_panel(stock_volume_full, vs, ve)
        svv_train = {k: slice_panel(v, ts, te) for k, v in stock_val_full.items()}
        svv_test = {k: slice_panel(v, vs, ve) for k, v in stock_val_full.items()}
        hsc_train = (
            slice_panel(hs300_close_full, ts, te)
            if hs300_close_full is not None
            else None
        )
        hsc_test = (
            slice_panel(hs300_close_full, vs, ve)
            if hs300_close_full is not None
            else None
        )

        # Slice pre-computed scores
        bs_simple_train = slice_panel(beta_scores_simple, ts, te)
        bs_simple_test = slice_panel(beta_scores_simple, vs, ve)
        bs_enhanced_train = slice_panel(beta_scores_enhanced, ts, te)
        bs_enhanced_test = slice_panel(beta_scores_enhanced, vs, ve)
        ac_v2_train = slice_panel(alpha_scores_v2, ts, te)
        ac_v2_test = slice_panel(alpha_scores_v2, vs, ve)

        # ── 1. PB_v6_simple ──
        nav = run_beta_backtest(ef_train, ev_train, bs_simple_train, hsc_train)
        all_results[f"{wn}_PB_simple_IS"] = m = compute_metrics(nav, hsc_train)
        is_shp = m.get("sharpe", 0)

        nav = run_beta_backtest(ef_test, ev_test, bs_simple_test, hsc_test)
        all_results[f"{wn}_PB_simple_OOS"] = m = compute_metrics(nav, hsc_test)
        oos_shp = m.get("sharpe", 0)
        print(
            f"      PB_simple: IS={is_shp:+.3f} → OOS={oos_shp:+.3f} (Δ={oos_shp - is_shp:+.3f})"
        )

        # ── 2. PB_enhanced ──
        nav = run_beta_backtest(ef_train, ev_train, bs_enhanced_train, hsc_train)
        all_results[f"{wn}_PB_enhanced_IS"] = m = compute_metrics(nav, hsc_train)
        is_shp = m.get("sharpe", 0)

        nav = run_beta_backtest(ef_test, ev_test, bs_enhanced_test, hsc_test)
        all_results[f"{wn}_PB_enhanced_OOS"] = m = compute_metrics(nav, hsc_test)
        oos_shp = m.get("sharpe", 0)
        print(
            f"      PB_enhanced: IS={is_shp:+.3f} → OOS={oos_shp:+.3f} (Δ={oos_shp - is_shp:+.3f})"
        )

        # ── 3. Pure Alpha ──
        nav = run_alpha_backtest(
            sc_train, sv_train, svv_train, pit_lookup, ac_v2_train, top_n=20
        )
        all_results[f"{wn}_PureAlpha_IS"] = m = compute_metrics(nav, hsc_train)
        is_shp = m.get("sharpe", 0)

        nav = run_alpha_backtest(
            sc_test, sv_test, svv_test, pit_lookup, ac_v2_test, top_n=20
        )
        all_results[f"{wn}_PureAlpha_OOS"] = m = compute_metrics(nav, hsc_test)
        oos_shp = m.get("sharpe", 0)
        print(
            f"      PureAlpha: IS={is_shp:+.3f} → OOS={oos_shp:+.3f} (Δ={oos_shp - is_shp:+.3f})"
        )

        # ── 4. Beta+Alpha combo ──
        nav = run_ba_backtest(
            ef_train,
            ev_train,
            sc_train,
            sv_train,
            svv_train,
            pit_lookup,
            hs300_industry,
            bs_simple_train,
            ac_v2_train,
            hsc_train,
        )
        all_results[f"{wn}_BA_IS"] = m = compute_metrics(nav, hsc_train)
        is_shp = m.get("sharpe", 0)

        nav = run_ba_backtest(
            ef_test,
            ev_test,
            sc_test,
            sv_test,
            svv_test,
            pit_lookup,
            hs300_industry,
            bs_simple_test,
            ac_v2_test,
            hsc_test,
        )
        all_results[f"{wn}_BA_OOS"] = m = compute_metrics(nav, hsc_test)
        oos_shp = m.get("sharpe", 0)
        print(
            f"      BA:       IS={is_shp:+.3f} → OOS={oos_shp:+.3f} (Δ={oos_shp - is_shp:+.3f})"
        )

    # ── Step 5: Aggregate ──
    print("\n[5/6] Aggregating results...")

    strategy_labels = [
        ("PB_simple", "PB_simple_IS", "PB_simple_OOS"),
        ("PB_enhanced", "PB_enhanced_IS", "PB_enhanced_OOS"),
        ("PureAlpha", "PureAlpha_IS", "PureAlpha_OOS"),
        ("BA", "BA_IS", "BA_OOS"),
    ]

    aggregate = {}
    for label, is_key, oos_key in strategy_labels:
        decay_list = []
        oos_sharpe_list = []
        oos_ann_list = []
        is_ann_list = []
        oos_calmar_list = []
        beats_bench = 0
        total_windows = 0

        for win in WINDOWS:
            wn = win["name"]
            isk = f"{wn}_{is_key}"
            oosk = f"{wn}_{oos_key}"
            if isk in all_results and oosk in all_results:
                m_is = all_results[isk]
                m_oos = all_results[oosk]
                decay_list.append(m_oos.get("sharpe", 0) - m_is.get("sharpe", 0))
                oos_sharpe_list.append(m_oos.get("sharpe", 0))
                oos_ann_list.append(m_oos.get("ann_ret", 0))
                is_ann_list.append(m_is.get("ann_ret", 0))
                oos_calmar_list.append(m_oos.get("calmar", 0))
                bench_ann = m_oos.get("bench_ann", 0)
                if m_oos.get("ann_ret", 0) > max(bench_ann, 0):
                    beats_bench += 1
                total_windows += 1

        if total_windows > 0:
            pos_win = sum(1 for s in oos_sharpe_list if s > 0)
            aggregate[label] = {
                "n_windows": total_windows,
                "avg_oos_sharpe": round(float(np.mean(oos_sharpe_list)), 4),
                "std_oos_sharpe": round(float(np.std(oos_sharpe_list)), 4),
                "avg_oos_annret": round(float(np.mean(oos_ann_list)), 4),
                "avg_oos_calmar": round(float(np.mean(oos_calmar_list)), 4),
                "avg_is_annret": round(float(np.mean(is_ann_list)), 4),
                "avg_decay": round(float(np.mean(decay_list)), 4),
                "oos_sharpe_win_rate": round(pos_win / total_windows, 3),
                "beats_bench_rate": round(beats_bench / total_windows, 3),
                "max_oos_sharpe": round(float(max(oos_sharpe_list)), 4),
                "min_oos_sharpe": round(float(min(oos_sharpe_list)), 4),
            }

    # ── Step 6: Summary Report ──
    print("\n" + "=" * 120)
    print("SUMMARY — 8-Window Rolling Walk-Forward")
    print("=" * 120)

    print("\n[Per-Window OOS Sharpe & AnnRet]")
    header = f"{'Window':<20}"
    for label, _, _ in strategy_labels:
        header += f"  {label + ' Shp':>10} {label + ' Ret':>8}"
    print(header)
    print("-" * len(header))

    for win in WINDOWS:
        wn = win["name"]
        row = f"{wn:<20}"
        for label, is_key, oos_key in strategy_labels:
            oosk = f"{wn}_{oos_key}"
            if oosk in all_results:
                m = all_results[oosk]
                row += f"  {m.get('sharpe', 0):>+8.3f}  {m.get('ann_ret', 0) * 100:>+6.1f}%"
            else:
                row += f"  {'N/A':>10} {'N/A':>8}"
        print(row)

    print("\n[Aggregate Statistics Across 8 Windows]")
    agg_header = (
        f"{'Strategy':<18} {'AvgOOSShp':>10} {'StdOOSShp':>10} "
        f"{'AvgCalmar':>10} {'ShpWin%':>8} {'BeatBmk%':>9} "
        f"{'AvgDecay':>9} {'MinShp':>8} {'MaxShp':>8}"
    )
    print(agg_header)
    print("-" * len(agg_header))
    for label in [s[0] for s in strategy_labels]:
        if label in aggregate:
            a = aggregate[label]
            print(
                f"{label:<18} {a['avg_oos_sharpe']:>+8.3f}  {a['std_oos_sharpe']:>8.3f}  "
                f"{a['avg_oos_calmar']:>8.3f}  {a['oos_sharpe_win_rate']:>6.0%}  "
                f"{a['beats_bench_rate']:>7.0%}  {a['avg_decay']:>+8.3f}  "
                f"{a['min_oos_sharpe']:>+8.3f}  {a['max_oos_sharpe']:>+8.3f}"
            )

    # HS300 benchmark per window
    print("\n[HS300 Benchmark per Window]")
    hs300_lines = []
    for win in WINDOWS:
        vs, ve = win["test"]
        hs300_slice = slice_panel(hs300_close_full, vs, ve)
        if hs300_slice is not None and len(hs300_slice) > 1:
            m = compute_metrics(hs300_slice / hs300_slice.iloc[0])
            hs300_lines.append(
                f"  {win['name']:20s}: AnnRet={m.get('ann_ret', 0) * 100:+6.2f}% Sharpe={m.get('sharpe', 0):+.3f}"
            )
    for line in hs300_lines:
        print(line)

    # Key takeaways
    print("\n" + "=" * 120)
    print("KEY TAKEAWAYS")
    print("=" * 120)

    for label in [s[0] for s in strategy_labels]:
        if label in aggregate:
            a = aggregate[label]
            sharpe_str = (
                f"OOS Sharpe μ={a['avg_oos_sharpe']:+.3f} σ={a['std_oos_sharpe']:.3f} "
                f"(range {a['min_oos_sharpe']:+.3f}~{a['max_oos_sharpe']:+.3f})"
            )
            win_str = (
                f"Win%={a['oos_sharpe_win_rate']:.0%} positive OOS, "
                f"BeatBmk={a['beats_bench_rate']:.0%}"
            )
            calmar_str = f"Avg Calmar={a.get('avg_oos_calmar', 0):.3f}"

            avg_shp = a["avg_oos_sharpe"]
            std_shp = a["std_oos_sharpe"]
            win_rate = a["oos_sharpe_win_rate"]

            if avg_shp > 0.3 and win_rate >= 0.625:
                verdict = "Robust edge detected — consistent across regimes"
            elif avg_shp > 0 and win_rate >= 0.5:
                verdict = "Marginal — positive average but inconsistent"
            elif avg_shp > 0.3:
                verdict = "Strong on average but high variance — regime dependent"
            else:
                verdict = "No reliable edge — Sharpe near zero or negative on average"

            print(f"\n  {label}:")
            print(f"    {sharpe_str}")
            print(f"    {win_str} | {calmar_str}")
            print(f"    Verdict: {verdict}")

    # Regime dependence
    print("\n  [Regime Dependence]")
    pb_label = "PB_simple"
    if pb_label in aggregate:
        a = aggregate[pb_label]
        std_shp = a["std_oos_sharpe"]
        avg_shp = a["avg_oos_sharpe"]
        if abs(avg_shp) > 0 and std_shp / abs(avg_shp) > 1.5:
            print(
                f"    HIGH: OOS Sharpe σ={std_shp:.3f} vs μ={avg_shp:.3f} (ratio={std_shp / abs(avg_shp):.1f}x)"
            )
        elif std_shp / abs(avg_shp) > 0.8 and abs(avg_shp) > 0:
            print(f"    MODERATE: OOS Sharpe σ={std_shp:.3f} vs μ={avg_shp:.3f}")
        else:
            print(f"    LOW: OOS Sharpe σ={std_shp:.3f} vs μ={avg_shp:.3f}")

    # Best/worst windows
    print("\n  [Best/Worst Test Periods per Strategy]")
    for label in [s[0] for s in strategy_labels]:
        best_shp = -999
        worst_shp = 999
        best_win = ""
        worst_win = ""
        for win in WINDOWS:
            wn = win["name"]
            oosk = f"{wn}_{label}_OOS"
            if oosk in all_results:
                shp = all_results[oosk].get("sharpe", 0)
                if shp > best_shp:
                    best_shp = shp
                    best_win = wn
                if shp < worst_shp:
                    worst_shp = shp
                    worst_win = wn
        print(
            f"  {label:<15}: Best={best_win:20s} (Shp {best_shp:+.3f}), Worst={worst_win:20s} (Shp {worst_shp:+.3f})"
        )

    # ── Save ──
    print(f"\n{'=' * 60}")
    print(f"Total time: {time.time() - t0:.0f}s")
    print(f"Saved: {OUT}")

    result_data = {
        "config": {
            "n_windows": len(WINDOWS),
            "windows": [
                {
                    "name": w["name"],
                    "train": f"{w['train'][0]}~{w['train'][1]}",
                    "test": f"{w['test'][0]}~{w['test'][1]}",
                }
                for w in WINDOWS
            ],
            "cost_bps": {
                "etf_round_trip": ETF_COST * 10000,
                "stock_round_trip": STOCK_COST * 10000,
            },
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    print("Done.")


if __name__ == "__main__":
    main()
