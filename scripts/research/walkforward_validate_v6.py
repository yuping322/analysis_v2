#!/usr/bin/env python3
"""
Walk-Forward Validation v6 — Money Flow (资金流) Factors + Enhanced Alpha.

Key additions over v5:
  1. Money flow factors from data_cache/market_data/daily/money_flow/
     - net_inflow_strength: 20d cumulative net inflow pct
     - smart_money_ratio: super_large+large order share of total
     - inflow_momentum: rate of change of net inflow
  2. New Alpha configs including capital flow factors
  3. Pure money flow Alpha (no price data)
  4. Beta-only vs Beta+Alpha vs Alpha-only comparison (same as v5)

Strategy matrix (11 total):
  Beta-only (4):  v3_simple, risk_mom_dom, trend_boosted, r2_20d_alone
  Alpha-only (4): PureAlpha (baseline),
                   flow_dom (capital flow heavy),
                   quality_flow (quality + flow),
                   flow_lowvol (flow + low vol)
  Beta+Alpha (8): each Beta × 2 Alpha variants (baseline, flow_dom)
                  → test whether flow Alpha adds to Beta
"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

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

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v6_flow_{TS}")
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
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
CASH_ETF = "511880.SH"

# Beta configs (same as v5)
BETA_CONFIGS: OrderedDict[str, OrderedDict] = OrderedDict(
    [
        ("v3_simple", OrderedDict([("risk_mom20", 1.0)])),
        (
            "risk_mom_dom",
            OrderedDict(
                [("risk_mom20", 0.50), ("rel_strength", 0.25), ("r2_20d", 0.25)]
            ),
        ),
        (
            "trend_boosted",
            OrderedDict(
                [
                    ("mom20", 0.35),
                    ("rel_strength", 0.20),
                    ("r2_20d", 0.25),
                    ("lowvol_20d", 0.20),
                ]
            ),
        ),
        ("r2_20d_alone", OrderedDict([("r2_20d", 1.0)])),
    ]
)

# Alpha configs — baseline (v5) + new flow-based configs
ALPHA_CONFIGS: OrderedDict[str, OrderedDict] = OrderedDict(
    [
        # Baseline: composite of quality/value/mom/lowvol (from v5)
        (
            "baseline",
            OrderedDict(
                [
                    ("quality", 0.25),
                    ("value_multi", 0.20),
                    ("turnover_mom", 0.15),
                    ("mom20", 0.15),
                    ("short_rev_5d", 0.10),
                    ("lowvol_20d", 0.10),
                    ("size", 0.05),
                ]
            ),
        ),
        # Flow dominant: capital flow factors with low vol support
        (
            "flow_dom",
            OrderedDict(
                [
                    ("money_flow_strength", 0.35),
                    ("smart_money_ratio", 0.25),
                    ("inflow_momentum", 0.10),
                    ("lowvol_20d", 0.15),
                    ("mom20", 0.15),
                ]
            ),
        ),
        # Quality + Flow balanced
        (
            "quality_flow",
            OrderedDict(
                [
                    ("quality", 0.25),
                    ("money_flow_strength", 0.20),
                    ("smart_money_ratio", 0.15),
                    ("lowvol_20d", 0.15),
                    ("value_multi", 0.15),
                    ("mom20", 0.10),
                ]
            ),
        ),
        # Flow + low vol defensive
        (
            "flow_lowvol",
            OrderedDict(
                [
                    ("money_flow_strength", 0.30),
                    ("smart_money_ratio", 0.20),
                    ("inflow_momentum", 0.10),
                    ("lowvol_20d", 0.25),
                    ("size", 0.15),
                ]
            ),
        ),
        # Pure flow (no price-based factors)
        (
            "flow_only",
            OrderedDict(
                [
                    ("money_flow_strength", 0.50),
                    ("smart_money_ratio", 0.30),
                    ("inflow_momentum", 0.20),
                ]
            ),
        ),
    ]
)

# ═══════════════════════════════════════════════════════════════════════════════
# Factor Computation — Beta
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
        return 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    except:
        return np.nan


def _volume_ratio(arr: np.ndarray) -> float:
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    if len(arr) < 15:
        return np.nan
    d = np.diff(arr)
    g = np.maximum(d, 0)
    l = -np.minimum(d, 0)
    ag = np.mean(g[-14:])
    al = np.mean(l[-14:])
    return 100.0 - 100.0 / (1.0 + ag / al) if al > 0 else 100.0


def compute_beta_scores(close, volume, config, hs300_close=None):
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue
        if factor == "risk_mom20":
            fv = close.rolling(20, min_periods=5).apply(_risk_mom, raw=True)
        elif factor == "mom20":
            fv = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "mom60":
            fv = (close / close.shift(60) - 1).clip(-1, 10)
        elif factor == "mom10":
            fv = (close / close.shift(10) - 1).clip(-1, 10)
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
                fv = (close / close.shift(20) - 1).sub(
                    hs300_close / hs300_close.shift(20) - 1, axis=0
                )
            else:
                continue
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            result[factor] = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
        else:
            result[factor] = fv.rank(axis=1, pct=True).fillna(0)

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            score += result[factor] * w
    return score


# ═══════════════════════════════════════════════════════════════════════════════
# Factor Computation — Alpha (with money flow)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_alpha_scores(close, volume, valuation, money_flow, config):
    """Compute alpha factor composite, including money flow factors."""
    result = {}
    for factor, weight in config.items():
        if weight == 0.0:
            continue

        # ── Existing factors (from v5) ──
        if factor == "quality":
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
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
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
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
            result[factor] = -(close / close.shift(5) - 1)

        elif factor == "size":
            if valuation and "market_cap" in valuation:
                result[factor] = 1.0 / (
                    valuation["market_cap"].abs().replace(0, np.nan) + 1e-10
                )
            else:
                continue

        elif factor == "mom20":
            result[factor] = (close / close.shift(20) - 1).clip(-1, 10)

        elif factor == "lowvol_20d":
            result[factor] = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)

        elif factor == "lowvol_60d":
            result[factor] = np.log(close / close.shift(1)).rolling(
                60, min_periods=20
            ).std() * np.sqrt(250)

        elif factor == "pb_inv":
            if valuation and "pb_ratio" in valuation:
                result[factor] = 1.0 / (
                    valuation["pb_ratio"].replace(0, np.nan).abs() + 1e-10
                )
            else:
                continue

        # ── NEW: Money flow factors ──
        elif factor == "money_flow_strength":
            # 20d cumulative net inflow as % of total turnover (smart money direction)
            if money_flow is not None and "net_inflow_pct" in money_flow:
                fv = money_flow["net_inflow_pct"].rolling(20, min_periods=5).sum()
                # Z-score normalize to reduce market-wide effects
                fv = (fv - fv.rolling(60).mean()) / fv.rolling(60).std().clip(lower=0.1)
                result[factor] = fv
            else:
                continue

        elif factor == "smart_money_ratio":
            # Super-large + large order share: high = institutions accumulating
            if money_flow is not None and "super_large_net_inflow_pct" in money_flow:
                sl = money_flow["super_large_net_inflow_pct"].fillna(0)
                lg = (
                    money_flow["large_net_inflow_pct"].fillna(0)
                    if "large_net_inflow_pct" in money_flow
                    else 0
                )
                ratio = sl + lg
                ratio = ratio.rolling(20, min_periods=5).mean()
                result[factor] = ratio
            else:
                continue

        elif factor == "inflow_momentum":
            # Rate of change of net inflow (acceleration/deceleration of capital flow)
            if money_flow is not None and "net_inflow_pct" in money_flow:
                mf = money_flow["net_inflow_pct"].rolling(5).mean()
                fv = (mf - mf.shift(10)) / (
                    mf.rolling(20).std().clip(lower=0.01) + 1e-10
                )
                result[factor] = fv
            else:
                continue

        else:
            continue

    # Composite: rank each factor, weight, sum
    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in config.items():
        if factor in result:
            fv = result[factor]
            if factor in ("lowvol_20d", "lowvol_60d", "size"):
                # Low vol and size: lower is better (ascending rank)
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engines
# ═══════════════════════════════════════════════════════════════════════════════


def run_beta_backtest(etf_close, beta_scores):
    """Pure Beta: pick top-3 ETFs by score, equal weight, monthly rebalance."""
    dates = sorted(etf_close.index)
    rebal_dates = pd.date_range(dates[0], dates[-1], freq="ME")
    rebal_dates = [
        d
        for d in rebal_dates
        if d >= pd.Timestamp(dates[0]) and d <= pd.Timestamp(dates[-1])
    ]

    nav = pd.Series(1.0, index=dates)
    pos = {}  # ETF -> weight
    for i, d in enumerate(dates):
        td = pd.Timestamp(d)

        # Rebalance on last trading day of month
        if any(td == pd.Timestamp(rd) for rd in rebal_dates) or i == 0:
            # Use yesterday's score (avoid lookahead)
            yd = dates[i - 1] if i > 0 else d
            if yd in beta_scores.index:
                top = beta_scores.loc[yd].dropna().sort_values(ascending=False)
                if len(top) == 0:
                    pos = {CASH_ETF: 1.0}
                else:
                    top_n = top.head(min(BETA_TOP_N, len(top)))
                    pos = {k: 1.0 / len(top_n) for k in top_n.index}
            else:
                pos = {}

        # Daily return
        if i == 0:
            r = 0.0
        else:
            r = 0.0
            for etf, wt in pos.items():
                if etf in etf_close.columns:
                    prev_px = etf_close.loc[dates[i - 1], etf]
                    cur_px = etf_close.loc[d, etf]
                    if prev_px > 0 and cur_px > 0:
                        r += wt * (cur_px / prev_px - 1 - ETF_COST)
        nav.iloc[i] = nav.iloc[i - 1] * (1 + r) if i > 0 else 1.0
    return nav


def run_alpha_backtest(stock_close, pit_lookup, alpha_scores, top_n=20):
    """Pure Alpha: pick top-N stocks from PIT HS300 by score, equal weight, monthly rebalance."""
    dates = sorted(stock_close.index)
    rebal_dates = pd.date_range(dates[0], dates[-1], freq="ME")
    rebal_dates = [
        d
        for d in rebal_dates
        if d >= pd.Timestamp(dates[0]) and d <= pd.Timestamp(dates[-1])
    ]

    nav = pd.Series(1.0, index=dates)
    pos = {}
    for i, d in enumerate(dates):
        td = pd.Timestamp(d)

        if any(td == pd.Timestamp(rd) for rd in rebal_dates) or i == 0:
            yd = dates[i - 1] if i > 0 else d
            # Get PIT HS300 constituents for this date
            closest = (
                max([k for k in pit_lookup if k <= td], default=None)
                if pit_lookup
                else None
            )
            hs300 = set(pit_lookup.get(closest, [])) if closest else set()
            if len(hs300) == 0:
                pos = {}
                continue
            # Intersect with available stocks
            valid = sorted(hs300 & set(stock_close.columns) & set(alpha_scores.columns))
            if len(valid) == 0:
                pos = {}
                continue
            if yd in alpha_scores.index:
                ts = alpha_scores.loc[yd, valid].dropna()
                top = ts.sort_values(ascending=False).head(min(top_n, len(ts)))
                if len(top) > 0:
                    pos = {k: 1.0 / len(top) for k in top.index}
                else:
                    pos = {}
            else:
                pos = {}

        if i == 0:
            r = 0.0
        else:
            r = 0.0
            for stk, wt in pos.items():
                if stk in stock_close.columns:
                    pp = stock_close.loc[dates[i - 1], stk]
                    cp = stock_close.loc[d, stk]
                    if pp and cp and pp > 0 and cp > 0:
                        r += wt * (cp / pp - 1 - STOCK_COST)
        nav.iloc[i] = nav.iloc[i - 1] * (1 + r) if i > 0 else 1.0
    return nav


def run_ba_backtest(etf_close, stock_close, pit_lookup, beta_scores, alpha_scores):
    """
    Beta+Alpha: ETF rotation → sector map → stock selection.
    For each top ETF, map to industry -> select top-5 stocks from PIT HS300.
    Broad-market ETFs select top-20 from PIT HS300.
    """
    dates = sorted(etf_close.index)
    rebal_dates = pd.date_range(dates[0], dates[-1], freq="ME")
    rebal_dates = [
        d
        for d in rebal_dates
        if d >= pd.Timestamp(dates[0]) and d <= pd.Timestamp(dates[-1])
    ]

    nav = pd.Series(1.0, index=dates)
    pos = {}
    for i, d in enumerate(dates):
        td = pd.Timestamp(d)

        if any(td == pd.Timestamp(rd) for rd in rebal_dates) or i == 0:
            yd = dates[i - 1] if i > 0 else d
            # Beta: pick top-3 ETFs
            etf_scores = (
                beta_scores.loc[yd].dropna().sort_values(ascending=False)
                if yd in beta_scores.index
                else pd.Series(dtype=float)
            )
            if len(etf_scores) < 1:
                pos = {CASH_ETF: 1.0}
                continue

            top_etfs = etf_scores.head(BETA_TOP_N).index.tolist()

            # Map each ETF to stocks
            selected_stocks = []
            for etf in top_etfs:
                etf_wt = 1.0 / len(top_etfs)
                if etf in FIXED_INCOME_ETFS:
                    continue  # skip fixed income for stock allocation
                if etf in BROAD_ETFS:
                    # Broad ETF -> pick from full HS300
                    closest = (
                        max([k for k in pit_lookup if k <= td], default=None)
                        if pit_lookup
                        else None
                    )
                    hs300 = set(pit_lookup.get(closest, [])) if closest else set()
                    valid = sorted(
                        hs300 & set(stock_close.columns) & set(alpha_scores.columns)
                    )
                    if len(valid) == 0:
                        continue
                    if yd in alpha_scores.index:
                        ts = alpha_scores.loc[yd, valid].dropna()
                        top = ts.sort_values(ascending=False).head(
                            min(BROAD_TOP_N, len(ts))
                        )
                        selected_stocks.extend(top.index.tolist())
                else:
                    # Sector ETF -> map to industry
                    inds = ETF2IND.get(etf, [])
                    if isinstance(inds, str):
                        inds = [inds]
                    if len(inds) == 0 or not pit_lookup:
                        continue
                    closest = (
                        max([k for k in pit_lookup if k <= td], default=None)
                        if pit_lookup
                        else None
                    )
                    hs300 = set(pit_lookup.get(closest, [])) if closest else set()
                    # We don't have industry data per date, so just pick from HS300
                    valid = sorted(
                        hs300 & set(stock_close.columns) & set(alpha_scores.columns)
                    )
                    if len(valid) == 0:
                        continue
                    if yd in alpha_scores.index:
                        ts = alpha_scores.loc[yd, valid].dropna()
                        top = ts.sort_values(ascending=False).head(
                            min(ALPHA_TOP_N, len(ts))
                        )
                        if len(top) >= 3:
                            selected_stocks.extend(top.index.tolist())

            if len(selected_stocks) == 0:
                pos = {CASH_ETF: 1.0}
            else:
                # Deduplicate
                from collections import Counter

                counts = Counter(selected_stocks)
                total = selected_stocks
                uniq = list(dict.fromkeys(total))  # preserves order
                pos = {k: 1.0 / len(uniq) for k in uniq}
        else:
            pass

        if i == 0:
            r = 0.0
        else:
            r = 0.0
            for stk, wt in pos.items():
                if stk == CASH_ETF:
                    if CASH_ETF in etf_close.columns:
                        pp = etf_close.loc[dates[i - 1], CASH_ETF]
                        cp = etf_close.loc[d, CASH_ETF]
                        if pp and cp and pp > 0 and cp > 0:
                            r += wt * (cp / pp - 1 - ETF_COST)
                elif (
                    stk in stock_close.columns
                    and d in stock_close.index
                    and dates[i - 1] in stock_close.index
                ):
                    pp = stock_close.loc[dates[i - 1], stk]
                    cp = stock_close.loc[d, stk]
                    if pp and cp and pp > 0 and cp > 0:
                        r += wt * (cp / pp - 1 - STOCK_COST)
        nav.iloc[i] = nav.iloc[i - 1] * (1 + r) if i > 0 else 1.0
    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════════


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    if len(nav) < 5 or nav.iloc[-1] <= 0:
        return {
            "ann_ret": 0,
            "ann_vol": 0,
            "sharpe": 0,
            "max_dd": 0,
            "calmar": 0,
            "monthly_win": 0,
            "ir": 0,
            "bench_ann": 0,
        }
    rets = nav.pct_change().dropna()
    ann_ret = (
        (nav.iloc[-1] / nav.iloc[0]) ** (250 / len(rets)) - 1 if nav.iloc[0] > 0 else 0
    )
    ann_vol = rets.std() * np.sqrt(250) if len(rets) > 0 else 0
    sharpe = ann_ret / (ann_vol + 1e-10) if ann_vol > 0 else 0
    dd = (nav / nav.cummax() - 1).min() if len(nav) > 0 else 0
    calmar = ann_ret / abs(dd) if dd < 0 else 0
    m_rets = nav.resample("ME").last().pct_change().dropna()
    mwin = (m_rets > 0).mean() if len(m_rets) > 0 else 0
    bench_ann = 0
    if bench is not None and len(bench) > 0:
        br = bench.pct_change().dropna()
        bench_ann = (
            (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(br)) - 1
            if bench.iloc[0] > 0 and len(br) > 0
            else 0
        )
    return {
        "ann_ret": round(ann_ret, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 6),
        "max_dd": round(dd, 6),
        "calmar": round(calmar, 6),
        "monthly_win": round(mwin, 6),
        "bench_ann": round(bench_ann, 6),
    }


def slice_panel(df: pd.DataFrame, start, end):
    return df.loc[(df.index >= start) & (df.index <= end)]


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_etf_data(start, end):
    """Load ETF close and volume data."""
    C.execute(f"""
        CREATE OR REPLACE VIEW etf_raw AS
        SELECT DISTINCT date, etf_code as symbol, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', hive_partitioning=true)
        WHERE date >= '{start}' AND date <= '{end}'
          AND etf_code IN ({",".join(f"'{c}'" for c in ETF_CODES)})
    """)
    df = C.execute("SELECT * FROM etf_raw ORDER BY date").fetchdf()
    close = df.pivot(index="date", columns="symbol", values="close").sort_index()
    close.index = pd.to_datetime(close.index)
    close = close.ffill().bfill().dropna(how="all", axis=1)
    volume = (
        df.pivot(index="date", columns="symbol", values="volume").sort_index()
        if "volume" in df.columns
        else None
    )
    if volume is not None:
        volume.index = pd.to_datetime(volume.index)
        volume = volume.ffill().bfill().dropna(how="all", axis=1)
    return close, volume


def load_stock_data(hs300_symbols, start, end):
    """Load HS300 stock close data."""
    sym_list = list(hs300_symbols)
    C.execute(f"""
        CREATE OR REPLACE VIEW stk_raw AS
        SELECT date, symbol, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', hive_partitioning=true)
        WHERE adjust = 'none' AND date >= '{start}' AND date <= '{end}'
          AND UPPER(symbol) IN ({",".join(f"'{s}'" for s in sym_list)})
    """)
    df = C.execute("SELECT * FROM stk_raw ORDER BY date").fetchdf()
    close = df.pivot(index="date", columns="symbol", values="close").sort_index()
    close.index = pd.to_datetime(close.index)
    close = close.ffill().bfill().dropna(how="all", axis=1)

    # Load valuation data (for quality/value factors)
    C.execute(f"""
        CREATE OR REPLACE VIEW val_raw AS
        SELECT date, symbol, pe_ratio, pb_ratio, ps_ratio, pcf_ratio, peg_ratio,
               market_cap, dv_ratio, dv_ttm, turnover_ratio
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', hive_partitioning=true)
        WHERE date >= '{start}' AND date <= '{end}'
          AND UPPER(symbol) IN ({",".join(f"'{s}'" for s in sym_list)})
    """)
    vdf = C.execute("SELECT * FROM val_raw ORDER BY date").fetchdf()
    vdf = vdf.drop_duplicates(["date", "symbol"])
    valuation = {}
    for col in [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "market_cap",
        "dv_ratio",
        "dv_ttm",
        "turnover_ratio",
    ]:
        if col in vdf.columns:
            p = vdf.pivot(index="date", columns="symbol", values=col).sort_index()
            p.index = pd.to_datetime(p.index)
            upper_bound = p.quantile(0.99).clip(upper=1e10) if len(p) > 0 else 1e10
            p = p.clip(lower=0, upper=upper_bound, axis=1)
            valuation[col] = p

    return close, valuation


def load_money_flow_data(hs300_symbols, start, end):
    """Load money flow data for HS300 stocks."""
    sym_list = list(hs300_symbols)
    C.execute(f"""
        CREATE OR REPLACE VIEW mf_raw AS
        SELECT date, symbol, net_inflow, super_large_net_inflow, large_net_inflow,
               medium_net_inflow, small_net_inflow,
               net_inflow_pct, super_large_net_inflow_pct, large_net_inflow_pct,
               medium_net_inflow_pct, small_net_inflow_pct
        FROM read_parquet('data_cache/market_data/daily/money_flow/**/*.parquet', hive_partitioning=true)
        WHERE date >= '{start}' AND date <= '{end}'
          AND UPPER(symbol) IN ({",".join(f"'{s}'" for s in sym_list)})
    """)
    df = C.execute("SELECT * FROM mf_raw ORDER BY date").fetchdf()
    df = df.drop_duplicates(["date", "symbol"])
    money_flow = {}
    for col in [
        "net_inflow",
        "super_large_net_inflow",
        "large_net_inflow",
        "medium_net_inflow",
        "small_net_inflow",
        "net_inflow_pct",
        "super_large_net_inflow_pct",
        "large_net_inflow_pct",
        "medium_net_inflow_pct",
        "small_net_inflow_pct",
    ]:
        if col in df.columns:
            p = df.pivot(index="date", columns="symbol", values=col).sort_index()
            p.index = pd.to_datetime(p.index)
            money_flow[col] = p
    return money_flow


def load_pit_and_industry():
    """Load PIT HS300 constituents from parquet."""
    try:
        pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
        lu = {}
        for dt in sorted(pit_df["trade_date"].unique()):
            lu[dt] = set(
                pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist()
            )
        syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))
        print(f"  PIT HS300: {len(lu)} snapshots, {len(syms)} unique symbols")
        return lu, syms
    except Exception as e:
        print(f"  WARNING: PIT HS300 not found ({e}), using fallback")
        return {}, set()


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 66)
    print("  Walk-Forward v6 — Money Flow (资金流) Factor Alpha")
    print("=" * 66)
    print(
        f"\n  Windows: {len(WINDOWS)}, Beta configs: {len(BETA_CONFIGS)}, Alpha configs: {len(ALPHA_CONFIGS)}"
    )
    print(
        f"  Total strategies: {len(BETA_CONFIGS)} (Beta) + {len(ALPHA_CONFIGS)} (Alpha) + {len(BETA_CONFIGS) * len(ALPHA_CONFIGS)} (BA)"
    )
    print(
        f"  = {len(BETA_CONFIGS) + len(ALPHA_CONFIGS) + len(BETA_CONFIGS) * len(ALPHA_CONFIGS)} per window"
    )
    print(f"  Output: {OUT}")

    # ── Step 1: Load Data ──
    print("\n[1/5] Loading data...")
    etf_close_full, etf_volume_full = load_etf_data(DATA_START, DATA_END)
    pit_lookup, hs300_syms = load_pit_and_industry()
    hs300_close_full = etf_close_full.get("510300.SH")
    stock_close_full, stock_val_full = load_stock_data(hs300_syms, DATA_START, DATA_END)
    money_flow_full = load_money_flow_data(hs300_syms, DATA_START, DATA_END)
    print(f"  ETF dates: {len(etf_close_full)}, Stock dates: {len(stock_close_full)}")
    if money_flow_full:
        print(
            f"  Money flow cols: {list(money_flow_full.keys())[:6]}... ({len(money_flow_full)} total)"
        )

    # ── Step 2: Pre-compute Beta scores ──
    print("\n[2/5] Computing Beta factor scores...")
    beta_scores_all = {}
    for bname, bconfig in BETA_CONFIGS.items():
        score = compute_beta_scores(
            etf_close_full, etf_volume_full, bconfig, hs300_close_full
        )
        beta_scores_all[bname] = score
        print(f"  Beta {bname:16s}: {score.shape}")

    # ── Step 3: Pre-compute Alpha scores for all configs ──
    print(f"\n[3/5] Computing Alpha factor scores ({len(ALPHA_CONFIGS)} configs)...")
    alpha_scores_all = {}
    for aname, aconfig in ALPHA_CONFIGS.items():
        score = compute_alpha_scores(
            stock_close_full, None, stock_val_full, money_flow_full, aconfig
        )
        alpha_scores_all[aname] = score
        print(f"  Alpha {aname:16s}: {score.shape}")

    # ── Step 4: Walk-forward ──
    print(f"\n[4/5] Walk-forward across {len(WINDOWS)} windows...")
    all_results = {}
    all_navs = {}

    for wi, win in enumerate(WINDOWS):
        wn = win["name"]
        ts, te = win["train"]
        vs, ve = win["test"]
        print(f"\n  [{wi + 1}/{len(WINDOWS)}] {wn}: train {ts}~{te}, test {vs}~{ve}")

        # Slice data
        ef_tr = slice_panel(etf_close_full, ts, te)
        ef_te = slice_panel(etf_close_full, vs, ve)
        sc_tr = slice_panel(stock_close_full, ts, te)
        sc_te = slice_panel(stock_close_full, vs, ve)
        hsc_tr = (
            slice_panel(hs300_close_full, ts, te)
            if hs300_close_full is not None
            else None
        )
        hsc_te = (
            slice_panel(hs300_close_full, vs, ve)
            if hs300_close_full is not None
            else None
        )

        # Beta-only
        for bname in BETA_CONFIGS:
            bstr = slice_panel(beta_scores_all[bname], ts, te)
            nav = run_beta_backtest(ef_tr, bstr)
            all_results[f"{wn}_B_{bname}_IS"] = compute_metrics(nav, hsc_tr)
            bste = slice_panel(beta_scores_all[bname], vs, ve)
            nav = run_beta_backtest(ef_te, bste)
            m = compute_metrics(nav, hsc_te)
            all_results[f"{wn}_B_{bname}_OOS"] = m
            print(" .", end="", flush=True)

        # Alpha-only (each config)
        for aname in ALPHA_CONFIGS:
            astr = slice_panel(alpha_scores_all[aname], ts, te)
            nav = run_alpha_backtest(sc_tr, pit_lookup, astr, BROAD_TOP_N)
            all_results[f"{wn}_A_{aname}_IS"] = compute_metrics(nav, hsc_tr)
            aste = slice_panel(alpha_scores_all[aname], vs, ve)
            nav = run_alpha_backtest(sc_te, pit_lookup, aste, BROAD_TOP_N)
            m = compute_metrics(nav, hsc_te)
            all_results[f"{wn}_A_{aname}_OOS"] = m
            print(" .", end="", flush=True)

        # Beta+Alpha combo (each Beta × each Alpha)
        for bname in BETA_CONFIGS:
            for aname in ALPHA_CONFIGS:
                bstr = slice_panel(beta_scores_all[bname], ts, te)
                astr = slice_panel(alpha_scores_all[aname], ts, te)
                nav = run_ba_backtest(ef_tr, sc_tr, pit_lookup, bstr, astr)
                all_results[f"{wn}_BA_{bname}_{aname}_IS"] = compute_metrics(
                    nav, hsc_tr
                )
                bste = slice_panel(beta_scores_all[bname], vs, ve)
                aste = slice_panel(alpha_scores_all[aname], vs, ve)
                nav = run_ba_backtest(ef_te, sc_te, pit_lookup, bste, aste)
                m = compute_metrics(nav, hsc_te)
                all_results[f"{wn}_BA_{bname}_{aname}_OOS"] = m
                print(" .", end="", flush=True)

        print("  done")

    # ── Step 5: Aggregate ──
    print("\n[5/5] Aggregating results...")

    # Build aggregate per strategy
    strat_keys = []
    for bname in BETA_CONFIGS:
        strat_keys.append(("B", bname, f"B_{bname}"))
    for aname in ALPHA_CONFIGS:
        strat_keys.append(("A", aname, f"A_{aname}"))
    for bname in BETA_CONFIGS:
        for aname in ALPHA_CONFIGS:
            strat_keys.append(("BA", f"{bname}_{aname}", f"BA_{bname}_{aname}"))

    aggregate = {}
    for _s_prefix, _s_name, s_label in strat_keys:
        oos_sharpes = []
        oos_annrets = []
        oos_calmars = []
        for win in WINDOWS:
            wn = win["name"]
            key = f"{wn}_{s_label}_OOS"
            if key in all_results:
                oos_sharpes.append(all_results[key].get("sharpe", 0))
                oos_annrets.append(all_results[key].get("ann_ret", 0))
                oos_calmars.append(all_results[key].get("calmar", 0))
        if len(oos_sharpes) > 0:
            aggregate[s_label] = {
                "n_windows": len(oos_sharpes),
                "avg_oos_sharpe": round(np.mean(oos_sharpes), 6),
                "std_oos_sharpe": round(np.std(oos_sharpes), 6),
                "avg_oos_annret": round(np.mean(oos_annrets), 6),
                "avg_oos_calmar": round(np.mean(oos_calmars), 6),
                "oos_sharpe_win_rate": round(
                    sum(1 for s in oos_sharpes if s > 0) / len(oos_sharpes), 6
                ),
                "max_oos_sharpe": round(max(oos_sharpes), 6),
                "min_oos_sharpe": round(min(oos_sharpes), 6),
            }

    # Print summary
    print("\n" + "=" * 66)
    print("  RESULTS SUMMARY")
    print("=" * 66)

    # Group by type
    print("\n  ── Beta-only strategies ──")
    print(
        f"  {'Strategy':20s} {'OOS Sharpe':>12s} {'Std':>8s} {'AnnRet':>10s} {'WinRate':>8s} {'Max':>8s} {'Min':>8s}"
    )
    print(f"  {'─' * 20} {'─' * 12} {'─' * 8} {'─' * 10} {'─' * 8} {'─' * 8} {'─' * 8}")
    for bname in BETA_CONFIGS:
        label = f"B_{bname}"
        if label in aggregate:
            a = aggregate[label]
            print(
                f"  {label:20s} {a['avg_oos_sharpe']:>+10.3f}  {a['std_oos_sharpe']:>6.3f}  {a['avg_oos_annret']:>+8.1%}  {a['oos_sharpe_win_rate']:>6.0%}  {a['max_oos_sharpe']:>+6.3f}  {a['min_oos_sharpe']:>+6.3f}"
            )

    print("\n  ── Alpha-only strategies ──")
    print(
        f"  {'Strategy':20s} {'OOS Sharpe':>12s} {'Std':>8s} {'AnnRet':>10s} {'WinRate':>8s} {'Max':>8s} {'Min':>8s}"
    )
    print(f"  {'─' * 20} {'─' * 12} {'─' * 8} {'─' * 10} {'─' * 8} {'─' * 8} {'─' * 8}")
    for aname in ALPHA_CONFIGS:
        label = f"A_{aname}"
        if label in aggregate:
            a = aggregate[label]
            print(
                f"  {label:20s} {a['avg_oos_sharpe']:>+10.3f}  {a['std_oos_sharpe']:>6.3f}  {a['avg_oos_annret']:>+8.1%}  {a['oos_sharpe_win_rate']:>6.0%}  {a['max_oos_sharpe']:>+6.3f}  {a['min_oos_sharpe']:>+6.3f}"
            )

    print("\n  ── Beta+Alpha: best combos ──")
    ba_agg = [(k, v) for k, v in aggregate.items() if k.startswith("BA_")]
    ba_agg.sort(key=lambda x: -x[1]["avg_oos_sharpe"])
    print(
        f"  {'Combination':30s} {'OOS Sharpe':>12s} {'Std':>8s} {'AnnRet':>10s} {'WinRate':>8s} {'Max':>8s} {'Min':>8s}"
    )
    print(f"  {'─' * 30} {'─' * 12} {'─' * 8} {'─' * 10} {'─' * 8} {'─' * 8} {'─' * 8}")
    for label, a in ba_agg[:10]:
        # Try to show B and A names separately
        parts = label.replace("BA_", "").split("_")
        bname = parts[0]
        aname = "_".join(parts[1:])
        print(
            f"  B:{bname:16s} A:{aname:12s} {a['avg_oos_sharpe']:>+8.3f}  {a['std_oos_sharpe']:>6.3f}  {a['avg_oos_annret']:>+8.1%}  {a['oos_sharpe_win_rate']:>6.0%}  {a['max_oos_sharpe']:>+6.3f}  {a['min_oos_sharpe']:>+6.3f}"
        )

    # Save results
    result = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_beta_configs": len(BETA_CONFIGS),
            "n_alpha_configs": len(ALPHA_CONFIGS),
            "windows": [
                {"name": w["name"], "train": w["train"], "test": w["test"]}
                for w in WINDOWS
            ],
            "cost_bps": {
                "etf_round_trip": int(ETF_COST * 10000),
                "stock_round_trip": int(STOCK_COST * 10000),
            },
        },
        "aggregate": aggregate,
    }

    with open(OUT / "result.json", "w") as f:
        json.dump(result, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\n  Time: {elapsed:.0f}s")
    print(f"  Results: {OUT}/result.json")
    print(f"\n{'=' * 66}")
    print("  KEY FINDING: Does money flow Alpha add value?")
    print(f"{'=' * 66}")

    # Compare baseline Alpha vs flow-based Alpha
    if "A_baseline" in aggregate and any(
        f"A_{k}" in aggregate for k in ALPHA_CONFIGS if k != "baseline"
    ):
        ba = aggregate["A_baseline"]
        print("\n  Alpha config comparison (OOS Sharpe):")
        print(f"  {'Config':20s}  {'Sharpe':>8s}  {'AnnRet':>8s}  {'WinRate':>8s}")
        for aname in ALPHA_CONFIGS:
            label = f"A_{aname}"
            if label in aggregate:
                a = aggregate[label]
                delta = a["avg_oos_sharpe"] - ba["avg_oos_sharpe"]
                print(
                    f"  {aname:20s}  {a['avg_oos_sharpe']:>+6.3f}  {a['avg_oos_annret']:>+6.1%}  {a['oos_sharpe_win_rate']:>6.0%}"
                )

    print("\n  Done!")


if __name__ == "__main__":
    main()
