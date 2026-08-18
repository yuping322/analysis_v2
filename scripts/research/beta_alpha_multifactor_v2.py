#!/usr/bin/env python3
"""
Beta+Alpha Multi-Factor Research v2 — Enhanced Factors.

Key improvements over v1:
  - Beta (ETF) factors: RSI, relative strength vs HS300, short-term momentum
  - Alpha (stock) factors: quality composite, value composite, turnover momentum,
    short-term reversal, size, low vol multi-window
  - 5 scenarios tested in one run → direct comparison
  - Money flow raw amounts normalized by market cap (available 2020-2026)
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

# ═══════════════════════════════════════════════════════════════════════════════
# Config
# ═══════════════════════════════════════════════════════════════════════════════

START = "2020-06-01"
END = "2026-06-30"
COMM = 0.0005  # 5bps commission
SLIP_S = 0.001  # 10bps stock slippage
SLIP_E = 0.0005  # 5bps ETF slippage
STAMP = 0.0005  # 5bps stamp duty (sell side)

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20  # stocks to pick from broad-market ETFs
CASH_ETF = "511880.SH"

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/beta_alpha_multifactor_v2_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

# ═══════════════════════════════════════════════════════════════════════════════
# Factor Configuration Definitions
# ═══════════════════════════════════════════════════════════════════════════════

# Each BETA_CONFIG / ALPHA_CONFIG is {name: {factor_name: weight}}
# Factors are computed by compute_beta_score / compute_alpha_score

BETA_CONFIGS: dict[str, dict[str, float]] = OrderedDict(
    {
        "v6_simple": {
            "risk_mom20": 1.0,  # single risk-adjusted momentum 20d (v6 style)
        },
        "baseline": {
            "mom20": 0.35,
            "mom60": 0.20,
            "lowvol_20d": 0.20,
            "r2_20d": 0.15,
            "volume_20d": 0.10,
        },
        "enhanced_v1": {
            "mom20": 0.20,
            "mom60": 0.10,
            "rel_strength": 0.20,  # relative strength vs HS300 (sector rotation)
            "rsi_14": 0.15,  # RSI trend strength (higher = stronger up-trend)
            "lowvol_20d": 0.15,
            "volume_20d": 0.10,
            "mom10": 0.10,  # MACD histogram momentum
        },
        "enhanced_v2": {
            "rel_strength": 0.30,  # sector rotation — strongest signal
            "mom20": 0.20,
            "rsi_14": 0.20,
            "mom10": 0.10,
            "lowvol_20d": 0.10,
            "volume_20d": 0.10,
        },
    }
)

ALPHA_CONFIGS: dict[str, dict[str, float]] = OrderedDict(
    {
        "baseline": {
            "mom20": 0.35,
            "lowvol_20d": 0.25,
            "pb_inv": 0.25,
            "volume_20d": 0.15,
        },
        "enhanced_v1": {
            "quality": 0.20,  # earnings_yield + peg_inv + dv_yield
            "value_multi": 0.20,  # PB⁻¹ + PE⁻¹ + PS⁻¹ composite
            "turnover_mom": 0.15,  # turnover_ratio change over 20d
            "lowvol_20d": 0.10,
            "lowvol_60d": 0.10,
            "mom20": 0.10,
            "short_rev_5d": 0.10,  # negative of 5d return
            "size": 0.05,  # inverse of market cap
        },
        "enhanced_v2": {
            "quality": 0.25,
            "value_multi": 0.20,
            "turnover_mom": 0.15,
            "mom20": 0.15,
            "short_rev_5d": 0.10,
            "lowvol_20d": 0.10,
            "size": 0.05,
        },
        "value_quality": {
            "quality": 0.30,
            "value_multi": 0.25,
            "turnover_mom": 0.15,
            "lowvol_20d": 0.15,
            "short_rev_5d": 0.15,
        },
    }
)

# Scenarios to run: (name, beta_config_name, alpha_config_name or None)
SCENARIOS = [
    ("PB_v6_simple", "v6_simple", None),  # Pure Beta (v6 style)
    ("PB_baseline", "baseline", None),  # Pure Beta (current multi-factor)
    ("PB_enhanced_v1", "enhanced_v1", None),  # Pure Beta (enhanced)
    ("PB_enhanced_v2", "enhanced_v2", None),  # Pure Beta (enhanced_v2)
    ("BA_enhanced_v1", "enhanced_v1", "enhanced_v1"),  # Best Beta + Best Alpha
    ("BA_enhanced_v2", "enhanced_v2", "enhanced_v2"),  # Enhanced_v2 Beta + Alpha
    ("BA_baseline", "baseline", "baseline"),  # Current baseline
    (
        "BA_value_quality",
        "enhanced_v1",
        "value_quality",
    ),  # Enhanced Beta + Value/Quality Alpha
]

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
# Factor Computation Functions
# ═══════════════════════════════════════════════════════════════════════════════


def _risk_mom(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: OLS slope x R² on log prices."""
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
    """R² of log-price OLS over the window."""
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
    """Recent volume vs median: arr[-1] / median(arr[:-1])."""
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)


def _rsi(arr: np.ndarray) -> float:
    """14-period RSI from close prices."""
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


def _macd_for_array(arr: np.ndarray) -> float:
    """Return MACD histogram value for the full array: MACD - signal."""
    if len(arr) < 35:
        return np.nan

    def _ema(vals: np.ndarray, period: int) -> float:
        if len(vals) < period:
            return float(np.mean(vals))
        k = 2.0 / (period + 1)
        r = float(np.mean(vals[:period]))
        for j in range(period, len(vals)):
            r = (vals[j] - r) * k + r
        return r

    ema12 = np.array([_ema(arr[: i + 1], 12) for i in range(len(arr))])
    ema26 = np.array([_ema(arr[: i + 1], 26) for i in range(len(arr))])
    macd = ema12 - ema26
    signal = np.array([_ema(macd[: i + 1], 9) for i in range(len(macd))])
    return float(macd[-1] - signal[-1])


def compute_beta_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    config: dict[str, float],
    hs300_close: pd.Series | None = None,
) -> pd.DataFrame:
    """Compute multi-factor Beta scores for ETFs given a config dict.

    config: {factor_name: weight, ...}
    Available factors: risk_mom20, mom20, mom60, mom10, lowvol_20d, lowvol_60d,
                       r2_20d, volume_20d, rsi_14, rel_strength, macd_hist
    """
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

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
            # Normalize RSI: center around 50, higher = stronger trend
            fv = (fv - 50) / 50
        elif factor == "rel_strength":
            if hs300_close is not None:
                etf_ret = close / close.shift(20) - 1
                if isinstance(hs300_close, pd.Series):
                    bench_ret = hs300_close / hs300_close.shift(20) - 1
                    fv = etf_ret.sub(bench_ret, axis=0)
                else:
                    continue
            else:
                continue
        elif factor == "macd_hist":
            fv = close.rolling(40, min_periods=35).apply(
                lambda x: _macd_for_array(x.values), raw=True
            )
            fv = fv / close * 100
        else:
            print(f"  [WARN] Unknown Beta factor: {factor}")
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            r = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
            scores += (1 - r) * weight
        else:
            scores += fv.rank(axis=1, pct=True).fillna(0) * weight

    return scores


def compute_alpha_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    valuation: dict | None,
    config: dict[str, float],
) -> pd.DataFrame:
    """Compute multi-factor Alpha scores for stocks given a config dict.

    config: {factor_name: weight, ...}
    Available factors:
      mom20, lowvol_20d, lowvol_60d, volume_20d, pb_inv,
      quality (earnings_yield + peg_inv + dv_yield composite),
      value_multi (PB⁻¹ + PE⁻¹ + PS⁻¹ composite),
      turnover_mom (turnover_ratio change / 20d),
      short_rev_5d (negative of 5d return),
      size (inverse of market_cap),
      earnings_yield_raw, div_yield_raw
    """
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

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
            fv = val_scores / max(n_components, 0.01)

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
            fv = val_scores / max(n_components, 0.01)

        elif factor == "turnover_mom":
            if valuation and "turnover_ratio" in valuation:
                tr = valuation["turnover_ratio"]
                tr_change = tr / tr.shift(20) - 1
                fv = tr_change.clip(-5, 10)
            else:
                continue

        elif factor == "short_rev_5d":
            ret_5d = close / close.shift(5) - 1
            fv = -ret_5d

        elif factor == "size":
            if valuation and "market_cap" in valuation:
                mc = valuation["market_cap"].abs().replace(0, np.nan)
                mc_inv = 1.0 / (mc + 1e-10)
                fv = mc_inv
            else:
                continue

        elif factor == "mom20":
            fv = close / close.shift(20) - 1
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

        elif factor == "volume_20d":
            if volume is not None:
                fv = volume.rolling(20, min_periods=5).apply(_volume_ratio, raw=True)
            else:
                continue

        elif factor == "pb_inv":
            if valuation and "pb_ratio" in valuation:
                fv = 1.0 / (valuation["pb_ratio"].replace(0, np.nan).abs() + 1e-10)
            else:
                continue

        elif factor == "earnings_yield_raw":
            if valuation and "pe_ratio" in valuation:
                fv = 1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
            else:
                continue

        elif factor == "div_yield_raw":
            if valuation and "dv_ratio" in valuation:
                fv = valuation["dv_ratio"].fillna(0)
            else:
                continue

        else:
            print(f"  [WARN] Unknown Alpha factor: {factor}")
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            r = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
            scores += (1 - r) * weight
        else:
            scores += fv.rank(axis=1, pct=True).fillna(0) * weight

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engine (shared, uses configurable factor sets)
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


def get_pit_stocks(
    dt: pd.Timestamp | str,
    pit_lookup: dict[pd.Timestamp, set[str]] | None,
    close_cols: set[str],
) -> set[str]:
    if pit_lookup is None:
        return close_cols
    dt = pd.Timestamp(dt)
    available = sorted(k for k in pit_lookup if k <= dt)
    if not available:
        return close_cols
    return pit_lookup[available[-1]] & close_cols


def run_backtest(
    etf_close: pd.DataFrame,
    etf_volume: pd.DataFrame | None,
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame | None,
    stock_valuation: dict | None,
    pit_lookup: dict[pd.Timestamp, set[str]] | None,
    hs300_industry: dict[str, str | list[str]],
    beta_config: dict[str, float],
    alpha_config: dict[str, float] | None,
    hs300_close: pd.Series | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run single backtest with given Beta and Alpha factor configs."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

    # Pre-compute scores
    beta_scores = compute_beta_scores(etf_close, etf_volume, beta_config, hs300_close)
    if alpha_config is not None:
        alpha_scores = compute_alpha_scores(
            stock_close, stock_volume, stock_valuation, alpha_config
        )
    else:
        alpha_scores = None

    cost_pct = COMM * 2 + SLIP_E * 2 + STAMP * 0.5
    positions: list[tuple[str, float]] = []
    log_entries = []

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

            new_pos = []
            n_stocks = 0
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
                                n_stocks += len(top)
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
                                n_stocks += len(top)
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
                                n_stocks += len(top)
                            else:
                                new_pos.append((e, etf_w))
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))

                else:
                    new_pos.append((e, etf_w))

            if not new_pos:
                new_pos = [(CASH_ETF, 1.0)]

            nav.iloc[i] *= 1 - cost_pct
            positions = new_pos

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_data() -> tuple:
    codes_str = ", ".join(repr(c) for c in ETF_CODES)

    df = C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    df = df.drop_duplicates(["date", "symbol"])
    etf_close = (
        df.pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )
    etf_volume = (
        df.pivot(index="date", columns="symbol", values="volume")
        .sort_index()
        .astype(float)
    )
    print(f"ETF data: {etf_close.shape}")

    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pit_lookup: dict[pd.Timestamp, set[str]] = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        sub = pit_df[pit_df["trade_date"] == dt]
        pit_lookup[dt] = set(sub["symbol"].str.upper().tolist())
    print(f"HS300 PIT: {len(pit_lookup)} snapshots")

    ind_path = Path("data_cache/temp/hs300_industry.parquet")
    hs300_industry: dict[str, str | list[str]] = {}
    if ind_path.exists():
        ind_df = pd.read_parquet(ind_path)
        col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
        hs300_industry = {
            k: v for k, v in zip(ind_df["symbol"], ind_df[col], strict=False) if pd.notna(v)
        }
    print(f"Industry: {len(hs300_industry)} stocks")

    return etf_close, etf_volume, pit_lookup, hs300_industry


def load_stock_data(symbols: list[str]) -> tuple:
    sym_str = ", ".join(repr(s.upper()) for s in symbols)

    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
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
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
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
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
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


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Beta+Alpha Multi-Factor Research v2 — Enhanced Factors")
print(f"Period: {START} ~ {END}")
print(f"Output: {OUT}")
print(f"Scenarios: {len(SCENARIOS)}")
print("=" * 60)

print("\n[1/3] Loading data...")
t1 = time.time()
etf_close, etf_volume, pit_lookup, hs300_industry = load_data()
hs300_close = etf_close["510300.SH"]
print(f"  Data loaded [{time.time() - t1:.0f}s]")

print("\n[2/3] Loading stock data...")
all_hs300 = set()
for snap in pit_lookup.values():
    all_hs300.update(snap)
all_hs300_list = sorted(all_hs300)
print(f"  Total unique HS300 stocks (2020-2026): {len(all_hs300_list)}")
stock_close, stock_volume, stock_valuation = load_stock_data(all_hs300_list)
print(f"  Stock data loaded [{time.time() - t1:.0f}s]")

print("\n[3/3] Running backtest scenarios...")
results: dict[str, dict] = {}
navs: dict[str, pd.Series] = {}

for s_name, beta_name, alpha_name in SCENARIOS:
    beta_cfg = BETA_CONFIGS[beta_name]
    alpha_cfg = ALPHA_CONFIGS[alpha_name] if alpha_name is not None else None
    label = f"{s_name} (β:{beta_name}" + (
        f" + α:{alpha_name})" if alpha_name else ", no α)"
    )
    print(f"\n  ── {label} ──")

    t2 = time.time()
    nav = run_backtest(
        etf_close,
        etf_volume,
        stock_close,
        stock_volume,
        stock_valuation,
        pit_lookup,
        hs300_industry,
        beta_cfg,
        alpha_cfg,
        hs300_close,
    )
    metrics = compute_metrics(nav, hs300_close)
    results[s_name] = metrics
    navs[s_name] = nav
    dur = time.time() - t2

    ann = metrics.get("ann_ret", 0)
    sharpe = metrics.get("sharpe", 0)
    mdd = metrics.get("max_dd", 0)
    calmar = metrics.get("calmar", 0)
    print(
        f"    AnnRet={ann * 100:+5.1f}% Sharpe={sharpe:+.3f} MaxDD={mdd * 100:.1f}% Calmar={calmar:+.3f} [{dur:.0f}s]"
    )

# Summary table
print("\n" + "=" * 90)
print("COMPARISON TABLE")
print("=" * 90)
print(
    f"{'Scenario':<22} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8} {'MWin':>6} {'IR':>8} {'Bench':>8}"
)
print("-" * 90)
for s_name, _, _ in SCENARIOS:
    m = results.get(s_name, {})
    ann = m.get("ann_ret", 0)
    sharpe = m.get("sharpe", 0)
    mdd = m.get("max_dd", 0)
    calmar = m.get("calmar", 0)
    mwin = m.get("monthly_win", 0)
    ir = m.get("ir", 0)
    bench = m.get("bench_ann", 0)
    print(
        f"{s_name:<22} {ann * 100:>7.1f}% {sharpe:>8.3f} {mdd * 100:>7.1f}% {calmar:>8.3f} {mwin * 100:>5.0f}% {ir:>8.3f} {bench * 100:>7.1f}%"
    )

# Year-by-year for top 3
top3 = sorted(
    results.keys(), key=lambda k: results[k].get("sharpe", -99), reverse=True
)[:3]
print("\nYear-by-year (top 3 by Sharpe):")
print(f"{'Year':<8} {'HS300':>8} ", end="")
for s in top3:
    print(f"{s:>18} ", end="")
print()
yl_all = set()
for s in top3:
    yl_all.update(results[s].get("year_ret", {}).keys())
for y in sorted(yl_all):
    hs_y = (
        compute_metrics(hs300_close / hs300_close.iloc[0]).get("year_ret", {}).get(y, 0)
    )
    print(f"{y:<8} {hs_y * 100:>7.1f}% ", end="")
    for s in top3:
        sy = results[s].get("year_ret", {}).get(y, 0)
        print(f"{sy * 100:>17.1f}% ", end="")
    print()

# Save
bench_nav = hs300_close / hs300_close.iloc[0]
result_data = {
    "scenarios": {s: results[s] for s in results},
    "configs": {
        "beta": {s: BETA_CONFIGS[s] for s in BETA_CONFIGS},
        "alpha": {s: ALPHA_CONFIGS[s] for s in ALPHA_CONFIGS},
    },
    "run_time_s": time.time() - t0,
}
with open(OUT / "result.json", "w") as f:
    json.dump(result_data, f, indent=2, default=str)

for s_name in navs:
    navs[s_name].to_frame("nav").to_parquet(OUT / f"nav_{s_name}.parquet")
bench_nav.to_frame("nav").to_parquet(OUT / "nav_hs300.parquet")

# Chart
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#bcbd22",
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    ax1.set_title("Pure Beta (ETF Rotation) — Multi-Factor Comparison")
    ax1.plot(
        bench_nav.index,
        bench_nav.values,
        label="HS300",
        alpha=0.5,
        color="gray",
        ls="--",
        lw=1,
    )
    for i, (s_name, _, _) in enumerate(SCENARIOS):
        if s_name.startswith("PB_") and s_name in navs:
            ax1.plot(
                navs[s_name].index,
                navs[s_name].values,
                label=s_name,
                color=colors[i % len(colors)],
                lw=1.5,
                alpha=0.9,
            )
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    ax2.set_title("Beta+Alpha — Stock Selection Layer")
    ax2.plot(
        bench_nav.index,
        bench_nav.values,
        label="HS300",
        alpha=0.5,
        color="gray",
        ls="--",
        lw=1,
    )
    for i, (s_name, _, _) in enumerate(SCENARIOS):
        if s_name.startswith("BA_") and s_name in navs:
            ax2.plot(
                navs[s_name].index,
                navs[s_name].values,
                label=s_name,
                color=colors[i % len(colors)],
                lw=1.5,
                alpha=0.9,
            )
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(OUT / "nav_comparison.png", dpi=150)
    plt.close()
    print("\nChart saved")
except ImportError as e:
    print(f"\nChart skipped: {e}")

print(f"\nSaved: {OUT}")
print(f"Total time: {time.time() - t0:.0f}s")
print("=" * 60)
