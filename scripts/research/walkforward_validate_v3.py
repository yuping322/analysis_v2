#!/usr/bin/env python3
"""
Walk-Forward Validation v3 — Out-of-Sample Beta + Alpha Testing.

Critical next step: validates whether PB_v6_simple's +5.9% AnnRet / Sharpe 0.212
holds out-of-sample, or if it's in-sample luck.

Approach:
  1. Train period: 2020-06 ~ 2023-12  (3.5 years)
  2. Test period:  2024-01 ~ 2026-06  (2.5 years)
  3. Run PB_v6_simple (risk_mom20 single factor) on both → IS vs OOS
  4. Try optimizing Beta factor weights on train → validate on test
  5. Run Pure Alpha (direct HS300 stock selection, no ETF layer) → isolate stock signal

Output: data_cache/temp/research/walkforward_v3_{timestamp}/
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

TRAIN_START = "2020-06-01"
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2026-06-30"

COMM = 0.0005
SLIP_S = 0.001
SLIP_E = 0.0005
STAMP = 0.0005

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
CASH_ETF = "511880.SH"

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/walkforward_v3_{TS}")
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
# Factor Computation (same as v2)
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
            r = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
            scores += (1 - r) * weight
        else:
            scores += fv.rank(axis=1, pct=True).fillna(0) * weight
    return scores


def compute_alpha_scores(close, volume, valuation, config):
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
                fv = (tr / tr.shift(20) - 1).clip(-5, 10)
            else:
                continue
        elif factor == "short_rev_5d":
            fv = -(close / close.shift(5) - 1)
        elif factor == "size":
            if valuation and "market_cap" in valuation:
                mc = valuation["market_cap"].abs().replace(0, np.nan)
                fv = 1.0 / (mc + 1e-10)
            else:
                continue
        elif factor == "mom20":
            fv = (close / close.shift(20) - 1).clip(-1, 10)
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
        else:
            continue

        if factor in ("lowvol_20d", "lowvol_60d"):
            r = fv.rank(axis=1, pct=True, ascending=True).fillna(0)
            scores += (1 - r) * weight
        else:
            scores += fv.rank(axis=1, pct=True).fillna(0) * weight
    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# Backtest Engine (same as v2, parameterized by date range)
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


def get_pit_stocks(dt, pit_lookup, close_cols):
    if pit_lookup is None:
        return close_cols
    dt = pd.Timestamp(dt)
    available = sorted(k for k in pit_lookup if k <= dt)
    if not available:
        return close_cols
    return pit_lookup[available[-1]] & close_cols


def run_backtest(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    stock_valuation,
    pit_lookup,
    hs300_industry,
    beta_config,
    alpha_config,
    hs300_close=None,
):
    """Single backtest run (copied from v2)."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

    beta_scores = compute_beta_scores(etf_close, etf_volume, beta_config, hs300_close)
    if alpha_config is not None:
        alpha_scores = compute_alpha_scores(
            stock_close, stock_volume, stock_valuation, alpha_config
        )
    else:
        alpha_scores = None

    cost_pct = COMM * 2 + SLIP_E * 2 + STAMP * 0.5
    positions = []
    last_nav = 1.0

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
# Pure Alpha — Direct HS300 Stock Selection (no ETF layer)
# ═══════════════════════════════════════════════════════════════════════════════


def run_pure_alpha_backtest(
    stock_close,
    stock_volume,
    stock_valuation,
    pit_lookup,
    alpha_config,
    top_n=20,
):
    """Pure Alpha: directly rank HS300 stocks by alpha scores, buy top N every month.
    No ETF rotation layer. This isolates whether stock-level Alpha has signal."""
    dates = stock_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

    alpha_scores = compute_alpha_scores(
        stock_close, stock_volume, stock_valuation, alpha_config
    )
    cost_pct = COMM * 2 + SLIP_S * 2 + STAMP * 0.5
    positions = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in stock_close.columns:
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
            if len(valid) >= top_n:
                tscores = alpha_scores.loc[yesterday, valid].dropna()
                if len(tscores) >= top_n:
                    top = (
                        tscores.sort_values(ascending=False).head(top_n).index.tolist()
                    )
                    ew = 1.0 / len(top)
                    new_pos = [(s, ew) for s in top]
                    nav.iloc[i] *= 1 - cost_pct
                    positions = new_pos
                else:
                    positions = []  # hold cash
            else:
                positions = []

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Pure Beta (no stocks) — Baseline for comparison
# ═══════════════════════════════════════════════════════════════════════════════


def run_pure_beta_backtest(etf_close, etf_volume, beta_config, hs300_close=None):
    """Pure Beta: ETF rotation only. No stock selection layer."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    beta_scores = compute_beta_scores(etf_close, etf_volume, beta_config, hs300_close)
    cost_pct = COMM * 2 + SLIP_E * 2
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
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]
        if today in rebal_dates:
            top_etfs = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            if top_etfs:
                ew = 1.0 / len(top_etfs)
                new_pos = [(e, ew) for e in top_etfs]
                nav.iloc[i] *= 1 - cost_pct
                positions = new_pos
            else:
                positions = []

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Weight Optimization — Find best Beta factor weights on train period
# ═══════════════════════════════════════════════════════════════════════════════


def optimize_beta_weights(
    etf_close,
    etf_volume,
    hs300_close,
    factor_grid: dict[str, list[float]],
) -> dict[str, float]:
    """Brute-force search over beta factor weight grid, maximize Sharpe on train."""
    best_sharpe = -999
    best_weights = {}
    best_nav = None

    factors = list(factor_grid.keys())
    ranges = [factor_grid[f] for f in factors]

    from itertools import product

    total = np.prod([len(r) for r in ranges])
    count = 0

    for combo in product(*ranges):
        config = dict(zip(factors, combo, strict=False))
        # Normalize to sum to 1.0
        total_w = sum(config.values())
        if total_w <= 0:
            continue
        config = {k: v / total_w for k, v in config.items()}

        nav = run_pure_beta_backtest(etf_close, etf_volume, config, hs300_close)
        metrics = compute_metrics(nav, hs300_close)
        sharpe = metrics.get("sharpe", -999)

        count += 1
        if count % 10 == 0 or count == 1 or count == total:
            print(f"    [opt] {config} → Sharpe={sharpe:.4f}", flush=True)

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_weights = config.copy()
            best_nav = nav

    return best_weights, best_sharpe, best_nav


# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_data(start, end):
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{start}' AND date <= '{end}'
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

    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pit_lookup = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        sub = pit_df[pit_df["trade_date"] == dt]
        pit_lookup[dt] = set(sub["symbol"].str.upper().tolist())

    ind_path = Path("data_cache/temp/hs300_industry.parquet")
    hs300_industry = {}
    if ind_path.exists():
        ind_df = pd.read_parquet(ind_path)
        col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
        hs300_industry = {
            k: v for k, v in zip(ind_df["symbol"], ind_df[col], strict=False) if pd.notna(v)
        }

    return etf_close, etf_volume, pit_lookup, hs300_industry


def load_stock_data(symbols, start, end):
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
    print(f"    Stock close: {close.shape}")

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
    print(f"    Stock volume: {volume.shape}")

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
    print(f"    Stock val: {len(valuation)} panels")
    return close, volume, valuation


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Walk-Forward Validation v3")
print(f"Train: {TRAIN_START} ~ {TRAIN_END}")
print(f"Test:  {TEST_START} ~ {TEST_END}")
print(f"Output: {OUT}")
print("=" * 60)

results_summary = {}

# ── 0. Load full data ──
print("\n[0/5] Loading data...")
t1 = time.time()
etf_close_full, etf_volume_full, pit_lookup, hs300_industry = load_data(
    TRAIN_START, TEST_END
)
hs300_close_full = etf_close_full["510300.SH"]
all_hs300 = set()
for snap in pit_lookup.values():
    all_hs300.update(snap)
all_hs300_list = sorted(all_hs300)
print(f"  Total unique HS300 stocks: {len(all_hs300_list)}")
stock_close_full, stock_volume_full, stock_valuation_full = load_stock_data(
    all_hs300_list, TRAIN_START, TEST_END
)
print(f"  Data loaded [{time.time() - t1:.0f}s]")

# Split into train/test
train_mask = (etf_close_full.index >= TRAIN_START) & (etf_close_full.index <= TRAIN_END)
test_mask = (etf_close_full.index >= TEST_START) & (etf_close_full.index <= TEST_END)
etf_close_train = etf_close_full.loc[train_mask]
etf_close_test = etf_close_full.loc[test_mask]
etf_volume_train = etf_volume_full.loc[train_mask]
etf_volume_test = etf_volume_full.loc[test_mask]
hs300_close_train = hs300_close_full.loc[train_mask]
hs300_close_test = hs300_close_full.loc[test_mask]

stock_train_mask = (stock_close_full.index >= TRAIN_START) & (
    stock_close_full.index <= TRAIN_END
)
stock_test_mask = (stock_close_full.index >= TEST_START) & (
    stock_close_full.index <= TEST_END
)
stock_close_train = stock_close_full.loc[stock_train_mask]
stock_close_test = stock_close_full.loc[stock_test_mask]
stock_volume_train = stock_volume_full.loc[stock_train_mask]
stock_volume_test = stock_volume_full.loc[stock_test_mask]
stock_val_train = {
    k: v.loc[(v.index >= TRAIN_START) & (v.index <= TRAIN_END)]
    for k, v in stock_valuation_full.items()
}
stock_val_test = {
    k: v.loc[(v.index >= TEST_START) & (v.index <= TEST_END)]
    for k, v in stock_valuation_full.items()
}

print(f"  Train dates: {len(etf_close_train)}  Test dates: {len(etf_close_test)}")

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 1: Walk-Forward PB_v6_simple — IS vs OOS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[1/5] Test 1: Walk-Forward PB_v6_simple (risk_mom20 single factor)")
print("=" * 60)

beta_simple = {"risk_mom20": 1.0}

print("  Train (2020-2023):")
nav_pb_train = run_pure_beta_backtest(
    etf_close_train, etf_volume_train, beta_simple, hs300_close_train
)
m_train = compute_metrics(nav_pb_train, hs300_close_train)
print(
    f"    AnnRet={m_train.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_train.get('sharpe', 0):+.3f} MaxDD={m_train.get('max_dd', 0) * 100:.1f}% Calmar={m_train.get('calmar', 0):+.3f}"
)
results_summary["PB_v6_simple_train"] = m_train

print("  Test (2024-2026):")
nav_pb_test = run_pure_beta_backtest(
    etf_close_test, etf_volume_test, beta_simple, hs300_close_test
)
m_test = compute_metrics(nav_pb_test, hs300_close_test)
print(
    f"    AnnRet={m_test.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_test.get('sharpe', 0):+.3f} MaxDD={m_test.get('max_dd', 0) * 100:.1f}% Calmar={m_test.get('calmar', 0):+.3f}"
)
results_summary["PB_v6_simple_test"] = m_test

print("  Full (2020-2026):")
nav_pb_full = run_pure_beta_backtest(
    etf_close_full, etf_volume_full, beta_simple, hs300_close_full
)
m_full = compute_metrics(nav_pb_full, hs300_close_full)
print(
    f"    AnnRet={m_full.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_full.get('sharpe', 0):+.3f} MaxDD={m_full.get('max_dd', 0) * 100:.1f}% Calmar={m_full.get('calmar', 0):+.3f}"
)
results_summary["PB_v6_simple_full"] = m_full

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 2: Optimize Beta weights on train → test on OOS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[2/5] Test 2: Optimize Beta weights on train → Test on OOS")
print("=" * 60)

factor_grid = {
    "mom20": [0.6, 0.8, 1.0],
    "lowvol_20d": [0.2, 0.4],
    "r2_20d": [0.2, 0.4],
}
print("  Searching optimal weights on train period...")
opt_weights, opt_sharpe, opt_nav_train = optimize_beta_weights(
    etf_close_train, etf_volume_train, hs300_close_train, factor_grid
)
print(f"  Best train weights: {opt_weights}, Sharpe={opt_sharpe:.4f}")
results_summary["opt_train_weights"] = opt_weights
results_summary["opt_train_sharpe"] = opt_sharpe

print("  Test period with opt weights:")
nav_opt_test = run_pure_beta_backtest(
    etf_close_test, etf_volume_test, opt_weights, hs300_close_test
)
m_opt_test = compute_metrics(nav_opt_test, hs300_close_test)
print(
    f"    AnnRet={m_opt_test.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_opt_test.get('sharpe', 0):+.3f} MaxDD={m_opt_test.get('max_dd', 0) * 100:.1f}% Calmar={m_opt_test.get('calmar', 0):+.3f}"
)
results_summary["PB_opt_test"] = m_opt_test

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 3: Enhanced Beta on train → test on OOS
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[3/5] Test 3: Enhanced Beta Configurations (IS vs OOS)")
print("=" * 60)

beta_configs_to_test = {
    "enhanced_v1": {
        "mom20": 0.20,
        "mom60": 0.10,
        "rel_strength": 0.20,
        "rsi_14": 0.15,
        "lowvol_20d": 0.15,
        "volume_20d": 0.10,
        "mom10": 0.10,
    },
    "enhanced_v2": {
        "rel_strength": 0.30,
        "mom20": 0.20,
        "rsi_14": 0.20,
        "mom10": 0.10,
        "lowvol_20d": 0.10,
        "volume_20d": 0.10,
    },
}

for cfg_name, cfg in beta_configs_to_test.items():
    print(f"\n  {cfg_name}:")
    nav_is = run_pure_beta_backtest(
        etf_close_train, etf_volume_train, cfg, hs300_close_train
    )
    m_is = compute_metrics(nav_is, hs300_close_train)
    print(
        f"    IS:  AnnRet={m_is.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_is.get('sharpe', 0):+.3f} MaxDD={m_is.get('max_dd', 0) * 100:.1f}%"
    )

    nav_oos = run_pure_beta_backtest(
        etf_close_test, etf_volume_test, cfg, hs300_close_test
    )
    m_oos = compute_metrics(nav_oos, hs300_close_test)
    print(
        f"    OOS: AnnRet={m_oos.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_oos.get('sharpe', 0):+.3f} MaxDD={m_oos.get('max_dd', 0) * 100:.1f}%"
    )

    results_summary[f"{cfg_name}_IS"] = m_is
    results_summary[f"{cfg_name}_OOS"] = m_oos

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 4: Pure Alpha — Direct HS300 Stock Selection (no ETF layer)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[4/5] Test 4: Pure Alpha — Direct HS300 Stock Selection")
print("=" * 60)

alpha_configs_to_test = {
    "enhanced_v1": {
        "quality": 0.20,
        "value_multi": 0.20,
        "turnover_mom": 0.15,
        "lowvol_20d": 0.10,
        "lowvol_60d": 0.10,
        "mom20": 0.10,
        "short_rev_5d": 0.10,
        "size": 0.05,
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
    "mom_only": {"mom20": 1.0},  # Baseline: pure momentum
    "quality_only": {"quality": 1.0},  # Pure quality
    "value_only": {"value_multi": 1.0},  # Pure value
}

for cfg_name, cfg in alpha_configs_to_test.items():
    print(f"\n  {cfg_name}:")
    try:
        nav_is = run_pure_alpha_backtest(
            stock_close_train,
            stock_volume_train,
            stock_val_train,
            pit_lookup,
            cfg,
            top_n=20,
        )
        m_is = compute_metrics(nav_is, hs300_close_train)
        print(
            f"    IS:  AnnRet={m_is.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_is.get('sharpe', 0):+.3f} MaxDD={m_is.get('max_dd', 0) * 100:.1f}% Calmar={m_is.get('calmar', 0):+.3f}"
        )

        nav_oos = run_pure_alpha_backtest(
            stock_close_test,
            stock_volume_test,
            stock_val_test,
            pit_lookup,
            cfg,
            top_n=20,
        )
        m_oos = compute_metrics(nav_oos, hs300_close_test)
        print(
            f"    OOS: AnnRet={m_oos.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_oos.get('sharpe', 0):+.3f} MaxDD={m_oos.get('max_dd', 0) * 100:.1f}% Calmar={m_oos.get('calmar', 0):+.3f}"
        )

        results_summary[f"PureAlpha_{cfg_name}_IS"] = m_is
        results_summary[f"PureAlpha_{cfg_name}_OOS"] = m_oos
    except Exception as e:
        print(f"    ERROR: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# TEST 5: Full Beta+Alpha (same as v2) with walk-forward
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("[5/5] Test 5: Full Beta+Alpha Multi-Layer (IS vs OOS)")
print("=" * 60)

ba_configs = [
    ("BA_enhanced_v1", "enhanced_v1", "enhanced_v1"),
    ("BA_value_quality", "enhanced_v1", "value_quality"),
]

beta_cfgs = beta_configs_to_test
alpha_cfgs = alpha_configs_to_test

for s_name, beta_name, alpha_name in ba_configs:
    bcfg = beta_cfgs.get(beta_name, beta_simple)
    acfg = alpha_cfgs.get(alpha_name, alpha_configs_to_test["enhanced_v1"])
    print(f"\n  {s_name} (β:{beta_name} + α:{alpha_name}):")

    # IS
    nav_is = run_backtest(
        etf_close_train,
        etf_volume_train,
        stock_close_train,
        stock_volume_train,
        stock_val_train,
        pit_lookup,
        hs300_industry,
        bcfg,
        acfg,
        hs300_close_train,
    )
    m_is = compute_metrics(nav_is, hs300_close_train)
    print(
        f"    IS:  AnnRet={m_is.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_is.get('sharpe', 0):+.3f} MaxDD={m_is.get('max_dd', 0) * 100:.1f}% Calmar={m_is.get('calmar', 0):+.3f}"
    )

    try:
        # OOS
        nav_oos = run_backtest(
            etf_close_test,
            etf_volume_test,
            stock_close_test,
            stock_volume_test,
            stock_val_test,
            pit_lookup,
            hs300_industry,
            bcfg,
            acfg,
            hs300_close_test,
        )
        m_oos = compute_metrics(nav_oos, hs300_close_test)
        print(
            f"    OOS: AnnRet={m_oos.get('ann_ret', 0) * 100:+5.1f}% Sharpe={m_oos.get('sharpe', 0):+.3f} MaxDD={m_oos.get('max_dd', 0) * 100:.1f}% Calmar={m_oos.get('calmar', 0):+.3f}"
        )
    except Exception as e:
        print(f"    OOS ERROR: {e}")
        m_oos = {"error": str(e)}

    results_summary[f"{s_name}_IS"] = m_is
    results_summary[f"{s_name}_OOS"] = m_oos

# ═══════════════════════════════════════════════════════════════════════════════
# Summary Table
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 110)
print("FINAL COMPARISON — In-Sample (2020-2023) vs Out-of-Sample (2024-2026)")
print("=" * 110)
print(
    f"{'Scenario':<30} {'IS AnnRet':>10} {'IS Sharpe':>10} {'OOS AnnRet':>10} {'OOS Sharpe':>10} {'OOS Calmar':>10} {'Decay':>8}"
)
print("-" * 110)

scenario_order = [
    ("PB_v6_simple", "PB_v6_simple_train", "PB_v6_simple_test"),
    ("PB_enhanced_v1", "enhanced_v1_IS", "enhanced_v1_OOS"),
    ("PB_enhanced_v2", "enhanced_v2_IS", "enhanced_v2_OOS"),
    ("PB_opt_weights", "opt_train_sharpe", "PB_opt_test"),
    ("BA_enhanced_v1", "BA_enhanced_v1_IS", "BA_enhanced_v1_OOS"),
    ("BA_value_quality", "BA_value_quality_IS", "BA_value_quality_OOS"),
]

for label, is_key, oos_key in scenario_order:
    if is_key in results_summary and oos_key in results_summary:
        m_is = results_summary[is_key]
        m_oos = results_summary[oos_key]

        if isinstance(m_is, dict) and isinstance(m_oos, dict):
            is_ann = m_is.get("ann_ret", 0)
            is_sharpe = m_is.get("sharpe", 0)
            oos_ann = m_oos.get("ann_ret", 0)
            oos_sharpe = m_oos.get("sharpe", 0)
            oos_calmar = m_oos.get("calmar", 0)
            decay = oos_sharpe - is_sharpe
            print(
                f"{label:<30} {is_ann * 100:>9.1f}% {is_sharpe:>10.3f} {oos_ann * 100:>9.1f}% {oos_sharpe:>10.3f} {oos_calmar:>10.3f} {decay:>+8.3f}"
            )
    elif is_key in results_summary:
        val = results_summary[is_key]
        if isinstance(val, float):
            print(f"{label:<30} {'':>10} {val:>10.3f} {'(train opt only)':>10}")

# Pure Alpha summary
print("\nPure Alpha — Direct HS300 Stock Selection:")
print(
    f"{'Scenario':<30} {'IS AnnRet':>10} {'IS Sharpe':>10} {'OOS AnnRet':>10} {'OOS Sharpe':>10} {'OOS Calmar':>10}"
)
print("-" * 90)
for cfg_name in alpha_configs_to_test:
    is_key = f"PureAlpha_{cfg_name}_IS"
    oos_key = f"PureAlpha_{cfg_name}_OOS"
    if is_key in results_summary and oos_key in results_summary:
        m_is = results_summary[is_key]
        m_oos = results_summary[oos_key]
        if isinstance(m_is, dict) and isinstance(m_oos, dict):
            print(
                f"{cfg_name:<30} {m_is.get('ann_ret', 0) * 100:>9.1f}% {m_is.get('sharpe', 0):>10.3f} {m_oos.get('ann_ret', 0) * 100:>9.1f}% {m_oos.get('sharpe', 0):>10.3f} {m_oos.get('calmar', 0):>10.3f}"
            )

# Save results
result_data = {
    "config": {
        "train": f"{TRAIN_START}~{TRAIN_END}",
        "test": f"{TEST_START}~{TEST_END}",
        "commission": {
            "comm": COMM,
            "slip_s": SLIP_S,
            "slip_e": SLIP_E,
            "stamp": STAMP,
        },
    },
    "scenarios": {k: v for k, v in results_summary.items() if isinstance(v, dict)},
}
with open(OUT / "result.json", "w") as f:
    json.dump(result_data, f, indent=2, default=str)

# Save NAVs
for name, nav in [
    ("hs300_train", hs300_close_train / hs300_close_train.iloc[0]),
    ("hs300_test", hs300_close_test / hs300_close_test.iloc[0]),
    ("PB_v6_simple_train", nav_pb_train),
    ("PB_v6_simple_test", nav_pb_test),
    ("PB_v6_simple_full", nav_pb_full),
]:
    try:
        nav.to_frame("nav").to_parquet(OUT / f"nav_{name}.parquet")
    except Exception:
        pass

# Chart
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(18, 10))

    # Top-left: PB_v6_simple IS vs OOS vs Full
    ax = axes[0, 0]
    ax.set_title("PB_v6_simple — IS(2020-2023) vs OOS(2024-2026) vs Full")
    ax.plot(
        nav_pb_full.index,
        nav_pb_full.values,
        label="Full 2020-2026",
        alpha=0.4,
        color="gray",
        ls="--",
    )
    ax.plot(
        nav_pb_train.index,
        nav_pb_train.values,
        label=f"Train IS (Sharpe {m_train.get('sharpe', 0):.3f})",
        alpha=0.9,
    )
    ax.plot(
        nav_pb_test.index,
        nav_pb_test.values,
        label=f"Test OOS (Sharpe {m_test.get('sharpe', 0):.3f})",
        alpha=0.9,
    )
    hs300_norm = hs300_close_full / hs300_close_full.iloc[0]
    ax.plot(
        hs300_norm.index,
        hs300_norm.values,
        label="HS300",
        alpha=0.4,
        color="green",
        ls=":",
    )
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Top-right: HS300 benchmark
    ax = axes[0, 1]
    ax.set_title("HS300 Benchmark")
    ax.plot(hs300_norm.index, hs300_norm.values, label="HS300", color="green", lw=1.5)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Bottom-left: Pure Alpha top performers
    ax = axes[1, 0]
    ax.set_title("Pure Alpha — Direct HS300 Stock Selection")
    for cfg_name in alpha_configs_to_test:
        oos_key = f"PureAlpha_{cfg_name}_OOS"
        if oos_key in results_summary and isinstance(results_summary[oos_key], dict):
            ax.plot(
                hs300_norm.index,
                hs300_norm.values,
                label="HS300",
                alpha=0.3,
                color="gray",
                ls="--",
            )
            # Load and plot
            try:
                nav_path = OUT / f"nav_PureAlpha_{cfg_name}_OOS.parquet"
                if nav_path.exists():
                    ndf = pd.read_parquet(nav_path)
                    ax.plot(
                        ndf.index,
                        ndf.values,
                        label=f"{cfg_name} OOS",
                        alpha=0.8,
                        lw=1.2,
                    )
            except Exception:
                pass
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Bottom-right: Decay bar chart
    ax = axes[1, 1]
    ax.set_title("IS → OOS Sharpe Decay")
    labels_bar = []
    is_s = []
    oos_s = []
    for label, is_key, oos_key in scenario_order:
        if is_key in results_summary and oos_key in results_summary:
            m_is = results_summary[is_key]
            m_oos = results_summary[oos_key]
            if isinstance(m_is, dict) and isinstance(m_oos, dict):
                labels_bar.append(label)
                is_s.append(m_is.get("sharpe", 0))
                oos_s.append(m_oos.get("sharpe", 0))
    x = np.arange(len(labels_bar))
    w = 0.35
    ax.bar(x - w / 2, is_s, w, label="IS", alpha=0.7)
    ax.bar(x + w / 2, oos_s, w, label="OOS", alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_bar, rotation=45, ha="right", fontsize=8)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    fig.savefig(OUT / "walkforward_comparison.png", dpi=150)
    plt.close()
    print("\n  Chart saved")
except ImportError as e:
    print(f"\n  Chart skipped: {e}")

# Key takeaways
print("\n" + "=" * 60)
print("KEY TAKEAWAYS")
print("=" * 60)

# Check PB_v6_simple decay
if all(k in results_summary for k in ["PB_v6_simple_train"]):
    m_is = results_summary["PB_v6_simple_train"]
    m_oos = results_summary["PB_v6_simple_test"]
    is_sharpe = m_is.get("sharpe", 0)
    oos_sharpe = m_oos.get("sharpe", 0)
    decay = oos_sharpe - is_sharpe
    if decay > -0.1:
        print(
            f"✅ PB_v6_simple: OOS Sharpe ({oos_sharpe:.3f}) close to IS ({is_sharpe:.3f}) — signal may be real!"
        )
        print(f"   Decay={decay:+.3f}, risk_mom20 factor appears robust.")
    elif decay > -0.3:
        print(
            f"⚠️ PB_v6_simple: Some decay ({decay:+.3f}) — needs further investigation."
        )
        print(f"   IS Sharpe={is_sharpe:.3f} → OOS Sharpe={oos_sharpe:.3f}")
    else:
        print(
            f"❌ PB_v6_simple: Significant decay ({decay:+.3f}) — likely in-sample overfitting."
        )
        print(f"   IS Sharpe={is_sharpe:.3f} → OOS Sharpe={oos_sharpe:.3f}")

# Check enhanced Beta decay
for cfg_name in beta_configs_to_test:
    is_key = f"{cfg_name}_IS"
    oos_key = f"{cfg_name}_OOS"
    if is_key in results_summary and oos_key in results_summary:
        m_is = results_summary[is_key]
        m_oos = results_summary[oos_key]
        if isinstance(m_is, dict) and isinstance(m_oos, dict):
            d = m_oos.get("sharpe", 0) - m_is.get("sharpe", 0)
            print(
                f"  {cfg_name}: IS={m_is.get('sharpe', 0):.3f} → OOS={m_oos.get('sharpe', 0):.3f} (Δ={d:+.3f})"
            )

# Check Pure Alpha
has_alpha_signal = False
for cfg_name in alpha_configs_to_test:
    oos_key = f"PureAlpha_{cfg_name}_OOS"
    if oos_key in results_summary:
        m_oos = results_summary[oos_key]
        if isinstance(m_oos, dict) and m_oos.get("sharpe", 0) > 0.1:
            has_alpha_signal = True
            print(
                f"✅ Pure Alpha +{cfg_name}: OOS Sharpe={m_oos.get('sharpe', 0):.3f} — stock-level signal detected!"
            )
if not has_alpha_signal:
    print("❌ Pure Alpha: All configurations show weak/no stock-level signal on OOS.")

print(f"\nSaved: {OUT}")
print(f"Total time: {time.time() - t0:.0f}s")
print("=" * 60)
