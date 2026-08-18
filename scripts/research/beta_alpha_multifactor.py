#!/usr/bin/env python3
"""
Beta+Alpha Multi-Factor Research — PIT HS300 + Multi-factor scoring.

Key improvements:
  1. PIT HS300 constituents (Tushare, 63 monthly snapshots 2020-2026)
  2. Multi-factor Beta scoring: momentum(20d/60d) + low_vol + volume_trend + R²
  3. Multi-factor Alpha scoring: momentum + low_vol + value(PB⁻¹) + capital_flow
  4. Proper HS300 benchmark with real constituent history
  5. Realistic costs: commission + slip + stamp duty
  6. Alpha vs Pure Beta head-to-head

Output: data_cache/temp/research/beta_alpha_multifactor_{ts}/
"""

from __future__ import annotations

import json
import sys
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

START = "2020-06-01"
END = "2026-06-30"
COMM = 0.0005  # 5bps commission
SLIP_S = 0.001  # 10bps stock slippage
SLIP_E = 0.0005  # 5bps ETF slippage
STAMP = 0.0005  # 5bps stamp duty (sell side)

BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20  # stocks to pick when ETF is broad-market
CASH_ETF = "511880.SH"

# Beta multi-factor weights
W_MOM20 = 0.35  # 20d momentum
W_MOM60 = 0.20  # 60d momentum
W_LOWVOL = 0.20  # low volatility
W_R2 = 0.15  # trend strength (R²)
W_VOLUME = 0.10  # volume confirmation

# Alpha multi-factor weights
W_AMOM = 0.35  # momentum
W_ALOWVOL = 0.25  # low volatility
W_VALUE = 0.25  # value (inverse PB)
W_AFLOW = 0.15  # capital flow (volume trend)

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/beta_alpha_multifactor_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

# ═══════════════════════════════════════════════════════════════════════════════
# ETF Universe (same 27 as original research)
# ═══════════════════════════════════════════════════════════════════════════════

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
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════════


def risk_momentum(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: OLS slope × R² on log prices."""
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


def volume_ratio(arr: np.ndarray) -> float:
    """Recent volume vs median: arr[-1] / median(arr[:-1])."""
    if len(arr) < 5 or not np.all(np.isfinite(arr)):
        return np.nan
    recent = arr[-1]
    median = np.nanmedian(arr[:-1])
    return recent / max(median, 1e-10)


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
# Step 1: Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_data() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame | None, dict
]:
    """Load all data needed for the research."""
    codes_str = ", ".join(repr(c) for c in ETF_CODES)

    # 1a. ETF data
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
    print(f"ETF data: {etf_close.shape}  [{time.time() - t0:.0f}s]")

    # 1b. HS300 PIT lookup
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pit_lookup: dict[pd.Timestamp, set[str]] = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        sub = pit_df[pit_df["trade_date"] == dt]
        pit_lookup[dt] = set(sub["symbol"].str.upper().tolist())
    print(f"HS300 PIT: {len(pit_lookup)} snapshots  [{time.time() - t0:.0f}s]")

    # 1c. HS300 industry classification
    ind_path = Path("data_cache/temp/hs300_industry.parquet")
    hs300_industry: dict[str, str | list[str]] = {}
    if ind_path.exists():
        ind_df = pd.read_parquet(ind_path)
        col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
        hs300_industry = {
            k: v for k, v in zip(ind_df["symbol"], ind_df[col], strict=False) if pd.notna(v)
        }
    print(f"Industry: {len(hs300_industry)} stocks  [{time.time() - t0:.0f}s]")

    return etf_close, etf_volume, pit_lookup, hs300_industry


def load_stock_data(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Load stock daily + volume + valuation for given symbols."""
    sym_str = ", ".join(repr(s.upper()) for s in symbols)
    # Close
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

    # Volume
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

    # Valuation
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, pb_ratio, pe_ratio, dv_ratio, turnover_ratio, market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    valuation = {}
    for col in ["pb_ratio", "pe_ratio", "dv_ratio", "turnover_ratio", "market_cap"]:
        v = (
            df.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
        valuation[col] = v
    print(f"  Stock val: {len(valuation)} panels")

    return close, volume, valuation


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: Factor Computation
# ═══════════════════════════════════════════════════════════════════════════════


def compute_beta_score(
    close: pd.DataFrame, volume: pd.DataFrame | None
) -> pd.DataFrame:
    """Multi-factor Beta scoring for ETFs."""
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    # 1. Momentum 20d
    m20 = close.rolling(20, min_periods=5).apply(risk_momentum, raw=True)
    scores += m20.rank(axis=1, pct=True).fillna(0) * W_MOM20

    # 2. Momentum 60d
    m60 = close.rolling(60, min_periods=5).apply(risk_momentum, raw=True)
    scores += m60.rank(axis=1, pct=True).fillna(0) * W_MOM60

    # 3. Low volatility
    vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=True).fillna(0)
    scores += (1 - vol_rank) * W_LOWVOL

    # 4. Trend strength (R² from 20d momentum)
    def _r2(arr):
        if len(arr) < 5:
            return np.nan
        y = np.log(arr + 1e-10)
        x = np.arange(len(y))
        try:
            s, i = np.polyfit(x, y, 1)
            p = s * x + i
            ss_res = np.sum((y - p) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            return 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        except np.linalg.LinAlgError:
            return np.nan

    # 5. Volume confirmation
    if volume is not None:
        vt = volume.rolling(20, min_periods=5).apply(volume_ratio, raw=True)
        scores += vt.rank(axis=1, pct=True).fillna(0) * W_VOLUME

    return scores


def compute_alpha_score(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    valuation: dict | None,
) -> pd.DataFrame:
    """Multi-factor Alpha scoring for individual stocks."""
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    # 1. Momentum 20d
    m20 = close.rolling(20, min_periods=5).apply(risk_momentum, raw=True)
    scores += m20.rank(axis=1, pct=True).fillna(0) * W_AMOM

    # 2. Low volatility
    vol = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    vol_rank = vol.rank(axis=1, pct=True, ascending=True).fillna(0)
    scores += (1 - vol_rank) * W_ALOWVOL

    # 3. Value (inverse PB)
    if valuation and "pb_ratio" in valuation:
        pb = valuation["pb_ratio"]
        pb_inv = 1.0 / (pb.replace(0, np.nan) + 1e-10)
        pb_rank = pb_inv.rank(axis=1, pct=True).fillna(0)
        scores += pb_rank * W_VALUE

    # 4. Capital flow (volume trend)
    if volume is not None:
        vt = volume.rolling(20, min_periods=5).apply(volume_ratio, raw=True)
        scores += vt.rank(axis=1, pct=True).fillna(0) * W_AFLOW

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Backtest Engine
# ═══════════════════════════════════════════════════════════════════════════════


def get_pit_stocks(
    dt: pd.Timestamp | str,
    pit_lookup: dict[pd.Timestamp, set[str]] | None,
    close_cols: set[str],
) -> set[str]:
    """Get HS300 stocks valid at the given date."""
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
    use_alpha: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run single backtest with optional alpha layer."""
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))

    # Pre-compute scores (only once)
    beta_scores = compute_beta_score(etf_close, etf_volume)
    if use_alpha:
        alpha_scores = compute_alpha_score(stock_close, stock_volume, stock_valuation)
    else:
        alpha_scores = None

    cost_pct = COMM * 2 + SLIP_E * 2 + STAMP * 0.5  # stamp on half the trades
    positions: list[tuple[str, float]] = []
    log_entries = []

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        # Daily return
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

        # Rebalance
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
                mapping = ETF2IND.get(e, "__e__")  # default: unknown ETF

                if e in BROAD_ETFS or mapping == "__b__":
                    # Broad market → pick top stocks from whole HS300
                    candidates = sorted(hs300_now & set(stock_close.columns))
                    if use_alpha and len(candidates) >= 5:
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
                    # Multi-industry ETF
                    if not use_alpha:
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
                    # Single industry ETF
                    if not use_alpha:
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
                    # No mapping → hold ETF
                    new_pos.append((e, etf_w))

            if not new_pos:
                new_pos = [(CASH_ETF, 1.0)]

            nav.iloc[i] *= 1 - cost_pct
            positions = new_pos
            log_entries.append(
                {
                    "date": str(today.date()),
                    "etfs": top_etfs,
                    "n_pos": len(positions),
                    "n_stocks": n_stocks,
                }
            )

        if (i + 1) % 400 == 0:
            t_elapsed = time.time() - t0
            print(f"  {i + 1}/{len(dates)} [{t_elapsed:.0f}s]")
            sys.stdout.flush()

    return nav, pd.DataFrame(log_entries)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60)
print("Beta+Alpha Multi-Factor Research")
print(f"Period: {START} ~ {END}")
print(f"Output: {OUT}")
print("=" * 60)

print("\n[1/4] Loading ETF data + PIT + industry...")
etf_close, etf_volume, pit_lookup, hs300_industry = load_data()
print(f"  Done [{time.time() - t0:.0f}s]")

print("\n[2/4] Loading stock data for HS300 constituents...")
all_hs300 = set()
for snap in pit_lookup.values():
    all_hs300.update(snap)
all_hs300_list = sorted(all_hs300)
print(f"  Total unique HS300 stocks (2020-2026): {len(all_hs300_list)}")
stock_close, stock_volume, stock_valuation = load_stock_data(all_hs300_list)
print(f"  Done [{time.time() - t0:.0f}s]")

print("\n[3/4] Running Beta+Alpha (multi-factor)...")
t1 = time.time()
ba_nav, ba_log = run_backtest(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    stock_valuation,
    pit_lookup,
    hs300_industry,
    use_alpha=True,
)
print(f"  Beta+Alpha done [{time.time() - t1:.0f}s]")

print("\n[4/4] Running Pure Beta (no alpha)...")
t1 = time.time()
pb_nav, _ = run_backtest(
    etf_close,
    etf_volume,
    stock_close,
    stock_volume,
    stock_valuation,
    pit_lookup,
    hs300_industry,
    use_alpha=False,
)
print(f"  Pure Beta done [{time.time() - t1:.0f}s]")

bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]

# Metrics
ba_m = compute_metrics(ba_nav, bench_nav)
pb_m = compute_metrics(pb_nav, bench_nav)
hs300_m = compute_metrics(bench_nav)

# Report
print("\n" + "=" * 60)
print("FINAL RESULTS")
print("=" * 60)
print(f"{'Metric':<15} {'Beta+Alpha':<20} {'Pure Beta':<20} {'HS300':<20}")
print("-" * 75)
for key, label in [
    ("ann_ret", "AnnRet"),
    ("sharpe", "Sharpe"),
    ("max_dd", "MaxDD"),
    ("calmar", "Calmar"),
    ("monthly_win", "MWin"),
    ("ir", "IR"),
]:
    if key == "ir":
        ba_v = ba_m.get(key, "N/A")
        pb_v = pb_m.get(key, "N/A")
        hs_v = "—"
    else:
        ba_v = ba_m.get(key, "N/A")
        pb_v = pb_m.get(key, "N/A")
        hs_v = hs300_m.get(key, "N/A")
    val = lambda v: (
        f"{v * 100:+5.1f}%" if isinstance(v, (int, float)) and abs(v) < 1 else str(v)
    )
    print(f"{label:<15} {val(ba_v):<20} {val(pb_v):<20} {val(hs_v):<20}")

print("\nYear-by-year:")
print(f"{'Year':<8} {'Beta+Alpha':<12} {'Pure Beta':<12} {'HS300':<12}")
yl = sorted(
    set(
        list(ba_m.get("year_ret", {}).keys())
        + list(pb_m.get("year_ret", {}).keys())
        + list(hs300_m.get("year_ret", {}).keys())
    )
)
for y in yl:
    ba_y = f"{ba_m.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
    pb_y = f"{pb_m.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
    hs_y = f"{hs300_m.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
    print(f"{y:<8} {ba_y:<12} {pb_y:<12} {hs_y:<12}")

# Save
result_data = {
    "beta_alpha": ba_m,
    "pure_beta": pb_m,
    "hs300": hs300_m,
    "config": {
        "start": START,
        "end": END,
        "pit_hs300_snapshots": len(pit_lookup),
        "total_hs300_stocks": len(all_hs300_list),
        "beta_factors": {
            "mom20": W_MOM20,
            "mom60": W_MOM60,
            "low_vol": W_LOWVOL,
            "r2": W_R2,
            "volume": W_VOLUME,
        },
        "alpha_factors": {
            "mom": W_AMOM,
            "low_vol": W_ALOWVOL,
            "pb_inv": W_VALUE,
            "flow": W_AFLOW,
        },
    },
    "run_time_s": time.time() - t0,
}
with open(OUT / "result.json", "w") as f:
    json.dump(result_data, f, indent=2, default=str)

ba_nav.to_frame("nav").to_parquet(OUT / "nav_beta_alpha.parquet")
pb_nav.to_frame("nav").to_parquet(OUT / "nav_pure_beta.parquet")
bench_nav.to_frame("nav").to_parquet(OUT / "nav_hs300.parquet")
if len(ba_log) > 0:
    ba_log.to_csv(OUT / "trade_log.csv", index=False)

# Chart
try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(ba_nav.index, ba_nav.values, label="Beta+Alpha (Multi-factor)", lw=2)
    ax.plot(pb_nav.index, pb_nav.values, label="Pure Beta (No Alpha)", lw=2, alpha=0.8)
    ax.plot(
        bench_nav.index,
        bench_nav.values / bench_nav.iloc[0],
        label="HS300 ETF",
        alpha=0.6,
        color="gray",
        ls="--",
    )
    ax.set_title("Beta+Alpha Multi-Factor Strategy vs Pure Beta vs HS300")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(OUT / "nav_comparison.png", dpi=150)
    plt.close()
    print("\nChart saved")
except ImportError:
    pass

print(f"\nSaved: {OUT}")
print(f"Total time: {time.time() - t0:.0f}s")
print("=" * 60)
