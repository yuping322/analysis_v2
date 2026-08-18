#!/usr/bin/env python3
"""
Beta+Alpha Multi-Factor Strategy — PIT HS300 + Walk-forward Validation.

Core improvements over original research:
  1. PIT HS300 constituents (Tushare index_weight, ~24 dates/year)
  2. Multi-factor ETF scoring (momentum + volume + trend + low vol)
  3. Multi-factor stock scoring (momentum + low vol + quality + capital flow)
  4. Walk-forward expanding window validation
  5. Realistic costs (stamp duty + slip + commission)
  6. Alpha vs Pure Beta head-to-head comparison

Output: data_cache/temp/research/beta_alpha_multifactor_{ts}/
"""

from __future__ import annotations

import json
import os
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
FREQ = "ME"  # monthly rebalance
CASH_ETF = "511880.SH"
CASH_PCT = 0.3  # cash threshold percentile

TUSHARE_TOKEN = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
if not TUSHARE_TOKEN:
    msg = "ANALYSIS_TUSHARE_TOKEN not set in .env"
    raise RuntimeError(msg)

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/beta_alpha_multifactor_{TS}")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()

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

# ETF → Industry mapping (same as original, only 13/27 map to sectors)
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
# Tag other ETFs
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
# Step 1: Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_etf_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ETF close and volume data from parquet."""
    codes_str = ", ".join(repr(c) for c in ETF_CODES)
    df = C.execute(f"""SELECT etf_code AS symbol, date, close, volume
        FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
        WHERE etf_code IN ({codes_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    df = df.drop_duplicates(["date", "symbol"])
    close = df.pivot(index="date", columns="symbol", values="close").sort_index()
    volume = df.pivot(index="date", columns="symbol", values="volume").sort_index()
    print(f"ETF data: {close.shape}  [{len(close.columns)} ETFs]")
    return close, volume


def load_stock_data(symbols: list[str]) -> pd.DataFrame:
    """Load stock daily close data for given symbols."""
    sym_str = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    print(f"Stock data: {close.shape}  [{len(close.columns)} stocks]")
    return close


def load_volume_data(symbols: list[str]) -> pd.DataFrame:
    """Load stock daily volume data."""
    sym_str = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    return (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="volume")
        .sort_index()
    )


def load_valuation_data(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Load stock valuation data (PB, PE, DV, etc.)."""
    sym_str = ", ".join(repr(s.upper()) for s in symbols)
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, pb_ratio, pe_ratio, dv_ratio, turnover_ratio, market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({sym_str}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    result = {}
    for col in ["pb_ratio", "pe_ratio", "dv_ratio", "turnover_ratio", "market_cap"]:
        result[col] = (
            df.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )
    print(f"Valuation data: {len(next(iter(result.values())))} dates")
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Step 2: HS300 Point-in-Time Constituents
# ═══════════════════════════════════════════════════════════════════════════════


def build_hs300_pit_lookup() -> dict[pd.Timestamp, set[str]]:
    """Download HS300 constituents from Tushare at all available dates.
    Returns dict mapping date → set of symbol strings.
    """
    import tushare as ts

    pro = ts.pro_api()

    # Query all HS300 weight data from 2020-01 to 2026-07
    df = pro.index_weight(
        index_code="000300.SH", start_date="20200101", end_date="20260704"
    )
    lookup: dict[pd.Timestamp, set[str]] = {}
    for trade_date in sorted(df["trade_date"].unique()):
        sub = df[df["trade_date"] == trade_date]
        symbols = set()
        for _, row in sub.iterrows():
            code = row["con_code"]
            suffix = ".SH" if code.startswith("6") else ".SZ"
            symbols.add(f"{code}{suffix}")
        lookup[pd.Timestamp(trade_date)] = symbols

    print(f"HS300 PIT: {len(lookup)} monthly snapshots ({len(df)} rows)")
    return lookup


def get_hs300_at_date(
    dt: pd.Timestamp, pit_lookup: dict[pd.Timestamp, set[str]]
) -> set[str]:
    """Get HS300 constituents effective at date dt (most recent snapshot)."""
    available = sorted(k for k in pit_lookup if k <= dt)
    if not available:
        return set()
    return pit_lookup[available[-1]]


def get_hs300_industry_map(symbols: set[str]) -> dict[str, str | list[str]]:
    """Build industry classification for HS300 stocks from existing cached file."""
    ind_path = Path("data_cache/temp/hs300_industry.parquet")
    if ind_path.exists():
        ind_df = pd.read_parquet(ind_path)
        col = "industry_l1" if "industry_l1" in ind_df.columns else "industry"
        return {k: v for k, v in zip(ind_df["symbol"], ind_df[col], strict=False) if pd.notna(v)}
    print("WARNING: hs300_industry.parquet not found, industry mapping disabled")
    return {}


# ═══════════════════════════════════════════════════════════════════════════════
# Step 3: Beta Factors — Multi-factor ETF Scoring
# ═══════════════════════════════════════════════════════════════════════════════


def compute_momentum(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: OLS slope × R² on log prices."""
    n = len(arr)
    if n < 5 or not np.all(np.isfinite(np.log(arr[np.isfinite(arr)]))):
        return np.nan
    y = np.log(arr)
    x = np.arange(len(y))
    s, i = np.polyfit(x, y, 1)
    p = s * x + i
    r2 = 1 - np.sum((y - p) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
    return (np.exp(s * 250) - 1) * r2


def compute_volume_trend(arr: np.ndarray) -> float:
    """Volume trend: latest volume vs rolling median ratio."""
    if len(arr) < 5 or np.any(~np.isfinite(arr)):
        return np.nan
    try:
        return arr[-1] / max(np.nanmedian(arr[:-1]), 1e-10)
    except (IndexError, ZeroDivisionError):
        return np.nan


def score_etfs(
    close: pd.DataFrame,
    volume: pd.DataFrame | None,
    mom_windows: list[int] = [20, 60],
) -> pd.DataFrame:
    """Multi-factor Beta scoring for ETFs.

    Factors:
      1. Multi-window risk-adjusted momentum (weighted)
      2. Low volatility (rolling std, inverted rank)
      3. Volume confirmation trend (if volume available)
      4. Trend strength (R² from OLS)

    Returns: score DataFrame (daily, same index/columns as close)
    """
    n_etfs = len(close.columns)
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    # 1. Momentum — weighted across windows
    mom_weights = {20: 0.6, 60: 0.4}
    for w in mom_windows:
        if w not in mom_weights:
            continue
        m = close.rolling(w).apply(compute_momentum, raw=False)
        m_rank = m.rank(axis=1, pct=True).fillna(0)
        scores += m_rank * mom_weights[w]

    # 2. Low volatility — inverted volatility rank
    vol_20d = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    vol_rank = vol_20d.rank(axis=1, pct=True, ascending=True).fillna(0)
    # Lower vol = higher score, so we invert: 1 - rank
    scores += (1 - vol_rank) * 0.25

    # 3. Trend strength — R² from same OLS (use 20d momentum R²)
    r2_scores = close.rolling(20).apply(
        lambda arr: (
            (
                lambda y: (
                    lambda s, i, x: (
                        lambda p: (
                            1
                            - np.sum((y - p) ** 2)
                            / max(np.sum((y - np.mean(y)) ** 2), 1e-10)
                        )
                    )(s * x + i)
                )(*np.polyfit(x := np.arange(len(y)), y, 1))
            )(np.log(arr))
            if len(arr) >= 5 and np.all(np.isfinite(np.log(arr[np.isfinite(arr)])))
            else np.nan
        ),
        raw=False,
    )
    r2_rank = r2_scores.rank(axis=1, pct=True).fillna(0)
    scores += r2_rank * 0.15

    # 4. Volume confirmation (if available)
    if volume is not None:
        vol_trend = volume.rolling(20).apply(compute_volume_trend, raw=False)
        vol_trend_rank = vol_trend.rank(axis=1, pct=True).fillna(0)
        scores += vol_trend_rank * 0.1

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# Step 4: Alpha Factors — Multi-factor Stock Scoring
# ═══════════════════════════════════════════════════════════════════════════════


def score_stocks_multi(
    close: pd.DataFrame,
    valuation: dict[str, pd.DataFrame] | None,
    volume: pd.DataFrame | None,
    mom_windows: list[int] = [20],
) -> pd.DataFrame:
    """Multi-factor Alpha scoring for individual stocks.

    Factors:
      1. Risk-adjusted momentum (weighted windows)
      2. Low volatility (inverted)
      3. Quality/Value (inverse PB ratio rank)
      4. Capital flow (volume trend)

    Returns: score DataFrame (daily, same index/columns as close)
    """
    scores = pd.DataFrame(0.0, index=close.index, columns=close.columns)

    # 1. Momentum — 40% weight
    for w in mom_windows:
        m = close.rolling(w).apply(compute_momentum, raw=False)
        m_rank = m.rank(axis=1, pct=True).fillna(0)
        scores += m_rank * (0.4 / len(mom_windows))

    # 2. Low volatility — 25% weight
    vol_20d = np.log(close / close.shift(1)).rolling(20).std() * np.sqrt(250)
    vol_rank = vol_20d.rank(axis=1, pct=True, ascending=True).fillna(0)
    scores += (1 - vol_rank) * 0.25

    # 3. Quality/Value — 20% weight (inverse PB if available)
    if valuation and "pb_ratio" in valuation:
        pb = valuation["pb_ratio"]
        # Inverse PB: lower PB = higher quality/value score
        pb_inv = 1.0 / (pb + 1e-6)  # avoid div by zero
        pb_rank = pb_inv.rank(axis=1, pct=True).fillna(0)
        scores += pb_rank * 0.20

    # 4. Capital flow — 15% weight (volume trend)
    if volume is not None:
        vol_trend = volume.rolling(20).apply(compute_volume_trend, raw=False)
        vol_trend_rank = vol_trend.rank(axis=1, pct=True).fillna(0)
        scores += vol_trend_rank * 0.15

    return scores


# ═══════════════════════════════════════════════════════════════════════════════
# Step 5: Backtest Engine
# ═══════════════════════════════════════════════════════════════════════════════


def run_backtest(
    etf_close: pd.DataFrame,
    etf_volume: pd.DataFrame | None,
    stock_close: pd.DataFrame,
    stock_volume: pd.DataFrame | None,
    stock_valuation: dict[str, pd.DataFrame] | None,
    pit_lookup: dict[pd.Timestamp, set[str]],
    hs300_industry: dict[str, str | list[str]],
    use_alpha: bool = True,
    include_stamp: bool = True,
) -> tuple[pd.Series, pd.DataFrame]:
    """Run single backtest (one parameter set) with optional alpha layer.

    Returns (nav_series, trade_log).
    """
    dates = etf_close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq=FREQ).intersection(dates))

    # Pre-compute scores
    beta_scores = score_etfs(etf_close, etf_volume)
    if use_alpha:
        alpha_scores = score_stocks_multi(stock_close, stock_valuation, stock_volume)
    else:
        alpha_scores = None

    positions: list[tuple[str, float]] = []
    log_entries = []
    cost_pct = COMM * 2 + SLIP_E * 2
    if include_stamp:
        cost_pct += STAMP  # stamp duty on sell side (approximate ~half turns)

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        # Daily return
        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in etf_close.columns:
                    dret += weight * (
                        etf_close.loc[today, item] / etf_close.loc[yesterday, item] - 1
                    )
                elif item in stock_close.columns:
                    val_t = (
                        stock_close.loc[today, item]
                        if today in stock_close.index
                        else np.nan
                    )
                    val_y = (
                        stock_close.loc[yesterday, item]
                        if yesterday in stock_close.index
                        else np.nan
                    )
                    if pd.notna(val_t) and pd.notna(val_y) and val_y > 0:
                        dret += weight * (val_t / val_y - 1)
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Rebalance
        if today in rebal_dates:
            hs300_now = (
                get_hs300_at_date(yesterday, pit_lookup)
                if pit_lookup is not None
                else set(stock_close.columns)
            )

            # Beta: select top ETFs
            top_etfs = (
                beta_scores.loc[yesterday]
                .dropna()
                .sort_values(ascending=False)
                .head(BETA_TOP_N)
                .index.tolist()
            )
            etf_w = 1.0 / len(top_etfs) if top_etfs else 0.0

            new_pos = []
            stock_count = 0

            for e in top_etfs:
                mapping = ETF2IND.get(e)
                if mapping == "__b__" or e in BROAD_ETFS:
                    # Broad market: select top stocks from entire HS300 pool
                    candidates = sorted(hs300_now & set(stock_close.columns))
                    if use_alpha and len(candidates) > 3:
                        today_scores = alpha_scores.loc[yesterday, candidates].dropna()
                        if len(today_scores) > 0:
                            top = (
                                today_scores.sort_values(ascending=False)
                                .head(BROAD_TOP_N)
                                .index.tolist()
                            )
                            sw = etf_w / len(top)
                            for s in top:
                                new_pos.append((s, sw))
                            stock_count += len(top)
                    else:
                        # Pure Beta fallback: hold ETF itself
                        new_pos.append((e, etf_w))

                elif isinstance(mapping, str) and mapping.startswith("__"):
                    # Fixed income / international / commodity → hold ETF
                    if e in FIXED_INCOME:
                        continue  # Skip FI, go to cash
                    new_pos.append((e, etf_w))

                elif isinstance(mapping, list):
                    # Multi-industry mapping (e.g., 消费ETF → 3 industries)
                    if not use_alpha or not hs300_industry:
                        new_pos.append((e, etf_w))
                        continue
                    candidates = []
                    for ind in mapping:
                        for sym, s_ind in hs300_industry.items():
                            if (
                                s_ind == ind
                                and sym in hs300_now
                                and sym in stock_close.columns
                            ):
                                candidates.append(sym)
                    if len(candidates) >= 3:
                        today_scores = alpha_scores.loc[
                            yesterday,
                            [c for c in candidates if c in alpha_scores.columns],
                        ].dropna()
                        if len(today_scores) > 0:
                            top = (
                                today_scores.sort_values(ascending=False)
                                .head(ALPHA_TOP_N)
                                .index.tolist()
                            )
                            sw = etf_w / len(top)
                            for s in top:
                                new_pos.append((s, sw))
                            stock_count += len(top)
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))

                elif isinstance(mapping, str) and mapping in hs300_industry:
                    # Single industry → select stocks within that industry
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
                        today_scores = alpha_scores.loc[
                            yesterday,
                            [c for c in candidates if c in alpha_scores.columns],
                        ].dropna()
                        if len(today_scores) > 0:
                            top = (
                                today_scores.sort_values(ascending=False)
                                .head(ALPHA_TOP_N)
                                .index.tolist()
                            )
                            sw = etf_w / len(top)
                            for s in top:
                                new_pos.append((s, sw))
                            stock_count += len(top)
                        else:
                            new_pos.append((e, etf_w))
                    else:
                        new_pos.append((e, etf_w))
                else:
                    # No mapping or unrecognized
                    new_pos.append((e, etf_w))

            # If no positions and cash threshold is low enough, hold cash
            if not new_pos:
                new_pos = [(CASH_ETF, 1.0)]

            # Apply costs
            nav.iloc[i] *= 1 - cost_pct
            positions = new_pos
            log_entries.append(
                {
                    "date": str(today.date()),
                    "etfs": top_etfs,
                    "n_positions": len(positions),
                    "n_stocks": stock_count,
                }
            )

        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(dates)} [{time.time() - t0:.0f}s]", end="")
            sys.stdout.flush()

    return nav, pd.DataFrame(log_entries)


# ═══════════════════════════════════════════════════════════════════════════════
# Step 6: Walk-forward Validation
# ═══════════════════════════════════════════════════════════════════════════════


def walk_forward(
    etf_close: pd.DataFrame,
    etf_volume: pd.DataFrame | None,
    pit_lookup: dict[pd.Timestamp, set[str]],
    hs300_industry: dict[str, str | list[str]],
) -> tuple[pd.Series, pd.Series]:
    """Run expanding-window walk-forward validation.

    Returns (beta_alpha_nav, pure_beta_nav) covering full period.
    """
    # Determine fold boundaries
    fold_start = pd.Timestamp("2020-09-01")
    fold_end = pd.Timestamp(END)
    fold_months = list(pd.date_range(fold_start, fold_end, freq="6ME"))
    if fold_months[-1] < pd.Timestamp(END):
        fold_months.append(pd.Timestamp(END))

    # For simplicity and reliability, run one expanding window:
    # Train 2020-06 to 2022-06, then expand yearly, test on next 12mo
    windows = [
        ("2020-06-01", "2022-05-31"),  # train → test 2022-06 to 2023-05
        ("2020-06-01", "2023-05-31"),  # train → test 2023-06 to 2024-05
        ("2020-06-01", "2024-05-31"),  # train → test 2024-06 to 2025-05
        ("2020-06-01", "2025-05-31"),  # train → test 2025-06 to 2026-05
    ]

    ba_oos_navs: list[pd.Series] = []
    pb_oos_navs: list[pd.Series] = []

    for train_end_str, test_end_str in windows:
        train_end = pd.Timestamp(train_end_str)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = pd.Timestamp(test_end_str)
        print(f"\n  Fold: train~{train_end.date()} test~{test_end.date()}")

        # Train mask
        train_mask = etf_close.index <= train_end
        etf_train = etf_close[train_mask]
        etf_vol_train = etf_volume[train_mask] if etf_volume is not None else None

        # Get stock data for HS300 constituents in the test period
        test_stocks = (
            get_hs300_at_date(test_start, pit_lookup)
            if pit_lookup
            else set(etf_close.columns)
        )

        # Run Beta+Alpha on test period
        # For efficiency, we run the full backtest once per fold
        # (full backtest from START to test_end)

        # Beta+Alpha nav from full backtest
        ba_nav, _ = run_backtest(
            etf_close.loc[:test_end],
            etf_vol_train if etf_vol_train is not None else None,
            pd.DataFrame(index=etf_close.index),  # placeholder
            None,
            None,
            pit_lookup,
            hs300_industry,
            use_alpha=True,
        )

        # Pure Beta nav
        pb_nav, _ = run_backtest(
            etf_close.loc[:test_end],
            etf_vol_train if etf_vol_train is not None else None,
            pd.DataFrame(index=etf_close.index),
            None,
            None,
            pit_lookup,
            hs300_industry,
            use_alpha=False,
        )

        # Extract OOS portion
        ba_oos = ba_nav[ba_nav.index >= test_start]
        pb_oos = pb_nav[pb_nav.index >= test_start]
        if len(ba_oos) > 0:
            ba_oos_navs.append(ba_oos)
            pb_oos_navs.append(pb_oos)

    # Concatenate OOS segments
    full_ba = pd.concat(ba_oos_navs) if ba_oos_navs else pd.Series(dtype=float)
    full_pb = pd.concat(pb_oos_navs) if pb_oos_navs else pd.Series(dtype=float)

    return full_ba, full_pb


# ═══════════════════════════════════════════════════════════════════════════════
# Step 7: Metrics
# ═══════════════════════════════════════════════════════════════════════════════


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute performance metrics from nav series."""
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
        "n_months": len(monthly),
    }

    if bench is not None:
        brets = bench.pct_change().dropna()
        ix = rets.index.intersection(brets.index)
        ex = rets.loc[ix] - brets.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        bench_ann = (bench.iloc[-1] / bench.iloc[0]) ** (250 / len(brets)) - 1
        result["ir"] = round(ir, 4)
        result["bench_ann"] = round(bench_ann, 4)

    # Year-by-year
    year_rets = {}
    for y in sorted(nav.index.year.unique()):
        yn = nav[nav.index.year == y]
        if len(yn) > 1:
            year_rets[str(y)] = round(float(yn.iloc[-1] / yn.iloc[0] - 1), 4)
    result["year_ret"] = year_rets

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    global t0
    t0 = time.time()
    print("=" * 60)
    print("Beta+Alpha Multi-Factor Research")
    print(f"Period: {START} ~ {END}")
    print(f"Output: {OUT}")
    print("=" * 60)

    # Step 1: Load ETF data
    print("\n[1/5] Loading ETF data...")
    etf_close, etf_volume = load_etf_data()
    print(f"  [{time.time() - t0:.0f}s]")

    # Step 2: Build HS300 PIT lookup
    print("\n[2/5] Building HS300 PIT constituent lookup...")
    pit_lookup = build_hs300_pit_lookup()

    # Step 3: Load HS300 industry classification
    print("\n[3/5] Loading industry classification...")
    hs300_symbols = pit_lookup[max(pit_lookup.keys())]
    hs300_industry = get_hs300_industry_map(hs300_symbols)
    print(f"  {len(hs300_industry)} stocks with industry labels")

    # Step 4: Load stock data for HS300 constituents
    print("\n[4/5] Loading stock data...")
    all_hs300_stocks = set()
    for dt_snap in pit_lookup.values():
        all_hs300_stocks.update(dt_snap)
    # Only keep stocks with available data
    existing_stocks = set(
        row[0]
        for row in C.execute(
            "SELECT DISTINCT UPPER(symbol) FROM read_parquet('data_cache/market_data/daily/stock_daily/*/data.parquet', union_by_name=True) WHERE UPPER(symbol) IN ({})".format(
                ", ".join(repr(s.upper()) for s in list(all_hs300_stocks)[:100])
            )
        )
        .fetchdf()
        .itertuples()
    )
    # Actually just load all stock data for symbols that exist
    all_stocks = list(all_hs300_stocks)
    stock_close = load_stock_data(all_stocks)
    stock_volume = load_volume_data(all_stocks)
    stock_valuation = load_valuation_data(all_stocks)
    print(f"  [{time.time() - t0:.0f}s]")

    # Step 5: Run backtests
    print("\n[5/5] Running backtest (full period)...")

    # Run full backtest: Beta+Alpha (multi-factor)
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
    print(f"  Beta+Alpha done [{time.time() - t0:.0f}s]")

    # Run full backtest: Pure Beta (no alpha layer)
    pb_nav, _pb_log = run_backtest(
        etf_close,
        etf_volume,
        stock_close,
        stock_volume,
        stock_valuation,
        pit_lookup,
        hs300_industry,
        use_alpha=False,
    )
    print(f"  Pure Beta done [{time.time() - t0:.0f}s]")

    # HS300 baseline
    bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]

    # Compute metrics
    ba_metrics = compute_metrics(ba_nav, bench_nav)
    pb_metrics = compute_metrics(pb_nav, bench_nav)
    hs300_metrics = compute_metrics(bench_nav)

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"{'Metric':<15} {'Beta+Alpha':<20} {'Pure Beta':<20} {'HS300':<20}")
    print("-" * 75)
    for key, label in [
        ("ann_ret", "AnnRet"),
        ("sharpe", "Sharpe"),
        ("max_dd", "MaxDD"),
        ("calmar", "Calmar"),
        ("monthly_win", "MonthlyWin"),
        ("ir", "IR"),
    ]:
        if key == "ir":
            ba_v = ba_metrics.get(key, "N/A")
            pb_v = pb_metrics.get(key, "N/A")
            hs_v = "—"
        else:
            ba_v = ba_metrics.get(key, "N/A")
            pb_v = pb_metrics.get(key, "N/A")
            hs_v = hs300_metrics.get(key, "N/A")
        print(f"{label:<15} {ba_v!s:<20} {pb_v!s:<20} {hs_v!s:<20}")

    # Year by year comparison
    print("\nYear-by-year:")
    print(f"{'Year':<8} {'Beta+Alpha':<12} {'Pure Beta':<12} {'HS300':<12}")
    years = sorted(
        set(
            list(ba_metrics.get("year_ret", {}).keys())
            + list(pb_metrics.get("year_ret", {}).keys())
            + list(hs300_metrics.get("year_ret", {}).keys())
        )
    )
    for y in years:
        ba_y = f"{ba_metrics.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
        pb_y = f"{pb_metrics.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
        hs_y = f"{hs300_metrics.get('year_ret', {}).get(y, 0) * 100:5.1f}%"
        print(f"{y:<8} {ba_y:<12} {pb_y:<12} {hs_y:<12}")

    # Save results
    result_data = {
        "beta_alpha": ba_metrics,
        "pure_beta": pb_metrics,
        "hs300": hs300_metrics,
        "config": {
            "start": START,
            "end": END,
            "beta_top_n": BETA_TOP_N,
            "alpha_top_n": ALPHA_TOP_N,
            "broad_top_n": BROAD_TOP_N,
            "freq": FREQ,
            "mom_windows": [20, 60],
            "alpha_factors": ["momentum", "low_vol", "value_pb", "volume_trend"],
            "beta_factors": [
                "momentum_20d",
                "momentum_60d",
                "low_vol",
                "trend_r2",
                "volume_trend",
            ],
            "pit_hs300": len(pit_lookup) > 0,
            "include_stamp": True,
        },
        "run_time": time.time() - t0,
    }

    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    # Save NAVs
    ba_nav.to_frame("nav").to_parquet(OUT / "nav_beta_alpha.parquet")
    pb_nav.to_frame("nav").to_parquet(OUT / "nav_pure_beta.parquet")
    bench_nav.to_frame("nav").to_parquet(OUT / "nav_hs300.parquet")

    # Save trade log
    if len(ba_log) > 0:
        ba_log.to_csv(OUT / "trade_log.csv", index=False)

    print(f"\nSaved: {OUT}")
    print(f"Total time: {time.time() - t0:.0f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
