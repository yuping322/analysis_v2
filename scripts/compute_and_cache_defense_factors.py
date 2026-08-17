#!/usr/bin/env python3
"""
Compute Strategy A defense factors from local parquet data and cache to data_cache/factors/.

Usage:
    python scripts/compute_and_cache_defense_factors.py --symbols 000001.sz,000002.sz
    python scripts/compute_and_cache_defense_factors.py --all
    python scripts/compute_and_cache_defense_factors.py --verify-only

This script:
1. Reads stock_daily data from data_cache/market_data/daily/stock_daily/
2. Computes all strategy_a defense factors (same logic as FactorBase classes in analysis_v2/factors/strategy_a.py)
3. Caches results to data_cache/factors/YYYY/YYYY-MM-DD/factors_strategy_a.parquet
4. Verifies cached data can be read back correctly

Uses adjust='none' data since qfq data requires adj_factor computation.
The computation logic (pct_change, rolling window) is identical to the FactorBase code.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ─── paths ───────────────────────────────────────────────
MARKET_DATA = Path("data_cache/market_data/daily/stock_daily")
FACTOR_CACHE = Path("data_cache/factors")

# ─── factor compute functions (identical to strategy_a.py) ─


def robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    """MAD-based robust z-score."""
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


def compute_defense_profitability(close: pd.Series) -> pd.Series:
    """过去20天正收益天数占比 — 使用普通pct_change(), 无前视偏差.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致:
    (pos_ratio - 0.5) centering.
    """
    rets = close.pct_change()
    return (rets > 0).rolling(window=20, min_periods=5).mean() - 0.5


def compute_defense_quality_raw(close: pd.Series) -> pd.Series:
    """60日风险调整收益: mean(log_return) / vol_60.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致.
    原始公式: log_ret.rolling(60).mean() / vol_60
    值越高 = 质量越好 (风险调整后收益越高).
    """
    log_ret = np.log(close / close.shift(1))
    vol_60 = close.pct_change().rolling(window=60, min_periods=20).std()
    return log_ret.rolling(window=60, min_periods=20).mean() / vol_60.replace(0, np.nan)


def compute_defense_price_stability(close: pd.Series) -> pd.Series:
    """防御价格稳定性 — -cv_60(波动率/60日均价), 负向: 值越高越稳定.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致.
    """
    rets = close.pct_change()
    vol_60 = rets.rolling(window=60, min_periods=20).std()
    cv_60 = vol_60 / close.rolling(window=60).mean().replace(0, np.nan)
    return -cv_60


def compute_dim_quality(close: pd.Series) -> pd.Series:
    """质量复合: 等权z-score合成 defense_profitability + defense_quality_raw + defense_price_stability.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致.
    所有子因子用 robust_zscore 标准化后等权平均.
    """
    rets = close.pct_change()
    log_ret = np.log(close / close.shift(1))

    # 子因子1: defense_profitability — (rets>0).rolling(20).mean() - 0.5
    dp = (rets > 0).rolling(window=20, min_periods=5).mean() - 0.5

    # 子因子2: defense_quality_raw — log_ret.rolling(60).mean() / vol_60
    vol_60 = rets.rolling(window=60, min_periods=20).std()
    dqr = log_ret.rolling(window=60, min_periods=20).mean() / vol_60.replace(0, np.nan)

    # 子因子3: defense_price_stability — -cv_60
    cv_60 = vol_60 / close.rolling(window=60).mean().replace(0, np.nan)
    dps = -cv_60

    return pd.DataFrame(
        {
            "dp": robust_zscore(dp.ffill().fillna(0)),
            "dqr": robust_zscore(dqr.ffill().fillna(0)),
            "dps": robust_zscore(dps.ffill().fillna(0)),
        }
    ).mean(axis=1, skipna=True)


def compute_liquidity_amihud(close: pd.Series, amount: pd.Series) -> pd.Series:
    """Amihud 非流动性: |收益| / 成交额.

    与 evaluate_defense_alpha_theme.py 和 FactorBase 一致.
    值越高流动性越差, 在策略合成中取负向使用.
    """
    ret_abs = close.pct_change().abs()
    safe_amt = amount.replace(0, np.nan).astype(float)
    return ret_abs / safe_amt


def compute_defense_accrual_proxy(close: pd.Series, volume: pd.Series) -> pd.Series:
    """应计利润 proxy: 价格动量排名 - 成交量趋势排名."""
    mom_20 = close.pct_change(20, fill_method=None)
    vol_ma20 = volume.rolling(20).mean()
    price_rank = mom_20.rank(pct=True)
    vol_rank = (volume / vol_ma20.replace(0, np.nan)).rank(pct=True)
    return price_rank - vol_rank


# ─── data loading ────────────────────────────────────────


def load_symbol_data(symbol: str, max_days: int = 600) -> pd.DataFrame | None:
    """Load stock daily data for a single symbol from Hive-partitioned parquet.

    Returns DataFrame with DatetimeIndex and OHLCV columns, or None if no data.
    Uses adjust='none' (raw) data for computation.
    """
    dirs = sorted([d for d in os.listdir(MARKET_DATA) if d.startswith("date=")])
    if not dirs:
        return None
    dirs = dirs[-max_days:]

    rows = []
    sym_lower = symbol.lower().strip()
    for d in dirs:
        date_str = d.split("=")[1]
        fpath = MARKET_DATA / d / "data.parquet"
        if not fpath.exists():
            continue
        try:
            df = pd.read_parquet(
                fpath,
                columns=[
                    "symbol",
                    "open",
                    "high",
                    "low",
                    "close",
                    "volume",
                    "amount",
                    "adjust",
                ],
            )
            sub = df[(df["symbol"] == sym_lower) & (df["adjust"] == "none")]
            if sub.empty:
                sub = df[(df["symbol"] == sym_lower) & (df["adjust"] == "hfq")]
            if sub.empty:
                continue
            row = sub.iloc[0].to_dict()
            row["date"] = date_str
            rows.append(row)
        except Exception:
            continue

    if not rows:
        return None
    result = pd.DataFrame(rows).sort_values("date").set_index("date")
    result.index = pd.to_datetime(result.index)
    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    for c in numeric_cols:
        if c in result.columns:
            result[c] = result[c].astype(float)
    return result


def list_all_symbols() -> list[str]:
    """List all unique symbols from recent market data."""
    dirs = sorted([d for d in os.listdir(MARKET_DATA) if d.startswith("date=")])
    if not dirs:
        return []
    # Use the most recent directory with the most data
    df = pd.read_parquet(MARKET_DATA / dirs[-1] / "data.parquet", columns=["symbol"])
    return sorted(df["symbol"].dropna().unique())


# ─── caching ─────────────────────────────────────────────


def compute_and_cache(
    symbols: list[str], *, verify: bool = False, limit_symbols: int | None = None
):
    """Compute defense factors for given symbols and cache to data_cache/factors/.

    Creates files like:
        data_cache/factors/2026/2026-06-30/factors_strategy_a.parquet
    """
    if limit_symbols:
        symbols = symbols[:limit_symbols]

    print(f"Processing {len(symbols)} symbols...")
    t0 = time.time()

    # Compute factors per symbol
    all_results: dict[str, pd.DataFrame] = {}
    symbol_count = 0
    for i, sym in enumerate(symbols):
        data = load_symbol_data(sym)
        if data is None or data.empty:
            continue

        close = data["close"].astype(float)
        amount = data["amount"].astype(float)
        volume = data["volume"].astype(float)

        factors = pd.DataFrame(index=data.index)
        factors["defense_profitability"] = compute_defense_profitability(close)
        factors["defense_quality_raw"] = compute_defense_quality_raw(close)
        factors["defense_price_stability"] = compute_defense_price_stability(close)
        factors["dim_quality"] = compute_dim_quality(close)
        factors["liquidity_amihud"] = compute_liquidity_amihud(close, amount)
        factors["defense_accrual_proxy"] = compute_defense_accrual_proxy(close, volume)

        all_results[sym] = factors
        symbol_count += 1
        if (i + 1) % 50 == 0 or i == 0:
            perc = f"{i + 1}/{len(symbols)}" if symbols else "?"
            print(f"  [{perc}] {symbol_count} symbols with data")

    # Organize by date
    factor_cols = [
        "defense_profitability",
        "defense_quality_raw",
        "defense_price_stability",
        "dim_quality",
        "liquidity_amihud",
        "defense_accrual_proxy",
    ]

    date_groups: dict[str, list[dict]] = {}
    for sym, factors_df in all_results.items():
        for dt, row in factors_df.iterrows():
            dt_str = dt.strftime("%Y-%m-%d")
            if dt_str not in date_groups:
                date_groups[dt_str] = []
            record = {"date": dt_str, "symbol": sym}
            has_valid = False
            for col in factor_cols:
                val = row.get(col)
                if (
                    isinstance(val, (int, float))
                    and not np.isnan(val)
                    and np.isfinite(val)
                ):
                    record[col] = val
                    has_valid = True
                else:
                    record[col] = np.nan
            if has_valid:
                date_groups[dt_str].append(record)

    # Write to cache
    cached_count = 0
    for dt_str, records in sorted(date_groups.items()):
        yr = dt_str[:4]
        cache_dir = FACTOR_CACHE / yr / dt_str
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / "factors_strategy_a.parquet"

        out_df = pd.DataFrame(records)
        out_df.to_parquet(cache_path, index=False)
        cached_count += 1

    elapsed = time.time() - t0
    print(f"\n{'=' * 50}")
    print("  Summary")
    print(f"{'=' * 50}")
    print(f"  Symbols with data: {symbol_count}")
    print(f"  Date directories cached: {cached_count}")
    print(f"  Time: {elapsed:.1f}s")

    if verify:
        verify_cache(symbols[:5], factor_cols)

    return cached_count


def verify_cache(symbols: list[str], factor_cols: list[str]):
    """Verify cached data can be read back correctly."""
    print(f"\n{'=' * 50}")
    print("  Verifying cache")
    print(f"{'=' * 50}")

    # Find most recent strategy_a cache files
    cache_files = sorted(Path(FACTOR_CACHE).rglob("factors_strategy_a.parquet"))

    if not cache_files:
        print("  WARNING: No factors_strategy_a.parquet files found in cache!")
        return

    for fpath in cache_files[-3:]:
        try:
            df = pd.read_parquet(fpath)
            dt = fpath.parent.name
            print(f"\n  {dt} ({len(df)} stocks):")
            for sym in symbols[:3]:
                if sym in df["symbol"].values:
                    row = df[df["symbol"] == sym]
                    vals = " | ".join(
                        f"{c}={row[c].values[0]:.4f}"
                        if c in row.columns and not np.isnan(row[c].values[0])
                        else f"{c}=N/A"
                        for c in factor_cols[:4]
                    )
                    print(f"    {sym}: {vals}")
        except Exception as e:
            print(f"  ERROR reading {fpath}: {e}")


# ─── cli ─────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Compute and cache defense factors")
    parser.add_argument("--symbols", type=str, help="Comma-separated symbols")
    parser.add_argument(
        "--all", action="store_true", help="Process all available symbols"
    )
    parser.add_argument(
        "--verify-only", action="store_true", help="Only verify cache, don't compute"
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit symbol count (for testing)"
    )
    args = parser.parse_args()

    factor_cols = [
        "defense_profitability",
        "defense_quality_raw",
        "defense_price_stability",
        "dim_quality",
        "liquidity_amihud",
        "defense_accrual_proxy",
    ]

    if args.verify_only:
        symbols = ["000001.sz", "000002.sz", "000333.sz", "600519.sh", "000858.sz"]
        verify_cache(symbols, factor_cols)
        return

    if args.all:
        symbols = list_all_symbols()
        print(f"Found {len(symbols)} symbols in market data")
    elif args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",")]
    else:
        symbols = [
            "000001.sz",
            "000002.sz",
            "000333.sz",
            "600519.sh",
            "000858.sz",
            "002415.sz",
        ]
        print(f"Testing with default symbols: {symbols}")

    compute_and_cache(symbols, verify=True, limit_symbols=args.limit)


if __name__ == "__main__":
    main()
