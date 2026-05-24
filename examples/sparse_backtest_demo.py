"""
端到端回测：ML pipeline 策略A 信号（每周5只小盘股）→ 稀疏信号回测
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis_v2.backtesting.sparse_analysis import (
    analyze_signal_frequency,
    decompose_signal_timing,
)
from analysis_v2.backtesting.sparse_signal import (
    convert_stock_code,
    csv_signal_backtest,
    read_strategy_csvs,
)
from analysis_v2.core.config import TEMP_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.data.storage import StorageDataSource

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# Use config-based path instead of hardcoded path
CSV_DIR = TEMP_DIR / "output" / "live"

# ── 1. 读取信号 ───────────────────────────────────
print("=" * 60)
print("  Step 1: Reading strategy C signals (smallcap10)")
print("=" * 60)

signals, _ = read_strategy_csvs(CSV_DIR, "strategy_C_smallcap10_*.csv")
files = sorted(Path(CSV_DIR).glob("strategy_C_smallcap10_*.csv"))
all_stocks = set()
for f in files:
    for s in pd.read_csv(f)["stock_id"]:
        all_stocks.add(convert_stock_code(s))
stocks = sorted(all_stocks)
print(f"  {len(files)} signal files, {len(stocks)} unique stocks")

# ── 2. 通过 StorageDataSource 读取本地 OHLCV 缓存 ──
print()
print("=" * 60)
print("  Step 2: Loading OHLCV from local cache")
print("=" * 60)

ds = StorageDataSource(table_registry=TABLES)
all_ohlcv = []
failed = 0
for i, sym in enumerate(stocks):
    try:
        df = ds.get_stock_daily(
            symbol=sym, start_date="2024-01-01", end_date="2026-12-31"
        )
        if df is not None and not df.empty:
            # StorageDataSource returns DataFrame with date as index and date column
            if "symbol" not in df.columns:
                df["symbol"] = sym
            all_ohlcv.append(df)
    except Exception as e:
        failed += 1
        logger.debug("Failed to load %s: %s", sym, e)
    if (i + 1) % 10 == 0 or i == len(stocks) - 1:
        print(f"    {i + 1}/{len(stocks)} ({len(all_ohlcv)} ok, {failed} failed)")

if not all_ohlcv:
    raise RuntimeError("无法从本地缓存加载 OHLCV 数据")

ohlcv = pd.concat([df.reset_index() for df in all_ohlcv], ignore_index=True)
ohlcv["date"] = pd.to_datetime(ohlcv["date"])
ohlcv = ohlcv.set_index(["date", "symbol"])

dates = sorted(ohlcv.index.get_level_values("date").unique())
print(f"  OHLCV: {len(ohlcv)} rows, {len(dates)} trading days")

# ── 3. 信号频率分析 ──────────────────────────────
print()
print("=" * 60)
print("  Step 3: Signal frequency analysis")
print("=" * 60)

signal_mask = pd.DataFrame(False, index=dates, columns=["signal"])
for date_str in signals:
    dt = pd.Timestamp(date_str)
    if dt in signal_mask.index:
        signal_mask.loc[dt] = True

freq = analyze_signal_frequency(signal_mask)
print(f"  Signals: {freq['total_signals']} ({freq['signals_per_year']:.0f}/yr)")

# ── 4. 回测 ──────────────────────────────────────
print()
print("=" * 60)
print("  Step 4: Weekly rebalance backtest")
print("=" * 60)

result = csv_signal_backtest(
    ohlcv=ohlcv,
    csv_dir=str(CSV_DIR),
    pattern="strategy_C_smallcap10_*.csv",
    initial_capital=1_000_000,
    commission=0.0003,
    slippage=0.001,
)

print(f"  Total return: {result.total_return:+.2%}")
print(f"  Annual return: {result.annual_return:+.2%}")
print(f"  Sharpe: {result.sharpe_ratio:.2f}")
print(f"  Max drawdown: {result.max_drawdown:.2%}")
print(f"  Trades: {result.trades}")
print(f"  Equity curve: {len(result.equity_curve)} days")

# ── 5. 收益分解 ──────────────────────────────────
print()
print("=" * 60)
print("  Step 5: Return decomposition")
print("=" * 60)

eq = np.array(result.equity_curve, dtype=float)
n_eq = len(eq)
n_dates = len(result.equity_dates)
if n_eq > 1 and n_dates > 1:
    min_n = min(n_eq, n_dates)
    strategy_rets = pd.Series(
        np.diff(eq[:min_n]) / eq[: min_n - 1],
        index=pd.to_datetime(result.equity_dates[1:min_n]),
    )
    close = ohlcv["close"].unstack()
    mkt_rets = close.pct_change().mean(axis=1).dropna()
    common = strategy_rets.index.intersection(mkt_rets.index)
    if len(common) > 5:
        td = decompose_signal_timing(signal_mask, mkt_rets, strategy_rets)
        print(f"  Timing (ann.): {td['timing_return']:+.2%}")
        print(f"  Selection (ann.): {td['selection_return']:+.2%}")
        print(f"  Excess (ann.): {td['total_excess_return']:+.2%}")

# ── 6. 总结 ──────────────────────────────────────
print()
print("=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Stocks: {len(stocks)}  Weeks: {len(signals)}")
print("  Strategy: Top10% → smallest 10 mcap (no EPS filter)")
print(f"  Sharpe: {result.sharpe_ratio:.2f}")
print(f"  Return (ann.): {result.annual_return:+.2%}")
print(f"  Max DD: {result.max_drawdown:.2%}")
print(f"  Trades: {result.trades}")
