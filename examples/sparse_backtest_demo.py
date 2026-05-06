"""
端到端例子：真实 A 股数据 + 信号 + 因子 → 稀疏信号回测
"""
import numpy as np
import pandas as pd

from analysis_v2.backtesting.sparse_signal import run_sparse_backtest
from analysis_v2.backtesting.sparse_analysis import (
    analyze_signal_frequency,
    compare_signal_days_ic,
    decompose_signal_timing,
    analyze_sparse_backtest,
)
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource

# ── 1. 获取真实 A 股数据 ─────────────────────────────────
print("=" * 60)
print("  Step 1: Fetching real A-share data (5 stocks, 2024)")
print("=" * 60)

ds = EastMoneyDataSource()
symbols = ['000001.SZ', '600519.SH', '000002.SZ', '600036.SH', '601318.SH']
all_data = []
for sym in symbols:
    df = ds.get_stock_daily(symbol=sym, start_date='2024-01-01', end_date='2024-12-31')
    df = df.reset_index()
    df['symbol'] = sym
    all_data.append(df)

ohlcv = pd.concat(all_data, ignore_index=True).set_index(['date', 'symbol'])
dates = sorted(ohlcv.index.get_level_values('date').unique())
close = ohlcv['close'].unstack()
print(f"  {len(dates)} trading days, {len(symbols)} stocks")
print(f"  Period: {dates[0].date()} ~ {dates[-1].date()}")

# ── 2. Signal: MA5 golden cross above MA20 ────────────
print()
print("=" * 60)
print("  Step 2: Signal = MA5 golden cross MA20")
print("=" * 60)

ma5 = close.rolling(5).mean()
ma20 = close.rolling(20).mean()
golden_cross = (ma5 > ma20) & (ma5.shift(1) <= ma20.shift(1))
signal_any = golden_cross.any(axis=1)
signal_any.iloc[:30] = False  # skip warmup
signal_mask = pd.DataFrame({'signal': signal_any}, index=dates)

freq = analyze_signal_frequency(signal_mask)
print(f"  Total signals: {freq['total_signals']}")
print(f"  Signal day ratio: {freq['signal_days_ratio']:.1%}")
print(f"  Frequency: every {freq['avg_gap_days']:.0f} days")
print(f"  Signals/year: {freq['signals_per_year']:.0f}")

# ── 3. Factor: RSI(14) ───────────────────────────────
print()
print("=" * 60)
print("  Step 3: Factor = RSI(14)")
print("=" * 60)

def rsi(s, w=14):
    d = s.diff()
    g = d.clip(lower=0).rolling(w).mean()
    l = (-d.clip(upper=0)).rolling(w).mean()
    return 100 - 100 / (1 + g / l.replace(0, np.nan))

factor_wide = close.apply(rsi, w=14)
print(f"  Factor matrix: {factor_wide.shape[0]}d x {factor_wide.shape[1]} stocks")
print(f"  Range: {factor_wide.min().min():.0f} ~ {factor_wide.max().max():.0f}")

# ── 4. Backtest ──────────────────────────────────────
print()
print("=" * 60)
print("  Step 4: Sparse backtest (signal → factor select top 20% → hold 10d)")
print("=" * 60)

result = run_sparse_backtest(
    ohlcv=ohlcv,
    factor=factor_wide,
    factor_name="rsi14_goldencross",
    signal_mask=signal_mask,
    holding_days=10,
    n_quantiles=5,
    direction="long",
    initial_capital=1_000_000,
    commission=0.0003,
)

print(f"  Total return: {result.total_return:+.2%}")
print(f"  Annual return: {result.annual_return:+.2%}")
print(f"  Sharpe ratio: {result.sharpe_ratio:.2f}")
print(f"  Max drawdown: {result.max_drawdown:.2%}")
print(f"  Trades: {result.trades}")
print(f"  Equity curve: {len(result.equity_curve)} periods")

# ── 5. IC analysis ───────────────────────────────────
print()
print("=" * 60)
print("  Step 5: IC on signal days vs non-signal days")
print("=" * 60)

forward_ret = close.pct_change(5).shift(-5)
ia = compare_signal_days_ic(signal_mask, factor_wide, forward_ret)

print(f"  IC on signal days: {ia['ic_mean_signal']:+.3f}")
print(f"  IC on non-signal days: {ia['ic_mean_non_signal']:+.3f}")
print(f"  IC IR signal: {ia['ic_ir_signal']:.2f}")
print(f"  IC IR non-signal: {ia['ic_ir_non_signal']:.2f}")
print(f"  t-stat: {ia['t_stat']:.2f}")
print(f"  p-value: {ia['p_value']:.3f}")
if ia['p_value'] < 0.05:
    print("  → SIGNIFICANT: factor works differently on signal days")
else:
    print("  → NOT significant: factor works similarly regardless of signal")

# ── 6. Timing vs selection decomposition ──────────────
print()
print("=" * 60)
print("  Step 6: Timing vs selection decomposition")
print("=" * 60)

strategy_rets = pd.Series(
    np.diff(result.equity_curve) / np.array(result.equity_curve[:-1], dtype=float),
    index=pd.to_datetime(result.equity_dates[1:]),
) if len(result.equity_curve) > 1 else pd.Series(dtype=float)

mkt_rets = close.pct_change().mean(axis=1).dropna()
common = strategy_rets.index.intersection(mkt_rets.index)
if len(common) > 5:
    td = decompose_signal_timing(signal_mask, mkt_rets, strategy_rets)
    print(f"  Timing return (ann.): {td['timing_return']:+.2%}")
    print(f"  Selection return (ann.): {td['selection_return']:+.2%}")
    print(f"  Total excess return: {td['total_excess_return']:+.2%}")
    print(f"  Timing contribution: {td['timing_ratio']:.1%}")
else:
    print("  Insufficient data")

# ── 7. Summary ────────────────────────────────────────
print()
print("=" * 60)
print("  SUMMARY")
print("=" * 60)
print(f"  Strategy: golden cross signal → RSI14 factor → hold 10d")
print(f"  Signal freq: {freq['signals_per_year']:.0f}x/year")
print(f"  Sharpe: {result.sharpe_ratio:.2f}")
print(f"  Ann. return: {result.annual_return:+.2%}")
if abs(ia['t_stat']) > 2:
    print("  ★ Factor signal-day IC is significantly different")
else:
    print("  ○ Factor IC difference not significant (small sample)")
print(f"  Note: 5 stocks × 180 days is a limited universe")
