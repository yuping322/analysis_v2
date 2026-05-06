"""
端到端例子：使用真实股票数据 + 真实信号 + 因子 → 稀疏信号回测分析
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
from analysis_v2.signals.cross import MACrossSignal
from analysis_v2.factors.technical import RSIFactor

# ── 1. 获取真实 A 股数据 ─────────────────────────────────
print("=" * 60)
print("1. 获取真实 A 股 5 只股票 2024 年数据")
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
print(f"  共 {len(dates)} 个交易日, {len(symbols)} 只股票")
print(f"  日期范围: {dates[0]} ~ {dates[-1]}")
print()

# ── 2. 用 MACrossSignal（金叉）生成信号 mask ──────────
print("=" * 60)
print("2. 信号生成：MACrossSignal (MA5/MA20 金叉)")
print("=" * 60)

signal = MACrossSignal(fast=5, slow=20)
signal_dates = set()
for sym in symbols:
    df = signal.detect(sym, end_date='2024-12-31')
    if df is not None and not df.empty:
        for d in df['date']:
            signal_dates.add(pd.Timestamp(d))

# 有些信号可能发生在非交易日（如周末），只取交易日
signal_dates = sorted(d for d in signal_dates if d in dates)
signal_mask = pd.DataFrame(False, index=dates, columns=['signal'])
signal_mask.loc[signal_dates] = True

freq = analyze_signal_frequency(signal_mask)
print(f"  信号总次数: {freq['total_signals']}")
print(f"  信号占比: {freq['signal_days_ratio']:.1%}")
print(f"  每年信号数: {freq['signals_per_year']:.0f}")
print(f"  平均间隔: {freq['avg_gap_days']:.1f} 天")
print()

# ── 3. 用 RSI(14) 因子 ──────────────────────────────────
print("=" * 60)
print("3. 因子计算：RSI(14)")
print("=" * 60)

factor_out = {}
for sym in symbols:
    f = RSIFactor(window=14).compute(sym, end_date='2024-12-31')
    if isinstance(f, pd.DataFrame):
        factor_out[sym] = f.iloc[:, 0]
    else:
        factor_out[sym] = f

factor_wide = pd.DataFrame(factor_out, index=dates)
factor_wide = factor_wide.dropna(how='all')
print(f"  因子矩阵: {factor_wide.shape[0]} 天 × {factor_wide.shape[1]} 只股票")
print(f"  因子范围: {factor_wide.min().min():.1f} ~ {factor_wide.max().max():.1f}")
print()

# ── 4. 回测：信号日 → 因子选 top 20% → 持有 10 天 ───
print("=" * 60)
print("4. 回测：信号日因子选股 top 20%（5分位最高组），持有10天")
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

print(f"  总收益率: {result.total_return:+.2%}")
print(f"  年化收益率: {result.annual_return:+.2%}")
print(f"  Sharpe Ratio: {result.sharpe_ratio:.2f}")
print(f"  最大回撤: {result.max_drawdown:.2%}")
print(f"  Calmar Ratio: {result.calmar_ratio:.2f}")
print(f"  交易次数: {result.trades}")
print(f"  胜率: {result.win_rate:.1%}")
print()

# ── 5. 信号质量分析 ─────────────────────────────────────
print("=" * 60)
print("5. 信号质量分析")
print("=" * 60)

analysis = analyze_sparse_backtest(
    signal_mask=signal_mask,
    factor_wide=factor_wide,
    factor=None,
    forward_returns=factor_wide.shift(-5) / factor_wide - 1,
    market_returns=None,
    strategy_returns=None,
)

if analysis.ic_analysis:
    ia = analysis.ic_analysis
    print(f"  信号日 IC 均值: {ia['ic_mean_signal']:+.4f}")
    print(f"  非信号日 IC 均值: {ia['ic_mean_non_signal']:+.4f}")
    print(f"  信号日 IC IR: {ia['ic_ir_signal']:.3f}")
    print(f"  非信号日 IC IR: {ia['ic_ir_non_signal']:.3f}")
    print(f"  t 统计量: {ia['t_stat']:.3f}")
    print(f"  p 值: {ia['p_value']:.4f}")
    if ia['p_value'] < 0.05:
        print(f"  → IC 差异显著（p<0.05），信号日因子选股能力不同")
    else:
        print(f"  → IC 差异不显著（p>=0.05），信号日与平日选股能力无显著差别")
else:
    print("  (IC 分析数据不足)")
print()

# ── 6. 等权重基准对比 ──────────────────────────────────
print("=" * 60)
print("6. 信号择时 vs 选股贡献分解")
print("=" * 60)

strategy_rets = pd.Series(
    np.diff(result.equity_curve) / result.equity_curve[:-1],
    index=pd.to_datetime(result.equity_dates[1:]),
) if len(result.equity_curve) > 1 else pd.Series(dtype=float)

close = ohlcv['close'].unstack()
mkt_rets = close.pct_change().mean(axis=1).dropna()
common_idx = strategy_rets.index.intersection(mkt_rets.index)
if len(common_idx) > 5:
    td = decompose_signal_timing(signal_mask, mkt_rets, strategy_rets)
    print(f"  择时收益（年化）: {td['timing_return']:+.2%}")
    print(f"  选股收益（年化）: {td['selection_return']:+.2%}")
    print(f"  总超额收益（年化）: {td['total_excess_return']:+.2%}")
    print(f"  择时贡献占比: {td['timing_ratio']:.1%}")
    print(f"  信号期市场收益: {td['market_return_in_signal_periods']:+.2%}")
    print(f"  非信号期市场收益: {td['market_return_in_non_signal_periods']:+.2%}")
else:
    print("  (数据不足)")
print()

# ── 7. 总结 ─────────────────────────────────────────────
print("=" * 60)
print("7. 总结")
print("=" * 60)
print(f"  策略: 金叉信号触发 → RSI14 因子选 top 20% → 持10天")
print(f"  Sharpe: {result.sharpe_ratio:.2f} | 年化收益: {result.annual_return:+.2%}")
print(f"  {'★ 信号日因子选股有效' if analysis.ic_analysis and abs(analysis.ic_analysis['t_stat']) > 2 else '○ 信号日因子选股有待验证'}")
PYEOF
