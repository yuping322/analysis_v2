"""回测 pb_ratio 在 HS300 上 2020-2025 — 完整版（含长端、短端、多空）."""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

t0 = time.time()
print("加载数据...")

from analysis_v2.core import FactorCache
from analysis_v2.core.symbols import get_stock_pool

cache = FactorCache()

hs300 = [s.lower() for s in get_stock_pool("HS300")]
print(f"HS300 成分股: {len(hs300)} 只")

print("加载行情面板...")
t1 = time.time()
market = cache.load_market_panel("2020-01-01", "2025-12-31")
close = market.get("close", pd.DataFrame())
print(f"行情面板: shape={close.shape}, 耗时={time.time() - t1:.1f}s")

hs300_with_data = [s for s in hs300 if s in close.columns]

print("加载 pb_ratio 因子...")
t1 = time.time()
pb = cache.get("pb_ratio", "2020-01-01", "2025-12-31")
print(f"因子: shape={pb.shape}, 耗时={time.time() - t1:.1f}s")

hs300_with_factor = [s for s in hs300_with_data if s in pb.columns]
pb = pb[hs300_with_factor]
close = close[hs300_with_factor]
common_dates = close.index.intersection(pb.index)
close = close.loc[common_dates]
pb = pb.loc[common_dates]
print(f"对齐: close={close.shape}, pb={pb.shape}, 股票={len(hs300_with_factor)} 只")
print(f"总耗时: {time.time() - t0:.1f}s")

from analysis_v2.data import get_index_daily

bench = get_index_daily("000300.SH", "2020-01-01", "2025-12-31")
bench_returns = (
    bench["close"].pct_change().dropna()
    if bench is not None and not bench.empty
    else None
)

from analysis_v2.backtesting.runner import BacktestRunner
from analysis_v2.backtesting.types import BacktestConfig

config = BacktestConfig(
    initial_capital=1_000_000,
    commission=0.0003,
    slippage=0.0,
    stamp_tax=0.001,
)
runner = BacktestRunner(config)

# IC 评估
from analysis_v2.evaluation.statistics.facade import FactorEval

eval_obj = FactorEval()
forward_ret = close.pct_change().shift(-1)
aligned_pb = pb.reindex(forward_ret.index).reindex(columns=forward_ret.columns)


def run_and_report(pb_data, direction_label, factor_label, save_suffix):
    result = runner.run(
        ohlcv=close,
        factor=pb_data,
        n_quantiles=5,
        direction="long",
        benchmark=bench_returns,
    )
    equity = result.equity_curve
    daily_ret_series = (
        result.daily_returns
        if hasattr(result, "daily_returns")
        else equity.pct_change().dropna()
    )

    total_return = (equity.iloc[-1] / equity.iloc[0] - 1) if len(equity) > 1 else 0
    trading_days = len(daily_ret_series)
    ann_return = (1 + total_return) ** (252 / max(trading_days, 1)) - 1
    ann_vol = daily_ret_series.std() * np.sqrt(252) if len(daily_ret_series) > 1 else 0
    sharpe = ann_return / ann_vol if ann_vol != 0 else 0
    cum_max = equity.expanding().max()
    dd = (equity - cum_max) / cum_max
    max_dd = dd.min() if not dd.empty else 0

    print(f"\n{'=' * 50}")
    print(f"  {factor_label} (long only)")
    print(f"{'=' * 50}")
    print(f"  总收益率:   {total_return:.2%}")
    print(f"  年化收益率: {ann_return:.2%}")
    print(f"  年化波动率: {ann_vol:.2%}")
    print(f"  夏普比率:   {sharpe:.2f}")
    print(f"  最大回撤:   {max_dd:.2%}")

    equity.to_csv(
        f"data_cache/temp/backtest/backtest_pb_ratio_2020_2025/equity_{save_suffix}.csv"
    )
    return {
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
    }


# 1) PB Long-only (top quantile = high PB → 成长股)
print("\n--- 回测 1: PB ratio (long only, 高PB=买入) ---")
r1 = run_and_report(pb, "long", "PB high (growth)", "pb_long")

# 2) PB negated — correct direction: long low PB (价值股)
print("\n--- 回测 2: -PB ratio (long only, 低PB=买入) ---")
r2 = run_and_report(-pb, "long", "PB low (value, -PB)", "neg_pb_long")

# 3) PB long-short — 买入高PB, 卖空低PB (验证因子区分度)
print("\n--- 回测 3: PB ratio (both, 多高PB空低PB) ---")
result3 = runner.run(
    ohlcv=close,
    factor=pb,
    n_quantiles=5,
    direction="both",
    benchmark=bench_returns,
)
equity3 = result3.equity_curve
daily_ret3 = (
    result3.daily_returns
    if hasattr(result3, "daily_returns")
    else equity3.pct_change().dropna()
)
tr3 = (equity3.iloc[-1] / equity3.iloc[0] - 1) if len(equity3) > 1 else 0
ann_r3 = (1 + tr3) ** (252 / max(len(daily_ret3), 1)) - 1
ann_v3 = daily_ret3.std() * np.sqrt(252) if len(daily_ret3) > 1 else 0
sharpe3 = ann_r3 / ann_v3 if ann_v3 != 0 else 0
cum_max3 = equity3.expanding().max()
dd3 = (equity3 - cum_max3) / cum_max3
max_dd3 = dd3.min() if not dd3.empty else 0
print(f"\n{'=' * 50}")
print("  PB ratio (long-short, 多高PB空低PB)")
print(f"{'=' * 50}")
print(f"  总收益率:   {tr3:.2%}")
print(f"  年化收益率: {ann_r3:.2%}")
print(f"  年化波动率: {ann_v3:.2%}")
print(f"  夏普比率:   {sharpe3:.2f}")
print(f"  最大回撤:   {max_dd3:.2%}")

# 4) -PB long-short (正确方向: 多低PB空高PB)
print("\n--- 回测 4: -PB ratio (both, 多低PB空高PB) ---")
result4 = runner.run(
    ohlcv=close,
    factor=-pb,
    n_quantiles=5,
    direction="both",
    benchmark=bench_returns,
)
equity4 = result4.equity_curve
daily_ret4 = (
    result4.daily_returns
    if hasattr(result4, "daily_returns")
    else equity4.pct_change().dropna()
)
tr4 = (equity4.iloc[-1] / equity4.iloc[0] - 1) if len(equity4) > 1 else 0
ann_r4 = (1 + tr4) ** (252 / max(len(daily_ret4), 1)) - 1
ann_v4 = daily_ret4.std() * np.sqrt(252) if len(daily_ret4) > 1 else 0
sharpe4 = ann_r4 / ann_v4 if ann_v4 != 0 else 0
cum_max4 = equity4.expanding().max()
dd4 = (equity4 - cum_max4) / cum_max4
max_dd4 = dd4.min() if not dd4.empty else 0
print(f"\n{'=' * 50}")
print("  -PB ratio (long-short, 多低PB空高PB)")
print(f"{'=' * 50}")
print(f"  总收益率:   {tr4:.2%}")
print(f"  年化收益率: {ann_r4:.2%}")
print(f"  年化波动率: {ann_v4:.2%}")
print(f"  夏普比率:   {sharpe4:.2f}")
print(f"  最大回撤:   {max_dd4:.2%}")

# IC 结果
ic_series = eval_obj.ic(aligned_pb, forward_ret, method="rank")
ic_summary = eval_obj.ic_summary(ic_series)
print(f"\n{'=' * 50}")
print("  Rank IC 分析")
print(f"{'=' * 50}")
print(f"  IC 均值:   {ic_summary.get('mean_ic', 0):.6f}")
print(f"  IC 标准差: {ic_summary.get('std_ic', 0):.6f}")
print(f"  IC IR:     {ic_summary.get('ir', 0):.4f}")
print(f"  IC t统计:  {ic_summary.get('t_stat', 0):.4f}")

# 分组收益
groups = eval_obj.group_returns(pb, forward_ret, n_groups=5)
print("\n分组收益 (PB分5档, 0=低PB, 4=高PB):")
for i, r in enumerate(groups.get("mean_return", [])):
    print(f"  Group {i}: {r:.4%}")
ls_val = groups.get("top_minus_bottom", 0)
if ls_val != 0:
    print(f"  High minus Low: {ls_val:.4%}")

# 保存汇总
summary = {
    "pb_long": r1,
    "neg_pb_long": r2,
    "pb_both": {
        "total_return": tr3,
        "ann_return": ann_r3,
        "ann_vol": ann_v3,
        "sharpe": sharpe3,
        "max_drawdown": max_dd3,
    },
    "neg_pb_both": {
        "total_return": tr4,
        "ann_return": ann_r4,
        "ann_vol": ann_v4,
        "sharpe": sharpe4,
        "max_drawdown": max_dd4,
    },
    "ic": {
        "mean_ic": ic_summary.get("mean_ic"),
        "ir": ic_summary.get("ir"),
        "t_stat": ic_summary.get("t_stat"),
    },
}
out_dir = Path("data_cache/temp/backtest/backtest_pb_ratio_2020_2025")
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print(f"\n结果已保存至: {out_dir.resolve()}")
