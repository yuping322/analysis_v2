#!/usr/bin/env python3
"""
Unified Backtest — 旧+新策略 × 多频率 × 多期间的统一回测引擎。

直接从 factors_cache/ 加载数据，独立运行，不需要 analysis_v2 包初始化。

与 run_comprehensive_official.py 的关系：
  - 本脚本：自包含回测引擎，不依赖 analysis_v2 包，对所有策略（含新因子）可用
  - run_comprehensive_official.py: 使用官方 factor_strategy 管线，仅 baseline 策略
  - verify/self_contained.py: 纯自包含精简验证
  - verify/bridge_official.py: 官方模块交叉验证

用法：
  uv run python scripts/strategy_a/src/backtest_unified.py --list-strategies
  uv run python scripts/strategy_a/src/backtest_unified.py --strategy S4_Composite --rebalance 10d
  uv run python scripts/strategy_a/src/backtest_unified.py --all --rebalance 5d,10d,20d
"""

from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_a/src/backtest_unified.py is deprecated. Use analysis_v2.ml.platform components instead.",
    DeprecationWarning,
    stacklevel=2,
)


import json
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))
from lib.common import BT_PERIODS, FACTOR_DIR, build_composite
from lib.common import load_factors_extended as load_factors
from src.strategy_definitions import (
    ALL_STRATEGIES,
    StrategyMeta,
    get_strategy_display,
)

# ── Rebalance Mask ────────────────────────────────────────────────────────────


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """Build boolean mask for rebalance days."""
    if freq == "daily":
        return pd.Series(True, index=index)
    if freq == "weekly":
        return pd.Series(index.weekday == 4, index=index)
    if freq == "monthly":
        return pd.Series(
            index.to_series()
            .dt.to_period("M")
            .ne(index.to_series().dt.to_period("M").shift(-1))
            .to_numpy(),
            index=index,
        )
    # Custom day interval (e.g. "5d")
    try:
        n = int(freq.replace("d", ""))
        return pd.Series(np.arange(len(index)) % n == 0, index=index)
    except (ValueError, AttributeError):
        return pd.Series(True, index=index)


# ── Backtest Engine ───────────────────────────────────────────────────────────


@dataclass
class BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    avg_turnover: float = 0.0
    avg_names: float = 0.0


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
) -> BTResult:
    """Long-only backtest with T+1 lag, cost model (mirrors factor_strategy.py)."""
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)
    w = w.shift(1).fillna(0.0)  # T+1
    w = w.where(_rebalance_mask(w.index, rebalance), np.nan).ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = 0.0008  # commission + slippage + stamp tax approx
    net = gross - turnover * cost
    eq = (1.0 + net).cumprod()

    if len(net) < 2:
        return BTResult()
    yr = len(net) / 252.0
    total_ret = float(eq.iloc[-1]) - 1.0
    ann_ret = float((1.0 + total_ret) ** (1.0 / yr) - 1.0) if total_ret > -1 else -1.0
    vol = float(net.std() * np.sqrt(252))
    sharpe = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 1e-12 else 0.0
    dd = (eq / eq.cummax() - 1.0).min()
    wr = float((net > 0).mean())

    return BTResult(
        total_return=total_ret,
        annual_return=ann_ret,
        sharpe_ratio=sharpe,
        max_drawdown=float(dd),
        win_rate=wr,
        avg_turnover=float(turnover.mean()),
        avg_names=float((w.abs() > 0).sum(axis=1).mean()),
    )


# ── Batch ─────────────────────────────────────────────────────────────────────


def backtest_all(
    close: pd.DataFrame,
    factor_cache: dict[str, pd.DataFrame],
    strategies: dict[str, StrategyMeta] | None = None,
    top_k: int = 30,
    rebalance: str = "weekly",
) -> dict[str, dict[str, BTResult]]:
    """Run all strategies × all periods."""
    if strategies is None:
        strategies = ALL_STRATEGIES
    results: dict[str, dict[str, BTResult]] = {}
    for sname, smeta in strategies.items():
        comp = build_composite(factor_cache, dict(smeta.weights), close)
        results[sname] = {}
        for plabel, pstart, pend in BT_PERIODS:
            c_slice = close.loc[pstart:pend]
            f_slice = comp.loc[pstart:pend]
            results[sname][plabel] = run_bt(
                c_slice, f_slice, top_k=top_k, rebalance=rebalance
            )
    return results


# ── Display ───────────────────────────────────────────────────────────────────


def print_summary(results: dict[str, dict[str, BTResult]], top_k: int, rebalance: str):
    """Print results table."""
    print(f"\n{'=' * 80}")
    print(f"  Top-{top_k} 周调仓回测结果 ({rebalance})")
    print(f"{'=' * 80}")
    header = (
        f"{'策略':28s}" + "".join(f"{p[0]:>14s}" for p in BT_PERIODS) + f"{'均值':>10s}"
    )
    print(header)
    print("-" * 80)

    for sname in sorted(results):
        r = results[sname]
        rets = [r.get(p[0], BTResult()).total_return for p in BT_PERIODS]
        avg = float(np.mean(rets)) if rets else 0.0
        ret_str = "".join(f"{v:>+13.1%}" for v in rets) + f"{avg:>+9.1%}"
        print(f"{get_strategy_display(sname):26s}  {ret_str}")

    print(f"\n{'=' * 80}")
    print(
        f"{'策略':28s}" + "".join(f"{p[0]:>14s}" for p in BT_PERIODS) + f"{'均值':>10s}"
    )
    print("-" * 80)
    for sname in sorted(results):
        r = results[sname]
        sh = [r.get(p[0], BTResult()).sharpe_ratio for p in BT_PERIODS]
        avg = float(np.mean(sh)) if sh else 0.0
        sh_str = "".join(f"{v:>+13.2f}" for v in sh) + f"{avg:>+9.2f}"
        print(f"{get_strategy_display(sname):26s}  {sh_str}")


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Unified backtest engine")
    parser.add_argument("--strategy", default=None, help="Strategy ID to test")
    parser.add_argument("--all", dest="run_all", action="store_true")
    parser.add_argument("--list-strategies", action="store_true")
    parser.add_argument("--list-factors", action="store_true")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument(
        "--rebalance", default="weekly", help="weekly/monthly/daily/5d/10d"
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.list_strategies:
        print("Available strategies:")
        for n in sorted(ALL_STRATEGIES):
            m = ALL_STRATEGIES[n]
            print(f"  {n:24s} — {m.display} ({m.group})")
        return 0

    if args.list_factors:
        print("Available factors in cache:")
        for p in sorted(FACTOR_DIR.glob("*.parquet")):
            print(f"  {p.stem}")
        return 0

    close, factor_cache = load_factors()
    strategies: dict[str, StrategyMeta] | None = None
    if args.strategy:
        if args.strategy not in ALL_STRATEGIES:
            print(f"Unknown strategy: {args.strategy}")
            return 1
        strategies = {args.strategy: ALL_STRATEGIES[args.strategy]}
    elif not args.run_all:
        strategies = {
            n: ALL_STRATEGIES[n] for n in ["S8_GrowthDefense", "S16_QualityGrowth"]
        }

    t0 = time.time()
    results = backtest_all(close, factor_cache, strategies, args.top_k, args.rebalance)
    elapsed = time.time() - t0

    if args.json:
        json_results: dict = {}
        for sname, spr in results.items():
            json_results[sname] = {}
            for plabel, bt in spr.items():
                json_results[sname][plabel] = {
                    "total_return": bt.total_return,
                    "sharpe_ratio": bt.sharpe_ratio,
                    "max_drawdown": bt.max_drawdown,
                }
        print(json.dumps(json_results, indent=2))
    else:
        print_summary(results, args.top_k, args.rebalance)
        print(f"\n  Elapsed: {elapsed:.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
