#!/usr/bin/env python3
"""
Strategy A — 自包含回测脚本

直接从 factors_cache/ 加载数据, 无需 analysis_v2 包初始化.
支持多策略 × 多期间的全链路回测.

用法:
  # 列出所有策略
  uv run python scripts/strategy_a/scripts/backtest.py --list-strategies

  # 运行默认 (S8_GrowthDefense, 全期)
  uv run python scripts/strategy_a/scripts/backtest.py

  # 指定策略、期间和 top-k
  uv run python scripts/strategy_a/scripts/backtest.py --strategy S16_QualityGrowth --from 2025-01-01 --to 2026-06-30 --top-k 30

  # 对比所有策略
  uv run python scripts/strategy_a/scripts/backtest.py --all

  # JSON 输出
  uv run python scripts/strategy_a/scripts/backtest.py --strategy S8_GrowthDefense --json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parent.parent.parent.parent
FACTOR_DIR = project_root / "scripts/strategy_a/factors_cache"


# ── Data loading (self-contained) ─────────────────────────────────────────────

def load_factors():
    """Load factors and close from cache."""
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    factors = {
        "yoy_eps_q": pd.read_parquet(FACTOR_DIR / "yoy_eps_q.parquet").sort_index(),
        "defense_profitability": pd.read_parquet(FACTOR_DIR / "defense_profitability.parquet").sort_index(),
        "dim_quality": pd.read_parquet(FACTOR_DIR / "dim_quality.parquet").sort_index(),
        "liquidity_amihud": pd.read_parquet(FACTOR_DIR / "liquidity_amihud.parquet").sort_index(),
        "flow_net_mom_20": pd.read_parquet(FACTOR_DIR / "flow_net_mom_20.parquet").sort_index(),
    }
    return close, factors


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


# ── Strategies ────────────────────────────────────────────────────────────────

STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
    "S12_StrategyA": {"defense_profitability": 0.4, "dim_quality": 0.3,
                       "liquidity_amihud": 0.15, "flow_net_mom_20": 0.15},
}
STRATEGY_NAMES = sorted(STRATEGIES.keys())


# ── Simplified backtest engine ────────────────────────────────────────────────

@dataclass
class BTResult:
    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    n_days: int = 0
    total_cost: float = 0.0
    daily_series: list = field(default_factory=list)


def run_bt(close: pd.DataFrame, factor: pd.DataFrame, *,
           top_k: int = 30, rebalance: str = "weekly",
           cost_bp: float = 0.8) -> BTResult:
    """
    Simplified long-only backtest with T+1 lag and transaction cost.
    Mirrors the logic in analysis_v2.backtesting.factor_strategy.
    """
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    # Build target weights from factor (top-k equal-weight)
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    # Enforce T+1: weights only take effect next day
    w = w.shift(1).fillna(0.0)

    # Apply rebalance schedule
    idx_series = pd.Series(w.index, index=w.index)
    if rebalance == "weekly":
        mask = pd.Series(w.index.weekday == 4, index=w.index)
        if not mask.any():
            week = idx_series.dt.isocalendar().week
            mask = pd.Series(week.ne(week.shift(-1)).to_numpy(), index=w.index)
        w = w.where(mask, np.nan, axis=0)
        w = w.ffill().fillna(0.0)
    elif rebalance == "monthly":
        month = idx_series.dt.to_period("M")
        mask = pd.Series(month.ne(month.shift(-1)).to_numpy(), index=w.index)
        w = w.where(mask, np.nan, axis=0)
        w = w.ffill().fillna(0.0)
    # daily: no mask

    # Run P&L
    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = to * cost_bp * 0.0001
    net = gross - cost
    eq = (1.0 + net).cumprod()

    tr = float(eq.iloc[-1]) - 1.0 if len(eq) > 0 else 0.0
    days = len(net)
    ar = (1.0 + tr) ** (252.0 / max(days, 1)) - 1.0 if days > 0 else 0.0
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) > 0 else 0.0
    cr = ar / abs(mdd) if mdd < 0 else 0.0
    wr = float((net > 0).mean()) if len(net) > 0 else 0.0
    total_cost = float(cost.sum())

    return BTResult(
        total_return=tr, annual_return=ar, sharpe_ratio=sr,
        max_drawdown=mdd, calmar_ratio=cr, win_rate=wr,
        total_trades=len(w.index), n_days=days, total_cost=total_cost,
        daily_series=net.tolist(),
    )


def build_composite(factors: dict[str, pd.DataFrame], weights: dict[str, float],
                    close: pd.DataFrame) -> pd.DataFrame:
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * w
    return comp.reindex(index=close.index)


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Strategy A 自包含回测")
    parser.add_argument("--strategy", type=str, default="S8_GrowthDefense",
                        choices=STRATEGY_NAMES, help="策略名称")
    parser.add_argument("--from", dest="start", type=str, default="2024-01-01",
                        help="开始日期")
    parser.add_argument("--to", dest="end", type=str, default="2026-06-30",
                        help="结束日期")
    parser.add_argument("--top-k", type=int, default=30, help="选股数量")
    parser.add_argument("--rebalance", type=str, default="weekly",
                        choices=["daily", "weekly", "monthly"], help="调仓频率")
    parser.add_argument("--cost", type=float, default=0.8, help="交易成本 (bp)")
    parser.add_argument("--all", action="store_true", help="回测所有策略")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--list-strategies", action="store_true", help="列出所有策略")
    args = parser.parse_args()

    if args.list_strategies:
        print("Available strategies:")
        for name, weights in sorted(STRATEGIES.items()):
            wstr = ", ".join(f"{k}: {v*100:.0f}%" for k, v in weights.items())
            print(f"  {name:30s} {wstr}")
        return 0

    if not FACTOR_DIR.exists():
        print(f"ERROR: Factor cache not found at {FACTOR_DIR}", file=sys.stderr)
        return 1

    t0 = time.time()
    close, factors = load_factors()
    print(f"Loaded: close{close.shape}, {len(factors)} factors ({time.time()-t0:.1f}s)")

    if args.all:
        # Run all strategies
        periods = [
            ("2024全年", "2024-01-01", "2024-12-31"),
            ("2025H1", "2025-01-01", "2025-06-30"),
            ("2025H2", "2025-07-01", "2025-12-31"),
            ("2026H1", "2026-01-01", "2026-06-30"),
        ]
        results = {}
        for sname in sorted(STRATEGIES.keys()):
            weights = STRATEGIES[sname]
            comp = build_composite(factors, weights, close)
            row = {}
            for plabel, ps, pe in periods:
                r = run_bt(close.loc[ps:pe], comp.loc[ps:pe],
                           top_k=args.top_k, rebalance=args.rebalance, cost_bp=args.cost)
                row[plabel] = {"ret": f"{r.total_return*100:.1f}%", "sharpe": f"{r.sharpe_ratio:.2f}"}
            results[sname] = row

        if args.json:
            print(json.dumps(results, indent=2, ensure_ascii=False))
        else:
            print(f"\n{'Strategy':30s} {'2024全年':>18s} {'2025H1':>18s} {'2025H2':>18s} {'2026H1':>18s}")
            print("-" * 102)
            for sname in sorted(STRATEGIES.keys()):
                r = results[sname]
                parts = [f"{r[p]['ret']}/{r[p]['sharpe']}" for p in ["2024全年", "2025H1", "2025H2", "2026H1"]]
                print(f"  {sname:28s} {'  '.join(f'{x:>15s}' for x in parts)}")
    else:
        # Run single strategy
        weights = STRATEGIES[args.strategy]
        comp = build_composite(factors, weights, close)
        
        sr = args.start
        er = args.end
        r = run_bt(close.loc[sr:er], comp.loc[sr:er],
                    top_k=args.top_k, rebalance=args.rebalance, cost_bp=args.cost)

        if args.json:
            print(json.dumps({
                "strategy": args.strategy,
                "period": f"{sr}_{er}",
                "top_k": args.top_k,
                "rebalance": args.rebalance,
                "total_return": r.total_return,
                "annual_return": r.annual_return,
                "sharpe_ratio": r.sharpe_ratio,
                "max_drawdown": r.max_drawdown,
                "calmar_ratio": r.calmar_ratio,
                "win_rate": r.win_rate,
                "total_trades": r.total_trades,
                "n_days": r.n_days,
                "total_cost": r.total_cost,
            }, indent=2))
        else:
            print(f"\n=== {args.strategy} Backtest ({sr} ~ {er}) ===\n")
            print(f"  Total Return:    {r.total_return*100:.2f}%")
            print(f"  Annual Return:   {r.annual_return*100:.2f}%")
            print(f"  Sharpe Ratio:    {r.sharpe_ratio:.2f}")
            print(f"  Max Drawdown:    {r.max_drawdown*100:.1f}%")
            print(f"  Calmar Ratio:    {r.calmar_ratio:.2f}")
            print(f"  Win Rate:        {r.win_rate*100:.1f}%")
            print(f"  Trading Days:    {r.n_days}")
            print(f"  Total Cost:      {r.total_cost:.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
