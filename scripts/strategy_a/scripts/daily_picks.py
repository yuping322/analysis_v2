#!/usr/bin/env python3
"""
Strategy A — 每日选股脚本 (自包含版)

直接从 factors_cache/ 加载数据, 无需 analysis_v2 包初始化.
支持 S8_GrowthDefense (推荐) 和 S16_QualityGrowth 等多种策略.

用法:
  uv run python scripts/strategy_a/scripts/daily_picks.py                          # 最新交易日
  uv run python scripts/strategy_a/scripts/daily_picks.py --date 2026-06-30        # 指定日期
  uv run python scripts/strategy_a/scripts/daily_picks.py --top-k 10 --json        # JSON 输出
  uv run python scripts/strategy_a/scripts/daily_picks.py --strategy S16_QualityGrowth --top-k 30
  uv run python scripts/strategy_a/scripts/daily_picks.py --output picks.csv       # 保存到文件
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parent.parent.parent.parent
FACTOR_DIR = project_root / "scripts/strategy_a/factors_cache"


def load_factors():
    """Load factors from cache (self-contained, no analysis_v2 imports)."""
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
    """Cross-sectional rank (pct) clipped to [0.01, 0.99]."""
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S12_StrategyA": {"defense_profitability": 0.4, "dim_quality": 0.3,
                       "liquidity_amihud": 0.15, "flow_net_mom_20": 0.15},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
}
STRATEGY_NAMES = sorted(STRATEGIES.keys())


def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A 每日选股")
    parser.add_argument("--date", type=str, default=None, help="选股日期 (默认最新)")
    parser.add_argument("--top-k", type=int, default=30, help="选股数量")
    parser.add_argument("--strategy", type=str, default="S8_GrowthDefense",
                        choices=STRATEGY_NAMES, help="策略名称 (默认 S8_GrowthDefense)")
    parser.add_argument("--json", action="store_true", help="JSON 输出")
    parser.add_argument("--output", type=str, default=None, help="CSV 保存路径")
    parser.add_argument("--min-price", type=float, default=1.0, help="最低股价 (default 1.0, 过滤垃圾股)")
    parser.add_argument("--list-strategies", action="store_true", help="列出所有可用策略")
    args = parser.parse_args()

    if args.list_strategies:
        print("Available strategies:")
        for name, weights in sorted(STRATEGIES.items()):
            wstr = ", ".join(f"{k}: {v*100:.0f}%" for k, v in weights.items())
            print(f"  {name:30s} {wstr}")
        return 0

    # Load factors from cache
    if not FACTOR_DIR.exists():
        print(f"ERROR: Factor cache not found at {FACTOR_DIR}", file=sys.stderr)
        print("Run the pipeline first: analysis-v2 research strategy-a --action evaluate", file=sys.stderr)
        return 1
    close, factors = load_factors()

    # Determine latest available date
    available_dates = close.index.sort_values()
    date_str = args.date
    if date_str is None:
        date_str = str(available_dates[-1].date())

    # Build composite score for the selected strategy
    weights = STRATEGIES[args.strategy]
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * w
    comp = comp.reindex(index=close.index)

    # Find the latest date <= date_str
    pick_date = pd.Timestamp(date_str)
    if pick_date not in comp.index:
        valid = [d for d in comp.index if str(d.date()) <= date_str]
        if not valid:
            print(f"ERROR: No data for {date_str}", file=sys.stderr)
            return 1
        pick_date = valid[-1]

    # ── Tradability filter ──────────────────────────────────────────────
    # 1) Remove stocks with NaN close or close < min_price (penny stocks)
    # 2) Remove stocks with NaN scores
    scores = comp.loc[pick_date].dropna()
    
    # Apply price filter
    if pick_date in close.index:
        px = close.loc[pick_date]
        scores = scores[px.reindex(scores.index).notna()]
        scores = scores[px.reindex(scores.index) >= args.min_price]
    
    scores = scores.sort_values(ascending=False)
    picks = scores.head(args.top_k)

    # Output
    result = [
        {"rank": i+1, "symbol": sym, "score": round(float(sc), 4)}
        for i, (sym, sc) in enumerate(picks.items())
    ]

    if args.json:
        print(json.dumps({
            "strategy": args.strategy,
            "date": str(pick_date.date()),
            "top_k": args.top_k,
            "picks": result,
        }))
    else:
        print(f"\n=== {args.strategy} Picks — {pick_date.date()} ===\n")
        print(f"{'Rank':<6} {'Symbol':<12} {'Score':<8}")
        print("-" * 26)
        for p in result:
            print(f"{p['rank']:<6} {p['symbol']:<12} {p['score']:.4f}")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "symbol", "score"])
            for p in result:
                w.writerow([p["rank"], p["symbol"], p["score"]])
        print(f"Saved to {out_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
