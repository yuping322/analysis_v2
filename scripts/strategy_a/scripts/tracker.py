#!/usr/bin/env python3
"""
Strategy A — 实盘跟踪监控脚本 (自包含版)

每天运行:
  1. 直接从 factors_cache/ 加载数据
  2. 计算 composite score, 输出 Top N 持仓
  3. 与上一期持仓对比, 输出调入/调出名单
  4. 检查 stop-loss 触发

用法:
  uv run python scripts/strategy_a/scripts/tracker.py
  uv run python scripts/strategy_a/scripts/tracker.py --dry-run
  uv run python scripts/strategy_a/scripts/tracker.py --date 2026-06-30
  uv run python scripts/strategy_a/scripts/tracker.py --save output/tracker
  uv run python scripts/strategy_a/scripts/tracker.py --strategy S8_GrowthDefense
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

project_root = Path(__file__).resolve().parent.parent.parent.parent
FACTOR_DIR = project_root / "scripts/strategy_a/factors_cache"


# ── Factors & strategies ──────────────────────────────────────────────────────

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
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S12_StrategyA": {"defense_profitability": 0.4, "dim_quality": 0.3,
                       "liquidity_amihud": 0.15, "flow_net_mom_20": 0.15},
}
STRATEGY_NAMES = sorted(STRATEGIES.keys())


def build_composite(factors: dict[str, pd.DataFrame], weights: dict[str, float],
                    close: pd.DataFrame) -> pd.DataFrame:
    """Build weighted composite score from factors."""
    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        rk = safe_rank(factors[name])
        comp += (rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5) * w
    return comp.reindex(index=close.index)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(description="Strategy A 实盘跟踪监控 (自包含版)")
    parser.add_argument("--dry-run", action="store_true", help="仅显示, 不落盘")
    parser.add_argument("--save", type=str, default="output/strategy_a_tracker",
                        help="输出目录 (默认 output/strategy_a_tracker)")
    parser.add_argument("--date", type=str, default=None, help="指定交易日 (默认最新)")
    parser.add_argument("--top-k", type=int, default=30, help="持仓数量 (默认30)")
    parser.add_argument("--strategy", type=str, default="S8_GrowthDefense",
                        choices=STRATEGY_NAMES, help="策略名称 (默认 S8_GrowthDefense)")
    parser.add_argument("--min-price", type=float, default=1.0, help="最低股价 (default 1.0, 过滤垃圾股)")
    parser.add_argument("--stop-loss", type=float, default=0.07,
                        help="单票止损线 (默认-7%)")
    parser.add_argument("--prev-file", type=str, default=None,
                        help="上一期持仓 CSV (默认从 save 目录自动找)")
    args = parser.parse_args()

    out_dir = Path(args.save)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    if not FACTOR_DIR.exists():
        print(f"[Tracker] ERROR: Factor cache not found at {FACTOR_DIR}", file=sys.stderr)
        return 1

    t0 = time.time()
    close, factors = load_factors()
    print(f"  [Data] close{close.shape}, {len(factors)} factors ({time.time()-t0:.1f}s)")

    # Determine date
    available = close.index.sort_values()
    date_str = args.date
    if date_str is None:
        date_str = str(available[-1].date())

    # Build composite
    t0 = time.time()
    comp = build_composite(factors, STRATEGIES[args.strategy], close)
    print(f"  [Factors] {time.time()-t0:.1f}s")

    # Find latest score date <= date_str
    pick_date = pd.Timestamp(date_str)
    if pick_date not in comp.index:
        valid = [d for d in comp.index if str(d.date()) <= date_str]
        if not valid:
            print(f"  [Tracker] No data available for {date_str}")
            return 1
        pick_date = valid[-1]

    # ── Tradability filter ──────────────────────────────────────────────
    scores = comp.loc[pick_date].dropna()
    if pick_date in close.index:
        px = close.loc[pick_date]
        scores = scores[px.reindex(scores.index).notna()]
        scores = scores[px.reindex(scores.index) >= args.min_price]
    scores = scores.sort_values(ascending=False)
    picks = scores.head(args.top_k)
    out_path = out_dir / f"picks_{pick_date.date()}.csv"

    # Save picks
    if not args.dry_run:
        with open(out_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "symbol", "score"])
            for i, (sym, sc) in enumerate(picks.items(), 1):
                w.writerow([i, sym, round(float(sc), 4)])
        print(f"  [Saved] {out_path}")

    # Print picks
    print(f"\n  [{args.strategy}] Top {args.top_k} picks on {pick_date.date()}:")
    for i, (sym, sc) in enumerate(picks.items(), 1):
        print(f"    {i:2d}. {sym:<10s} score={sc:.4f}")

    # Compare with previous holdings
    prev_file = args.prev_file
    if prev_file is None and not args.dry_run:
        prev_candidates = sorted(out_dir.glob("picks_*.csv"))
        if len(prev_candidates) >= 2:
            prev_file = str(prev_candidates[-2])

    if prev_file:
        prev_path = Path(prev_file)
        if prev_path.exists():
            prev_df = pd.read_csv(prev_path)
            prev_picks = set(prev_df["symbol"].tolist())
            curr_picks = set(picks.index)
            new_entries = curr_picks - prev_picks
            removed = prev_picks - curr_picks
            print(f"\n  [Holdings Change vs {prev_path.name}]")
            if new_entries:
                print(f"    🟢 New entries ({len(new_entries)}): {', '.join(sorted(new_entries)[:10])}")
                if len(new_entries) > 10:
                    print(f"      ... and {len(new_entries)-10} more")
            if removed:
                print(f"    🔴 Removed ({len(removed)}): {', '.join(sorted(removed)[:10])}")
                if len(removed) > 10:
                    print(f"      ... and {len(removed)-10} more")
            if not new_entries and not removed:
                print("    No changes")
        else:
            print(f"\n  [Holdings] Previous file not found: {prev_path}")
    else:
        cands = sorted(out_dir.glob("picks_*.csv"))
        if len(cands) <= 1:
            print(f"\n  [Holdings] First run (or only 1 pick file) — no comparison")
        else:
            print(f"\n  [Holdings] Run with --prev-file to compare")

    # Stop-loss check
    if not args.dry_run:
        prev_candidates = sorted(out_dir.glob("picks_*.csv"))
        if len(prev_candidates) >= 2:
            prev_fn = prev_candidates[-2]
            entry_date_str = prev_fn.stem.replace("picks_", "")
            try:
                entry_date = pd.Timestamp(entry_date_str)
            except Exception:
                entry_date = None
            if entry_date is not None and entry_date in close.index:
                entry_prices = close.loc[entry_date]
                curr_prices = close.loc[pick_date]
                triggered = []
                for sym, _ in picks.items():
                    if sym not in curr_prices.index or sym not in entry_prices.index:
                        continue
                    entry = entry_prices[sym]
                    curr = curr_prices[sym]
                    if pd.notna(entry) and pd.notna(curr) and entry > 0:
                        loss = curr / entry - 1
                        if loss < -args.stop_loss:
                            triggered.append((sym, loss))
                if triggered:
                    print(f"\n  🔴 STOP-LOSS TRIGGERED ({len(triggered)} stocks):")
                    for sym, loss in sorted(triggered, key=lambda x: x[1]):
                        print(f"    {sym:<10s} loss={loss*100:.1f}%")
                else:
                    print(f"\n  ✅ No stop-loss triggered (threshold {args.stop_loss*100:.0f}%)")
            else:
                print(f"\n  ⚠️ Skip stop-loss: entry date {entry_date_str} not in data")
        else:
            print(f"\n  ⚠️ Skip stop-loss: need >=2 pick files for entry reference")

    # Save prices snapshot
    if not args.dry_run:
        prices_path = out_dir / f"prices_{pick_date.date()}.csv"
        try:
            close_slice = close.loc[pick_date]
            with open(prices_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["symbol", "close"])
                for sym in picks.index:
                    if sym in close_slice.index and pd.notna(close_slice[sym]):
                        w.writerow([sym, round(float(close_slice[sym]), 3)])
            print(f"  [Prices] Saved to {prices_path}")
        except Exception as e:
            print(f"  ⚠️ Prices save failed: {e}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
