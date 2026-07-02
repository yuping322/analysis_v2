"""market-state CLI — `analysis-v2 market-state report`."""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from analysis_v2.evaluation.statistics.regime.market_state import (
    MarketState,
    compute_state_conditional_alpha,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
HISTORY_FILE = ROOT / "data_cache" / "temp" / "research" / "market_state" / "oos_validation.parquet"
ALPHA_FILE = ROOT / "data_cache" / "temp" / "evaluation" / "market_analysis" / "merged_daily_alpha.csv"
STATE_PANEL = ROOT / "data_cache" / "temp" / "research" / "market_state" / "state_panel.parquet"


def _cmd_report(args: argparse.Namespace) -> int:
    """Print market state report: current state, duration, conditional alphas."""
    if not HISTORY_FILE.exists():
        logger.error("No state history found. Run `python -m analysis_v2.evaluation.regime.market_state` first.")
        return 1

    states = pd.read_parquet(HISTORY_FILE)

    # Current state
    latest = states.iloc[-1]
    current_state = MarketState(latest["state"])
    current_label = current_state.label_cn()
    current_action = current_state.smb_action()

    # How long in current state
    runs = (states["state"] != states["state"].shift(1)).cumsum()
    current_run_id = runs.iloc[-1]
    in_state_since = states[states["state"] == current_state.value]["date"].iloc[0]
    days_in_state = (states["date"].iloc[-1] - in_state_since).days

    # State transitions
    switches = states[states["state"] != states["state"].shift(1)]
    yearly_switches = len(switches) / max((states["date"].iloc[-1] - states["date"].iloc[0]).days / 365.25, 0.1)

    # State distribution
    dist = states["state"].value_counts()
    total_days = len(states)

    # Conditional alphas
    alpha = pd.read_csv(ALPHA_FILE, parse_dates=["date"])
    key_dims = ["SMB", "Theme", "Defense", "Alpha", "Activity"]
    cond = compute_state_conditional_alpha(states, alpha, key_dims)

    # State duration stats
    durations = states.groupby(runs)["date"].agg(["count", "first", "last"])
    durations.index = durations["first"]
    dur_by_state = states.groupby("state")["date"].transform(
        lambda x: x.groupby((x != x.shift(1)).cumsum()).transform("count")
    )
    avg_dur = states.groupby("state").apply(
        lambda g: g.groupby((g["state"] != g["state"].shift(1)).cumsum())["date"].transform("count").mean()
    )

    print("=" * 72)
    print(f"  市场状态报告  |  {states['date'].iloc[-1].date()}")
    print("=" * 72)
    print(f"\n当前状态: {current_label}")
    print(f"  进入状态: {in_state_since.date()} ({days_in_state} 天前)")
    print(f"  建议动作: {current_action}")
    print(f"  触发原因: {latest['reason']}")
    print(f"\n切换统计:")
    print(f"  累计切换: {len(switches)} 次 ({yearly_switches:.1f} 次/年)")
    print(f"  平均持续: {durations['count'].mean():.0f} 天")
    print(f"\n状态分布 ({total_days} 天):")
    for s, c in dist.items():
        lbl = MarketState(s).label_cn() if s in [m.value for m in MarketState] else s
        d = avg_dur.get(s, 0)
        print(f"  {lbl:16s}: {c:4d} 天 ({c/total_days*100:5.1f}%), 平均持续 {d:.0f} 天")
    print(f"\n条件 alpha (bp/天):")
    for _, r in cond.iterrows():
        lbl = MarketState(r["state"]).label_cn() if r["state"] in [m.value for m in MarketState] else r["state"]
        sig = "✅" if r["p_value"] < 0.05 else " "
        print(f"  {lbl:16s} | {r['dimension']:>10s}: "
              f"{r['mean_alpha_bp']:+7.1f}bp (t={r['t_stat']:+5.2f}, p={r['p_value']:.4f}) {sig}")

    print(f"\n最近 5 次切换:")
    for _, r in switches.tail(5).iterrows():
        lbl = MarketState(r["state"]).label_cn() if r["state"] in [m.value for m in MarketState] else r["state"]
        print(f"  {r['date'].date()} → {lbl:16s} ({r['reason']})")
    print("=" * 72)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    """Run full market state validation."""
    from analysis_v2.evaluation.statistics.regime.market_state import run_full_validation, StateConfig
    config = StateConfig()
    result = run_full_validation(config)
    oos = result.get("oos", {})
    all_pass = all([
        oos.get("oos/annual_switches_pass", False),
        oos.get("oos/avg_duration_pass", False),
        oos.get("oos/smb_spread_pass", False),
    ])
    print(f"  ALL PASS: {all_pass}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("market-state", help="市场状态报告：查看当前状态/运行验证")
    sub = p.add_subparsers(dest="action", required=True)

    p1 = sub.add_parser("report", help="输出当前市场状态报告")
    p1.add_argument("--json", action="store_true", help="JSON 格式输出")
    p1.set_defaults(handler=_cmd_report)

    p2 = sub.add_parser("run", help="运行完整市场状态验证")
    p2.add_argument("--smooth", type=int, default=30, help="状态平滑窗口（天）")
    p2.set_defaults(handler=_cmd_run)