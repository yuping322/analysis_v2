"""market-state CLI — `analysis-v2 market-state report`."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

# Lazy imports: pandas, MarketState, SentimentCycleRegimeSignal are inside functions
logger = logging.getLogger(__name__)

from analysis_v2.core.store.parquet import write_atomic_parquet

ROOT = Path(__file__).resolve().parents[2]
from analysis_v2.core.config import TEMP_MARKET_ANALYSIS_DIR, TEMP_MARKET_STATE_DIR

HISTORY_FILE = TEMP_MARKET_STATE_DIR / "oos_validation.parquet"
ALPHA_FILE = TEMP_MARKET_ANALYSIS_DIR / "merged_daily_alpha.csv"
STATE_PANEL = TEMP_MARKET_STATE_DIR / "state_panel.parquet"
SENTIMENT_CACHE = TEMP_MARKET_STATE_DIR / "sentiment_cycle.parquet"

REGIME_CN = {
    "ice": "冰点",
    "cold": "冷清",
    "neutral": "中性",
    "hot": "活跃/高潮",
    "overheat": "过热",
    "unknown": "未知",
}


def _cmd_report(args: argparse.Namespace) -> int:
    """Print market state report: current state, duration, conditional alphas."""

    # Lazy imports for market state types
    from analysis_v2.evaluation.statistics.regime.market_state import (
        MarketState,
        compute_state_conditional_alpha,
    )

    if not HISTORY_FILE.exists():
        logger.error(
            "No state history found. Run `python -m analysis_v2.evaluation.regime.market_state` first."
        )
        return 1

    # allowlisted: 单文件产物读取（market_state 模块写入的 state history）
    states = pd.read_parquet(HISTORY_FILE)

    # Current state
    latest = states.iloc[-1]
    current_state = MarketState(latest["state"])
    current_label = current_state.label_cn()
    current_action = current_state.smb_action()

    # How long in current state
    runs = (states["state"] != states["state"].shift(1)).cumsum()
    current_run_id = runs.iloc[-1]
    in_state_since = states.loc[runs == runs.iloc[-1], "date"].iloc[0]
    days_in_state = (states["date"].iloc[-1] - in_state_since).days

    # State transitions
    switches = states[states["state"] != states["state"].shift(1)]
    yearly_switches = len(switches) / max(
        (states["date"].iloc[-1] - states["date"].iloc[0]).days / 365.25, 0.1
    )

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
    avg_dur = states.groupby("state").apply(
        lambda g: g["date"].diff().dt.days.ne(1).cumsum().value_counts().mean()
    )

    print("=" * 72)
    _show_sentiment_cycle(
        _detect_sentiment_cycle(refresh=getattr(args, "refresh_sentiment", False))
    )
    print(f"  市场状态报告  |  {states['date'].iloc[-1].date()}")
    print("=" * 72)
    print(f"\n当前状态: {current_label}")
    print(f"  进入状态: {in_state_since.date()} ({days_in_state} 天前)")
    print(f"  建议动作: {current_action}")
    print(f"  触发原因: {latest['reason']}")
    print("\n切换统计:")
    print(f"  累计切换: {len(switches)} 次 ({yearly_switches:.1f} 次/年)")
    print(f"  平均持续: {durations['count'].mean():.0f} 天")
    print(f"\n状态分布 ({total_days} 天):")
    for s, c in dist.items():
        lbl = MarketState(s).label_cn() if s in [m.value for m in MarketState] else s
        d = avg_dur.get(s, 0)
        print(
            f"  {lbl:16s}: {c:4d} 天 ({c / total_days * 100:5.1f}%), 平均持续 {d:.0f} 天"
        )
    print("\n条件 alpha (bp/天):")
    for _, r in cond.iterrows():
        lbl = (
            MarketState(r["state"]).label_cn()
            if r["state"] in [m.value for m in MarketState]
            else r["state"]
        )
        sig = "✅" if r["p_value"] < 0.05 else " "
        print(
            f"  {lbl:16s} | {r['dimension']:>10s}: "
            f"{r['mean_alpha_bp']:+7.1f}bp (t={r['t_stat']:+5.2f}, p={r['p_value']:.4f}) {sig}"
        )

    print("\n最近 5 次切换:")
    for _, r in switches.tail(5).iterrows():
        lbl = (
            MarketState(r["state"]).label_cn()
            if r["state"] in [m.value for m in MarketState]
            else r["state"]
        )
        print(f"  {r['date'].date()} → {lbl:16s} ({r['reason']})")
    print("=" * 72)
    return 0


def _detect_sentiment_cycle(refresh: bool = False) -> pd.DataFrame | None:
    """Detect sentiment cycle regime with caching."""
    from datetime import datetime, timedelta

    import pandas as pd

    from analysis_v2.signals.regime import SentimentCycleRegimeSignal

    now = datetime.now()
    if not refresh and SENTIMENT_CACHE.exists():
        mod_time = datetime.fromtimestamp(SENTIMENT_CACHE.stat().st_mtime)
        if (now - mod_time) < timedelta(hours=4):
            try:
                # allowlisted: 单文件产物读取（SentimentCycleRegimeSignal 写出的 cache）
                return pd.read_parquet(SENTIMENT_CACHE)
            except Exception:
                pass
    try:
        signal = SentimentCycleRegimeSignal(window=63)
        result = signal.detect()
        if result is not None and not result.empty:
            SENTIMENT_CACHE.parent.mkdir(parents=True, exist_ok=True)
            from analysis_v2.core.store.normalize import normalize_for_storage

            normalized = normalize_for_storage(result, preserve_extra=True)
            write_atomic_parquet(normalized, SENTIMENT_CACHE)
        return result
    except Exception as e:
        logger.debug("Sentiment cycle detection failed: %s", e)
        return None


def _show_sentiment_cycle(df: pd.DataFrame | None) -> None:
    """Display sentiment cycle regime section of report."""
    if df is None or df.empty:
        return

    meta_col = df["metadata"]
    regimes = meta_col.apply(lambda x: x.get("regime", "unknown"))
    latest = df.iloc[-1]
    meta = latest["metadata"]
    current_regime = meta.get("regime", "unknown")

    # Duration in current regime
    current_run_days = 1
    if len(df) > 1:
        regime_changes = regimes != regimes.shift(1)
        if regime_changes.any():
            last_change_idx = regime_changes[::-1].idxmax()
            current_run_start = last_change_idx
            current_run_days = len(df) - df.index.get_loc(current_run_start)

    # Trend direction
    import numpy as np

    ORDER = {"ice": 0, "cold": 1, "neutral": 2, "hot": 3, "overheat": 4}
    vals = [ORDER.get(r, 2) for r in regimes.tail(10).tolist() if r in ORDER]
    trend_text = ""
    if len(vals) >= 3:
        diff = np.mean(np.diff(vals))
        if diff > 0.3:
            trend_text = "发酵升温" if vals[-1] < 4 else "高潮延续"
        elif diff < -0.3:
            trend_text = "退潮降温"
        else:
            trend_text = {
                3: "高位震荡",
                4: "高位震荡",
                0: "低位徘徊",
                1: "低位徘徊",
            }.get(vals[-1], "中性震荡")

    print()
    print("-" * 72)
    print("  情绪周期状态")
    print("-" * 72)
    print(f"  当前状态: {REGIME_CN.get(current_regime, current_regime)}")
    print(f"  最近信号: {latest['date']}")
    print(f"  持续天数: {current_run_days} 天")
    if trend_text:
        print(f"  趋势方向: {trend_text}")
    print(f"\n  涨停家数 z-score: {meta.get('limit_z', 0):+.2f}")
    print(f"  溢价率   z-score: {meta.get('prem_z', 0):+.2f}")
    print(f"  涨停家数: {meta.get('limit_count', 0):.0f}")
    print(f"  平均溢价率: {meta.get('premium_rate', 0.0):.2f}%")

    # Recent transitions
    if len(df) > 1:
        prev_regime = regimes.shift(1)
        switches = df[regimes != prev_regime]
        if len(switches) > 0:
            print("\n  最近 5 次状态切换:")
            for _, r in switches.tail(5).iterrows():
                rm = r["metadata"]
                plus_z = f"z={rm.get('limit_z', 0):+.1f}/{rm.get('prem_z', 0):+.1f}"
                print(f"    {rm.get('regime', ''):>10s} {r['date']}  {plus_z}")
    print("=" * 72)


def _cmd_run(args: argparse.Namespace) -> int:
    """Run full market state validation."""
    from pathlib import Path

    from analysis_v2.evaluation.statistics.regime.market_state import (
        STATE_PANEL,
        StateConfig,
        run_full_validation,
    )

    if not Path(STATE_PANEL).exists():
        logger.error(
            "State panel file not found: %s\n"
            "  Run the data pipeline first:\n"
            "    python -m analysis_v2.evaluation.statistics.regime.market_state",
            STATE_PANEL,
        )
        return 1

    config = StateConfig()
    result = run_full_validation(config)
    oos = result.get("oos", {})
    all_pass = all(
        [
            oos.get("oos/annual_switches_pass", False),
            oos.get("oos/avg_duration_pass", False),
            oos.get("oos/smb_spread_pass", False),
        ]
    )
    print(f"  ALL PASS: {all_pass}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("state", help="市场状态报告：查看当前状态/运行验证")
    sub = p.add_subparsers(dest="action", required=True)

    p1 = sub.add_parser("report", help="输出当前市场状态报告")
    p1.add_argument("--json", action="store_true", help="JSON 格式输出")
    p1.add_argument(
        "--refresh-sentiment",
        action="store_true",
        default=False,
        help="强制刷新情绪周期缓存（重新从数据库检测）",
    )
    p1.set_defaults(handler=_cmd_report)

    p2 = sub.add_parser("run", help="运行完整市场状态验证")
    p2.add_argument("--smooth", type=int, default=30, help="状态平滑窗口（天）")
    p2.set_defaults(handler=_cmd_run)
