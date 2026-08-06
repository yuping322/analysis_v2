"""
多日信号验证与日间一致性分析

对指定股票和日期范围批量运行基线信号检测，
产出每只股票的日间信号触发矩阵、一致性评分、信号质量指标。

Usage:
    from analysis_v2.timing_engine.multi_day_verifier import MultiDayVerifier
    mv = MultiDayVerifier(symbols=["000001"], dates=["20260424","20260425","20260428"])
    mv.run()
    mv.print_report()
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


@dataclass
class DailySignalSnapshot:
    """单日单标的的信号快照"""

    symbol: str
    date: str
    minute_signals: list[dict] = field(default_factory=list)
    daily_signals: list[dict] = field(default_factory=list)

    @property
    def all_signals(self) -> list[dict]:
        return self.minute_signals + self.daily_signals

    @property
    def total_count(self) -> int:
        return len(self.all_signals)

    @property
    def unique_signal_names(self) -> set:
        return set(s["signal_name"] for s in self.all_signals)

    @property
    def buy_count(self) -> int:
        return sum(1 for s in self.all_signals if s["direction"] == "buy")

    @property
    def sell_count(self) -> int:
        return sum(1 for s in self.all_signals if s["direction"] == "sell")

    @property
    def signal_density(self) -> float:
        """信号密度 = 总触发信号数 / 唯一信号数（反映每 bar 平均触发）"""
        n_unique = len(self.unique_signal_names)
        return self.total_count / n_unique if n_unique > 0 else 0.0

    @property
    def duplicate_rate(self) -> float:
        """重复触发率 = 1 - (唯一信号数 / 总触发数)"""
        if self.total_count == 0:
            return 0.0
        return 1.0 - (len(self.unique_signal_names) / self.total_count)

    @property
    def direction_ratio(self) -> float:
        """方向比 = buy / (buy + sell)，越接近0.5越均衡"""
        total_d = self.buy_count + self.sell_count
        return self.buy_count / total_d if total_d > 0 else 0.0


@dataclass
class SignalConsistencyStats:
    """单个信号的跨日一致性统计"""

    signal_name: str
    signal_type: str
    total_days: int
    trigger_days: int
    trigger_rate: float
    avg_strength: float
    direction_mode: str
    direction_ratio: float
    triggered_on: list[str] = field(default_factory=list)

    @property
    def is_always_on(self) -> bool:
        return self.trigger_rate >= 0.9

    @property
    def is_conditional(self) -> bool:
        return 0.1 < self.trigger_rate < 0.9

    @property
    def is_rare(self) -> bool:
        return self.trigger_rate <= 0.1


# =====================================================================
# 日期工具
# =====================================================================


def generate_calendar_dates(start_date: str, end_date: str) -> list[str]:
    """生成 YYYYMMDD 格式日期列表（不跳过周末/节假日）"""
    start = datetime.strptime(start_date, "%Y%m%d")
    end = datetime.strptime(end_date, "%Y%m%d")
    dates = []
    cur = start
    while cur <= end:
        dates.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return dates


def detect_date_range(arg: str) -> tuple[str, str] | None:
    """尝试解析 '20260424-20260430' → ('20260424','20260430')"""
    if "-" in arg and len(arg) == 17:
        parts = arg.split("-")
        if len(parts) == 2 and len(parts[0]) == 8 and len(parts[1]) == 8:
            return (parts[0], parts[1])
    return None


# =====================================================================
# 信号检测
# =====================================================================


def signal_result_to_dict(sr) -> dict:
    return {
        "signal_name": sr.signal_name,
        "signal_type": sr.signal_type,
        "direction": sr.direction,
        "strength": sr.strength,
        "date": str(sr.date) if sr.date else "",
    }


def run_baseline_for_date(
    symbol: str, date: str, timeout_seconds: int = 90
) -> tuple[list[dict], list[dict]]:
    """对单一日期的单只股票运行基线信号检测，返回 (分钟信号列表, 日线信号列表)

    Args:
        symbol: 股票代码
        date: 日期 YYYYMMDD
        timeout_seconds: 单个检测超时（秒），默认 90s
    """

    from ..data.abstract_data_source import DataSourceContext
    from .config import MINUTE_SIGNALS, PRE_MARKET_SIGNALS

    try:
        ds = DataSourceContext.get_data_source()
    except RuntimeError:
        from ..data_v2 import build_production_view

        ds = build_production_view()
        DataSourceContext.set_data_source(ds)

    iso_date = f"{date[:4]}-{date[4:6]}-{date[6:8]}"

    def _detect() -> tuple[list[dict], list[dict]]:
        from .engine import TimingEngine

        engine = TimingEngine(watchlist=[symbol])
        sr = engine.scan(
            symbol,
            date=iso_date,
            run_minute=True,
            run_daily=True,
            minute_signal_names=list(MINUTE_SIGNALS),
            daily_signal_names=list(PRE_MARKET_SIGNALS),
        )
        minute_list = [signal_result_to_dict(s) for s in sr.minute_signals]
        daily_list = [signal_result_to_dict(s) for s in sr.daily_signals]
        return minute_list, daily_list

    # 超时保护（仅 Unix 支持 SIGALRM）
    import threading

    result: list = []
    exception: list = []

    def worker():
        try:
            result.append(_detect())
        except Exception as e:
            exception.append(e)

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout=timeout_seconds)

    if exception:
        raise exception[0]
    if not result:
        raise TimeoutError(f"信号检测超时 ({timeout_seconds}s): {symbol} {date}")

    return result[0]


# =====================================================================
# 主验证器
# =====================================================================


class MultiDayVerifier:
    """多日信号验证与日间一致性分析"""

    def __init__(self, symbols: list[str], dates: list[str], min_strength: float = 0.0):
        self.symbols = symbols
        self.dates = dates  # YYYYMMDD
        self.min_strength = min_strength  # 过滤低强度信号
        self.results: dict[str, dict[str, DailySignalSnapshot]] = {}

    def run(self) -> MultiDayVerifier:
        logger.info("多日验证开始: %d 标的 × %d 天", len(self.symbols), len(self.dates))
        total = len(self.symbols) * len(self.dates)
        done = 0
        for symbol in self.symbols:
            self.results[symbol] = {}
            for date in self.dates:
                done += 1
                # Skip weekends
                dt = datetime.strptime(date, "%Y%m%d")
                if dt.weekday() >= 5:
                    logger.debug("  [%s] %s 跳过（周末）", symbol, date)
                    self.results[symbol][date] = DailySignalSnapshot(
                        symbol=symbol,
                        date=date,
                    )
                    continue
                logger.info("  [%s] %s 检测中 (%d/%d)...", symbol, date, done, total)
                try:
                    minute_sigs, daily_sigs = run_baseline_for_date(symbol, date)
                    if self.min_strength > 0:
                        minute_sigs = [
                            s
                            for s in minute_sigs
                            if s.get("strength", 0) >= self.min_strength
                        ]
                        daily_sigs = [
                            s
                            for s in daily_sigs
                            if s.get("strength", 0) >= self.min_strength
                        ]
                    self.results[symbol][date] = DailySignalSnapshot(
                        symbol=symbol,
                        date=date,
                        minute_signals=minute_sigs,
                        daily_signals=daily_sigs,
                    )
                except Exception as e:
                    logger.warning("  [%s] %s 失败: %s", symbol, date, e)
                    self.results[symbol][date] = DailySignalSnapshot(
                        symbol=symbol,
                        date=date,
                    )
        return self

    def get_consistency_stats(self, symbol: str) -> list[SignalConsistencyStats]:
        symbol_results = self.results.get(symbol, {})
        if not symbol_results:
            return []

        signal_days: dict[str, dict] = {}

        for date, snap in sorted(symbol_results.items()):
            for sig in snap.all_signals:
                name = sig["signal_name"]
                if name not in signal_days:
                    st = sig.get("signal_type", "")
                    signal_days[name] = {
                        "signal_name": name,
                        "signal_type": st,
                        "days": set(),
                        "directions": [],
                        "strengths": [],
                    }
                entry = signal_days[name]
                entry["days"].add(date)
                entry["directions"].append(sig["direction"])
                entry["strengths"].append(sig["strength"])

        active_dates = [d for d in self.dates if d in symbol_results]
        total_days = len(active_dates)

        stats = []
        for name, entry in sorted(signal_days.items()):
            trigger_days = len(entry["days"])
            trigger_rate = trigger_days / total_days if total_days > 0 else 0.0
            avg_s = (
                sum(entry["strengths"]) / len(entry["strengths"])
                if entry["strengths"]
                else 0.0
            )
            dc = defaultdict(int)
            for d in entry["directions"]:
                dc[d] += 1
            mode = max(dc, key=dc.get) if dc else "hold"
            b = dc.get("buy", 0)
            s = dc.get("sell", 0)
            dr = b / (b + s) if (b + s) > 0 else 0.5
            stats.append(
                SignalConsistencyStats(
                    signal_name=name,
                    signal_type=entry["signal_type"],
                    total_days=total_days,
                    trigger_days=trigger_days,
                    trigger_rate=trigger_rate,
                    avg_strength=avg_s,
                    direction_mode=mode,
                    direction_ratio=dr,
                    triggered_on=sorted(entry["days"]),
                )
            )
        return stats

    # =============================================================
    # 报告输出
    # =============================================================

    def print_report(self):
        all_dates = sorted(set(d for sd in self.results.values() for d in sd))
        active_dates = [
            d
            for d in all_dates
            if any(
                sd.get(d) and sd.get(d).total_count > 0 for sd in self.results.values()
            )
        ]

        print(f"\n{'=' * 88}")
        print("  多日信号验证对比报告")
        print(f"{'=' * 88}")
        print(
            f"  日期范围: {self.dates[0]} → {self.dates[-1]}  (含 {len(active_dates)} 个有效交易日)"
        )
        print(f"  股票标的: {', '.join(self.symbols)}  ({len(self.symbols)} 只)")
        if self.min_strength > 0:
            print(f"  强度过滤: ≥{self.min_strength}")
        print(f"{'=' * 88}")

        for symbol in self.symbols:
            self._print_symbol_report(symbol, active_dates)

        # ── 跨标的汇总 ──
        self._print_cross_section_summary(active_dates)

    def _print_symbol_report(self, symbol: str, active_dates: list[str]):
        snapshots = self.results.get(symbol, {})
        if not snapshots:
            return

        print(f"\n{'─' * 88}")
        print(f"  📈 {symbol}")
        print(f"{'─' * 88}")

        # ── 每日信号摘要表 ──
        print("\n  ◆ 每日信号摘要")
        hdr = (
            f"  {'日期':<12} {'总触发':>7} {'唯一':>6} "
            f"{'密度':>7} {'重复率':>7} {'Buy':>6} {'Sell':>6} {'方向比':>7}"
        )
        print(hdr)
        print(
            f"  {'─' * 11:<12} {'─' * 5:>7} {'─' * 4:>6} "
            f"{'─' * 5:>7} {'─' * 5:>7} {'─' * 4:>6} {'─' * 4:>6} {'─' * 5:>7}"
        )

        totals = {"total": 0, "unique": 0, "buy": 0, "sell": 0}
        for date in active_dates:
            snap = snapshots.get(date)
            if snap is None:
                continue
            line = (
                f"  {date:<12} {snap.total_count:>7} {len(snap.unique_signal_names):>6} "
                f"{snap.signal_density:>7.2f} {snap.duplicate_rate:>7.2f} "
                f"{snap.buy_count:>6} {snap.sell_count:>6} {snap.direction_ratio:>7.2f}"
            )
            print(line)
            totals["total"] += snap.total_count
            totals["unique"] += len(snap.unique_signal_names)
            totals["buy"] += snap.buy_count
            totals["sell"] += snap.sell_count

        # ── 信号质量指标汇总 ──
        densities = [s.signal_density for s in snapshots.values() if s.total_count > 0]
        dup_rates = [s.duplicate_rate for s in snapshots.values() if s.total_count > 0]
        dir_ratios = [
            s.direction_ratio for s in snapshots.values() if s.total_count > 0
        ]

        print("\n  ◆ 信号质量指标（跨日汇总）")
        if densities:
            print(
                f"    信号密度 (触发数/唯一):  avg={sum(densities) / len(densities):.2f}  "
                f"min={min(densities):.2f}  max={max(densities):.2f}"
            )
        if dup_rates:
            print(
                f"    重复触发率:              avg={sum(dup_rates) / len(dup_rates):.2f}  "
                f"min={min(dup_rates):.2f}  max={max(dup_rates):.2f}"
            )
        if dir_ratios:
            print(
                f"    方向比 (Buy占比):        avg={sum(dir_ratios) / len(dir_ratios):.2f}  "
                f"min={min(dir_ratios):.2f}  max={max(dir_ratios):.2f}"
            )
            bias = abs(sum(dir_ratios) / len(dir_ratios) - 0.5)
            if bias > 0.3:
                print(f"    ⚠️  方向严重偏斜 (偏{bias:.0%}) — Buy/Sell 不均衡")
            elif bias > 0.15:
                print(f"    ⚡ 方向轻度偏斜 (偏{bias:.0%})")

        # ── 日间一致性 ──
        stats = self.get_consistency_stats(symbol)
        if not stats:
            return

        always_on = [s for s in stats if s.is_always_on]
        conditional = [s for s in stats if s.is_conditional]
        rare = [s for s in stats if s.is_rare]

        print("\n  ◆ 信号日间一致性")
        print(f"    有效交易日: {len(active_dates)}")
        print(f"    信号种类数: {len(stats)}")
        print(f"    ├─ 稳定触发 (≥90%): {len(always_on)} 个")
        print(f"    ├─ 条件触发 (10-90%): {len(conditional)} 个")
        print(f"    └─ 罕见触发 (≤10%): {len(rare)} 个")

        if always_on:
            print("\n    ▸ 稳定触发信号（每天必出）")
            for s in sorted(always_on, key=lambda x: -x.trigger_rate):
                print(
                    f"      ✅ {s.signal_name:<32s}  "
                    f"触发率={s.trigger_rate:.0%}  "
                    f"方向={s.direction_mode:<5s}  "
                    f"强度={s.avg_strength:.2f}"
                )

        if conditional:
            print("\n    ▸ 条件触发信号（只在特定行情出现）")
            for s in sorted(conditional, key=lambda x: -x.trigger_rate):
                print(
                    f"      ⚡ {s.signal_name:<32s}  "
                    f"触发率={s.trigger_rate:.0%}  "
                    f"方向={s.direction_mode:<5s}  "
                    f"强度={s.avg_strength:.2f}  "
                    f"触发日={','.join(s.triggered_on)}"
                )

        if rare:
            print("\n    ▸ 罕见触发信号（极端行情才出）")
            for s in sorted(rare, key=lambda x: -x.trigger_rate):
                print(
                    f"      🌟 {s.signal_name:<32s}  "
                    f"触发率={s.trigger_rate:.0%}  "
                    f"方向={s.direction_mode:<5s}  "
                    f"强度={s.avg_strength:.2f}  "
                    f"仅={','.join(s.triggered_on)}"
                )

        # ── 信号触发矩阵 ──
        triggered = [s for s in stats if s.trigger_days > 0]
        if triggered and len(active_dates) > 1:
            print("\n  ◆ 信号触发矩阵（●=触发  ·=未触发）")
            h = f"  {'信号名':<34s}"
            for d in active_dates:
                h += f" {d[4:8]:>6s}"
            h += f" {'率':>5s}"
            print(h)
            for s in triggered:
                sig_days = set(s.triggered_on)
                line = f"  {s.signal_name:<34s}"
                for d in active_dates:
                    line += f" {' ●':>6s}" if d in sig_days else f" {' ·':>6s}"
                line += f" {s.trigger_rate:>4.0%}"
                print(line)

        print(f"{'─' * 88}")

    def _print_cross_section_summary(self, active_dates: list[str]):
        """跨标的汇总对比"""
        if len(self.symbols) <= 1:
            return

        print(f"\n{'─' * 88}")
        print("  📊 跨标的汇总")
        print(f"{'─' * 88}")

        print("\n  ◆ 各标的质量指标对比")
        hdr = (
            f"  {'标的':<10} {'avg密度':>8} {'avg重复率':>9} "
            f"{'avg方向比':>9} {'稳定信号':>8} {'条件信号':>8} {'罕见信号':>8}"
        )
        print(hdr)
        print(
            f"  {'─' * 8:<10} {'─' * 6:>8} {'─' * 7:>9} "
            f"{'─' * 7:>9} {'─' * 6:>8} {'─' * 6:>8} {'─' * 6:>8}"
        )

        for symbol in self.symbols:
            snapshots = self.results.get(symbol, {})
            densities = [
                s.signal_density for s in snapshots.values() if s.total_count > 0
            ]
            dup_rates = [
                s.duplicate_rate for s in snapshots.values() if s.total_count > 0
            ]
            dir_ratios = [
                s.direction_ratio for s in snapshots.values() if s.total_count > 0
            ]
            stats = self.get_consistency_stats(symbol)
            always = sum(1 for s in stats if s.is_always_on)
            cond = sum(1 for s in stats if s.is_conditional)
            rare = sum(1 for s in stats if s.is_rare)
            avg_d = sum(densities) / len(densities) if densities else 0
            avg_dup = sum(dup_rates) / len(dup_rates) if dup_rates else 0
            avg_dir = sum(dir_ratios) / len(dir_ratios) if dir_ratios else 0
            print(
                f"  {symbol:<10} {avg_d:>8.2f} {avg_dup:>9.2f} "
                f"{avg_dir:>9.2f} {always:>8} {cond:>8} {rare:>8}"
            )

        print(f"\n{'=' * 88}")
        print("  报告结束")
        print(f"{'=' * 88}")

    def save_csv(self, path: str) -> None:
        """Export daily signal summary to CSV."""
        import csv

        rows = []
        for symbol in self.symbols:
            snapshots = self.results.get(symbol, {})
            for date in sorted(snapshots):
                snap = snapshots[date]
                rows.append(
                    {
                        "symbol": symbol,
                        "date": date,
                        "total_signals": snap.total_count,
                        "unique_signals": len(snap.unique_signal_names),
                        "signal_density": round(snap.signal_density, 2),
                        "duplicate_rate": round(snap.duplicate_rate, 2),
                        "buy_count": snap.buy_count,
                        "sell_count": snap.sell_count,
                        "direction_ratio": round(snap.direction_ratio, 2),
                    }
                )
        if not rows:
            return
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
