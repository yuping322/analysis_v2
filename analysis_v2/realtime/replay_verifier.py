"""Replay verifier — 通过 TimingEngine 验证实时 K 线合成 + 信号检测一致性。

将历史逐笔成交回放为 Bar，每根 5min Bar 经过 TimingEngine.scan() 跑信号。
最终对比基线（全量数据）与回放（渐进数据）的信号结果。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd

from ..timing_engine.config import MINUTE_SIGNALS, PRE_MARKET_SIGNALS
from ..timing_engine.engine import ScanResult, TimingEngine

from .accumulating_data_source import AccumulatingDataSource
from .bar_builder import BarBuilder
from .types import BarEvent, TickEvent

logger = logging.getLogger(__name__)


@dataclass
class ComparisonReport:
    """Result of comparing baseline vs replay signal detection."""
    symbol: str
    date: str
    baseline_count: int
    replay_count: int
    matched: int
    mismatched: int
    missing_in_baseline: int
    missing_in_replay: int
    details: List[Dict[str, Any]] = field(default_factory=list)


class ReplayVerifier:
    """回放验证器：所有信号计算经过 TimingEngine.scan() 收口。

    对比基线（全量数据一次性扫描）与回放（逐 K 线渐进扫描）的信号差异。

    Usage:
        verifier = ReplayVerifier("000001", "20260428")
        verifier.run_baseline()
        verifier.run_replay()
        report = verifier.compare()
        verifier.print_report(report)
    """

    def __init__(self, symbol: str, date: str, max_ticks: int = 800):
        self.symbol = symbol
        self.replay_date = date
        self.max_ticks = max_ticks
        self._iso_date = self._to_iso(date)

        self._base_ds = self._create_data_source()
        self._tick_ds = self._create_tick_client()
        self._engine = TimingEngine(watchlist=[symbol])

        self._accumulating_ds = AccumulatingDataSource(
            self._base_ds, symbol, self._iso_date,
        )
        self._bar_builder = BarBuilder(freqs=["1min", "5min"])
        self._bar_builder.on_bar_completed = self._on_bar

        self._baseline: Optional[ScanResult] = None
        self._replay_daily: Optional[ScanResult] = None
        self._incremental_results: List[ScanResult] = []
        self._bar_timeline: List[BarEvent] = []
        self._daily_bar: Optional[BarEvent] = None

    # ── 生命周期 ────────────────────────────────────────

    def close(self):
        try:
            self._base_ds.close()
        except Exception:
            pass
        try:
            self._tick_ds.close()
        except Exception:
            pass

    # ── 基线扫描 ────────────────────────────────────────

    def run_baseline(self):
        """基线：用全量分钟 + 日线数据一次性扫描，经过 TimingEngine。"""
        from ..data.abstract_data_source import DataSourceContext

        original = self._get_current_ds()
        DataSourceContext.set_data_source(self._base_ds)

        try:
            self._baseline = self._engine.scan(
                self.symbol,
                date=self._iso_date,
                run_minute=True,
                run_daily=True,
                minute_signal_names=list(MINUTE_SIGNALS),
                daily_signal_names=list(PRE_MARKET_SIGNALS),
            )
            logger.info(
                "Baseline: %d minute + %d daily signals",
                len(self._baseline.minute_signals),
                len(self._baseline.daily_signals),
            )
        finally:
            if original is not None:
                DataSourceContext.set_data_source(original)

    # ── 逐笔回放 ────────────────────────────────────────

    def run_replay(self):
        """回放：逐笔合成 K 线 → 每根 5min Bar 经过 TimingEngine.scan()。

        AccumulatingDataSource 保证信号检测看到渐进增长的数据窗口。
        """
        from ..data.abstract_data_source import DataSourceContext

        original = self._get_current_ds()
        DataSourceContext.set_data_source(self._accumulating_ds)

        try:
            ticks_df = self._fetch_ticks()
            if ticks_df is None or ticks_df.empty:
                logger.warning("No tick data fetched for replay")
                return

            total = len(ticks_df)
            for _, row in ticks_df.iterrows():
                tick = self._row_to_tick(row)
                self._bar_builder.on_tick(tick)

            self._bar_builder.flush()

            # 收盘后：用最后 1min Bar 构建日 K 线，跑日线信号
            if self._daily_bar is not None:
                daily_bar_event = BarEvent(
                    symbol=self._daily_bar.symbol,
                    freq="day",
                    open=self._daily_bar.open,
                    high=self._daily_bar.high,
                    low=self._daily_bar.low,
                    close=self._daily_bar.close,
                    volume=self._daily_bar.volume,
                    amount=self._daily_bar.amount,
                    timestamp=self._daily_bar.timestamp,
                )
                self._accumulating_ds.set_daily_bar(daily_bar_event)

            self._replay_daily = self._engine.scan(
                self.symbol,
                date=self._iso_date,
                run_daily=True,
                daily_signal_names=list(PRE_MARKET_SIGNALS),
            )
            logger.info(
                "Replay daily: %d signals",
                len(self._replay_daily.daily_signals),
            )

            logger.info(
                "Replay complete: %d ticks → %d bars, %d incremental scans",
                total, len(self._bar_timeline), len(self._incremental_results),
            )
        finally:
            if original is not None:
                DataSourceContext.set_data_source(original)

    # ── Bar 回调 ────────────────────────────────────────

    def _on_bar(self, bar: BarEvent):
        """BarBuilder 回调：每根 K 线完成时经过 TimingEngine 扫描。"""
        self._accumulating_ds.append_minute_bar(bar)
        self._bar_timeline.append(bar)

        if bar.freq == "5min":
            bar_time = bar.timestamp.strftime("%H:%M")
            sr = self._engine.scan(
                self.symbol,
                date=self._iso_date,
                time=bar_time,
                run_minute=True,
                minute_signal_names=list(MINUTE_SIGNALS),
            )
            self._incremental_results.append(sr)

        if bar.freq == "1min":
            self._daily_bar = bar

    # ── 对比 ────────────────────────────────────────────

    def compare(self) -> ComparisonReport:
        """比较基线 vs 回放（取最后一根 bar 的快照）。"""
        minute_baseline = self._baseline.minute_signals if self._baseline else []
        minute_replay = (
            self._incremental_results[-1].minute_signals
            if self._incremental_results else []
        )
        daily_baseline = self._baseline.daily_signals if self._baseline else []
        daily_replay = (
            self._replay_daily.daily_signals if self._replay_daily else []
        )

        def _key(sr) -> str:
            return f"{sr.signal_name}-{sr.direction}"

        def _to_dict(sr):
            return {
                "signal_name": sr.signal_name,
                "direction": sr.direction,
                "strength": sr.strength,
                "signal_type": sr.signal_type,
            }

        details: List[Dict[str, Any]] = []
        matched = mismatched = missing_bl = missing_rp = 0

        for source, bl_list, rp_list in [
            ("minute", minute_baseline, minute_replay),
            ("daily", daily_baseline, daily_replay),
        ]:
            bl_map = {_key(s): _to_dict(s) for s in bl_list}
            rp_map = {_key(s): _to_dict(s) for s in rp_list}

            for k in set(bl_map) | set(rp_map):
                bl, rp = bl_map.get(k), rp_map.get(k)
                if bl and rp:
                    if bl["strength"] == rp["strength"] and bl["direction"] == rp["direction"]:
                        matched += 1
                    else:
                        mismatched += 1
                        details.append({
                            "signal_name": k, "baseline": bl, "replay": rp, "source": source,
                        })
                elif bl and not rp:
                    missing_rp += 1
                    details.append({
                        "signal_name": k, "baseline": bl, "replay": None, "source": source,
                    })
                else:
                    missing_bl += 1
                    details.append({
                        "signal_name": k, "baseline": None, "replay": rp, "source": source,
                    })

        return ComparisonReport(
            symbol=self.symbol,
            date=self.replay_date,
            baseline_count=len(minute_baseline) + len(daily_baseline),
            replay_count=len(minute_replay) + len(daily_replay),
            matched=matched, mismatched=mismatched,
            missing_in_baseline=missing_bl,
            missing_in_replay=missing_rp,
            details=details,
        )

    # ── 输出 ────────────────────────────────────────────

    @staticmethod
    def print_report(report: ComparisonReport):
        lines = [
            "", "=" * 60,
            f"  实时因子验证对比报告",
            f"  {report.symbol}  {report.date}",
            "=" * 60, "",
            f"  Baseline 信号数: {report.baseline_count}",
            f"  Replay   信号数: {report.replay_count}",
            f"  匹配 (MATCH):   {report.matched}",
            f"  差异 (MISMATCH): {report.mismatched}",
            f"  Baseline 独有:   {report.missing_in_replay}",
            f"  Replay 独有:     {report.missing_in_baseline}",
            "",
        ]
        if report.mismatched > 0 or report.missing_in_baseline > 0 or report.missing_in_replay > 0:
            lines.append("  ── 差异明细 ──")
            for d in report.details:
                tag = f"[{d['source']}]"
                bl, rp = d["baseline"], d["replay"]
                if bl and rp:
                    lines.append(
                        f"    {tag} {d['signal_name']}: "
                        f"BL({bl['direction']}/{bl['strength']:.2f}) != "
                        f"RP({rp['direction']}/{rp['strength']:.2f})"
                    )
                elif bl:
                    lines.append(
                        f"    {tag} {d['signal_name']}: "
                        f"仅 Baseline 存在 ({bl['direction']}/{bl['strength']:.2f})"
                    )
                else:
                    lines.append(
                        f"    {tag} {d['signal_name']}: "
                        f"仅 Replay 存在 ({rp['direction']}/{rp['strength']:.2f})"
                    )

        if report.matched == report.baseline_count == report.replay_count:
            lines.append("  ✅ 完全一致: Baseline 与 Replay 信号结果完全匹配")
        elif report.mismatched == 0 and report.missing_in_replay > 0:
            lines.append("  ⚠️  Baseline 有额外信号（Replay 数据窗口较短）")
        lines.extend(["", "=" * 60])
        print("\n".join(lines))

    def print_timeline(self):
        """逐 bar 信号时间线。"""
        if not self._incremental_results:
            return

        lines = [f"\n  ── 逐 bar 信号时间线 ── {self.symbol} ──"]
        for sr in self._incremental_results:
            signals = sr.minute_signals
            if not signals:
                continue
            time_str = sr.timestamp.split()[-1] if " " in sr.timestamp else sr.timestamp
            parts = []
            for s in signals:
                parts.append(f"{s.signal_name}: {s.direction}({s.strength:.2f})")
            lines.append(f"    {time_str} 5min bar → {', '.join(parts)}")

        if len(lines) > 1:
            print("\n".join(lines))

    # ── 内部 ────────────────────────────────────────────

    @staticmethod
    def _to_iso(date_str: str) -> str:
        d = date_str.strip()
        return f"{d[:4]}-{d[4:6]}-{d[6:8]}"

    def _create_data_source(self):
        """用于信号检测的数据源 — baostock 优先，避免 akshare/py_mini_racer 慢速。"""
        from ..data.router import AutoDataSource
        import pandas as pd
        ds = AutoDataSource(priority={'daily_ohlcv': ['baostock'], 'minute': ['baostock']})
        for src in ds._sources.values():
            if hasattr(src, 'get_trading_calendar'):
                src.get_trading_calendar = lambda **kw: pd.DatetimeIndex([])
        return ds

    def _create_tick_client(self):
        """仅用于获取逐笔成交数据。"""
        from ..data.mootdx_adapter import MootdxDataSource
        return MootdxDataSource(
            bestip=False, timeout=8, multithread=False,
            server=("110.41.147.114", 7709),
        )

    def _fetch_ticks(self) -> Optional[pd.DataFrame]:
        client = self._tick_ds._get_client()
        code = self.symbol.split(".")[0]
        page_size = 2000

        all_frames = []
        start = 0
        total = 0

        while True:
            remaining = self.max_ticks - total
            offset = min(page_size, remaining)
            if offset <= 0:
                break
            try:
                result = client.transactions(
                    symbol=code, start=start, offset=offset, date=self.replay_date,
                )
            except Exception as e:
                logger.error("Fetch ticks error at start=%d: %s", start, e)
                break
            if result is None:
                break
            df = pd.DataFrame(result) if isinstance(result, (dict, list)) else result
            if df.empty:
                break
            all_frames.append(df)
            total += len(df)
            start += len(df)
            if len(df) < offset:
                break

        if not all_frames:
            return None

        full = pd.concat(all_frames, ignore_index=True)
        full = full.iloc[::-1].reset_index(drop=True)
        logger.info("Fetched %d ticks for %s on %s", len(full), code, self.replay_date)
        return full

    def _row_to_tick(self, row) -> TickEvent:
        code = self.symbol.split(".")[0]
        time_val = str(row.get("time", "0")).strip()
        if ":" in time_val:
            parts = time_val.split(":")
            h, m, s = int(parts[0]), int(parts[1]), int(parts[2]) if len(parts) > 2 else 0
        else:
            t = int(float(time_val))
            h, m, s = t // 10000, (t // 100) % 100, t % 100
        ts = datetime.now().replace(hour=h, minute=m, second=s, microsecond=0)
        price = float(row.get("price", 0))
        volume = int(float(row.get("vol", row.get("volume", 0))))
        amount = float(row.get("amount", 0)) or price * volume
        dir_raw = int(row.get("buyorsell", row.get("direction", 0)))
        direction = {0: "neutral", 1: "buy", 2: "sell"}.get(dir_raw, "neutral")
        return TickEvent(
            symbol=code, price=price, volume=volume,
            amount=amount, timestamp=ts, direction=direction,
        )

    @staticmethod
    def _get_current_ds():
        from ..data.abstract_data_source import DataSourceContext
        try:
            return DataSourceContext.get_data_source()
        except RuntimeError:
            return None
