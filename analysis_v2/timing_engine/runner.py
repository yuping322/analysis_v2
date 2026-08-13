"""EngineRunner — 统一 daemon/live/replay 生命周期管理。

将 TimingEngine(纯逻辑)、Trigger(唤醒源)、OutputBus(输出)组装为完整运行环境。
"""

from __future__ import annotations

import datetime
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .bar_builder import BarBuilder
    from .signal_runner import RealtimeSignalRunner

from ..core.types import BarEvent
from ..core.data_context import DataSourceContext
from ..core.types import DataSourceLike as AbstractDataSource
from ._tick_utils import fetch_ticks as _fetch_ticks
from ._tick_utils import row_to_tick as _row_to_tick
from .config import LiveConfig, ScheduleConfig
from .engine import TimingEngine
from .output import OutputBus, OutputEvent

logger = logging.getLogger(__name__)


# ── 触发器事件 ──────────────────────────────────────────


@dataclass
class TriggerEvent:
    """触发器事件：由 Trigger 子类生成,驱动 EngineRunner 工作。"""

    type: str  # "pre_market" | "bar" | "after_hours"
    timestamp: datetime.datetime
    symbol: str | None = None
    bar: BarEvent | None = None
    description: str = ""


# ── 触发器接口 ──────────────────────────────────────────


class Trigger(ABC):
    """触发器抽象：定义"何时唤醒引擎"的策略。

    三种实现：
      - TimerTrigger:   定时轮询(旧 daemon 模式)
      - BarTrigger:     K线驱动(旧 live 模式)
      - ReplayTrigger:  回放历史逐笔(验证模式)
    """

    @abstractmethod
    def start(self, on_event: Callable[[TriggerEvent], None]) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...


# ── 定时触发器 ──────────────────────────────────────────


class TimerTrigger(Trigger):
    """定时轮询触发器：每隔 intraday_interval 分钟执行一次扫描。

    替代旧的 TimeBasedScheduler 盘中循环。
    """

    def __init__(
        self,
        watchlist: list[str],
        config: ScheduleConfig | None = None,
    ):
        self._config = config or ScheduleConfig()
        self._watchlist = watchlist
        self._pre_market_done = False
        self._after_hours_done = False
        self._last_intraday: datetime.datetime | None = None
        self._running = False
        self._on_event: Callable[[TriggerEvent], None] | None = None

    def _to_minutes(self, t: datetime.time) -> int:
        return t.hour * 60 + t.minute

    def _is_trading_day(self, dt: datetime.datetime) -> bool:
        return dt.weekday() < 5

    def _parse_time(self, time_str: str) -> datetime.time:
        try:
            parts = time_str.strip().split(":")
            return datetime.time(int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            return datetime.time(9, 30)

    def start(self, on_event: Callable[[TriggerEvent], None]) -> None:
        self._on_event = on_event
        self._running = True
        logger.info(
            "TimerTrigger started (interval=%d min)",
            self._config.intraday_interval_minutes,
        )
        while self._running:
            now = datetime.datetime.now()
            event = self._check(now)
            if event is not None and self._on_event:
                try:
                    self._on_event(event)
                except Exception as e:
                    logger.error("TimerTrigger callback error: %s", e)
            time.sleep(self._config.check_interval_seconds)

    def stop(self) -> None:
        self._running = False

    def reset(self) -> None:
        self._pre_market_done = False
        self._after_hours_done = False
        self._last_intraday = None

    def _check(self, now: datetime.datetime) -> TriggerEvent | None:
        if not self._is_trading_day(now):
            return None

        today = now.date()
        if (
            hasattr(self, "_last_check_date")
            and self._last_check_date
            and today != self._last_check_date
        ):
            self._pre_market_done = False
            self._after_hours_done = False
            self._last_intraday = None
        self._last_check_date = today

        cur = self._to_minutes(now.time())
        open_t = self._to_minutes(self._parse_time(self._config.market_open_time))
        close_t = self._to_minutes(self._parse_time(self._config.market_close_time))
        pre_t = self._to_minutes(self._parse_time(self._config.pre_market_time))
        after_t = self._to_minutes(self._parse_time(self._config.after_hours_time))

        # 盘前
        if (
            self._config.enable_pre_market
            and not self._pre_market_done
            and pre_t <= cur < open_t
        ):
            self._pre_market_done = True
            return TriggerEvent("pre_market", now, description="盘前扫描")

        # 盘后
        if (
            self._config.enable_after_hours
            and not self._after_hours_done
            and cur >= after_t
        ):
            self._after_hours_done = True
            return TriggerEvent("after_hours", now, description="盘后汇总")

        # 盘中
        if self._config.enable_intraday and open_t <= cur < close_t:
            if self._last_intraday is None:
                self._last_intraday = now
                return TriggerEvent("intraday", now, description="盘中首次扫描")
            elapsed = (now - self._last_intraday).total_seconds()
            if elapsed >= self._config.intraday_interval_minutes * 60:
                self._last_intraday = now
                return TriggerEvent("intraday", now, description="盘中扫描")

        return None


# ── K线驱动触发器 ──────────────────────────────────────


class BarTrigger(Trigger):
    """K线驱动触发器：连接通达信,逐笔合成K线,每根5min Bar 触发一次扫描。

    替代旧的 TimingEngine.run_live() / _on_realtime_bar() 逻辑。
    """

    def __init__(
        self,
        watchlist: list[str],
        data_source: AbstractDataSource,
        live_config: LiveConfig | None = None,
    ):
        self._watchlist = watchlist
        self._base_ds = data_source
        self._lc = live_config or LiveConfig()
        self._runner: RealtimeSignalRunner | None = None
        self._bar_builder: BarBuilder | None = None
        self._on_event: Callable[[TriggerEvent], None] | None = None
        self._running = False

    def start(self, on_event: Callable[[TriggerEvent], None]) -> None:
        from . import BarBuilder, HybridDataSource, RealtimeSignalRunner

        self._on_event = on_event
        logger.info("BarTrigger starting: %d symbols, 5min bars", len(self._watchlist))

        # 搭建实时管道
        live_runner = RealtimeSignalRunner(data_source=self._base_ds)
        hybrid = HybridDataSource(self._base_ds, live_runner)
        DataSourceContext.set_data_source(hybrid)

        bar_builder = BarBuilder(freqs=["5min"])
        bar_builder.on_bar_completed = self._on_bar_completed
        self._bar_builder = bar_builder
        self._runner = live_runner

        # 订阅逐笔
        def _on_tick(symbol: str, tick_df: Any) -> None:
            try:
                bar_builder.on_ticks_batch(symbol, tick_df)
            except Exception as e:
                logger.debug("Tick processing error for %s: %s", symbol, e)

        self._on_tick = _on_tick
        self._base_ds.connect()
        self._base_ds.subscribe_ticks(self._watchlist, self._on_tick)

        # 盘前扫描
        if self._lc.enable_pre_market and self._on_event:
            self._on_event(
                TriggerEvent(
                    "pre_market",
                    datetime.datetime.now(),
                    description="实时模式盘前扫描",
                )
            )

        # 主循环
        self._running = True
        max_reconnect_delay = 60
        reconnect_delay = 1
        consecutive_errors = 0
        last_status_time = 0.0
        try:
            while self._running:
                try:
                    # 连接检查 + 自动重连
                    if (
                        hasattr(self._base_ds, "is_connected")
                        and not self._base_ds.is_connected()
                    ):
                        logger.warning("数据源断线,尝试重连...")
                        if hasattr(self._base_ds, "connect"):
                            self._base_ds.connect()
                        if hasattr(self._base_ds, "subscribe_ticks"):
                            self._base_ds.subscribe_ticks(
                                self._watchlist, self._on_tick
                            )
                        logger.info("重连成功")
                        reconnect_delay = 1
                        consecutive_errors = 0

                    # 定期输出实时行情(每轮输出一次)
                    now = time.time()
                    if now - last_status_time >= self._lc.check_interval_seconds:
                        last_status_time = now
                        self._print_live_status()

                    time.sleep(self._lc.check_interval_seconds)
                    consecutive_errors = 0
                    reconnect_delay = 1

                except InterruptedError:
                    continue
                except Exception as e:
                    consecutive_errors += 1
                    logger.error("主循环异常 (%d/%d): %s", consecutive_errors, 5, e)
                    if consecutive_errors >= 5:
                        logger.error("连续 5 次异常,停止 BarTrigger")
                        self._running = False
                        break
                    time.sleep(reconnect_delay)
                    reconnect_delay = min(reconnect_delay * 2, max_reconnect_delay)
        except KeyboardInterrupt:
            logger.info("BarTrigger stopped by user")
        finally:
            self._cleanup()

    def _print_live_status(self) -> None:
        try:
            if not self._watchlist:
                return
            ds = self._base_ds
            if hasattr(ds, "get_quotes"):
                df = ds.get_quotes(self._watchlist)
                if df is not None and not df.empty:
                    now_str = datetime.datetime.now().strftime("%H:%M:%S")
                    lines = []
                    for _, row in df.iterrows():
                        code = row.get("code", "")
                        price = float(row.get("price", 0) or 0)
                        last_close = float(row.get("last_close", 0) or 0)
                        high = float(row.get("high", 0) or 0)
                        low = float(row.get("low", 0) or 0)
                        open_p = float(row.get("open", 0) or 0)
                        change_pct = (
                            ((price / last_close) - 1) * 100 if last_close else 0
                        )
                        vol = float(row.get("vol", 0) or 0)
                        change_sign = "▲" if change_pct >= 0 else "▼"
                        vol_str = (
                            f"{vol / 1e8:.2f}亿" if vol >= 1e8 else f"{vol / 1e4:.0f}万"
                        )
                        lines.append(
                            f"[{now_str}] {code:6s}  "
                            f"{price:>8.2f}  {change_sign}{change_pct:+7.3f}%  "
                            f"O:{open_p:>8.2f}  H:{high:>8.2f}  L:{low:>8.2f}  "
                            f"vol: {vol_str:>8s}"
                        )
                    if lines:
                        print()
                        print("\n".join(lines), flush=True)
        except Exception as e:
            logger.debug("Live status output failed: %s", e)

    def stop(self) -> None:
        self._running = False

    def _on_bar_completed(self, bar: BarEvent) -> None:
        if not self._on_event:
            return
        self._on_event(
            TriggerEvent(
                type="bar",
                timestamp=bar.timestamp,
                symbol=bar.symbol,
                bar=bar,
                description=f"{bar.freq} bar completed",
            )
        )

    def _cleanup(self) -> None:
        if self._bar_builder:
            try:
                self._bar_builder.flush()
            except Exception as e:
                logger.debug("BarBuilder flush error: %s", e)
        if self._base_ds:
            try:
                self._base_ds.disconnect()
            except Exception as e:
                logger.debug("Data source disconnect error: %s", e)
        self._runner = None
        self._bar_builder = None
        logger.info("BarTrigger cleaned up")


# ── 回放触发器 ──────────────────────────────────────────


class ReplayTrigger(Trigger):
    """回放历史逐笔成交,按时间顺序触发 Bar 事件。

    用于验证(replay)：确保实时K线合成 + 信号检测与基线一致。
    """

    def __init__(
        self,
        symbol: str,
        date: str,
        data_source: AbstractDataSource,
        max_ticks: int = 800,
    ):
        self.symbol = symbol
        self.date = date
        self._base_ds = data_source
        self._max_ticks = max_ticks
        self._on_event: Callable[[TriggerEvent], None] | None = None
        self._bar_builder: BarBuilder | None = None

    def start(self, on_event: Callable[[TriggerEvent], None]) -> None:
        from .accumulating_data_source import AccumulatingDataSource

        self._on_event = on_event
        logger.info("ReplayTrigger: %s on %s", self.symbol, self.date)

        date_iso = f"{self.date[:4]}-{self.date[4:6]}-{self.date[6:8]}"
        ads = AccumulatingDataSource(self._base_ds, self.symbol, date_iso)
        DataSourceContext.set_data_source(ads)

        bar_builder = BarBuilder(freqs=["1min", "5min"])
        bar_builder.on_bar_completed = self._on_bar
        self._bar_builder = bar_builder

        ticks = self._fetch_ticks()
        if ticks is None or ticks.empty:
            logger.warning("No tick data for %s on %s", self.symbol, self.date)
            return

        for _, row in ticks.iterrows():
            tick = self._row_to_tick(row)
            bar_builder.on_tick(tick)

        bar_builder.flush()

        if self._on_event:
            self._on_event(
                TriggerEvent(
                    "after_hours",
                    datetime.datetime.now(),
                    symbol=self.symbol,
                    description="回放完成",
                )
            )

    def stop(self) -> None:
        pass

    def _on_bar(self, bar: BarEvent) -> None:
        if not self._on_event:
            return
        self._on_event(
            TriggerEvent(
                type="bar",
                timestamp=bar.timestamp,
                symbol=bar.symbol,
                bar=bar,
                description=f"Replay {bar.freq} bar",
            )
        )

    def _fetch_ticks(self) -> Any:
        client = self._base_ds._get_client()
        return _fetch_ticks(client, self.symbol, self.date, self._max_ticks)

    def _row_to_tick(self, row):
        return _row_to_tick(row, self.symbol, date=self.date)


# ── EngineRunner ─────────────────────────────────────────


class EngineRunner:
    """统一运行器：组装 Engine + Trigger + OutputBus。

    两种模式共享同一个主循环框架：
      - timer 模式：TimerTrigger 定时唤醒 → scan → OutputBus
      - realtime 模式：BarTrigger K线唤醒 → scan → OutputBus

    用法:
        engine = TimingEngine(watchlist=["600519.SH"])
        trigger = TimerTrigger(engine.watchlist)
        output = OutputBus()
        output.subscribe(PrintHandler())
        runner = EngineRunner(engine, trigger, output)
        runner.run()
    """

    def __init__(
        self,
        engine: TimingEngine,
        trigger: Trigger,
        output: OutputBus | None = None,
    ):
        self._engine = engine
        self._trigger = trigger
        self._output = output or OutputBus()
        self._running = False

    @property
    def engine(self) -> TimingEngine:
        return self._engine

    @property
    def output(self) -> OutputBus:
        return self._output

    def run(self) -> None:
        """启动主循环。阻塞直到 KeyboardInterrupt 或 trigger 结束。"""
        self._running = True
        logger.info("EngineRunner started")
        try:
            self._trigger.start(self._on_trigger_event)
        except KeyboardInterrupt:
            logger.info("EngineRunner stopped by user")
        finally:
            self._running = False
            self._trigger.stop()

    def stop(self) -> None:
        self._running = False
        self._trigger.stop()

    def _on_trigger_event(self, event: TriggerEvent) -> None:
        try:
            handler = {
                "pre_market": self._handle_pre_market,
                "bar": self._handle_bar,
                "intraday": self._handle_intraday,
                "after_hours": self._handle_after_hours,
                "scan_once": self._handle_scan_once,
            }.get(event.type)
            if handler is not None:
                handler(event)
            else:
                logger.warning("Unknown event type: %s", event.type)
        except Exception as e:
            logger.error("Event handler error for %s: %s", event.type, e)

    def _handle_pre_market(self, event: TriggerEvent) -> None:
        results = self._engine.scan_pre_market(
            date=event.timestamp.strftime("%Y-%m-%d"),
        )
        for sym, sr in results.items():
            self._output.emit(
                OutputEvent(
                    type="scan",
                    symbol=sym,
                    timestamp=sr.timestamp,
                    scan_result=sr,
                )
            )
        self._output.emit(
            OutputEvent(
                type="summary",
                symbol="",
                timestamp="",
                extra={
                    "decisions": {
                        sym: sr.daily_decision
                        for sym, sr in results.items()
                        if sr.daily_decision is not None
                    },
                    "summaries": {sym: sr.daily_summary for sym, sr in results.items()},
                },
            )
        )

    def _handle_bar(self, event: TriggerEvent) -> None:
        if not event.symbol:
            return
        sr = self._engine.scan(
            event.symbol,
            date=event.timestamp.strftime("%Y-%m-%d"),
            time=event.timestamp.strftime("%H:%M"),
            run_minute=True,
            run_daily=True,
        )
        self._output.emit(
            OutputEvent(
                type="scan",
                symbol=event.symbol,
                timestamp=event.timestamp.strftime("%Y-%m-%d %H:%M"),
                scan_result=sr,
            )
        )

    def _handle_intraday(self, event: TriggerEvent) -> None:
        for symbol in self._engine.watchlist:
            sr = self._engine.scan(
                symbol,
                date=event.timestamp.strftime("%Y-%m-%d"),
                time=event.timestamp.strftime("%H:%M"),
                run_minute=True,
                run_daily=True,
            )
            self._output.emit(
                OutputEvent(
                    type="scan",
                    symbol=symbol,
                    timestamp=event.timestamp.strftime("%Y-%m-%d %H:%M"),
                    scan_result=sr,
                )
            )

    @staticmethod
    def _handle_after_hours(event: TriggerEvent) -> None:
        logger.info("After-hours event: no additional processing needed")

    def _handle_scan_once(self, event: TriggerEvent) -> None:
        sr = self._engine.scan(
            event.symbol or "",
            date=event.timestamp.strftime("%Y-%m-%d"),
            run_minute=True,
            run_daily=True,
        )
        self._output.emit(
            OutputEvent(
                type="scan",
                symbol=sr.symbol,
                timestamp=sr.timestamp,
                scan_result=sr,
            )
        )
