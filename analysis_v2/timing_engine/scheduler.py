"""TimeBasedScheduler — 纯时间检查工具，无循环无回调。

不再管理运行生命周期（由 EngineRunner/TimerTrigger 负责），
仅提供盘前/盘中/盘后的时间触发逻辑。
"""

from dataclasses import dataclass
from datetime import datetime, time
from typing import Any, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass
class SchedulerEvent:
    event_type: str
    timestamp: datetime
    description: str = ""


class TimeBasedScheduler:

    def __init__(self, config: Optional[Any] = None):
        from .config import schedule as default_config
        self._config = config or default_config
        self.reset()

    @property
    def config(self):
        return self._config

    def check_trigger(self, now: datetime) -> Optional[SchedulerEvent]:
        """检查当前时间是否触发了盘前/盘中/盘后事件。

        不包含事件回调，由调用方自行处理事件。
        """
        if not self._is_trading_day(now):
            return None

        current_time = now.time()
        current_minutes = self._to_minutes(current_time)
        open_minutes = self._to_minutes(self._parse_time(self._config.market_open_time))
        close_minutes = self._to_minutes(self._parse_time(self._config.market_close_time))
        pre_market_minutes = self._to_minutes(self._parse_time(self._config.pre_market_time))
        after_hours_minutes = self._to_minutes(self._parse_time(self._config.after_hours_time))

        if (self._config.enable_pre_market and not self._pre_market_done
                and current_minutes >= pre_market_minutes and current_minutes < open_minutes):
            self._pre_market_done = True
            return SchedulerEvent("pre_market", now, "盘前扫描")

        if (self._config.enable_after_hours and not self._after_hours_done
                and current_minutes >= after_hours_minutes):
            self._after_hours_done = True
            return SchedulerEvent("after_hours", now, "盘后汇总")

        if self._config.enable_intraday and open_minutes <= current_minutes < close_minutes:
            if self._last_intraday is None:
                self._last_intraday = now
                return SchedulerEvent("intraday", now, "开盘首次扫描")
            elapsed = (now - self._last_intraday).total_seconds()
            if elapsed >= self._config.intraday_interval_minutes * 60:
                self._last_intraday = now
                return SchedulerEvent("intraday", now, "盘中扫描")

        return None

    def reset(self) -> None:
        self._pre_market_done = False
        self._after_hours_done = False
        self._last_intraday: Optional[datetime] = None

    def _is_trading_day(self, dt: datetime) -> bool:
        return dt.weekday() < 5

    def _to_minutes(self, t: time) -> int:
        return t.hour * 60 + t.minute

    @staticmethod
    def _parse_time(time_str: str) -> time:
        try:
            parts = time_str.strip().split(":")
            return time(int(parts[0]), int(parts[1]))
        except (ValueError, IndexError):
            logger.warning("Invalid time format: %s, using 09:30", time_str)
            return time(9, 30)
