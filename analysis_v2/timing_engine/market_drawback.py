"""
MarketDrawbackDetector — 市场情绪退潮检测，5 信号复合判断。

Signals:
  S1: 涨停数 < 20 (danger zone)
  S2: 跌停数 > 30 (danger zone)
  S3: 最高连板 < 2  (danger zone)
  S4: 晋级率 < 15%  (danger zone)
  S5: 龙头断板 (leader broken)

判定:
  ANY of S1/S2/S3 → is_drawback = True
  仅 S4/S5       → caution
  全无           → ok
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
LUP_DIR = PROJ / "data_cache" / "market_data" / "limit_up_pool"


@dataclass
class DrawbackResult:
    is_drawback: bool
    triggered_signals: list[str]
    sentiment_score: float  # 0-100, 越高越健康
    recovery_days: int  # 距离上次退潮的天数
    position_cap: float  # 仓位上限 0.0-1.0


class MarketDrawbackDetector:
    """市场情绪退潮检测 — 5 信号复合判断。"""

    def __init__(self, lookback_days: int = 5):
        self.lookback_days = lookback_days

    def check(
        self,
        date_str: str | None = None,
        sentiment_data: dict[str, Any] | None = None,
    ) -> DrawbackResult:
        if date_str is None:
            date_str = str(datetime.now(tz=None).date())

        data = sentiment_data if sentiment_data is not None else self._fetch_data(date_str)
        if data is None:
            return DrawbackResult(
                is_drawback=False,
                triggered_signals=[],
                sentiment_score=50.0,
                recovery_days=0,
                position_cap=1.0,
            )

        triggered: list[str] = []

        # S1: 涨停数 < 20
        zt = data.get("zt_count", 0)
        if zt < 20:
            triggered.append("S1:涨停数<20")

        # S2: 跌停数 > 30
        dt = data.get("dt_count", 0)
        if dt > 30:
            triggered.append("S2:跌停数>30")

        # S3: 最高连板 < 2
        max_lb = data.get("max_lianban", 0)
        if max_lb < 2:
            triggered.append("S3:最高连板<2")

        # S4: 晋级率 < 15%
        advance_rate = data.get("advance_rate", 100.0)
        if advance_rate < 15.0:
            triggered.append(f"S4:晋级率{advance_rate:.1f}%<15%")

        # S5: 龙头断板
        leader_broken = data.get("leader_broken", False)
        if leader_broken:
            triggered.append("S5:龙头断板")

        # 判定: ANY of S1/S2/S3 → drawback
        hard_signals = {"S1:涨停数<20", "S2:跌停数>30", "S3:最高连板<2"}
        triggered_set = set(triggered)
        is_drawback = bool(triggered_set & hard_signals)

        # 情绪得分 0-100
        score = self._calc_score(zt, dt, max_lb, advance_rate)

        # 仓位上限
        if is_drawback:
            cap = 0.0
        elif any(s.startswith(("S4", "S5")) for s in triggered):
            cap = 0.5
        else:
            cap = 1.0

        # recovery_days
        recovery = self._days_since_last_drawback(date_str)

        return DrawbackResult(
            is_drawback=is_drawback,
            triggered_signals=triggered,
            sentiment_score=score,
            recovery_days=recovery,
            position_cap=cap,
        )

    def _fetch_data(self, date_str: str) -> dict[str, Any] | None:
        """获取单日盘面数据。"""
        lup_dir = LUP_DIR / f"date={date_str}"
        if not lup_dir.exists():
            logger.debug("drawback: no limit_up_pool for %s", date_str)
            return None

        try:
            lup = pd.read_parquet(lup_dir / "limit_up.parquet")
            ldn_path = lup_dir / "limit_down.parquet"
            ldn = pd.read_parquet(ldn_path) if ldn_path.exists() else pd.DataFrame()

            zt = len(lup)
            dt = len(ldn)
            max_lb = int(lup["连板数"].max()) if "连板数" in lup.columns else 0
            advance_rate = self._calc_advance_rate(date_str, lup)
            leader_broken = self._check_leader_broken(date_str, lup)
        except Exception as e:
            logger.warning("drawback fetch_data %s failed: %s", date_str, e)
            return None

        return {
            "zt_count": zt,
            "dt_count": dt,
            "max_lianban": max_lb,
            "advance_rate": advance_rate,
            "leader_broken": leader_broken,
        }

    def _calc_advance_rate(self, date_str: str, today_lup: pd.DataFrame) -> float:
        """晋级率: 昨日涨停股今日继续涨停占比。"""
        prev = str(pd.Timestamp(date_str) - timedelta(days=1))[:10]
        prev_dir = LUP_DIR / f"date={prev}"
        if not prev_dir.exists():
            return 100.0
        try:
            prev_lup = pd.read_parquet(prev_dir / "limit_up.parquet")
            if prev_lup.empty:
                return 100.0
            prev_codes = set(prev_lup["代码"].astype(str))
            today_codes = set(today_lup["代码"].astype(str))
            if not prev_codes:
                return 100.0
            progressed = len(prev_codes & today_codes)
            return round(progressed / len(prev_codes) * 100, 2)
        except Exception:
            return 100.0

    def _check_leader_broken(self, date_str: str, today_lup: pd.DataFrame) -> bool:
        """龙头断板: 昨日最高连板股不在今日涨停池中。"""
        prev = str(pd.Timestamp(date_str) - timedelta(days=1))[:10]
        prev_dir = LUP_DIR / f"date={prev}"
        if not prev_dir.exists():
            return False
        try:
            prev_lup = pd.read_parquet(prev_dir / "limit_up.parquet")
            if prev_lup.empty or "连板数" not in prev_lup.columns:
                return False
            max_lb = prev_lup["连板数"].max()
            leaders = set(prev_lup[prev_lup["连板数"] == max_lb]["代码"].astype(str))
            today_codes = set(today_lup["代码"].astype(str))
            return len(leaders - today_codes) > 0
        except Exception:
            return False

    def _calc_score(self, zt: int, dt: int, max_lb: int, adv: float) -> float:
        """综合情绪得分 0-100。"""
        s1 = min(zt / 50.0, 1.0) * 25
        s2 = max(1.0 - dt / 50.0, 0.0) * 25
        s3 = min(max_lb / 7.0, 1.0) * 25
        s4 = min(adv / 50.0, 1.0) * 25
        return round(s1 + s2 + s3 + s4, 1)

    def _days_since_last_drawback(self, date_str: str) -> int:
        """距离上次退潮信号的天数（简化：搜索前 20 天）。"""
        end = pd.Timestamp(date_str)
        for i in range(1, 21):
            d = str((end - timedelta(days=i)).date())[:10]
            data = self._fetch_data(d)
            if data is None:
                continue
            zt, dt, max_lb = data["zt_count"], data["dt_count"], data["max_lianban"]
            if zt < 20 or dt > 30 or max_lb < 2:
                return i
        return 0
