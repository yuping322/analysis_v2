"""
SentimentGate — 基于涨停家数的市场情绪门控。

在 orchestrator pre_market_scan() 中作为前置过滤器：
情绪过低(zt < 30) 时跳过信号检测，直接返回空仓。

mode: "standard" | "second_board" | "combined"

standard:
  zt >= 50 → 满仓 (1.0)
  zt >= 30 → 正常 (1.0)
  zt <  30 → 空仓 (0.0)

second_board:
  zt >= 20 → 满仓 (1.0)
  zt >= 10 → 半仓 (0.5)
  zt <  10 → 空仓 (0.0)

combined:
  zt >= 30 AND max_lianban >= 3 → confirm
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
LUP_DIR = PROJ / "data_cache" / "market_data" / "limit_up_pool"
DAILY_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"


@dataclass
class SentimentGateResult:
    can_open: bool
    position_ratio: float
    sentiment_level: str  # "high" / "mid" / "low"
    phase: str  # "ice_point" / "drawback" / "startup" / "ferment" / "climax"
    zt_count: int
    dt_count: int
    max_lianban: int
    reasons: list[str] = field(default_factory=list)


class SentimentGate:
    """情绪开关 — 基于涨停家数的市场情绪门控"""

    MODE_CONFIG: ClassVar[dict[str, dict[str, Any]]] = {
        "standard": {
            "high_threshold": 50,
            "mid_threshold": 30,
            "high_ratio": 1.0,
            "mid_ratio": 1.0,
            "low_ratio": 0.0,
        },
        "second_board": {
            "high_threshold": 20,
            "mid_threshold": 10,
            "high_ratio": 1.0,
            "mid_ratio": 0.5,
            "low_ratio": 0.0,
        },
    }

    def __init__(self, mode: str = "standard"):
        if mode not in self.MODE_CONFIG:
            msg = f"Unknown mode: {mode}. Options: {list(self.MODE_CONFIG)}"
            raise ValueError(msg)
        self.mode = mode
        self._config = self.MODE_CONFIG[mode]

    def check(self, date_str: str | None = None) -> SentimentGateResult:
        """返回仓位比例及推理。

        date_str: "YYYY-MM-DD" 格式，None 则用今日。
        """
        data = self.get_sentiment_data(date_str)
        zt = data.get("zt_count", 0)
        dt = data.get("dt_count", 0)
        max_lb = data.get("max_lianban", 0)

        phase = self.classify_phase(zt, dt, max_lb)
        cfg = self._config

        if zt >= cfg["high_threshold"]:
            level = "high"
            ratio = cfg["high_ratio"]
        elif zt >= cfg["mid_threshold"]:
            level = "mid"
            ratio = cfg["mid_ratio"]
        else:
            level = "low"
            ratio = cfg["low_ratio"]

        reasons = [
            f"涨停 {zt}家 (阈值:{cfg['mid_threshold']}) → {level}",
            f"跌停 {dt}家",
            f"最高连板 {max_lb}",
            f"情绪阶段: {phase}",
        ]

        if self.mode == "combined":
            confirmed = zt >= 30 and max_lb >= 3
            reasons.append(f"combined确认: {'通过' if confirmed else '未通过'}")
            ratio = ratio if confirmed else 0.0

        return SentimentGateResult(
            can_open=ratio > 0,
            position_ratio=ratio,
            sentiment_level=level,
            phase=phase,
            zt_count=zt,
            dt_count=dt,
            max_lianban=max_lb,
            reasons=reasons,
        )

    def get_sentiment_data(self, date_str: str | None = None) -> dict[str, int]:
        """从本地 limit_up_pool / stock_daily 获取数据。"""
        if date_str is None:
            date_str = str(datetime.now().date())

        # 优先从 limit_up_pool Parquet 读取
        lup = self._read_limit_up_pool(date_str)
        if lup is not None:
            return lup

        stock = self._read_stock_daily(date_str)
        if stock is not None:
            return stock

        logger.warning("sentiment_gate: no data for %s, returning zeros", date_str)
        return {"zt_count": 0, "dt_count": 0, "max_lianban": 0}

    def _read_limit_up_pool(self, date_str: str) -> dict[str, int] | None:
        lup_dir = LUP_DIR / f"date={date_str}"
        if not lup_dir.exists():
            return None
        try:
            lup = pd.read_parquet(lup_dir / "limit_up.parquet")
            ldn = pd.read_parquet(lup_dir / "limit_down.parquet")
            zt = len(lup)
            dt = len(ldn)
            max_lb = int(lup["连板数"].max()) if "连板数" in lup.columns else 0
        except Exception as e:
            logger.debug("read_limit_up_pool %s failed: %s", date_str, e)
            return None

        return {"zt_count": zt, "dt_count": dt, "max_lianban": max_lb}

    def _read_stock_daily(self, date_str: str) -> dict[str, int] | None:
        """回退：从 stock_daily change_pct 估算涨停数。"""
        con = duckdb.connect()
        try:
            df = con.execute(f"""
                SELECT change_pct
                FROM read_parquet('{DAILY_DIR}/*/data.parquet',
                                  union_by_name=true, hive_partitioning=true)
                WHERE date::DATE = '{date_str}'
                  AND change_pct IS NOT NULL
                  AND pre_close > 0
            """).fetchdf()
        except Exception as e:
            logger.debug("read_stock_daily %s failed: %s", date_str, e)
            return None
        finally:
            con.close()

        if df.empty:
            return None
        zt = int(((df["change_pct"] >= 9.5) & (df["change_pct"] <= 11.0)).sum())
        dt = int(((df["change_pct"] <= -9.5) & (df["change_pct"] >= -11.0)).sum())
        max_lb = 0
        return {"zt_count": zt, "dt_count": dt, "max_lianban": max_lb}

    def classify_phase(self, zt_count: int, dt_count: int, max_lianban: int) -> str:
        """五阶段情绪分类。

        Returns: "ice_point" / "drawback" / "startup" / "ferment" / "climax"
        """
        if zt_count <= 10:
            return "ice_point"
        if dt_count > 30 or max_lianban < 2:
            return "drawback"
        if zt_count > 50:
            return "climax"
        if zt_count > 30:
            return "ferment"
        return "startup"
