"""
情绪周期状态机 — 基于涨停板活动的市场情绪状态检测

根据每日涨停数、溢价率等指标将市场分为四个情绪状态：
  ICE (冰点)     → ≤10 涨停
  WARMING (回暖) → 11-30 涨停, 溢价率>0
  HEAT (高潮)    → >30 涨停, 溢价率>0
  COOLING (退潮) → 溢价率<0 (成交量高但赚钱效应差)

使用方法:
    from analysis_v2.timing_engine.limit_regime import LimitRegimeDetector
    detector = LimitRegimeDetector()
    daily = detector.build_regime_machine()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core import FactorCache

logger = logging.getLogger(__name__)


class LimitRegime(Enum):
    ICE = "ICE"
    WARMING = "WARMING"
    HEAT = "HEAT"
    COOLING = "COOLING"

    @property
    def cn_name(self) -> str:
        return {"ICE": "冰点", "WARMING": "回暖", "HEAT": "高潮", "COOLING": "退潮"}[
            self.value
        ]


@dataclass
class RegimeResult:
    date: date
    regime: LimitRegime
    limit_up_count: int
    prem_rate: float
    prem_accel: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "date": str(self.date),
            "regime": self.regime.value,
            "limit_up_count": self.limit_up_count,
            "prem_rate": round(self.prem_rate, 4),
            "prem_accel": round(self.prem_accel, 4),
        }


class LimitRegimeDetector:
    """情绪周期状态机检测器"""

    def __init__(
        self,
        ice_threshold: int = 10,
        heat_threshold: int = 30,
        stock_daily_path: Path | None = None,
    ):
        self.ice_threshold = ice_threshold
        self.heat_threshold = heat_threshold
        # 保留以兼容旧调用方；当前实现走 FactorCache，不直接消费路径
        self.stock_daily_path = stock_daily_path

    def _is_limit_up(self, change_pct: float) -> bool:
        return (9.5 <= change_pct <= 11.0) or (19.5 <= change_pct <= 21.0)

    def load_stock_daily(
        self,
        start_date: str = "2015-01-01",
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """通过 FactorCache 加载每日 change_pct + pre_close 面板。

        Returns:
            DataFrame with columns [date, symbol, change_pct]
        """
        from datetime import datetime

        end = end_date or datetime.now().strftime("%Y-%m-%d")
        panels = FactorCache().load_market_panel(
            start_date, end, columns=["change_pct", "pre_close"]
        )
        change_pct = panels.get("change_pct")
        pre_close = panels.get("pre_close")
        if change_pct is None or pre_close is None or change_pct.empty:
            return pd.DataFrame(columns=["date", "symbol", "change_pct"])

        long_cp = change_pct.stack().rename("change_pct").reset_index()
        long_pc = pre_close.stack().rename("pre_close").reset_index()
        merged = long_cp.merge(long_pc, on=["date", "symbol"], how="inner")
        merged = merged[merged["change_pct"].notna() & (merged["pre_close"] > 0)]
        merged["date"] = pd.to_datetime(merged["date"])
        return merged[["date", "symbol", "change_pct"]].sort_values(["date", "symbol"])

    def build_regime_machine(self, sd: pd.DataFrame | None = None) -> pd.DataFrame:
        """从 stock_daily 计算每日情绪状态。"""
        if sd is None:
            sd = self.load_stock_daily()

        sd["is_limit_up"] = sd["change_pct"].apply(self._is_limit_up)

        daily = (
            sd.groupby("date")
            .agg(
                limit_up_count=("is_limit_up", "sum"),
                total_traded=("symbol", "count"),
            )
            .reset_index()
        )
        daily["limit_up_ratio"] = daily["limit_up_count"] / daily["total_traded"]

        # 溢价率: 昨日涨停股今天的平均 change_pct
        sd_sorted = sd.sort_values(["symbol", "date"])
        sd_sorted["prev_limit_up"] = sd_sorted.groupby("symbol")["is_limit_up"].shift(1)
        prem = (
            sd_sorted[sd_sorted["prev_limit_up"] == True]
            .groupby("date")
            .agg(
                prem_rate=("change_pct", "mean"),
            )
            .reset_index()
        )

        daily = daily.merge(prem, on="date", how="left")
        daily["prem_rate"] = daily["prem_rate"].fillna(0.0)
        daily["prem_accel"] = daily["prem_rate"].diff().fillna(0.0)

        # Regime 分类
        conditions = [
            daily["limit_up_count"] <= self.ice_threshold,
            (daily["limit_up_count"] > self.heat_threshold) & (daily["prem_rate"] > 0),
            daily["prem_rate"] <= 0,
        ]
        choices = [LimitRegime.ICE, LimitRegime.HEAT, LimitRegime.COOLING]
        daily["regime"] = np.select(conditions, choices, default=LimitRegime.WARMING)
        daily["regime_next"] = daily["regime"].shift(-1)

        logger.info(
            "Regime: ICE=%d WARMING=%d HEAT=%d COOLING=%d",
            (daily["regime"] == LimitRegime.ICE).sum(),
            (daily["regime"] == LimitRegime.WARMING).sum(),
            (daily["regime"] == LimitRegime.HEAT).sum(),
            (daily["regime"] == LimitRegime.COOLING).sum(),
        )
        return daily

    @staticmethod
    def transition_matrix(daily: pd.DataFrame) -> dict[str, dict[str, float]]:
        d = daily.sort_values("date").copy()
        d["regime_prev"] = d["regime"].shift(1)
        states = ["ICE", "WARMING", "HEAT", "COOLING"]
        matrix = {}
        for s_from in states:
            sub = d[d["regime_prev"] == s_from]
            total = len(sub)
            matrix[s_from] = {"n": total}
            for s_to in states:
                cnt = len(sub[sub["regime"] == s_to])
        matrix[s_from][s_to] = round(cnt / total, 3) if total > 0 else 0
        return matrix
