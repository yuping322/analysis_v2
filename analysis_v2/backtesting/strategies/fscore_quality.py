"""fscore_quality.py — F-Score + Quality 策略类

基于 5 因子（f_score, accrual, grossprofit, debt_to_equity_ratio, current_ratio）
等权 z-score 合成的 long-only 排名策略。

OOS (2024-01 ~ 2025-12, A-share ~5500, 30-hold, 5d rebalance):
    Sharpe=1.060, AnnRet=30.05%, MaxDD=-30.10%
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy


class FScoreQualityStrategy(BaseStrategy):
    name = "fscore_quality"
    version = "1.0.0"
    description = "F-Score + Quality 等权 z-score 合成选股"
    tags = ["quality", "value", "fundamental", "long-only"]

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        self.top_n = config.get("top_n", 30)
        self.rebalance_days = config.get("rebalance_days", 5)
        self.factor_names = config.get(
            "factor_names",
            ["f_score", "accrual", "grossprofit", "debt_to_equity_ratio", "current_ratio"],
        )
        self.reversed = {"accrual", "debt_to_equity_ratio"}
        self._date_count = 0
        self._portfolio: list[str] = []

    def on_start(self, data: pd.DataFrame) -> None:
        self._date_count = 0
        self._portfolio = []

    def on_data(self, data: pd.DataFrame, date: str) -> None:
        self._date_count += 1
        if self._date_count % self.rebalance_days != 0:
            return
        # data: date's cross-section — build z-score composite
        available = []
        for fname in self.factor_names:
            if fname not in data.columns:
                continue
            fv = data[fname].copy()
            if fname in self.reversed:
                fv = -fv
            fv = (fv - fv.mean()) / (fv.std() + 1e-10)
            available.append(fv)
        if len(available) < 2:
            return
        composite = pd.concat(available, axis=1).mean(axis=1)
        top = composite.dropna().sort_values(ascending=False).head(self.top_n)
        self._portfolio = list(top.index)

    def to_config(self) -> dict:
        return {
            "class": self.__class__.__name__,
            "name": self.name,
            "version": self.version,
            "top_n": self.top_n,
            "rebalance_days": self.rebalance_days,
            "factor_names": self.factor_names,
        }


__all__ = ["FScoreQualityStrategy"]
