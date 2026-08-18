"""主题共振信号 — 实时检测主题共振事件

ThemeResonanceSignal(SignalBase):
    当该股票所属主题篮子的共振分数 ≥ 0.3 时，输出 buy 信号。
    自动注册到 SignalRegistry。
"""

from __future__ import annotations

import logging

import pandas as pd

from ..core.theme_config import ThemeRegistry
from .base import SignalBase

logger = logging.getLogger(__name__)


class ThemeResonanceSignal(SignalBase):
    """主题共振信号 — 实时检测主题共振"""

    name: str = "theme_resonance"
    signal_type: str = "synergy"
    description: str = "当主题篮子共振分数 ≥ 0.3 时触发买入信号"
    timeframe: str = "daily"
    tags: list[str] = ["synergy", "theme", "breakout", "momentum"]

    def detect(
        self,
        symbol: str,
        end_date: str | None = None,
    ) -> pd.DataFrame:
        """检测该股票所属主题是否处于共振状态

        Returns:
            DataFrame 列: date, type, direction, strength, metadata
            无共振时返回空 DataFrame
        无共振时返回空 DataFrame
        """
        registry = ThemeRegistry()
        # 先检查反向索引，避免触发规则引擎的数据源初始化
        if not registry.has_symbol(symbol):
            return pd.DataFrame()
        themes = registry.resolve_theme(symbol)
        if not themes:
            return pd.DataFrame()

        # 对第一个主题计算共振分数
        theme_name = themes[0]
        basket = registry.get_basket(theme_name)
        if len(basket) < 3:
            return pd.DataFrame()

        try:
            from ..factors.synergy_factor import ThemeResonanceFactor

            factor = ThemeResonanceFactor(
                name="_signal_resonance_check",
                window=5,
                metric="resonance",
            )
            value = factor.compute(symbol, end_date)
            resonance = float(value.iloc[0]) if not value.empty else 0.0
        except Exception:
            logger.debug("Failed to compute resonance for %s", symbol)
            return pd.DataFrame()

        if resonance < 0.3:
            return pd.DataFrame()

        # 获取具体哪些股票触发了突破（用于 metadata）
        firing = []
        try:
            from ..signals.breakthrough import BreakoutSignal

            bs = BreakoutSignal(lookback_days=20, volume_mult=1.5)
            for sym in basket:
                try:
                    res = bs.detect(sym, end_date)
                    if not res.empty and res["direction"].iloc[-1] == "buy":
                        firing.append(sym)
                except Exception:
                    continue
        except Exception:
            pass

        date = end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
        return pd.DataFrame(
            [
                {
                    "date": pd.Timestamp(date),
                    "type": "synergy_resonance",
                    "direction": "buy",
                    "strength": float(resonance),
                    "metadata": {
                        "theme": theme_name,
                        "confirmed_stocks": firing,
                        "basket_size": len(basket),
                        "resonance": resonance,
                    },
                },
            ]
        )
