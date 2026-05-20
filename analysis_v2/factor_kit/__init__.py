"""factor_kit — 声明式因子规范。

因子作者只需写计算逻辑，取数/并发/落盘由框架自动处理。

Usage:
    from analysis_v2.factor_kit import factor, F

    @factor(
        name="ma_20",
        category="technical",
        inputs=F.ohlcv("close"),
        history=20,
    )
    def ma_20(close):
        return F.group_rolling_mean(close, window=20)

    @factor(
        name="aroon_up_25",
        category="momentum",
        inputs=F.ohlcv("high"),
        history=25,
    )
    def aroon_up_25(high):
        return (25 - F.group_ts_argmax_from_now(high, 25)) / 25 * 100

    @factor(
        name="champ_001",
        category="champion",
        expression="rank(close / sma(close, 20))",
    )
    def _(): ...
"""

from __future__ import annotations

from ._api import F
from ._decorator import factor

__all__ = ["F", "factor"]
