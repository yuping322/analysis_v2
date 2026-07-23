"""ETF 择时因子基类

- ``ETFTimingSymbolFactor``: 个股/ETF/指数级时序，注入 symbol，继承 :class:`FactorBase`
- ``ETFTimingMarketFactor``: 市场级宏观/截面时序，广播到全部 symbol，
  继承 :class:`MacroFactorBase`，``_broadcast_to_all=True``，子类只实现
  ``_compute_macro`` 返回单维时间序列。
"""

from __future__ import annotations

from analysis_v2.factors.base import FactorBase
from analysis_v2.factors.macro_base import MacroFactorBase


class ETFTimingSymbolFactor(FactorBase):
    """ETF 择时 — symbol 级因子基类。"""

    category = "etf_timing"
    cross_sectional = False


class ETFTimingMarketFactor(MacroFactorBase):
    """ETF 择时 — 市场级因子基类。

    子类只需实现 ``_compute_macro``，返回单维时间序列。
    `compute_batch` 自动广播到全部 symbols（继承自 MacroFactorBase）。
    """

    category = "etf_timing"
    _frequency = "daily"
    _publish_lag_days = 0
    _broadcast_to_all = True
    cross_sectional = True
