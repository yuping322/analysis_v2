"""
情绪扩展因子 — sent_* 前缀，来自 evaluate_defense_alpha_theme.py add_sentiment_composite

桥接: defense_sentiment.py 已实现 defense_* 前缀，本模块补充 sent_* 前缀及额外因子:
    - sent_vol_ratio: 个股 vol 与市场 vol 的比值
    - sent_adv_ratio: 涨跌比
    - sent_adv_ma5: 5日涨跌比移动平均
    - sent_limit_proximity: 涨停接近度
    - sent_composite: 综合情绪指数

依赖: defense_sentiment 模块中的基础因子
"""

from __future__ import annotations

import logging

import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


# ── Panel-level batch computation ────────────────────────


def compute_sentiment_ext_panels(
    input_panels: dict[str, pd.DataFrame],
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """Sentiment 扩展面板 — 返回 input_panels 中所有 sent_* 面板。

    与 evaluate_defense_alpha_theme.add_sentiment_composite 匹配。
    compute_sentiment_panels 已产出 defense_* + sent_* 全部面板，
    此函数纯粹作为 sent_* 面板的只读包装存在。
    """
    return {k: v for k, v in input_panels.items() if k.startswith("sent_")}


# ── 1. sent_vol_ratio ─────────────────────────────────────────


@FactorRegistry.register("sent_vol_ratio", aliases=["SENT_VOL_RATIO"])
class SentVolRatioFactor(FactorBase):
    """个股波动率 vs 市场平均波动率的比值。"""

    name = "sent_vol_ratio"
    category = "defense_sentiment"
    description = "情绪 — 个股波动率与市场波动率比值"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # No market-wide data in single-stock mode, return NaN series
        logger.debug(
            f"sent_vol_ratio requires cross-sectional data; {symbol} returns NaN"
        )
        return pd.Series(
            dtype=float,
            index=_trim_result(df["close"].pct_change().rolling(20).std(), count).index,
        )


# ── 2. sent_adv_ratio ─────────────────────────────────────────


@FactorRegistry.register("sent_adv_ratio", aliases=["SENT_ADV_RATIO"])
class SentAdvRatioFactor(FactorBase):
    """市场涨跌比 — 当日上涨股票占比。

    注: 单只股票模式无法计算，返回 NaN。
        使用 compute_batch() 获取全市场涨跌比。
    """

    name = "sent_adv_ratio"
    category = "defense_sentiment"
    description = "情绪 — 市场涨跌比"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        logger.debug(
            f"sent_adv_ratio requires cross-sectional data; {symbol} returns NaN"
        )
        return pd.Series(
            dtype=float, index=_trim_result(df["close"].pct_change(), count).index
        )


# ── 3. sent_adv_ma5 ─────────────────────────────────────────


@FactorRegistry.register("sent_adv_ma5", aliases=["SENT_ADV_MA5"])
class SentAdvMa5Factor(FactorBase):
    """5日涨跌比移动平均。"""

    name = "sent_adv_ma5"
    category = "defense_sentiment"
    description = "情绪 — 5日涨跌比移动平均"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return SentAdvRatioFactor(name=self.name, data_source=self.data_source).compute(
            symbol, end_date=end_date, **kwargs
        )


# ── 4. sent_limit_proximity ────────────────────────────────


@FactorRegistry.register("sent_limit_proximity", aliases=["SENT_LIMIT_PROXIMITY"])
class SentLimitProximityFactor(FactorBase):
    """涨停接近度: 0.1 - |pct_change|，越接近涨停值越小。"""

    name = "sent_limit_proximity"
    category = "defense_sentiment"
    description = "情绪 — 涨停接近度"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ret = df["close"].pct_change(fill_method=None).abs()
        result = 0.1 - ret
        return _trim_result(result, count)


# ── 5. sent_composite ──────────────────────────────────────


@FactorRegistry.register("sent_composite", aliases=["SENT_COMPOSITE"])
class SentCompositeFactor(FactorBase):
    """综合情绪指数 — 等权 z-score 合成所有 sent_* 因子。

    注: 单只股票无法获取全市场数据，推荐使用 compute_batch()。
    """

    name = "sent_composite"
    category = "defense_sentiment"
    description = "综合情绪指数"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        # Only limit_proximity available in single-stock mode
        ret = df["close"].pct_change(fill_method=None).abs()
        limit_prox = 0.1 - ret
        result = limit_prox.rolling(120, min_periods=20).rank(pct=True)
        return _trim_result(result, count)
