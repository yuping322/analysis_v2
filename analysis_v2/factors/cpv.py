"""
Price-Volume Correlation (CPV) 高频价量相关性因子

基于华泰证券研报《高频价量相关性，意想不到的选股因子》复现。

核心思想：计算股价与成交量的滚动相关系数。当价量相关性降低或转负时，
意味着价格与成交量走势出现分歧（信息非效率），这类股票后续倾向于修复。

Reference:
- 华泰证券《高频价量相关性，意想不到的选股因子》
- Hugo2046 聚宽社区实现
"""

from __future__ import annotations

import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


class BasePVCorrFactor(FactorBase):
    """价量相关性基类 — 共享 rolling correlation 计算逻辑。"""

    corr_window: int = 10
    use_returns: bool = False
    min_history: int = 15
    error_policy: str = "tolerant"

    def _compute_pv_corr(self, close: pd.Series, volume: pd.Series) -> pd.Series:
        """Compute rolling close-volume correlation.

        If use_returns=True, compute correlation of returns instead of levels.
        """
        if self.use_returns:
            p_ret = close.pct_change()
            v_ret = volume.pct_change()
            return p_ret.rolling(self.corr_window, min_periods=self.corr_window).corr(
                v_ret
            )
        return close.rolling(self.corr_window, min_periods=self.corr_window).corr(
            volume
        )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = max(count + self.corr_window + 10, 260)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "volume"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        corr = self._compute_pv_corr(close, volume)
        # Trim to requested count
        if count is not None and len(corr) > count:
            corr = corr.iloc[-count:]
        return corr

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        cols: dict[str, pd.Series] = {}
        for sym in symbols:
            try:
                s = self.compute(sym, end_date=end_date, **kwargs)
                if not s.empty:
                    cols[sym] = s
            except Exception as exc:
                logger.debug("%s %s: %s", self.name, sym, exc)
                continue
        if not cols:
            return pd.DataFrame()
        df = pd.DataFrame(cols)
        if start_date:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        return df


@FactorRegistry.register(
    "pv_corr_5d",
    aliases=["PV_CORR_5D", "价量相关5日"],
)
class PVCorr5dFactor(BasePVCorrFactor):
    """5 日滚动价量相关系数（level-level）。

    计算过去 5 个交易日收盘价与成交量的 Pearson 相关系数。
    值越低表示价量背离越严重，潜在反转机会越大。
    """

    name = "pv_corr_5d"
    corr_window = 5
    category = "price_volume"
    description = "5日滚动价量相关系数"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：rolling(5).corr(close, volume)\n"
        "经济含义：衡量过去5天价格与成交量在时序上的同步程度。\n"
        "低值=价量背离=信息非效率。\n"
        "符号处理：[-1, 1]，越低越好\n"
        "使用场景：与 CPV 复合因子配合使用\n"
    )


@FactorRegistry.register(
    "pv_corr_10d",
    aliases=["PV_CORR_10D", "价量相关10日"],
)
class PVCorr10dFactor(BasePVCorrFactor):
    """10 日滚动价量相关系数（level-level）。

    计算过去 10 个交易日收盘价与成交量的 Pearson 相关系数。
    是华泰 CPV 因子的核心组件。
    """

    name = "pv_corr_10d"
    corr_window = 10
    category = "price_volume"
    description = "10日滚动价量相关系数"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：rolling(10).corr(close, volume)\n"
        "经济含义：与 pv_corr_5d 类似，但窗口更长，对短期噪音更不敏感。\n"
        "符号处理：[-1, 1]，越低越好\n"
        "缺失处理：数据不足 10 个交易日返回空\n"
        "使用场景：华泰研报核心因子，低分位股票未来超额收益显著\n"
    )


@FactorRegistry.register(
    "pv_corr_ret_20d",
    aliases=["PV_CORR_RET_20D", "价量收益率相关20日"],
)
class PVCorrRet20dFactor(BasePVCorrFactor):
    """20 日滚动价量收益率相关系数（return-return）。

    计算过去 20 个交易日价格收益率与成交量变化率的相关系数。
    比 level-level 版本更关注"增量信息"的同步性。
    """

    name = "pv_corr_ret_20d"
    corr_window = 20
    use_returns = True
    category = "price_volume"
    description = "20日滚动价量收益率相关系数"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：rolling(20).corr(close.pct_change(), volume.pct_change())\n"
        "经济含义：衡量价格变化幅度与成交量变化幅度的同步程度。"
        "当价格涨但成交量不配合（低相关）= 上涨不可持续。\n"
        "符号处理：[-1, 1]\n"
        "缺失处理：数据不足 20 个交易日返回空\n"
    )
    min_history = 30


@FactorRegistry.register(
    "pv_corr_trend",
    aliases=["PV_CORR_TREND", "价量相关趋势"],
)
class PVCorrTrendFactor(BasePVCorrFactor):
    """价量相关系数趋势因子。

    计算当前 10 日价量相关系数与 20 日前的差值。
    正趋势 = 价量关系正在恢复（同步性增强）
    负趋势 = 价量关系正在恶化（背离加深）
    """

    name = "pv_corr_trend"
    corr_window = 10
    category = "price_volume"
    description = "价量相关系数趋势（当前 - 20日前）"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：rolling(10).corr(close, volume) 的 20 日差分\n"
        "经济含义：价量同步性正在改善还是恶化。"
        "负趋势表示背离正在加剧。\n"
        "符号处理：负值 = 趋势向下，可能预示反转机会\n"
    )
    min_history = 30

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        corr = super().compute(symbol, end_date=end_date, **kwargs)
        if corr.empty:
            return pd.Series(dtype=float)
        trend = corr - corr.shift(20)
        return trend.dropna()


@FactorRegistry.register(
    "cpv_composite",
    aliases=["CPV", "CPV_COMPOSITE", "高频价量复合"],
)
class CPVCompositeFactor(BasePVCorrFactor):
    """CPV 复合因子 — 高频价量相关性综合得分。

    综合多个窗口的价量相关性信号，取均值作为复合得分。
    - pv_corr_5d: 短期价量同步性
    - pv_corr_10d: 中期价量同步性
    - pv_corr_ret_20d: 收益率同步性

    复合得分越低，价量背离越严重，潜在反转机会越大。
    这是华泰研报"高频价量相关性"因子的核心输出。
    """

    name = "cpv_composite"
    corr_window = 10
    category = "price_volume"
    description = "CPV复合因子（价量相关性综合得分）"
    detail = (
        "数据来源：get_stock_daily(close, volume)\n"
        "构造/计算方法：计算 5d/10d level 相关和 20d return 相关，取均值\n"
        "经济含义：综合衡量价格与成交量的多窗口同步性。"
        "复合得分越低=价量背离越严重=未来修复概率越大。\n"
        "符号处理：原始复合得分（越负越好）\n"
        "缺失处理：任意窗口数据不足时跳过该窗口\n"
    )
    min_history = 30

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=260, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        required = {"close", "volume"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        # Three components
        corr_5d = close.rolling(5, min_periods=5).corr(volume)
        corr_10d = close.rolling(10, min_periods=10).corr(volume)
        p_ret = close.pct_change()
        v_ret = volume.pct_change()
        corr_ret_20d = p_ret.rolling(20, min_periods=20).corr(v_ret)

        # Composite = mean of available components
        composite = pd.concat([corr_5d, corr_10d, corr_ret_20d], axis=1).mean(axis=1)

        # Trim to requested count
        count = kwargs.get("count", 250)
        if count is not None and len(composite) > count:
            composite = composite.iloc[-count:]
        return composite

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        # Falls back to BasePVCorrFactor.compute_batch which loops over symbols
        return super().compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            _ctx=_ctx,
            **kwargs,
        )


__all__ = [
    "CPVCompositeFactor",
    "PVCorr5dFactor",
    "PVCorr10dFactor",
    "PVCorrRet20dFactor",
    "PVCorrTrendFactor",
]
