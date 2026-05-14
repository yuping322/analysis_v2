"""
Layer 3: 资产宏观暴露因子

衡量指数/行业/ETF 对宏观变量变化的敏感度（滚动 beta）。
每个因子对不同的 symbol 返回不同的 beta 值。

目标 symbol 可以是：
  - 宽基指数（000300.SH, 000905.SH 等）
  - 申万行业名称（"银行", "电子" 等）
  - ETF 代码（510050.SH 等）
  - 个股代码（000001.SZ 等）

计算方式：60 日（默认）滚动回归
  Beta = Cov(r_asset, Delta_macro) / Var(Delta_macro)
"""

from __future__ import annotations

import logging
from abc import abstractmethod

import pandas as pd

from .base import FactorRegistry
from .macro_base import MacroFactorBase

logger = logging.getLogger(__name__)


def _read_col(df: pd.DataFrame, col: str) -> pd.Series:
    """从 DataFrame 提取列，兼容宽格式（schema列名）和窄格式（date/indicator/value）"""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    if col in df.columns:
        if "date" in df.columns:
            return df.set_index("date")[col].sort_index()
        return df[col].sort_index()
    if "indicator" in df.columns and "value" in df.columns:
        return df.set_index("date")["value"].sort_index()
    logger.warning("Cannot find column '%s' in %s", col, list(df.columns))
    return pd.Series(dtype=float)


class MacroSensitivityBase(MacroFactorBase):
    """宏观敏感度因子基类（Layer 3）

    对每个 symbol 独立计算滚动 beta。
    symbol 可以是：指数代码 / 行业名称 / ETF代码 / 个股代码
    """

    _frequency = "daily"
    _broadcast_to_all = False

    def _compute_macro(self, end_date: str | None = None, **kwargs) -> pd.Series:
        """Sensitivity 基类不直接使用 _compute_macro，而是 override compute"""
        return pd.Series(dtype=float)

    @abstractmethod
    def _get_macro_series(self, end_date: str | None = None, **kwargs) -> pd.Series:
        """返回宏观变量时间序列（日频）"""

    @abstractmethod
    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """返回标的的收盘价时间序列"""

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        window = kwargs.get("window", 60)
        macro = self._get_macro_series(end_date=end_date, **kwargs)
        if macro.empty:
            return pd.Series(dtype=float)
        price = self._get_price_series(symbol, end_date=end_date, **kwargs)
        if price.empty:
            return pd.Series(dtype=float)
        asset_ret = price.pct_change(fill_method=None)

        df = pd.DataFrame({"asset": asset_ret, "macro": macro}).dropna()
        if len(df) < window:
            return pd.Series(dtype=float)

        cov = df["asset"].rolling(window).cov(df["macro"])
        var = df["macro"].rolling(window).var()
        beta = cov / var

        if end_date:
            beta = beta[beta.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count:
            beta = beta.tail(count)
        return beta

    def _get_daily_price(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        """通过数据源获取日频收盘价，自动判断 symbol 类型"""
        count = kwargs.get("count")
        fetch_count = max(count + 50, 500) if count else 500

        # 1. 先试个股（最常见，且 SessionDataSource 已缓存，即便不是个股也很快）

        try:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=fetch_count
            )
            if df is not None and not df.empty and "close" in df.columns:
                return df["close"]
        except Exception:  # noqa: BLE001
            logger.debug("get_daily_price: stock failed for %s", symbol)

        # 2. 试指数
        try:
            df = self.data_source.get_index_daily(
                symbol, end_date=end_date, count=fetch_count
            )
            if df is not None and not df.empty and "close" in df.columns:
                return df["close"]
        except Exception:  # noqa: BLE001
            logger.debug("get_daily_price: index failed for %s", symbol)

        # 3. 试 ETF
        try:
            df = self.data_source.get_etf_hist(symbol, end_date=end_date)
            if df is not None and not df.empty and "close" in df.columns:
                return df["close"]
        except Exception:  # noqa: BLE001
            logger.debug("get_daily_price: etf failed for %s", symbol)

        logger.debug(
            "get_daily_price: no data for symbol=%s, tried index/stock/etf", symbol
        )
        return pd.Series(dtype=float)


# =========================================================================
# 具体敏感度因子
# =========================================================================


class RateBetaFactor(MacroSensitivityBase):
    """利率敏感度因子：资产收益率对 10Y 国债收益率变化的敏感度"""

    name = "rate_beta"
    description = "资产收益率对 10Y 国债收益率变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_bond_yield（10Y 国债收益率）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_Yield) / Var(Delta_Yield)\n"
        "经济含义：衡量资产对利率变化的敏感度。银行/保险通常为正 beta，科技为负。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于跨资产的利率风险暴露分析。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_bond_yield()
        series = _read_col(df, "yield_10y")
        if series.empty:
            return pd.Series(dtype=float)
        return series.diff()

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register(
    "rate_beta", RateBetaFactor, aliases=["利率敏感度", "rate_beta"]
)


class GoldBetaFactor(MacroSensitivityBase):
    """黄金敏感度因子：资产收益率对金价变化的敏感度"""

    name = "gold_beta"
    description = "资产收益率对黄金价格变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_gold_price（黄金价格）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_gold) / Var(Delta_gold)\n"
        "经济含义：衡量资产与黄金的联动性。正值=与黄金同向波动（避险资产）。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的避险/风险属性。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_gold_price()
        if df.empty or "gold_change_pct" not in df.columns:
            return pd.Series(dtype=float)
        return df.set_index("date")["gold_change_pct"].sort_index()

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register(
    "gold_beta", GoldBetaFactor, aliases=["黄金敏感度", "gold_beta"]
)


class OilBetaFactor(MacroSensitivityBase):
    """原油敏感度因子：资产收益率对油价变化的敏感度"""

    name = "oil_beta"
    description = "资产收益率对原油价格变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_crude_oil（原油价格）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_oil) / Var(Delta_oil)\n"
        "经济含义：衡量资产与原油价格的联动性。能源/化工通常为正，航空为负。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的能源价格暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_crude_oil()
        if df.empty or "crude_oil_change_pct" not in df.columns:
            return pd.Series(dtype=float)
        return df.set_index("date")["crude_oil_change_pct"].sort_index()

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register("oil_beta", OilBetaFactor, aliases=["原油敏感度", "oil_beta"])


class FxBetaFactor(MacroSensitivityBase):
    """汇率敏感度因子：资产收益率对 USD/CNY 汇率变化的敏感度"""

    name = "fx_beta"
    description = "资产收益率对 USD/CNY 汇率变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_currency_exchange_rate（USD/CNY）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_FX) / Var(Delta_FX)\n"
        "经济含义：衡量资产对人民币汇率变化的敏感度。出口企业为正，航空/进口为负。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的汇率风险暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_currency_exchange_rate()
        if df.empty or "usd_cny" not in df.columns:
            return pd.Series(dtype=float)
        return df.set_index("date")["usd_cny"].sort_index().diff()

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register("fx_beta", FxBetaFactor, aliases=["汇率敏感度", "fx_beta"])


class LiquidityBetaFactor(MacroSensitivityBase):
    """流动性敏感度因子：资产收益率对 Shibor 隔夜变化的敏感度"""

    name = "liquidity_beta"
    description = "资产收益率对 Shibor 隔夜利率变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_shibor_rate（Shibor隔夜）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_Shibor) / Var(Delta_Shibor)\n"
        "经济含义：衡量资产对短期资金成本变化的敏感度。高杠杆行业通常负值更大。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的流动性风险暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_shibor_rate()
        series = _read_col(df, "shibor_overnight")
        return series

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register(
    "gold_beta", GoldBetaFactor, aliases=["黄金敏感度", "gold_beta"]
)


class OilBetaFactor(MacroSensitivityBase):
    """原油敏感度因子：资产收益率对油价变化的敏感度"""

    name = "oil_beta"
    description = "资产收益率对原油价格变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_crude_oil（原油价格）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_oil) / Var(Delta_oil)\n"
        "经济含义：衡量资产与原油价格的联动性。能源/化工通常为正，航空为负。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的能源价格暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_crude_oil()
        series = _read_col(df, "crude_oil_change_pct")
        return series

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register("oil_beta", OilBetaFactor, aliases=["原油敏感度", "oil_beta"])


class FxBetaFactor(MacroSensitivityBase):
    """汇率敏感度因子：资产收益率对 USD/CNY 汇率变化的敏感度"""

    name = "fx_beta"
    description = "资产收益率对 USD/CNY 汇率变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_currency_exchange_rate（USD/CNY）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_FX) / Var(Delta_FX)\n"
        "经济含义：衡量资产对人民币汇率变化的敏感度。出口企业为正，航空/进口为负。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的汇率风险暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_currency_exchange_rate()
        series = _read_col(df, "usd_cny")
        return series.diff() if not series.empty else series

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register("fx_beta", FxBetaFactor, aliases=["汇率敏感度", "fx_beta"])


class LiquidityBetaFactor(MacroSensitivityBase):
    """流动性敏感度因子：资产收益率对 Shibor 隔夜变化的敏感度"""

    name = "liquidity_beta"
    description = "资产收益率对 Shibor 隔夜利率变化的 60 日滚动 beta"
    detail = (
        "数据来源：get_index_daily（指数日线close），get_shibor_rate（Shibor隔夜）\n"
        "构造/计算方法：60日滚动回归 Beta = Cov(r, Delta_Shibor) / Var(Delta_Shibor)\n"
        "经济含义：衡量资产对短期资金成本变化的敏感度。高杠杆行业通常负值更大。\n"
        "缺失处理：数据不足 60 日时返回空 Series\n"
        "使用场景/局限：用于识别资产的流动性风险暴露。"
    )

    def _get_macro_series(self, end_date=None, **kwargs) -> pd.Series:  # noqa: ARG002
        df = self.data_source.get_shibor_rate()
        series = _read_col(df, "shibor_overnight")
        return series.diff() if not series.empty else series

    def _get_price_series(
        self, symbol: str, end_date: str | None = None, **kwargs
    ) -> pd.Series:
        return self._get_daily_price(symbol, end_date=end_date, **kwargs)


FactorRegistry.register(
    "liquidity_beta",
    LiquidityBetaFactor,
    aliases=["流动性敏感度", "liquidity_beta"],
)
