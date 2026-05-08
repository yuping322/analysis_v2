"""
Barra风格因子模块 (CNE5/CNE6)

实现：
- beta                      CAPM贝塔（指数加权，半衰期63，窗口252）
- momentum                  动量因子（Barra风格：滞后21日，504日窗口，半衰期126）
- residual_volatility       残差波动率（0.74*daily_std + 0.16*cumulative_range + 0.10*historical_sigma）
- liquidity_barra           流动性因子（0.35*月换手对数 + 0.35*季换手对数 + 0.30*年换手对数）
- earnings_yield            盈利收益率（净利润 / 市值）
- book_to_price             账面市值比（净资产 / 市值）
- size                      规模因子（ln(市值)）
- non_linear_size           非线性市值（正交化市值立方，匹配商业参考数据）
- profitability             盈利能力因子（Barra CNE6：营业利润/净资产）
- growth                    成长因子（Barra CNE6：营收增长率）
- leverage                  杠杆因子（Barra CNE6：总负债/总资产）

数据通过 AbstractDataSource 抽象接口获取。
"""

from __future__ import annotations

from typing import Optional, List
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _get_col(df: pd.DataFrame, candidates: list[str]):
    """从 DataFrame 中按候选列名查找并返回 Series。"""
    if df is None or df.empty:
        return None
    for col in candidates:
        if col in df.columns:
            series = df[col].astype(float)
            if series.notna().sum() > 0:
                return series
    return None


def _calc_yoy_growth_quarter_aware(series: pd.Series) -> pd.Series:
    """Calculate YOY growth with quarter-aware alignment using vectorized groupby."""
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    df = series.to_frame(name="value")
    df["quarter"] = df.index.quarter
    prev_value = df.groupby("quarter")["value"].shift(1)
    return safe_divide(series - prev_value, prev_value.abs())


# =====================================================================
# Beta因子
# =====================================================================


@FactorRegistry.register("beta", aliases=["beta", "Beta", "贝塔"])
class BetaFactor(FactorBase):
    """CAPM Beta因子，使用指数加权协方差/方差，半衰期63日，窗口252日。"""

    name = "beta"
    category = "barra"
    description = "CAPM贝塔（指数加权，半衰期63，窗口252）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 252,
        halflife: int = 63,
        index_code: str = "000300.SH",
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window if count else window + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        stock_returns = close.pct_change(fill_method=None)

        index_df = self.data_source.get_index_daily(
            index_code, end_date=end_date, count=need_count
        )
        if index_df.empty or "close" not in index_df.columns:
            return pd.Series(dtype=float)

        market_returns = index_df["close"].astype(float).pct_change(fill_method=None)

        common_idx = stock_returns.index.intersection(market_returns.index)
        if len(common_idx) < window:
            return pd.Series(dtype=float)

        stock_returns = stock_returns.loc[common_idx]
        market_returns = market_returns.loc[common_idx]

        covariance = (stock_returns * market_returns).ewm(halflife=halflife).mean()
        market_variance = (market_returns**2).ewm(halflife=halflife).mean()

        beta = safe_divide(covariance, market_variance)

        # EWMA values are valid from the start; no need to trim

        if count is not None and count > 0:
            beta = beta.tail(count)

        return beta


@FactorRegistry.register("raw_beta", aliases=["RAW_BETA", "raw_beta"])
class RawBetaFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252, 对标商业源 raw_beta"""

    name = "raw_beta"
    category = "risk"
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减, 对标商业源raw_beta)"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        index_code: str = "000300.SH",
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count", 1)
        need_count = max(504, count + 252 + 20)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df is None or df.empty or len(df) < 252:
            return pd.Series(dtype=float)

        stock_ret = df["close"].astype(float).pct_change(fill_method=None)

        index_df = self.data_source.get_index_daily(
            index_code, end_date=end_date, count=need_count
        )
        if index_df.empty or "close" not in index_df.columns:
            return pd.Series(dtype=float)

        market_ret = index_df["close"].astype(float).pct_change(fill_method=None)

        common_idx = stock_ret.index.intersection(market_ret.index)
        if len(common_idx) < 252:
            return pd.Series(dtype=float)

        stock_ret = stock_ret.loc[common_idx]
        market_ret = market_ret.loc[common_idx]

        rolling_cov = stock_ret.rolling(252, min_periods=20).cov(market_ret)
        rolling_var = market_ret.rolling(252, min_periods=20).var().replace(0, np.nan)
        raw_beta = safe_divide(rolling_cov, rolling_var)

        if count and count > 0:
            raw_beta = raw_beta.tail(count)

        return raw_beta


# =====================================================================
# 动量因子（Barra风格）
# =====================================================================


@FactorRegistry.register("momentum", aliases=["momentum", "Momentum", "动量"])
class MomentumFactor(FactorBase):
    """Barra动量因子：滞后21日的过去504日对数收益率指数加权平均，半衰期126日。"""

    name = "momentum"
    category = "barra"
    description = "动量因子（Barra风格：滞后21日，504日窗口，半衰期126）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 504,
        lag: int = 21,
        halflife: int = 126,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window + lag if count else window + lag + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        log_returns = np.log(safe_divide(close, close.shift(1)))
        lagged = log_returns.shift(lag)

        momentum = lagged.ewm(halflife=halflife).mean()

        # Only trim if we have enough data
        if len(momentum) > window + lag - 1:
            momentum = momentum.iloc[window + lag - 1 :]

        if count is not None and count > 0:
            momentum = momentum.tail(count)

        return momentum


# =====================================================================
# 残差波动率因子
# =====================================================================


@FactorRegistry.register(
    "residual_volatility", aliases=["residual_volatility", "残差波动率"]
)
class ResidualVolatilityFactor(FactorBase):
    """残差波动率：0.74*daily_std + 0.16*cumulative_range + 0.10*historical_sigma。"""

    name = "residual_volatility"
    category = "barra"
    description = "残差波动率（0.74*日波动率 + 0.16*累积区间 + 0.10*历史波动率）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 252,
        index_code: str = "000300.SH",
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window if count else window + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required_cols = {"close", "high", "low"}
        if not required_cols.issubset(set(df.columns)):
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        returns = close.pct_change(fill_method=None)

        index_df = self.data_source.get_index_daily(
            index_code, end_date=end_date, count=need_count
        )
        if index_df.empty or "close" not in index_df.columns:
            return pd.Series(dtype=float)

        market_returns = index_df["close"].astype(float).pct_change(fill_method=None)

        common_idx = returns.index.intersection(market_returns.index)
        if len(common_idx) < window:
            return pd.Series(dtype=float)

        returns = returns.loc[common_idx]
        market_returns = market_returns.loc[common_idx]
        close_aligned = close.loc[common_idx]
        high_aligned = high.loc[common_idx]
        low_aligned = low.loc[common_idx]

        excess_returns = returns - market_returns

        daily_std = excess_returns.rolling(window).std()

        cumulative_range = safe_divide(high_aligned - low_aligned, close_aligned.shift(1))
        cumulative_range = cumulative_range.rolling(window).mean()

        historical_sigma = returns.rolling(window).std()

        residual_vol = (
            0.74 * daily_std + 0.16 * cumulative_range + 0.10 * historical_sigma
        )

        residual_vol = residual_vol.iloc[window - 1 :]

        if count is not None and count > 0:
            residual_vol = residual_vol.tail(count)

        return residual_vol


# =====================================================================
# 累积区间因子（残差波动率组件）
# =====================================================================


@FactorRegistry.register(
    "cumulative_range", aliases=["cumulative_range"]
)
class CumulativeRangeFactor(FactorBase):
    """累积区间：(high - low) / close.shift(1) 的滚动均值。"""

    name = "cumulative_range"
    category = "barra"
    description = "累积区间因子（(最高价-最低价)/前日收盘价 的滚动均值）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 252,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window if count else window + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required_cols = {"close", "high", "low"}
        if not required_cols.issubset(set(df.columns)):
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        cr = (high - low) / close.shift(1)
        cr = cr.replace([np.inf, -np.inf], np.nan)
        result = cr.rolling(window).mean()

        result = result.iloc[window - 1 :]

        if count is not None and count > 0:
            result = result.tail(count)

        return result


# =====================================================================
# 历史波动率因子（残差波动率组件）
# =====================================================================


@FactorRegistry.register(
    "historical_sigma", aliases=["historical_sigma"]
)
class HistoricalSigmaFactor(FactorBase):
    """历史波动率：收益率的滚动标准差。"""

    name = "historical_sigma"
    category = "barra"
    description = "历史波动率因子（日收益率的滚动标准差）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 252,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + window if count else window + 10) + 20

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "close" not in df.columns:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        returns = close.pct_change(fill_method=None)
        result = returns.rolling(window).std()

        result = result.iloc[window - 1 :]

        if count is not None and count > 0:
            result = result.tail(count)

        return result


# =====================================================================
# 流动性因子（Barra风格）
# =====================================================================


@FactorRegistry.register(
    "liquidity_barra", aliases=["流动性"],
)
class LiquidityBarraFactor(FactorBase):
    """流动性因子：0.35*月换手对数 + 0.35*季换手对数 + 0.30*年换手对数。"""

    name = "liquidity_barra"
    category = "barra"
    description = "流动性因子（换手率对数的加权平均：0.35*月+0.35*季+0.30*年）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        need_count = (count + 252 if count else 260) + 10

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count, adjust="qfq"
        )
        if df.empty or "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)

        turnover = df["turnover_rate"].astype(float)

        monthly_turnover = turnover.rolling(21).mean()
        quarterly_turnover = turnover.rolling(63).mean()
        annual_turnover = turnover.rolling(252).mean()

        with np.errstate(divide="ignore", invalid="ignore"):
            monthly_log = np.log(monthly_turnover)
            quarterly_log = np.log(quarterly_turnover)
            annual_log = np.log(annual_turnover)

        liquidity = (
            0.35 * monthly_log + 0.35 * quarterly_log + 0.30 * annual_log
        )

        if len(liquidity) > 251:
            liquidity = liquidity.iloc[251:]

        if count is not None and count > 0:
            liquidity = liquidity.tail(count)

        return liquidity


# =====================================================================
# 盈利收益率因子
# =====================================================================


@FactorRegistry.register(
    "earnings_yield", aliases=["earnings_yield", "盈利收益率"]
)
class EarningsYieldFactor(FactorBase):
    """盈利收益率：净利润 / 市值。"""

    name = "earnings_yield"
    category = "barra"
    description = "盈利收益率（净利润 / 市值）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        market_cap = val_df["market_cap"].astype(float)
        market_cap = market_cap.where(market_cap > 0, np.nan)

        fin_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_df.empty:
            return pd.Series(dtype=float)

        if "net_profit" not in fin_df.columns:
            return pd.Series(dtype=float)

        net_profit = fin_df["net_profit"].astype(float)

        common_idx = net_profit.index.intersection(market_cap.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        net_profit = net_profit.loc[common_idx]
        market_cap = market_cap.loc[common_idx]

        # Use TTM (trailing 4 quarters) if available, otherwise annualize single quarter
        if len(net_profit) >= 4:
            annualized_profit = net_profit.rolling(window=4, min_periods=1).sum()
        else:
            annualized_profit = net_profit * 4
        earnings_yield = safe_divide(annualized_profit, market_cap)

        if end_date:
            earnings_yield = earnings_yield[
                earnings_yield.index <= pd.Timestamp(end_date)
            ]

        count = kwargs.get("count")
        if count is not None and count > 0:
            earnings_yield = earnings_yield.tail(count)

        return earnings_yield


# =====================================================================
# 账面市值比
# =====================================================================


@FactorRegistry.register(
    "book_to_price", aliases=["book_to_price", "book_to_market", "B/P", "账面市值比"]
)
class BookToPriceFactor(FactorBase):
    """账面市值比：净资产 / 市值。"""

    name = "book_to_price"
    category = "barra"
    description = "账面市值比（净资产 / 市值）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        market_cap = val_df["market_cap"].astype(float)
        market_cap = market_cap.where(market_cap > 0, np.nan)

        fin_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if fin_df.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(fin_df, ["total_equity", "equity_parent", "股东权益合计", "股东权益", "所有者权益合计", "净资产", "归属于母公司股东的权益"])
        if total_equity is None:
            return pd.Series(dtype=float)

        total_equity = total_equity.reindex(market_cap.index).ffill()
        common_idx = total_equity.dropna().index.intersection(market_cap.dropna().index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        total_equity = total_equity.loc[common_idx]
        market_cap = market_cap.loc[common_idx]

        book_to_price = safe_divide(total_equity, market_cap)

        if end_date:
            book_to_price = book_to_price[
                book_to_price.index <= pd.Timestamp(end_date)
            ]

        count = kwargs.get("count")
        if count is not None and count > 0:
            book_to_price = book_to_price.tail(count)

        return book_to_price


# =====================================================================
# Size因子（市值对数）
# =====================================================================


@FactorRegistry.register("size", aliases=["size", "Size", "规模"])
class SizeFactor(FactorBase):
    """规模因子：ln(市值)。"""

    name = "size"
    category = "barra"
    description = "规模因子（市值对数）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty or "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        market_cap = df["market_cap"].astype(float)

        valid = market_cap > 0
        result = pd.Series(dtype=float, index=market_cap.index)
        result[valid] = np.log(market_cap[valid])
        result[~valid] = np.nan

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


# =====================================================================
# 非线性市值因子
# =====================================================================


@FactorRegistry.register(
    "non_linear_size", aliases=["non_linear_size", "非线性市值"]
)
class NonLinearSizeFactor(FactorBase):
    """非线性市值因子：residuals(z^3 ~ z)，z = zscore(ln(market_cap))。

    截面正交化：先 z-score 市值对数，再对 z^3 与 z 做 OLS 回归取残差。
    此公式匹配商业参考数据（非原始 size^3 - 0.5*size）。
    """

    name = "non_linear_size"
    category = "barra"
    description = "非线性市值（正交化市值立方）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        market_cap = val_df["market_cap"].astype(float)

        valid = market_cap > 0
        size = pd.Series(dtype=float, index=market_cap.index)
        size[valid] = np.log(market_cap[valid])

        non_linear_size = size**3 - 0.5 * size

        if end_date:
            non_linear_size = non_linear_size[
                non_linear_size.index <= pd.Timestamp(end_date)
            ]

        count = kwargs.get("count")
        if count is not None and count > 0:
            non_linear_size = non_linear_size.tail(count)

        return non_linear_size


# =====================================================================
# 盈利能力因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register(
    "profitability", aliases=["profitability", "盈利能力"]
)
class ProfitabilityFactor(FactorBase):
    """盈利能力因子：Barra CNE6公式 = operating_profit / total_equity。"""

    name = "profitability"
    category = "barra"
    description = "盈利能力因子（营业利润/净资产）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        fin_balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if fin_balance.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(fin_balance, ["total_equity", "equity_parent", "股东权益合计", "股东权益", "所有者权益合计", "净资产", "归属于母公司股东的权益"])
        if total_equity is None:
            return pd.Series(dtype=float)

        total_equity = total_equity.where(total_equity > 0, np.nan)

        fin_income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_income.empty:
            return pd.Series(dtype=float)

        operating_profit = _get_col(fin_income, ["operating_profit", "total_profit", "net_profit", "营业利润", "利润总额", "净利润"])
        if operating_profit is None:
            return pd.Series(dtype=float)

        total_equity = _get_col(fin_balance, ["total_equity", "equity_parent", "股东权益合计", "股东权益", "所有者权益合计", "净资产", "归属于母公司股东的权益"])
        if total_equity is None:
            return pd.Series(dtype=float)
        total_equity = total_equity.where(total_equity > 0, np.nan)

        fin_income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_income.empty:
            return pd.Series(dtype=float)

        operating_profit = _get_col(fin_income, ["operating_profit", "total_profit", "net_profit", "营业利润", "利润总额", "净利润"])
        if operating_profit is None:
            return pd.Series(dtype=float)

        common_idx = operating_profit.index.intersection(total_equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        operating_profit = operating_profit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        profitability = safe_divide(operating_profit, total_equity)

        if end_date:
            profitability = profitability[
                profitability.index <= pd.Timestamp(end_date)
            ]

        count = kwargs.get("count")
        if count is not None and count > 0:
            profitability = profitability.tail(count)

        return profitability


# =====================================================================
# 成长因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register("growth", aliases=["growth", "成长"])
class GrowthFactor(FactorBase):
    """成长因子：Barra CNE6公式 = 营收增长率（同比）或 (revenue_t - revenue_t-4) / (|revenue_t| + |revenue_t-4|)。"""

    name = "growth"
    category = "barra"
    description = "成长因子（营收同比增长率）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        fin_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_df.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(fin_df, ["operating_revenue", "revenue", "营业收入", "营业总收入", "total_revenue"])
        if revenue is None:
            return pd.Series(dtype=float)

        growth = _calc_yoy_growth_quarter_aware(revenue)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth


# =====================================================================
# 杠杆因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register("leverage", aliases=["leverage", "杠杆"])
class LeverageFactor(FactorBase):
    """杠杆因子：Barra CNE6公式 = total_debt / total_assets。"""

    name = "leverage"
    category = "barra"
    description = "杠杆因子（总负债/总资产）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        **kwargs,
    ) -> pd.Series:
        fin_df = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if fin_df.empty:
            return pd.Series(dtype=float)

        required = ["total_liabilities", "total_assets"]
        if not all(col in fin_df.columns for col in required):
            return pd.Series(dtype=float)

        total_liabilities = fin_df["total_liabilities"].astype(float)
        total_assets = fin_df["total_assets"].astype(float)

        total_assets = total_assets.where(total_assets > 0, np.nan)

        leverage = safe_divide(total_liabilities, total_assets)

        if end_date:
            leverage = leverage[leverage.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            leverage = leverage.tail(count)

        return leverage


@FactorRegistry.register(
    "relative_strength", aliases=["relative_strength", "RELATIVE_STRENGTH"],
)
class RelativeStrengthFactor(FactorBase):
    """相对强度：动量因子的截面标准化值"""

    name = "relative_strength"
    category = "barra"
    description = "相对强度（动量因子的截面Z-score标准化）"

    def compute_batch(
        self, symbols: List[str], end_date: Optional[str] = None, **kwargs
    ) -> pd.DataFrame:
        momentum_factor = FactorRegistry.get("momentum")
        if momentum_factor is None:
            return pd.DataFrame()
        mom_result = momentum_factor.compute_batch(symbols, end_date=end_date, **kwargs)
        if mom_result.empty:
            return pd.DataFrame()
        last_vals = mom_result.iloc[-1]
        vals = last_vals.values.astype(float)
        mask = np.isfinite(vals)
        if mask.sum() < 5:
            return pd.DataFrame()
        mean = np.mean(vals[mask])
        std = np.std(vals[mask])
        if std < 1e-10:
            z_scores = np.zeros_like(vals)
        else:
            z_scores = (vals - mean) / std
        result = pd.DataFrame([dict(zip(last_vals.index[mask], z_scores[mask]))], 
                              index=[mom_result.index[-1]])
        return result

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        """回退到单个stock时返回NaN（需要截面数据）"""
        return pd.Series(dtype=float)


__all__ = [
    "BetaFactor",
    "MomentumFactor",
    "ResidualVolatilityFactor",
    "LiquidityBarraFactor",
    "EarningsYieldFactor",
    "BookToPriceFactor",
    "SizeFactor",
    "NonLinearSizeFactor",
    "ProfitabilityFactor",
    "GrowthFactor",
    "LeverageFactor",
]
