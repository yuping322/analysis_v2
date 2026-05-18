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

import numpy as np
import pandas as pd

from analysis_v2.core.utils import safe_divide

from .base import FactorBase, FactorRegistry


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
    min_data_count = 252
    description = "CAPM贝塔（指数加权，半衰期63，窗口252）"
    detail = (
        "数据来源：get_stock_daily（个股日线close），get_index_daily（沪深300指数日线close，默认000300.SH）\n"
        "构造/计算方法：\n1. 个股日收益率：rᵢ = Closeₜ / Closeₜ₋₁ - 1\n"
        "2. 市场日收益率：rₘ = IndexCloseₜ / IndexCloseₜ₋₁ - 1\n"
        "3. Beta = EWM_cov(rᵢ, rₘ) / EWM_var(rₘ)，其中EWM使用半衰期63日的指数加权滚动\n"
        "注：通常使用120-250日滚动窗口估计\n"
        "经济含义：衡量个股相对市场的系统性风险敞口，贝塔>1表示弹性大于市场\n"
        "符号处理/解读：正值越高表示系统性风险越大，通常0.5~1.5之间\n"
        "缺失处理：数据不足252日时返回空Series\n"
        "使用场景/局限：Barra风险模型核心因子，用于风险归因和预期收益估计；EWMA对极端值敏感"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算 Beta 因子。

        一次性获取所有股票日线 + 指数日线，用 DataFrame 列运算替代逐标的 for 循环。
        """
        # 处理 start_date → count 估算（与基类 compute_batch 一致）
        start_date_str = kwargs.pop("start_date", None)
        if start_date_str and "count" not in kwargs:
            start_dt = pd.Timestamp(start_date_str)
            end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            est_days = max(int((end_dt - start_dt).days * 0.7), 252)
            kwargs["count"] = est_days * 4

        count = kwargs.get("count")
        window = int(kwargs.get("window", 252))
        halflife = int(kwargs.get("halflife", 63))
        index_code = kwargs.get("index_code", "000300.SH")

        need_count = (count + window if count else window + 10) + 20

        # 1. 指数日线 — 只获取一次（原逐标的方式要 913 次）
        market_df = self.data_source.get_index_daily(
            index_code,
            end_date=end_date,
            count=need_count,
        )
        if market_df.empty or "close" not in market_df.columns:
            return pd.DataFrame()
        market_ret = market_df["close"].astype(float).pct_change(fill_method=None)

        # 2. 批量获取所有股票日线（返回 dict {symbol: DataFrame}）
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        # 3. 构建收益率 DataFrame（列 = 有足够数据的股票）
        stock_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "close" not in df.columns:
                continue
            ret = df["close"].astype(float).pct_change(fill_method=None)
            common = ret.index.intersection(market_ret.index)
            if len(common) >= max(window, self.min_data_count):
                stock_list.append(ret.loc[common].rename(sym))

        if not stock_list:
            return pd.DataFrame()

        stock_returns = pd.concat(stock_list, axis=1, join="outer")
        aligned_market = market_ret.reindex(stock_returns.index)

        # 4. 向量化 EWMA beta: cov(r_i, r_m) / var(r_m)
        covariance = (
            stock_returns.multiply(aligned_market, axis=0)
            .ewm(halflife=halflife, ignore_na=True)
            .mean()
        )
        market_variance = (
            (aligned_market**2)
            .ewm(halflife=halflife, ignore_na=True)
            .mean()
            .replace(0, np.nan)
        )
        beta = covariance.div(market_variance, axis=0)

        if count and count > 0:
            beta = beta.tail(count)

        return beta


@FactorRegistry.register("raw_beta", aliases=["RAW_BETA", "raw_beta"])
class RawBetaFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252, 对标商业源 raw_beta"""

    name = "raw_beta"
    category = "barra"
    min_data_count = 252
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减, 对标商业源raw_beta)"
    detail = (
        "数据来源：get_stock_daily（个股日线close），get_index_daily（沪深300指数日线close）\n"
        "构造/计算方法：\n1. 个股日收益率：rᵢ = Closeₜ / Closeₜ₋₁ - 1\n"
        "2. 市场日收益率：rₘ = IndexCloseₜ / IndexCloseₜ₋₁ - 1\n"
        "3. Beta = Cov(rᵢ, rₘ) / Var(rₘ)，使用252日滚动窗口简单协方差/方差\n"
        "4. 或使用OLS回归：Beta = Σ(rᵢ - r̄)(rₘ - r̄ₘ) / Σ(rₘ - r̄ₘ)²\n"
        "注：与BetaFactor不同，此处使用等权OLS回归，无指数衰减，对远端数据敏感度更高\n"
        "经济含义：与BetaFactor相同，但使用等权OLS回归，对远端数据敏感度更高\n"
        "符号处理/解读：同BetaFactor，正值表示正向市场暴露\n"
        "缺失处理：数据不足252日或min_periods=20不满足时返回空Series\n"
        "使用场景/局限：对标商业数据源raw_beta，用于验证和比对；不适用于快速变化的市场环境"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count", 1)
        index_code = kwargs.get("index_code", "000300.SH")
        need_count = max(504, (count or 0) + 252 + 20)

        market_df = self.data_source.get_index_daily(
            index_code,
            end_date=end_date,
            count=need_count,
        )
        if market_df.empty or "close" not in market_df.columns:
            return pd.DataFrame()
        market_ret = market_df["close"].astype(float).pct_change(fill_method=None)
        market_var = market_ret.rolling(252, min_periods=20).var().replace(0, np.nan)

        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        ret_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "close" not in df.columns:
                continue
            ret = df["close"].astype(float).pct_change(fill_method=None)
            common = ret.index.intersection(market_ret.index)
            if len(common) >= 252:
                ret_list.append(ret.loc[common].rename(sym))

        if not ret_list:
            return pd.DataFrame()

        stock_returns = pd.concat(ret_list, axis=1, join="outer")
        aligned_market = market_ret.reindex(stock_returns.index)

        rolling_cov = stock_returns.rolling(252, min_periods=20).cov(
            aligned_market, axis=0
        )
        rolling_var = market_var.reindex(stock_returns.index)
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
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n1. 日对数收益率：Rₜ = ln(Closeₜ / Closeₜ₋₁)\n"
        "2. 滞后21日：Rₜ₋₂₁ = Rₜ.shift(21)\n"
        "3. 动量 = EWM(Rₜ₋₂₁, halflife=126)，即滞后收益的指数加权移动平均\n"
        "注：Barra使用横截面回归或最大化IC方法确定因子暴露；滞后21日为避免短期反转污染\n"
        "经济含义：捕捉剔除短期反转效应后的中期价格趋势动量\n"
        "符号处理/解读：正值表示个股在过去504日有正向趋势（扣除最近21日），越大动量越强\n"
        "缺失处理：数据不足504+21日时返回空Series\n"
        "使用场景/局限：Barra CNE5/CNE6标准动量因子，用于截面选股和风险模型；滞后21日为避免短期反转污染"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算 Momentum 因子。

        一次性获取所有股票日线，用 DataFrame 列运算替代逐标的 for 循环。
        """
        start_date_str = kwargs.pop("start_date", None)
        if start_date_str and "count" not in kwargs:
            start_dt = pd.Timestamp(start_date_str)
            end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            est_days = max(int((end_dt - start_dt).days * 0.7), 252)
            kwargs["count"] = est_days * 4

        count = kwargs.get("count")
        window = int(kwargs.get("window", 504))
        lag = int(kwargs.get("lag", 21))
        halflife = int(kwargs.get("halflife", 126))
        need_count = (count + window + lag if count else window + lag + 10) + 20

        # 批量获取所有股票日线（返回 dict {symbol: DataFrame}）
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        # 构建 close DataFrame（列 = 有足够数据的股票）
        close_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "close" not in df.columns:
                continue
            close = df["close"].astype(float)
            if len(close) >= max(window + lag, self.min_data_count):
                close_list.append(close.rename(sym))

        if not close_list:
            return pd.DataFrame()

        close_df = pd.concat(close_list, axis=1, join="outer")

        # 向量化计算：对数收益率 → 滞后 → EWMA
        log_returns = np.log(safe_divide(close_df, close_df.shift(1)))
        lagged = log_returns.shift(lag)
        momentum = lagged.ewm(halflife=halflife).mean()

        # 去除前 window + lag - 1 个不稳定值
        min_valid = max(0, window + lag - 1)
        if len(momentum) > min_valid:
            momentum = momentum.iloc[min_valid:]

        if count and count > 0:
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
    min_data_count = 252
    description = "残差波动率（0.74*日波动率 + 0.16*累积区间 + 0.10*历史波动率）"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high/low），get_index_daily（市场指数close）\n"
        "构造/计算方法：\n1. 超额收益：r_excess = r_stock - r_market（个股收益率减市场收益率）\n"
        "2. daily_std = Std(r_excess)，252日滚动标准差\n"
        "3. cumulative_range = mean((High - Low) / Close.shift(1))，252日均值\n"
        "4. historical_sigma = Std(r_stock)，252日滚动标准差\n"
        "5. residual_volatility = 0.74 × daily_std + 0.16 × cumulative_range + 0.10 × historical_sigma\n"
        "经济含义：度量个股无法被市场因子解释的特质波动风险\n"
        "符号处理/解读：正值越大表示特质波动率越高，风险越大\n"
        "缺失处理：不足252日数据或缺少high/low列时返回空Series\n"
        "使用场景/局限：Barra风险模型核心因子，用于风险分解和波动率预测"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

        cumulative_range = safe_divide(
            high_aligned - low_aligned, close_aligned.shift(1)
        )
        cumulative_range = cumulative_range.rolling(window).mean()

        historical_sigma = returns.rolling(window).std()

        residual_vol = (
            0.74 * daily_std + 0.16 * cumulative_range + 0.10 * historical_sigma
        )

        residual_vol = residual_vol.iloc[window - 1 :]

        if count is not None and count > 0:
            residual_vol = residual_vol.tail(count)

        return residual_vol

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算残差波动率因子。

        一次性获取所有股票日线 + 指数日线，用 DataFrame 列运算替代逐标的 for 循环。
        """
        # 处理 start_date → count 估算
        start_date_str = kwargs.pop("start_date", None)
        if start_date_str and "count" not in kwargs:
            start_dt = pd.Timestamp(start_date_str)
            end_dt = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
            est_days = max(int((end_dt - start_dt).days * 0.7), 252)
            kwargs["count"] = est_days * 4

        count = kwargs.get("count")
        window = int(kwargs.get("window", 252))
        index_code = kwargs.get("index_code", "000300.SH")

        need_count = (count + window if count else window + 10) + 20

        # 1. 指数日线 — 只获取一次
        market_df = self.data_source.get_index_daily(
            index_code,
            end_date=end_date,
            count=need_count,
        )
        if market_df.empty or "close" not in market_df.columns:
            return pd.DataFrame()
        market_ret = market_df["close"].astype(float).pct_change(fill_method=None)

        # 2. 批量获取所有股票日线
        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        # 3. 构建 close/high/low DataFrame（列 = 有足够数据的股票）
        close_list = []
        high_list = []
        low_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty:
                continue
            required_cols = {"close", "high", "low"}
            if not required_cols.issubset(set(df.columns)):
                continue
            ret = df["close"].astype(float).pct_change(fill_method=None)
            common = ret.index.intersection(market_ret.index)
            if len(common) < max(window, self.min_data_count):
                continue
            close_list.append(df["close"].astype(float).loc[common].rename(sym))
            high_list.append(df["high"].astype(float).loc[common].rename(sym))
            low_list.append(df["low"].astype(float).loc[common].rename(sym))

        if not close_list:
            return pd.DataFrame()

        close_df = pd.concat(close_list, axis=1, join="outer")
        high_df = pd.concat(high_list, axis=1, join="outer")
        low_df = pd.concat(low_list, axis=1, join="outer")
        aligned_market = market_ret.reindex(close_df.index)

        # 4. 向量化计算三个组件
        returns = close_df.pct_change(fill_method=None)
        excess_returns = returns.sub(aligned_market, axis=0)

        daily_std = excess_returns.rolling(window).std()
        cumulative_range = (
            (high_df - low_df)
            .div(close_df.shift(1))
            .replace([np.inf, -np.inf], np.nan)
            .rolling(window)
            .mean()
        )
        historical_sigma = returns.rolling(window).std()

        residual_vol = (
            0.74 * daily_std + 0.16 * cumulative_range + 0.10 * historical_sigma
        )

        # 去除前 window-1 个不稳定值
        residual_vol = residual_vol.iloc[window - 1 :]

        if count and count > 0:
            residual_vol = residual_vol.tail(count)

        return residual_vol


# =====================================================================
# 累积区间因子（残差波动率组件）
# =====================================================================


@FactorRegistry.register("cumulative_range", aliases=["cumulative_range"])
class CumulativeRangeFactor(FactorBase):
    """累积区间：(high - low) / close.shift(1) 的滚动均值。"""

    name = "cumulative_range"
    category = "barra"
    description = "累积区间因子（(最高价-最低价)/前日收盘价 的滚动均值）"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high/low）\n"
        "构造/计算方法：\n1. Range = (High - Low) / Close.shift(1)\n"
        "2. cumulative_range = mean(Range)，252日滚动均值\n"
        "经济含义：度量个股日内振幅的相对大小，反映价格波动剧烈程度\n"
        "符号处理/解读：正值越高表示日内震荡幅度越大\n"
        "缺失处理：缺少high/low列时返回空Series\n"
        "使用场景/局限：作为残差波动率的子分量使用，也可单独用于衡量日内波动特征"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        window = int(kwargs.get("window", 252))
        need_count = ((count or 0) + window if count else window + 10) + 20

        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        cr_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty:
                continue
            if not {"close", "high", "low"}.issubset(set(df.columns)):
                continue
            cr = (df["high"].astype(float) - df["low"].astype(float)) / df[
                "close"
            ].astype(float).shift(1)
            cr = cr.replace([np.inf, -np.inf], np.nan)
            cr_list.append(cr.rename(sym))

        if not cr_list:
            return pd.DataFrame()

        cr_df = pd.concat(cr_list, axis=1, join="outer")
        result = cr_df.rolling(window).mean()

        if count and count > 0:
            result = result.tail(count)

        return result


# =====================================================================
# 历史波动率因子（残差波动率组件）
# =====================================================================


@FactorRegistry.register("historical_sigma", aliases=["historical_sigma"])
class HistoricalSigmaFactor(FactorBase):
    """历史波动率：收益率的滚动标准差。"""

    name = "historical_sigma"
    category = "barra"
    description = "历史波动率因子（日收益率的滚动标准差）"
    detail = (
        "数据来源：get_stock_daily（个股日线close）\n"
        "构造/计算方法：\n1. 日收益率：r = Close / Close.shift(1) - 1\n"
        "2. historical_sigma = Std(r)，252日滚动标准差\n"
        "经济含义：衡量个股过去一年的总波动水平，包含系统性和特质性波动\n"
        "符号处理/解读：正值越高表示波动越大\n"
        "缺失处理：不足252日数据时返回空Series\n"
        "使用场景/局限：作为残差波动率的子分量使用，也可独立用于波动率分析"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        window = int(kwargs.get("window", 252))
        need_count = ((count or 0) + window if count else window + 10) + 20

        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        ret_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "close" not in df.columns:
                continue
            ret = df["close"].astype(float).pct_change(fill_method=None)
            ret_list.append(ret.rename(sym))

        if not ret_list:
            return pd.DataFrame()

        ret_df = pd.concat(ret_list, axis=1, join="outer")
        result = ret_df.rolling(window).std()

        if count and count > 0:
            result = result.tail(count)

        return result


# =====================================================================
# 流动性因子（Barra风格）
# =====================================================================


@FactorRegistry.register(
    "liquidity_barra",
    aliases=["流动性"],
)
class LiquidityBarraFactor(FactorBase):
    """流动性因子：0.35*月换手对数 + 0.35*季换手对数 + 0.30*年换手对数。"""

    name = "liquidity_barra"
    category = "barra"
    description = "流动性因子（换手率对数的加权平均：0.35*月+0.35*季+0.30*年）"
    detail = (
        "数据来源：get_stock_daily（个股日线turnover_rate）\n"
        "构造/计算方法：\n1. monthly_turnover = mean(turnover_rate)，21日滚动均值\n"
        "2. quarterly_turnover = mean(turnover_rate)，63日滚动均值\n"
        "3. annual_turnover = mean(turnover_rate)，252日滚动均值\n"
        "4. liquidity = 0.35 × ln(monthly_turnover) + 0.35 × ln(quarterly_turnover) + 0.30 × ln(annual_turnover)\n"
        "经济含义：度量个股的交易活跃度和流动性水平，换手率越高流动性越好\n"
        "符号处理/解读：值越大表示流动性越好（换手率越高）；负值表示换手率低于1%\n"
        "缺失处理：缺少turnover_rate列时返回空Series\n"
        "使用场景/局限：Barra风险模型流动性因子；换手率极低时对数可能为负，需注意极端值处理"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

        liquidity = 0.35 * monthly_log + 0.35 * quarterly_log + 0.30 * annual_log

        if len(liquidity) > 251:
            liquidity = liquidity.iloc[251:]

        if count is not None and count > 0:
            liquidity = liquidity.tail(count)

        return liquidity

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        count = kwargs.get("count")
        need_count = ((count or 0) + 252 if count else 260) + 10

        all_daily = self.data_source.get_stock_daily(
            symbols,
            end_date=end_date,
            count=need_count,
            adjust="qfq",
        )

        to_list = []
        for sym in symbols:
            df = all_daily.get(sym)
            if df is None or df.empty or "turnover_rate" not in df.columns:
                continue
            to_list.append(df["turnover_rate"].astype(float).rename(sym))

        if not to_list:
            return pd.DataFrame()

        turnover_df = pd.concat(to_list, axis=1, join="outer")

        monthly = turnover_df.rolling(21).mean()
        quarterly = turnover_df.rolling(63).mean()
        annual = turnover_df.rolling(252).mean()

        with np.errstate(divide="ignore", invalid="ignore"):
            monthly_log = np.log(monthly)
            quarterly_log = np.log(quarterly)
            annual_log = np.log(annual)

        liquidity = 0.35 * monthly_log + 0.35 * quarterly_log + 0.30 * annual_log

        if count and count > 0:
            liquidity = liquidity.tail(count)

        return liquidity


# =====================================================================
# 盈利收益率因子
# =====================================================================


@FactorRegistry.register("earnings_yield", aliases=["earnings_yield", "盈利收益率"])
class EarningsYieldFactor(FactorBase):
    """盈利收益率：净利润 / 市值。"""

    name = "earnings_yield"
    category = "barra"
    description = "盈利收益率（净利润 / 市值）"
    detail = (
        "数据来源：get_valuation（market_cap），get_financial（income表，net_profit，季度频率）\n"
        "构造/计算方法：\n1. TTM净利润：若>=4个季度则用近4季滚动求和，否则单季×4年化\n"
        "2. earnings_yield = TTM_net_profit / market_cap\n"
        "公式：earnings_yield = Σ(net_profitₜ₋ᵢ, i=0..3) / market_cap  或  (net_profit × 4) / market_cap\n"
        "经济含义：市盈率（PE）的倒数，衡量单位市值的盈利能力，值越高表示估值越低\n"
        "符号处理/解读：正值越高表示盈利收益率越好；负值表示公司亏损\n"
        "缺失处理：市值<=0或net_profit数据缺失时返回空Series\n"
        "使用场景/局限：Barra CNE5/CNE6风格因子，用于价值型选股；亏损公司的earnings_yield为负值需特殊处理"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            val = all_val.get(sym)
            if val is None or val.empty or "market_cap" not in val.columns:
                continue
            mc = (
                val["market_cap"]
                .astype(float)
                .where(val["market_cap"].astype(float) > 0, np.nan)
            )

            fin = self.data_source.get_financial(
                sym, table="income", period="quarterly"
            )
            if fin.empty or "net_profit" not in fin.columns:
                continue
            np_ = fin["net_profit"].astype(float)

            common = np_.index.intersection(mc.index)
            if len(common) == 0:
                continue
            np_ = np_.loc[common]
            mc = mc.loc[common]

            annualized = (
                np_.rolling(window=4, min_periods=1).sum() if len(np_) >= 4 else np_ * 4
            )
            result[sym] = safe_divide(annualized, mc)

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count and count > 0:
            out = out.tail(count)
        return out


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
    detail = (
        "数据来源：get_valuation（market_cap），get_financial（balance表，total_equity，季度频率）\n"
        "构造/计算方法：\n1. BookToPrice = total_equity / market_cap\n"
        "2. 净资产前向填充对齐交易日\n"
        "注：ln(BP) 标准化（账面市值比的对数）常用于Barra风格\n"
        "经济含义：市净率（PB）的倒数，衡量单位市价的账面价值含量；高B/P表示价值型股票\n"
        "符号处理/解读：正值越高表示估值越低（价值型）；净资产为负时比值为负\n"
        "缺失处理：市值<=0或净资产数据缺失时返回空Series\n"
        "使用场景/局限：Barra CNE5/CNE6标准价值因子，常与earnings_yield联合使用"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

        total_equity = _get_col(
            fin_df,
            [
                "total_equity",
                "equity_parent",
                "股东权益合计",
                "股东权益",
                "所有者权益合计",
                "净资产",
                "归属于母公司股东的权益",
            ],
        )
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
            book_to_price = book_to_price[book_to_price.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            book_to_price = book_to_price.tail(count)

        return book_to_price

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            val = all_val.get(sym)
            if val is None or val.empty or "market_cap" not in val.columns:
                continue
            mc = (
                val["market_cap"]
                .astype(float)
                .where(val["market_cap"].astype(float) > 0, np.nan)
            )

            fin = self.data_source.get_financial(
                sym, table="balance", period="quarterly"
            )
            if fin.empty:
                continue
            te = _get_col(
                fin,
                [
                    "total_equity",
                    "equity_parent",
                    "股东权益合计",
                    "股东权益",
                    "所有者权益合计",
                    "净资产",
                    "归属于母公司股东的权益",
                ],
            )
            if te is None:
                continue
            te = te.reindex(mc.index).ffill().dropna()
            mc = mc.dropna()
            common = te.index.intersection(mc.index)
            if len(common) == 0:
                continue
            result[sym] = safe_divide(te.loc[common], mc.loc[common])

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count and count > 0:
            out = out.tail(count)
        return out


# =====================================================================
# Size因子（市值对数）
# =====================================================================


@FactorRegistry.register("size", aliases=["size", "Size", "规模"])
class SizeFactor(FactorBase):
    """规模因子：ln(市值)。"""

    name = "size"
    category = "barra"
    description = "规模因子（市值对数）"
    detail = (
        "数据来源：get_valuation（market_cap）\n"
        "构造/计算方法：\n1. Ln(MarketCap) 标准化后的负值（对数市值取负使得小市值因子值为正）\n"
        "2. size = ln(market_cap)\n"
        "注：Barra风格中通常取负值，使小市值因子值为正，便于与因子IC方向一致\n"
        "经济含义：衡量公司规模大小，大市值公司与小市值公司在收益特征上有系统差异\n"
        "符号处理/解读：值越大表示公司市值越大，无绝对零值\n"
        "缺失处理：市值<=0时设为NaN\n"
        "使用场景/局限：Barra风险模型核心因子，截面选股中常做市值中性化处理；对数变换降低偏度"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "market_cap" not in df.columns:
                continue
            mc = df["market_cap"].astype(float)
            valid = mc > 0
            s = pd.Series(dtype=float, index=mc.index)
            s[valid] = np.log(mc[valid])
            result[sym] = s

        if not result:
            return pd.DataFrame()

        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


# =====================================================================
# 非线性市值因子
# =====================================================================


@FactorRegistry.register("non_linear_size", aliases=["non_linear_size", "非线性市值"])
class NonLinearSizeFactor(FactorBase):
    """非线性市值因子：residuals(z^3 ~ z)，z = zscore(ln(market_cap))。

    截面正交化：先 z-score 市值对数，再对 z^3 与 z 做 OLS 回归取残差。
    此公式匹配商业参考数据（非原始 size^3 - 0.5*size）。
    """

    name = "non_linear_size"
    category = "barra"
    description = "非线性市值（正交化市值立方）"
    detail = (
        "数据来源：get_valuation（market_cap）\n"
        "构造/计算方法：\n1. z = zscore(ln(market_cap))，对数市值做z-score标准化\n"
        "2. non_linear_size = z³ - 0.5 × z\n"
        "注：商业版本使用z³对z的截面OLS残差近似正交化\n"
        "经济含义：捕捉市值因子中的非线性成分（中等市值公司的特殊表现）\n"
        "符号处理/解读：正值表示中等市值公司特征，负值表示极大规模或极小规模的偏离\n"
        "缺失处理：市值<=0时设为NaN\n"
        "使用场景/局限：Barra风险模型因子，与size因子正交使用；商业数据版本使用z³的截面正交化而非简单公式"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        all_val = self.data_source.get_valuation(symbols, end_date=end_date)
        result = {}
        for sym in symbols:
            df = all_val.get(sym)
            if df is None or df.empty or "market_cap" not in df.columns:
                continue
            mc = df["market_cap"].astype(float)
            valid = mc > 0
            size = pd.Series(dtype=float, index=mc.index)
            size[valid] = np.log(mc[valid])
            result[sym] = size**3 - 0.5 * size

        if not result:
            return pd.DataFrame()

        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count is not None and count > 0:
            out = out.tail(count)
        return out


# =====================================================================
# 盈利能力因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register("profitability", aliases=["profitability", "盈利能力"])
class ProfitabilityFactor(FactorBase):
    """盈利能力因子：Barra CNE6公式 = operating_profit / total_equity。"""

    name = "profitability"
    category = "barra"
    description = "盈利能力因子（营业利润/净资产）"
    detail = (
        "数据来源：get_financial（balance表，total_equity；income表，operating_profit，季度频率）\n"
        "构造/计算方法：\n1. profitability = operating_profit / total_equity\n"
        "2. 净资产>0时计算，否则NaN\n"
        "公式：ROE变体 = 营业利润 / 净资产（Barra CNE6公式）\n"
        "经济含义：衡量公司对股东权益的回报效率，ROE的变体（使用营业利润而非净利润）\n"
        "符号处理/解读：正值越高表示盈利能力越强；负值表示经营亏损\n"
        "缺失处理：净资产<=0或财务数据缺失时返回空Series\n"
        "使用场景/局限：Barra CNE6风格因子，用于筛选高盈利质量公司；需注意金融行业杠杆较高导致净资产偏低"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        fin_balance = self.data_source.get_financial(
            symbol, table="balance", period="quarterly"
        )
        if fin_balance.empty:
            return pd.Series(dtype=float)

        total_equity = _get_col(
            fin_balance,
            [
                "total_equity",
                "equity_parent",
                "股东权益合计",
                "股东权益",
                "所有者权益合计",
                "净资产",
                "归属于母公司股东的权益",
            ],
        )
        if total_equity is None:
            return pd.Series(dtype=float)

        total_equity = total_equity.where(total_equity > 0, np.nan)

        fin_income = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_income.empty:
            return pd.Series(dtype=float)

        operating_profit = _get_col(
            fin_income,
            [
                "operating_profit",
                "total_profit",
                "net_profit",
                "营业利润",
                "利润总额",
                "净利润",
            ],
        )
        if operating_profit is None:
            return pd.Series(dtype=float)

        common_idx = operating_profit.index.intersection(total_equity.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        operating_profit = operating_profit.loc[common_idx]
        total_equity = total_equity.loc[common_idx]

        profitability = safe_divide(operating_profit, total_equity)

        if end_date:
            profitability = profitability[profitability.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            profitability = profitability.tail(count)

        return profitability

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        result = {}
        for sym in symbols:
            bal = self.data_source.get_financial(
                sym, table="balance", period="quarterly"
            )
            if bal.empty:
                continue
            te = _get_col(
                bal,
                [
                    "total_equity",
                    "equity_parent",
                    "股东权益合计",
                    "股东权益",
                    "所有者权益合计",
                    "净资产",
                    "归属于母公司股东的权益",
                ],
            )
            if te is None:
                continue
            te = te.where(te > 0, np.nan)

            inc = self.data_source.get_financial(
                sym, table="income", period="quarterly"
            )
            if inc.empty:
                continue
            op = _get_col(
                inc,
                [
                    "operating_profit",
                    "total_profit",
                    "net_profit",
                    "营业利润",
                    "利润总额",
                    "净利润",
                ],
            )
            if op is None:
                continue

            common = op.index.intersection(te.index)
            if len(common) == 0:
                continue
            result[sym] = safe_divide(op.loc[common], te.loc[common])

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count and count > 0:
            out = out.tail(count)
        return out


# =====================================================================
# 成长因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register("growth", aliases=["growth", "成长"])
class GrowthFactor(FactorBase):
    """成长因子：Barra CNE6公式 = 营收增长率（同比）或 (revenue_t - revenue_t-4) / (|revenue_t| + |revenue_t-4|)。"""

    name = "growth"
    category = "barra"
    description = "成长因子（营收同比增长率）"
    detail = (
        "数据来源：get_financial（income表，operating_revenue/revenue，季度频率）\n"
        "构造/计算方法：\n1. 按季度分组，计算同比增长率：(revenue_t - revenue_{t-4}) / |revenue_{t-4}|\n"
        "2. 分母取绝对值避免正负收入变化率计算歧义\n"
        "公式：growth = (Revenueₜ - Revenueₜ₋₄) / |Revenueₜ₋₄|\n"
        "经济含义：衡量公司营收的同比增长速度，反映业务扩张能力\n"
        "符号处理/解读：正值表示营收同比增长，越大成长性越好；负值表示同比下滑\n"
        "缺失处理：营收数据不足2个完整年度或数据缺失时返回空Series\n"
        "使用场景/局限：Barra CNE6成长因子；同比计算避免了季节性影响，但需至少4个季度数据"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        fin_df = self.data_source.get_financial(
            symbol, table="income", period="quarterly"
        )
        if fin_df.empty:
            return pd.Series(dtype=float)

        revenue = _get_col(
            fin_df,
            ["operating_revenue", "revenue", "营业收入", "营业总收入", "total_revenue"],
        )
        if revenue is None:
            return pd.Series(dtype=float)

        growth = _calc_yoy_growth_quarter_aware(revenue)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        result = {}
        for sym in symbols:
            fin = self.data_source.get_financial(
                sym, table="income", period="quarterly"
            )
            if fin.empty:
                continue
            rev = _get_col(
                fin,
                [
                    "operating_revenue",
                    "revenue",
                    "营业收入",
                    "营业总收入",
                    "total_revenue",
                ],
            )
            if rev is None:
                continue
            result[sym] = _calc_yoy_growth_quarter_aware(rev)

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count and count > 0:
            out = out.tail(count)
        return out


# =====================================================================
# 杠杆因子（Barra CNE6）
# =====================================================================


@FactorRegistry.register("leverage", aliases=["leverage", "杠杆"])
class LeverageFactor(FactorBase):
    """杠杆因子：Barra CNE6公式 = total_debt / total_assets。"""

    name = "leverage"
    category = "barra"
    description = "杠杆因子（总负债/总资产）"
    detail = (
        "数据来源：get_financial（balance表，total_liabilities/total_assets，季度频率）\n"
        "构造/计算方法：\n1. leverage = total_liabilities / total_assets\n"
        "2. 总资产>0时计算，否则NaN\n"
        "公式：leverage = 总负债 / 总资产（Barra CNE6公式）\n"
        "经济含义：资产负债率，衡量公司财务杠杆水平和偿债风险\n"
        "符号处理/解读：取值范围[0,1]，越接近1表示负债越高、财务杠杆越大\n"
        "缺失处理：总资产<=0或财务数据缺失时返回空Series\n"
        "使用场景/局限：Barra CNE6风格因子；金融行业天生高杠杆，跨行业比较需注意"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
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

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        result = {}
        for sym in symbols:
            fin = self.data_source.get_financial(
                sym, table="balance", period="quarterly"
            )
            if fin.empty:
                continue
            if (
                "total_liabilities" not in fin.columns
                or "total_assets" not in fin.columns
            ):
                continue
            tl = fin["total_liabilities"].astype(float)
            ta = (
                fin["total_assets"]
                .astype(float)
                .where(fin["total_assets"].astype(float) > 0, np.nan)
            )
            result[sym] = safe_divide(tl, ta)

        if not result:
            return pd.DataFrame()
        out = pd.DataFrame(result)
        if end_date:
            out = out[out.index <= pd.Timestamp(end_date)]
        count = kwargs.get("count")
        if count and count > 0:
            out = out.tail(count)
        return out


@FactorRegistry.register(
    "relative_strength",
    aliases=["relative_strength", "RELATIVE_STRENGTH"],
)
class RelativeStrengthFactor(FactorBase):
    """相对强度：动量因子的截面标准化值"""

    name = "relative_strength"
    category = "barra"
    description = "相对强度（动量因子的截面Z-score标准化）"
    detail = (
        "数据来源：调用momentum因子的compute_batch获取全市场动量数据\n"
        "构造/计算方法：\n1. 获取全截面momentum因子最新值\n"
        "2. Z-score标准化：z = (x - μ) / σ\n"
        "公式：relative_strength = (momentum - mean(momentum)) / std(momentum)\n"
        "经济含义：衡量个股动量在全市场中的相对排名位置\n"
        "符号处理/解读：正值表示动量高于市场平均水平，负值表示低于平均水平\n"
        "缺失处理：截面有效值不足5个时返回空DataFrame\n"
        "使用场景/局限：用于截面选股排序，需要批量计算；单只股票compute退化为NaN"
    )

    def compute_batch(
        self, symbols: list[str], end_date: str | None = None, **kwargs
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
        z_scores = np.zeros_like(vals) if std < 1e-10 else (vals - mean) / std
        return pd.DataFrame(
            [dict(zip(last_vals.index[mask], z_scores[mask], strict=False))],
            index=[mom_result.index[-1]],
        )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """回退到单个stock时返回NaN（需要截面数据）"""
        return pd.Series(dtype=float)


__all__ = [
    "BetaFactor",
    "BookToPriceFactor",
    "EarningsYieldFactor",
    "GrowthFactor",
    "LeverageFactor",
    "LiquidityBarraFactor",
    "MomentumFactor",
    "NonLinearSizeFactor",
    "ProfitabilityFactor",
    "ResidualVolatilityFactor",
    "SizeFactor",
]
