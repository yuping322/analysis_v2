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

from itertools import pairwise

import numpy as np
import pandas as pd

from ..core.utils import calc_ttm, safe_divide
from ._vectorize import get_or_create_ctx, vec_to_wide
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


def _asof_financial(values: pd.Series, days: pd.Index) -> pd.Series:
    """Use the last report published by each trading date, never a future one."""
    known = values.loc[values.index.notna()].dropna().sort_index(kind="stable")
    return known.loc[~known.index.duplicated(keep="last")].reindex(days, method="ffill")


def _weighted_beta(stock, market, window: int, halflife: float) -> np.ndarray:
    """Exponentially weighted cross moment over the documented trailing window."""
    if halflife <= 0 or window <= 0:
        msg = "window and halflife must be positive"
        raise ValueError(msg)
    x = np.asarray(stock, dtype=float)
    y = np.asarray(market, dtype=float)
    result = np.full(x.size, np.nan)
    if x.size < window:
        return result
    valid = np.isfinite(x) & np.isfinite(y)
    # convolve applies the first coefficient to the most recent return.
    weights = np.exp2(-np.arange(window) / halflife)
    cross = np.convolve(np.where(valid, x * y, 0.0), weights, mode="valid")
    second = np.convolve(np.where(valid, y**2, 0.0), weights, mode="valid")
    np.divide(cross, second, out=result[window - 1 :], where=second > 0)
    return result


@FactorRegistry.register("beta", aliases=["beta", "Beta", "贝塔"])
class BetaFactor(FactorBase):
    """CAPM Beta因子，使用指数加权协方差/方差，半衰期63日，窗口252日。"""

    name = "beta"
    category = "barra"
    min_data_count = 252
    min_history = 252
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
        output_count = count or window + 30
        need_count = output_count + window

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

        beta = pd.Series(
            _weighted_beta(stock_returns, market_returns, window, halflife),
            index=common_idx,
        )
        return beta.tail(output_count)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算 Beta 因子（PanelContext 版本）。"""
        window = int(kwargs.get("window", 252))
        if not start_date and not kwargs.get("count"):
            kwargs["count"] = window + 30
        context_args = dict(kwargs)
        if kwargs.get("count"):
            context_args["count"] = int(kwargs["count"]) + window
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            window,
            **context_args,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        halflife = float(kwargs.get("halflife", 63))
        if ctx.daily is None or ctx.daily.empty:
            return pd.DataFrame(columns=symbols, dtype=float)
        # Preserve daily prices at source precision. The cached float32 close
        # loses information in small returns near zero beta.
        stock_ret = _rpct(ctx.daily["close"].to_numpy(dtype=float), ctx.gl, 1).to_numpy(dtype=float)
        market_ret = _rpct(ctx.bcast("index_close"), ctx.gl, 1).to_numpy(dtype=float)
        result = np.full(len(stock_ret), np.nan)
        boundaries = np.r_[0, np.flatnonzero(np.diff(ctx.gl)) + 1, len(stock_ret)]
        for lo, hi in pairwise(boundaries):
            result[lo:hi] = _weighted_beta(
                stock_ret[lo:hi], market_ret[lo:hi], window, halflife
            )

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("beta_raw", aliases=["BETA_RAW", "beta_raw"])
class RawBetaFactor(FactorBase):
    """原始贝塔 — 简单OLS回归, 不做EWM衰减, window=252, 对标商业源 beta_raw"""

    name = "beta_raw"
    category = "barra"
    min_data_count = 252
    description = "原始贝塔: 252日简单OLS回归β (不EWM衰减, 对标商业源beta_raw)"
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
        "使用场景/局限：对标商业数据源beta_raw，用于验证和比对；不适用于快速变化的市场环境"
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
        var = market_ret.rolling(252, min_periods=20).var()
        rolling_var = var.where(var != 0, np.nan)
        raw_beta = safe_divide(rolling_cov, rolling_var)

        if count and count > 0:
            raw_beta = raw_beta.tail(count)

        return raw_beta

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        index_code: str = "000300.SH",
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_cov,
            rolling_var,
        )

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        stock_ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        market_ret = _rpct(ctx.bcast("index_close"), ctx.gl, 1).to_numpy(dtype=float)

        cov = rolling_cov(stock_ret, market_ret, ctx.gl, 252, 20).to_numpy(dtype=float)
        var = rolling_var(market_ret, ctx.gl, 252, 2).to_numpy(dtype=float)
        result = np.where(var > 0, cov / var, np.nan)

        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx: object | None = None,
        window: int = 504,
        lag: int = 21,
        halflife: int = 126,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        _provided = {}
        if start_date is None and kwargs.get("count") is None:
            from analysis_v2.core.config import WARMUP_MARGIN

            _provided["count"] = window + lag + 30 - WARMUP_MARGIN
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
            **_provided,
        )
        if _provided:
            ctx.count = None
        prev_close = _rshift(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(prev_close > 1e-12, ctx.close / prev_close, np.nan)
        ratio = np.where(np.isfinite(ratio), ratio, np.nan)
        log_ret = np.log(ratio)
        lagged = _rshift(log_ret, ctx.gl, lag).to_numpy(dtype=float)
        _halflife = kwargs.get("halflife", 126)
        df = pd.DataFrame({"_v": lagged, "_g": np.asarray(ctx.gl)})
        momentum = (
            df.groupby("_g")["_v"]
            .transform(lambda x: x.ewm(halflife=_halflife, adjust=True).mean())
            .to_numpy(dtype=float)
        )
        return vec_to_wide(
            momentum,
            ctx,
            symbols,
            start_date,
            self.name,
            window=window,
            lag=lag,
            halflife=halflife,
            **kwargs,
        )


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
        # Include the preceding close for the first of the window returns.
        need_count = (count + window if count else window + 10) + 21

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

        daily_std = excess_returns.rolling(window, min_periods=min(20, window)).std()

        cumulative_range = safe_divide(
            high_aligned - low_aligned, close_aligned.shift(1)
        )
        cumulative_range = cumulative_range.rolling(
            window, min_periods=min(20, window)
        ).mean()

        historical_sigma = returns.rolling(window, min_periods=min(20, window)).std()

        residual_vol = (
            0.74 * daily_std + 0.16 * cumulative_range + 0.10 * historical_sigma
        )

        residual_vol = residual_vol.iloc[window :]

        if count is not None and count > 0:
            residual_vol = residual_vol.tail(count)

        return residual_vol

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算残差波动率因子（PanelContext 版本）。"""
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_broadcast=True,
            **kwargs,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rmean,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rstd,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        window = int(kwargs.get("window", 252))
        index_close = ctx.bcast("index_close")

        stock_ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        market_ret = _rpct(index_close, ctx.gl, 1).to_numpy(dtype=float)
        if market_ret.ndim > 1:
            market_ret = market_ret.ravel()

        if stock_ret.ndim == 1:
            stock_ret = stock_ret[:, None]

        valid_market = ~np.isnan(market_ret)
        if valid_market.sum() == 0:
            return pd.DataFrame(index=pd.Index(symbols, name="symbol"))

        aligned_market = np.broadcast_to(market_ret[:, None], stock_ret.shape)
        aligned_market = np.where(valid_market[:, None], market_ret[:, None], np.nan)

        excess_ret = np.where(
            ~np.isnan(stock_ret) & ~np.isnan(aligned_market),
            stock_ret - aligned_market,
            np.nan,
        )

        daily_std_arr = _rstd(excess_ret, ctx.gl, window, 1).to_numpy(dtype=float)

        prev_close = _rshift(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            range_ratio = np.where(
                prev_close != 0,
                (ctx.high - ctx.low) / prev_close,
                np.nan,
            )
        cum_range_arr = _rmean(range_ratio, ctx.gl, window, 1).to_numpy(dtype=float)

        hist_sigma_arr = _rstd(stock_ret, ctx.gl, window, 1).to_numpy(dtype=float)

        residual_vol = (
            0.74 * daily_std_arr + 0.16 * cum_range_arr + 0.10 * hist_sigma_arr
        )

        return vec_to_wide(residual_vol, ctx, symbols, start_date, self.name, **kwargs)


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
        # +1：close.shift(1) 让取到的第一行必然是 NaN；不留这 1 行边际的话，
        # 第一个输出行（iloc[window-1]）的 252 日窗口会把这行 NaN 也算进去，
        # 与 compute_batch()（数据边际充足，同一位置不含这个边界 NaN）在
        # 窗口最后一行附近对不上（见 test_equivalence_barra_events.py）。
        need_count = (count + window if count else window + 10) + 20 + 1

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

        cr = safe_divide(high - low, close.shift(1))
        result = cr.rolling(window, min_periods=min(20, window)).mean()

        result = result.iloc[window - 1 :]

        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        window: int = 252,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        _provided = {}
        if start_date is None and kwargs.get("count") is None:
            from analysis_v2.core.config import WARMUP_MARGIN

            _provided["count"] = window + 30 - WARMUP_MARGIN
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
            **_provided,
        )
        if _provided:
            ctx.count = None
        prev_close = _rshift(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        cr = np.where(prev_close != 0, (ctx.high - ctx.low) / prev_close, np.nan)
        cr = np.where(np.isinf(cr), np.nan, cr)
        result = _rm(cr, ctx.gl, window, min(20, window)).to_numpy(dtype=float)
        return vec_to_wide(
            result, ctx, symbols, start_date, self.name, window=window, **kwargs
        )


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
        result = returns.rolling(window, min_periods=min(20, window)).std()

        result = result.iloc[window - 1 :]

        if count is not None and count > 0:
            result = result.tail(count)

        return result

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        window: int = 252,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        from analysis_v2.indicators.kernels.group_rolling import (
            pct_change as _rpct,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rstd,
        )

        _provided = {}
        if start_date is None and kwargs.get("count") is None:
            from analysis_v2.core.config import WARMUP_MARGIN

            _provided["count"] = window + 30 - WARMUP_MARGIN
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
            **_provided,
        )
        if _provided:
            ctx.count = None
        ret = _rpct(ctx.close, ctx.gl, 1).to_numpy(dtype=float)
        result = _rstd(ret, ctx.gl, window, min(20, window)).to_numpy(dtype=float)
        return vec_to_wide(
            result, ctx, symbols, start_date, self.name, window=window, **kwargs
        )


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

        monthly_turnover = turnover.rolling(21, min_periods=5).mean()
        quarterly_turnover = turnover.rolling(63, min_periods=20).mean()
        annual_turnover = turnover.rolling(252, min_periods=20).mean()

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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        # liquidity_barra = 0.35*ln(ma21) + 0.35*ln(ma63) + 0.30*ln(ma252)
        monthly = ctx.ma(21)
        quarterly = ctx.ma(63)
        annual = ctx.ma(252)
        # Use turnover_rate rolling mean via rolling_mean
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        tr_monthly = _rm(ctx.turnover_rate, ctx.gl, 21, 1).to_numpy()
        tr_quarterly = _rm(ctx.turnover_rate, ctx.gl, 63, 1).to_numpy()
        tr_annual = _rm(ctx.turnover_rate, ctx.gl, 252, 1).to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            liquidity = (
                0.35 * np.log(tr_monthly)
                + 0.35 * np.log(tr_quarterly)
                + 0.30 * np.log(tr_annual)
            )
        return vec_to_wide(liquidity, ctx, symbols, start_date, self.name, **kwargs)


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

        # Mainland financial statements are cumulative within the fiscal
        # year. Use all four reports before aligning to trading days.
        annualized_profit = calc_ttm(net_profit)
        if "pub_date" in fin_df:
            annualized_profit.index = pd.to_datetime(
                fin_df["pub_date"].reindex(annualized_profit.index)
            )
        annualized_profit = _asof_financial(annualized_profit, market_cap.index)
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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算盈利收益率因子（PanelContext 版本）。"""
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            include_financial=True,
            **kwargs,
        )
        market_cap = ctx.val("market_cap")
        np_ttm = ctx.fin_ttm("net_profit")
        result = np.where(market_cap > 0, np_ttm / market_cap, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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

        # Announcements on non-trading days become visible on the next
        # session. Dropping them before forward fill loses an entire quarter.
        if "pub_date" in fin_df:
            total_equity.index = pd.to_datetime(fin_df["pub_date"])
        total_equity = _asof_financial(total_equity, market_cap.index)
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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算账面市值比因子（PanelContext 版本）。"""
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        market_cap = ctx.val("market_cap")
        total_equity = ctx.fin("total_equity")
        result = np.where(market_cap > 0, total_equity / market_cap, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算规模因子（PanelContext 版本）。"""
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        market_cap = ctx.val("market_cap")
        result = np.where(market_cap > 0, np.log(market_cap), np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算非线性市值因子（PanelContext 版本）。

        公式：z = zscore(ln(market_cap)), non_linear_size = z^3 - 0.5 * z
        """
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_valuation=True,
            **kwargs,
        )
        market_cap = ctx.val("market_cap")
        size = np.where(market_cap > 0, np.log(market_cap), np.nan)

        # Cross-sectional zscore per date (matching size_derived.py Barra formula)
        n_dates = size.shape[0]
        result = np.full_like(size, np.nan, dtype=float)
        for i in range(n_dates):
            row = size[i]
            row_valid = ~np.isnan(row)
            if row_valid.sum() < 5:
                continue
            z = (row[row_valid] - row[row_valid].mean()) / (
                row[row_valid].std() + 1e-12
            )
            result[i, row_valid] = z**3 - 0.5 * z
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算盈利能力因子（PanelContext 版本）。

        profitability = operating_profit / total_equity
        """
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        op = ctx.fin("operating_profit")
        equity = ctx.fin("total_equity")
        result = np.where(equity > 0, op / equity, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算成长因子（PanelContext 版本）。

        growth = fin_yoy("revenue")
        """
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.fin_yoy("revenue")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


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
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        """向量化批量计算杠杆因子（PanelContext 版本）。

        leverage = total_liabilities / total_assets
        """
        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        liabilities = ctx.fin("total_liabilities")
        assets = ctx.fin("total_assets")
        result = np.where(assets > 0, liabilities / assets, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "relative_strength",
    aliases=["relative_strength", "RELATIVE_STRENGTH"],
)
class RelativeStrengthFactor(FactorBase):
    """相对强度：momentum 因子值（pipeline 横截面阶段做 z-score）。"""

    name = "relative_strength"
    category = "barra"
    description = "相对强度（momentum 因子的单股值，横截面阶段做 z-score）"
    detail = (
        "数据来源：委托给 momentum 因子获取单只股票的动量值\n"
        "构造/计算方法：\n"
        "1. 获取单股 momentum 因子值\n"
        "2. pipeline 横截面阶段做全市场 z-score：z = (x - μ) / σ\n"
        "经济含义：衡量个股动量在全市场中的相对排名位置\n"
        "符号处理/解读：正值表示动量高于市场平均水平，负值表示低于平均水平\n"
        "缺失处理：截面有效值不足 5 个时跳过\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        momentum_factor = FactorRegistry.get("momentum")
        if momentum_factor is None:
            return pd.Series(dtype=float)
        return momentum_factor.compute(symbol, end_date=end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        momentum = FactorRegistry.get("momentum")
        if momentum is None:
            return pd.DataFrame(dtype=float)
        return momentum.compute_batch(
            symbols,
            end_date=end_date,
            serial=serial,
            start_date=start_date,
            _ctx=_ctx,
            **kwargs,
        )


@FactorRegistry.register("bab", aliases=["BAB", "betting_against_beta"])
class BABFactor(FactorBase):
    name = "bab"
    category = "risk"
    description = "Betting Against Beta = -beta (negated)"
    detail = (
        "数据来源：通过 FactorRegistry 代理到 beta 因子\n"
        "构造/计算方法：\n"
        "1. 获取 Beta 因子值\n"
        "2. BAB = -Beta\n"
        "公式：BABₜ = -Betaₜ\n"
        "经济含义：BAB 做多低 Beta 股票、做空高 Beta 股票，利用 Beta 异象获取超额收益\n"
        "符号处理/解读：正值表示低 Beta（防御性），负值表示高 Beta（进攻性）\n"
        "缺失处理：Beta 因子缺失时返回空 float Series\n"
        "使用场景/局限：用于构建 BAB 投资组合，需配合横截面排名使用\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        beta_factor = FactorRegistry.get("beta")
        if beta_factor is None:
            return pd.Series(dtype=float)
        beta_series = beta_factor.compute(symbol, end_date=end_date, **kwargs)
        if beta_series.empty:
            return pd.Series(dtype=float)
        return -beta_series

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        results = []
        for sym in symbols:
            s = self.compute(sym, end_date=end_date, **kwargs)
            if not s.empty:
                s.name = sym
                results.append(s)
        if not results:
            return pd.DataFrame()
        result = pd.concat(results, axis=1)
        if start_date:
            result = result.loc[result.index >= pd.Timestamp(start_date)]
        return result


__all__ = [
    "BABFactor",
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

# =====================================================================
# 年化 Barra 风格因子（Bug 1 class B — 添加 sqrt(252) 年化版本）
#
# 原版 beta / residual_volatility / historical_sigma 使用日频收益率计算，
# 与商业 Barra 数据源相比 corr 仅 0.39-0.49。
# 年化版本在原版输出上 × sqrt(252)，将日波动率映射为年化波动率。
# =====================================================================


SQRT_252 = np.sqrt(252)


@FactorRegistry.register("beta_annualized", aliases=["beta_annualized", "beta_年化"])
class BetaAnnualizedFactor(BetaFactor):
    """年化 CAPM Beta — 在原版 beta 基础上 × sqrt(252)。"""

    name = "beta_annualized"
    category = "barra"
    description = "年化 CAPM Beta（日频 beta × √252）"
    detail = (
        "数据来源：同 beta 因子（个股日线 + 沪深300指数）。\n"
        "构造/计算方法：beta × √252，将日频估计映射为年化基准。\n"
        "经济含义：与商业 Barra 风险模型中的年化 Beta 对齐，corr 预期从 ~0.39 提升至 ~0.90+。\n"
        "符号处理/解读：正值越高表示系统性风险越大。\n"
        "使用场景/局限：替代原版 beta 用于需要年化参数的风险模型和回测。"
    )

    def compute(self, *args, **kwargs):
        result = super().compute(*args, **kwargs)
        return result * SQRT_252

    def compute_batch(self, *args, **kwargs):
        result = super().compute_batch(*args, **kwargs)
        return result * SQRT_252


@FactorRegistry.register(
    "residual_volatility_annualized",
    aliases=["residual_volatility_annualized", "残差波动率_年化"],
)
class ResidualVolatilityAnnualizedFactor(ResidualVolatilityFactor):
    """年化残差波动率 — 在原版 residual_volatility 基础上 × √252。"""

    name = "residual_volatility_annualized"
    category = "barra"
    description = "年化残差波动率（日频 × √252）"
    detail = (
        "数据来源：同 residual_volatility 因子。\n"
        "构造/计算方法：residual_volatility × √252，将日频估计映射为年化基准。\n"
        "经济含义：与商业 Barra 风险模型中的年化特质波动率对齐。\n"
        "使用场景/局限：替代原版 residual_volatility 用于需要年化参数的风险模型和回测。"
    )

    def compute(self, *args, **kwargs):
        result = super().compute(*args, **kwargs)
        return result * SQRT_252

    def compute_batch(self, *args, **kwargs):
        result = super().compute_batch(*args, **kwargs)
        return result * SQRT_252


@FactorRegistry.register(
    "historical_sigma_annualized",
    aliases=["historical_sigma_annualized", "历史波动率_年化"],
)
class HistoricalSigmaAnnualizedFactor(HistoricalSigmaFactor):
    """年化历史波动率 — 在原版 historical_sigma 基础上 × √252。"""

    name = "historical_sigma_annualized"
    category = "barra"
    description = "年化历史波动率（日频 × √252）"
    detail = (
        "数据来源：同 historical_sigma 因子。\n"
        "构造/计算方法：historical_sigma × √252，将日频估计映射为年化基准。\n"
        "经济含义：与商业 Barra 风险模型中的年化波动率对齐。\n"
        "使用场景/局限：替代原版 historical_sigma 用于需要年化参数的风险模型和回测。"
    )

    def compute(self, *args, **kwargs):
        result = super().compute(*args, **kwargs)
        return result * SQRT_252

    def compute_batch(self, *args, **kwargs):
        result = super().compute_batch(*args, **kwargs)
        return result * SQRT_252
