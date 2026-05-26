"""
自定义因子模块

实现：
- zscore          RSRS择时Z-Score因子
- zscore_slope    RSRS斜率因子
- score           综合评分因子
- get_single_factor_list  单因子查询函数（模块级工具函数）

数据通过 AbstractDataSource 抽象接口获取：
- get_stock_daily() → OHLCV数据（用于zscore/zscore_slope）
- get_valuation() → 估值数据（用于score）
- get_stock_daily_batch() → 批量日线（用于get_single_factor_list）
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.config import FACTOR_FALLBACK_COUNT, WARMUP_MARGIN
from ..core.utils import safe_divide, trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)


def _compute_rolling_beta(
    high: pd.Series,
    low: pd.Series,
    window: int,
) -> pd.Series:
    """
    计算滚动窗口线性回归斜率（beta）。

    对每个窗口拟合: High = alpha + beta * Low + epsilon

    Args:
        high: 最高价序列
        low: 最低价序列
        window: 回归窗口大小

    Returns:
        beta斜率序列，索引与high对齐（前window个值为NaN）
    """
    h = high.values.astype(float)
    l = low.values.astype(float)
    n = len(h)
    if n < window:
        return pd.Series(dtype=float)

    h_win = np.lib.stride_tricks.sliding_window_view(h, window)
    l_win = np.lib.stride_tricks.sliding_window_view(l, window)

    sum_x = l_win.sum(axis=1)
    sum_y = h_win.sum(axis=1)
    sum_xy = (l_win * h_win).sum(axis=1)
    sum_xx = (l_win * l_win).sum(axis=1)

    denom = window * sum_xx - sum_x * sum_x
    beta = np.where(denom != 0, (window * sum_xy - sum_x * sum_y) / denom, np.nan)

    return pd.Series(beta, index=high.index[window - 1 :])


@FactorRegistry.register("zscore", aliases=["zscore", "ZSCORE", "RSRS_Z"])
class ZScoreFactor(FactorBase):
    """RSRS Z-Score因子（阻力支撑相对强度Z分数）"""

    name = "zscore"
    category = "custom"
    description = "RSRS择时Z-Score因子，线性回归High on Low后标准化斜率"
    detail = (
        "数据来源：get_stock_daily（个股日线high/low，前复权）\n"
        "构造/计算方法：\n"
        "1. OLS回归斜率beta（18日滚动窗口）：\n"
        "   High_t = α + β × Low_t + ε_t\n"
        "   β = Σ(Low - μ_L)(High - μ_H) / Σ(Low - μ_L)²\n"
        "   解析解：β = (nΣ(Low·High) - ΣLowΣHigh) / (nΣ(Low²) - (ΣLow)²)\n"
        "2. Z-Score标准化：\n"
        "   ZScore = (β_t - mean(β_{t-17}:β_t)) / std(β_{t-17}:β_t)\n"
        "注：两阶段滚动窗口（内层18日回归，外层18日z-score）\n"
        "经济含义：RSRS（阻力支撑相对强度）指标，度量支撑位的斜率相对历史水平的偏离程度\n"
        "符号处理/解读：正值越大表示支撑斜率显著偏高（阻力增强信号），负值越大表示支撑斜率显著偏低（支撑减弱信号）\n"
        "缺失处理：数据不足18日时返回空Series\n"
        "使用场景/局限：用于大盘择时和个股支撑阻力分析；牛市中偏高，熊市中偏低"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        window: int = 18,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        if end_date:
            mask = df.index <= pd.Timestamp(end_date)
            high = high[mask]
            low = low[mask]

        betas = _compute_rolling_beta(high, low, window)
        if betas.empty:
            return pd.Series(dtype=float)

        beta_mean = betas.rolling(window=window, min_periods=window // 2).mean()
        beta_std = betas.rolling(window=window, min_periods=window // 2).std()

        zscore = safe_divide(betas - beta_mean, beta_std)

        if count is not None and count > 0:
            zscore = zscore.tail(count)

        return zscore


@FactorRegistry.register("zscore_slope", aliases=["zscore_slope", "RSRS_slope"])
class ZScoreSlopeFactor(FactorBase):
    """RSRS斜率因子（返回原始斜率beta，可选平滑）"""

    name = "zscore_slope"
    category = "custom"
    description = "RSRS斜率因子，线性回归High on Low的斜率beta"
    detail = (
        "数据来源：get_stock_daily（个股日线high/low，前复权）\n"
        "构造/计算方法：\n"
        "1. OLS回归斜率beta（18日滚动窗口）：\n"
        "   High_t = α + β × Low_t + ε_t\n"
        "   β = Σ(Low - μ_L)(High - μ_H) / Σ(Low - μ_L)²\n"
        "   解析解：β = (nΣ(Low·High) - ΣLowΣHigh) / (nΣ(Low²) - (ΣLow)²)\n"
        "2. 平滑：5日滚动均值\n"
        "   SmoothBeta_t = mean(β_{t-4}, β_{t-3}, β_{t-2}, β_{t-1}, β_t)\n"
        "注：斜率>1表示High相对Low更强（支撑强），斜率<1表示相对弱\n"
        "经济含义：RSRS原始斜率，度量支撑位的绝对强度；斜率上升表示阻力位相对支撑位在增强\n"
        "符号处理/解读：正值表示High随Low上升而上升（正相关），值越大支撑阻力趋势越强\n"
        "缺失处理：数据不足18日时返回空Series\n"
        "使用场景/局限：用于与zscore对比分析，原始斜率更适合趋势确认，zscore更适合拐点判断"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        window: int = 18,
        slope_window: int = 5,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = (
            count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT
        )

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        if "high" not in df.columns or "low" not in df.columns:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        if end_date:
            mask = df.index <= pd.Timestamp(end_date)
            high = high[mask]
            low = low[mask]

        betas = _compute_rolling_beta(high, low, window)
        if betas.empty:
            return pd.Series(dtype=float)

        smooth_beta = betas.rolling(window=slope_window, min_periods=1).mean()

        if count is not None and count > 0:
            smooth_beta = smooth_beta.tail(count)

        return smooth_beta


@FactorRegistry.register("score", aliases=["score", "SCORE", "综合得分"])
class ScoreFactor(FactorBase):
    """多因子综合评分因子"""

    name = "score"
    category = "custom"
    description = "多因子综合评分，Z-Score标准化，扩展窗口，估值因子取反"
    detail = (
        "数据来源：通过FactorRegistry调用多个注册因子（默认pe_ratio/pb_ratio/roe/inc_revenue_year_on_year）\n"
        "构造/计算方法：\n"
        "1. 扩展窗口Z-score标准化：\n"
        "   μ_t = mean(x_1, x_2, ..., x_{t-1})（历史expanding均值）\n"
        "   σ_t = std(x_1, x_2, ..., x_{t-1})（历史expanding标准差）\n"
        "   Z_t = (x_t - μ_t) / σ_t\n"
        "2. 估值因子取反（低估值为正信号）：\n"
        "   ValuationFactors = {pe_ratio, pb_ratio, ps_ratio, pcf_ratio}\n"
        "   Z_t(valuation) = -Z_t\n"
        "3. 加权求和：\n"
        "   Score = Σ(w_i × Z_i)，其中 Σw_i = 1\n"
        "注：expanding标准化使用shift(1)避免未来函数，使用滚动20日均值作为fallback\n"
        "经济含义：综合多个维度的因子评分，值越高表示综合质量越好（低估值+高盈利+高成长）\n"
        "符号处理/解读：正值表示综合评分高于历史均值，负值表示低于历史均值；绝对值越大偏离越大\n"
        "缺失处理：所有子因子计算失败时返回空Series；低频因子向前填充对齐\n"
        "使用场景/局限：用于一键式综合选股评分，权重可自定义；标准化使用expanding窗口需注意全历史均值漂移"
    )

    _valuation_factors = {"pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio"}

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        factors: list[str] | None = None,
        weights: list[float] | None = None,
        **kwargs,
    ) -> pd.Series:
        if factors is None:
            factors = ["pe_ratio", "pb_ratio", "roe", "inc_revenue_year_on_year"]
            weights = [0.25, 0.25, 0.25, 0.25]

        if weights is None:
            weights = [1.0 / len(factors)] * len(factors)

        if len(factors) != len(weights):
            weights = [1.0 / len(factors)] * len(factors)

        count = kwargs.get("count")
        # 需要更多历史数据用于Z-Score标准化
        fetch_count = (
            count
            if count is not None and count > 0
            else FACTOR_FALLBACK_COUNT + WARMUP_MARGIN
        )

        score: pd.Series | None = None

        for factor_name, weight in zip(factors, weights):
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                continue

            try:
                factor_series = factor.compute(
                    symbol, end_date=end_date, count=fetch_count
                )
            except Exception as e:
                logger.debug(
                    "ScoreFactor: factor '%s' compute failed: %s", factor_name, e
                )
                continue

            if factor_series.empty:
                continue

            # 对于低频数据（财务指标），向前填充到高频
            if len(factor_series) < fetch_count * 0.5:
                # 获取估值因子的日期索引作为参考
                if score is not None:
                    factor_series = factor_series.reindex(score.index).ffill()
                else:
                    # 先获取一个高频因子作为参考
                    ref_factor = FactorRegistry.get("pe_ratio")
                    if ref_factor:
                        ref_series = ref_factor.compute(
                            symbol, end_date=end_date, count=fetch_count
                        )
                        if not ref_series.empty:
                            factor_series = factor_series.reindex(
                                ref_series.index
                            ).ffill()

            mean_vals = factor_series.expanding(min_periods=1).mean().shift(1)
            std_vals = factor_series.expanding(min_periods=2).std().shift(1)

            rolling_mean = (
                factor_series.rolling(window=20, min_periods=5).mean().shift(1)
            )
            rolling_std = factor_series.rolling(window=20, min_periods=5).std().shift(1)

            mean_vals = mean_vals.fillna(rolling_mean)
            std_vals = std_vals.fillna(rolling_std)

            normalized = safe_divide(
                factor_series - mean_vals,
                std_vals,
                fill_value=0.0,
                near_zero_threshold=1e-12,
            )

            if factor_name in self._valuation_factors:
                normalized = -normalized

            if score is None:
                score = normalized * weight
            else:
                score = score + normalized * weight

        if score is None:
            return pd.Series(dtype=float)

        if count is not None and count > 0:
            score = score.tail(count)

        score = score.dropna()

        return score

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        factors = kwargs.get("factors")
        weights = kwargs.get("weights")
        if factors is None:
            factors = ["pe_ratio", "pb_ratio", "roe", "inc_revenue_year_on_year"]
            weights = [0.25, 0.25, 0.25, 0.25]

        if weights is None:
            weights = [1.0 / len(factors)] * len(factors)

        if len(factors) != len(weights):
            weights = [1.0 / len(factors)] * len(factors)

        score_df: pd.DataFrame | None = None

        for factor_name, weight in zip(factors, weights, strict=False):
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                continue

            try:
                if hasattr(factor, "compute_batch"):
                    factor_df = factor.compute_batch(
                        symbols,
                        end_date=end_date,
                        start_date=start_date,
                        _ctx=_ctx,
                        **kwargs,
                    )
                else:
                    factor_df = get_single_factor_list(
                        factor_name, symbols, end_date=end_date, **kwargs
                    )
            except Exception as e:
                logger.debug(
                    "ScoreFactor: factor '%s' compute_batch failed: %s",
                    factor_name,
                    e,
                )
                continue

            if factor_df is None or factor_df.empty:
                continue

            # Forward fill for low-frequency factors
            if len(factor_df) < 100:
                factor_df = factor_df.reindex(
                    pd.date_range(
                        factor_df.index.min(), factor_df.index.max(), freq="B"
                    )
                ).ffill()

            # Per-symbol expanding Z-score
            mean_vals = factor_df.apply(
                lambda col: col.expanding(min_periods=1).mean().shift(1)
            )
            std_vals = factor_df.apply(
                lambda col: col.expanding(min_periods=2).std().shift(1)
            )

            rolling_mean = factor_df.apply(
                lambda col: col.rolling(window=20, min_periods=5).mean().shift(1)
            )
            rolling_std = factor_df.apply(
                lambda col: col.rolling(window=20, min_periods=5).std().shift(1)
            )

            mean_vals = mean_vals.fillna(rolling_mean)
            std_vals = std_vals.fillna(rolling_std)

            normalized = safe_divide(
                factor_df - mean_vals,
                std_vals,
                fill_value=0.0,
                near_zero_threshold=1e-12,
            )

            if factor_name in self._valuation_factors:
                normalized = -normalized

            if score_df is None:
                score_df = normalized * weight
            else:
                score_df = score_df + normalized * weight

        if score_df is None:
            return pd.DataFrame()

        count = kwargs.get("count")
        if count is not None and count > 0:
            score_df = score_df.tail(count)

        return score_df.dropna(how="all")


def get_single_factor_list(
    factor_name: str,
    symbols: list[str] | None = None,
    end_date: str | None = None,
    count: int | None = None,
    **kwargs,
) -> pd.DataFrame:
    """
    获取单个因子在多个证券上的值。

    JoinQuant风格API：返回DataFrame，index为日期，columns为证券代码。

    Args:
        factor_name: 因子名称
        symbols: 证券代码列表
        end_date: 截止日期
        count: 历史数据数量

    Returns:
        因子值矩阵
    """
    if symbols is None:
        return pd.DataFrame()

    try:
        factor = FactorRegistry.get(factor_name)
    except ValueError:
        return pd.DataFrame()

    result = {}
    for symbol in symbols:
        try:
            series = factor.compute(symbol, end_date=end_date, count=count, **kwargs)
            if not series.empty:
                result[symbol] = series
        except Exception as e:
            logger.debug(
                "get_single_factor_list: factor '%s' compute failed for %s: %s",
                factor_name,
                symbol,
                e,
            )
            continue

    if not result:
        return pd.DataFrame()

    return pd.DataFrame(result)


@FactorRegistry.register("combined_factor", aliases=["COMBINED_FACTOR"])
class CombinedFactor(FactorBase):
    name = "combined_factor"
    category = "custom"
    description = "多因子组合因子"
    detail = (
        "数据来源：通过FactorRegistry调用多个注册因子（默认rsi_14/volatility_20/momentum_10）\n"
        "构造/计算方法：\n"
        "支持多种组合方法：\n"
        "1. equal（等权平均）：mean(f_1, f_2, ..., f_k)\n"
        "2. rank（百分位秩平均）：mean(rank(f_1), rank(f_2), ..., rank(f_k))\n"
        "3. zscore（扩展窗口标准化平均）：\n"
        "   Z_t = (f_t - mean(f_{t-1})) / std(f_{t-1})，再mean()\n"
        "4. weighted（自定义权重加权平均）：Σ(w_i × f_i)，Σw_i=1\n"
        "公式：Combined = mean(rank(f_1), rank(f_2), ..., rank(f_k)) for method='rank'\n"
        "注：rank方法将各因子转换为[0,1]百分位秩，可消除因子量纲差异\n"
        "经济含义：将多个因子信号合成为一个综合性指标，降低单因子噪音\n"
        "符号处理/解读：取决于组合方法，正值表示综合信号偏多\n"
        "缺失处理：所有子因子计算失败时返回空Series\n"
        "使用场景/局限：用于多因子信号融合和策略集成，可根据不同市场环境选择不同组合方法"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        factors: list[str] | None = None,
        weights: list[float] | None = None,
        method: str = "weighted",
        **kwargs,
    ) -> pd.Series:
        from .base import FactorRegistry

        if factors is None:
            factors = ["rsi_14", "volatility_20", "momentum_10"]

        factor_values = {}
        for factor_name in factors:
            try:
                factor = FactorRegistry.get(factor_name)
            except ValueError:
                continue
            try:
                value = factor.compute(symbol, end_date, **kwargs)
                if isinstance(value, pd.Series) and not value.empty:
                    factor_values[factor_name] = value
            except Exception as e:
                logger.warning(f"CombinedFactor: {factor_name} failed: {e}")

        if not factor_values:
            return pd.Series(dtype=float)

        df_factors = pd.DataFrame(factor_values)

        if method == "equal":
            result = df_factors.mean(axis=1)
        elif method == "rank":
            ranked = df_factors.rank(pct=True, axis=0)
            result = ranked.mean(axis=1)
        elif method == "zscore":
            mean_vals = df_factors.expanding(min_periods=2).mean().shift(1)
            std_vals = df_factors.expanding(min_periods=2).std().shift(1)
            standardized = (df_factors - mean_vals) / std_vals.replace(0, np.nan)
            result = standardized.mean(axis=1)
        elif method == "weighted":
            if weights is None:
                weights = [1.0 / len(df_factors.columns)] * len(df_factors.columns)

            weights_array = np.array(weights[: len(df_factors.columns)])
            weights_array = weights_array / weights_array.sum()

            result = (df_factors * weights_array).sum(axis=1)
        else:
            result = df_factors.mean(axis=1)

        count = kwargs.get("count")
        return trim_result(result, count)


@FactorRegistry.register("factor_momentum", aliases=["FACTOR_MOMENTUM"])
class FactorMomentumFactor(FactorBase):
    name = "factor_momentum"
    category = "momentum"
    description = "因子动量因子"
    detail = (
        "数据来源：通过FactorRegistry调用其他因子作为输入源\n"
        "构造/计算方法：\n"
        "公式：FactorMomentum = (F_t - F_{t-n}) / |F_{t-n}|\n"
        "其中 n=lookback（默认20）\n"
        "等价于：FactorMomentum = F_t / F_{t-n} - 1\n"
        "步骤：\n"
        "1. 获取底层因子值序列 F = factor.compute(symbol)\n"
        "2. 计算历史值 F_past = F.shift(lookback)\n"
        "3. 动量 = (F - F_past) / |F_past|\n"
        "注：衡量因子自身在过去一段时间内的变化趋势，是'因子的因子'\n"
        "经济含义：度量某个因子自身在过去一段时间内的变化趋势，因子的因子\n"
        "符号处理/解读：正值表示因子值在上升，负值表示因子值在下降\n"
        "缺失处理：底层因子计算失败时返回空Series；分母为0时设为NaN\n"
        "使用场景/局限：用于捕捉因子值的趋势变化，可作为因子择时和动态权重调整的依据"
    )

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        factor_name: str = "rsi_14",
        lookback: int = 20,
        **kwargs,
    ) -> pd.Series:
        from .base import FactorRegistry

        try:
            factor = FactorRegistry.get(factor_name)
        except ValueError:
            return pd.Series(dtype=float)

        try:
            count = kwargs.get("count")
            fetch_count = max(lookback + (count or 0) + 50, lookback + 100)

            # Remove count from kwargs to avoid duplicate parameter conflict
            safe_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
            factor_values = factor.compute(
                symbol, end_date=end_date, count=fetch_count, **safe_kwargs
            )

            if factor_values.empty:
                return pd.Series(dtype=float)

            factor_past = factor_values.shift(lookback)

            result = safe_divide(factor_values - factor_past, factor_past.abs())
            result = result.replace([np.inf, -np.inf], np.nan)

            return trim_result(result, count)
        except Exception as e:
            logger.warning(
                "FactorMomentumFactor: compute failed for symbol=%s: %s", symbol, e
            )
            return pd.Series(dtype=float)


__all__ = [
    "CombinedFactor",
    "FactorMomentumFactor",
    "ScoreFactor",
    "ZScoreFactor",
    "ZScoreSlopeFactor",
    "get_single_factor_list",
]
