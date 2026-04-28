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

from typing import Optional, List
import logging
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide, trim_result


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

    return pd.Series(beta, index=high.index[window - 1:])


@FactorRegistry.register("zscore", aliases=["zscore", "ZSCORE", "RSRS_Z"])
class ZScoreFactor(FactorBase):
    """RSRS Z-Score因子（阻力支撑相对强度Z分数）"""

    name = "zscore"
    category = "custom"
    description = "RSRS择时Z-Score因子，线性回归High on Low后标准化斜率"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 18,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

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

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        window: int = 18,
        slope_window: int = 5,
        **kwargs,
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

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

    _valuation_factors = {"pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio"}

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factors: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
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
        fetch_count = count if count is not None and count > 0 else 500

        score: Optional[pd.Series] = None

        for factor_name, weight in zip(factors, weights):
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                continue

            try:
                factor_series = factor.compute(symbol, end_date=end_date, count=fetch_count)
            except Exception as e:
                logger.debug("ScoreFactor: factor '%s' compute failed: %s", factor_name, e)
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
                        ref_series = ref_factor.compute(symbol, end_date=end_date, count=fetch_count)
                        if not ref_series.empty:
                            factor_series = factor_series.reindex(ref_series.index).ffill()

            mean_vals = factor_series.expanding(min_periods=1).mean().shift(1)
            std_vals = factor_series.expanding(min_periods=2).std().shift(1)

            rolling_mean = factor_series.rolling(window=20, min_periods=5).mean().shift(1)
            rolling_std = factor_series.rolling(window=20, min_periods=5).std().shift(1)

            mean_vals = mean_vals.fillna(rolling_mean)
            std_vals = std_vals.fillna(rolling_std)

            std_vals_safe = std_vals.replace(0, np.nan)
            normalized = (factor_series - mean_vals) / std_vals_safe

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


def get_single_factor_list(
    factor_name: str,
    symbols: Optional[List[str]] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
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

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return pd.DataFrame()

    result = {}
    for symbol in symbols:
        try:
            series = factor.compute(symbol, end_date=end_date, count=count, **kwargs)
            if not series.empty:
                result[symbol] = series
        except Exception as e:
            logger.debug("get_single_factor_list: factor '%s' compute failed for %s: %s", factor_name, symbol, e)
            continue

    if not result:
        return pd.DataFrame()

    return pd.DataFrame(result)





@FactorRegistry.register("combined_factor", aliases=["COMBINED_FACTOR"])
class CombinedFactor(FactorBase):
    name = "combined_factor"
    category = "multi_factor"
    description = "多因子组合因子"
    
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factors: Optional[List[str]] = None,
        weights: Optional[List[float]] = None,
        method: str = "weighted",
        **kwargs
    ) -> pd.Series:
        from .base import FactorRegistry
        
        if factors is None:
            factors = ["rsi_14", "volatility_20", "momentum_10"]
        
        factor_values = {}
        for factor_name in factors:
            factor = FactorRegistry.get(factor_name)
            if factor is not None:
                try:
                    value = factor.compute(symbol, end_date, **kwargs)
                    if isinstance(value, pd.Series) and not value.empty:
                        factor_values[factor_name] = value
                except Exception as e:
                    logger.debug("CombinedFactor: factor '%s' compute failed: %s", factor_name, e)
                    pass
        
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
            
            weights_array = np.array(weights[:len(df_factors.columns)])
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
    
    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
        factor_name: str = "rsi_14",
        lookback: int = 20,
        **kwargs
    ) -> pd.Series:
        from .base import FactorRegistry
        
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            return pd.Series(dtype=float)
        
        try:
            count = kwargs.get("count")
            fetch_count = max(lookback + (count or 0) + 50, lookback + 100)
            
            # Remove count from kwargs to avoid duplicate parameter conflict
            safe_kwargs = {k: v for k, v in kwargs.items() if k != "count"}
            factor_values = factor.compute(symbol, end_date=end_date, count=fetch_count, **safe_kwargs)
            
            if factor_values.empty:
                return pd.Series(dtype=float)
            
            factor_past = factor_values.shift(lookback)
            
            result = safe_divide(factor_values - factor_past, factor_past.abs())
            result = result.replace([np.inf, -np.inf], np.nan)
            
            return trim_result(result, count)
        except Exception as e:
            logger.debug("FactorMomentumFactor: compute failed: %s", e)
            return pd.Series(dtype=float)

__all__ = [
    "ZScoreFactor",
    "ZScoreSlopeFactor",
    "ScoreFactor",
    "CombinedFactor",
    "FactorMomentumFactor",
    "get_single_factor_list",
]
