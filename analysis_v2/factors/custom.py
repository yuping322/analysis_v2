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
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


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
    betas = []

    for i in range(window, len(high)):
        low_window = low.iloc[i - window : i].values
        high_window = high.iloc[i - window : i].values

        try:
            n = len(low_window)
            sum_x = np.sum(low_window)
            sum_y = np.sum(high_window)
            sum_xy = np.sum(low_window * high_window)
            sum_xx = np.sum(low_window * low_window)

            beta = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x * sum_x)
            betas.append(beta)
        except Exception:
            betas.append(np.nan)

    return pd.Series(betas, index=high.index[window:])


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
        fetch_count = count if count is not None and count > 0 else 250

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
        fetch_count = count if count is not None and count > 0 else 250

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
        fetch_count = count if count is not None and count > 0 else 250

        score: Optional[pd.Series] = None

        for factor_name, weight in zip(factors, weights):
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                continue

            try:
                factor_series = factor.compute(symbol, end_date=end_date, count=fetch_count)
            except Exception:
                continue

            if factor_series.empty:
                continue

            mean_vals = factor_series.expanding(min_periods=1).mean().shift(1)
            std_vals = factor_series.expanding(min_periods=2).std().shift(1)

            rolling_mean = factor_series.rolling(window=20, min_periods=5).mean().shift(1)
            rolling_std = factor_series.rolling(window=20, min_periods=5).std().shift(1)

            mean_vals = mean_vals.fillna(rolling_mean)
            std_vals = std_vals.fillna(rolling_std)

            if std_vals.min() > 0:
                normalized = (factor_series - mean_vals) / std_vals
            else:
                normalized = factor_series - mean_vals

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
        except Exception:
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
                except Exception:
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
        
        def _trim_result(result, count):
            if count is not None and count > 0:
                return result.tail(count)
            return result
            
        count = kwargs.get("count")
        return _trim_result(result, count)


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
            factor_values = factor.compute(symbol, end_date=end_date, count=fetch_count, **kwargs)
            
            if factor_values.empty:
                return pd.Series(dtype=float)
            
            factor_past = factor_values.shift(lookback)
            
            result = safe_divide(factor_values - factor_past, factor_past.abs())
            result = result.replace([np.inf, -np.inf], np.nan)
            
            def _trim_result(result, count):
                if count is not None and count > 0:
                    return result.tail(count)
                return result
                
            return _trim_result(result, count)
        except Exception:
            return pd.Series(dtype=float)

__all__ = [
    "ZScoreFactor",
    "ZScoreSlopeFactor",
    "ScoreFactor",
    "CombinedFactor",
    "FactorMomentumFactor",
    "get_single_factor_list",
]
