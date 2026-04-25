"""因子计算器 - 使用 FactorRegistry 注册表

从天级别批量计算所有因子。
通过 CachedDataSource 预加载数据，避免重复 API 请求。
"""

import logging
from typing import Dict, List, Optional

import pandas as pd

from ..factors import FactorRegistry
from ..factors.preprocess import Preprocessor

logger = logging.getLogger(__name__)


class CachedDataSource:
    """缓存数据源 - 从预加载的数据返回，不发 API 请求

    用于 daily_job 批量计算时，避免因子计算时重复请求 API。
    """

    def __init__(self, daily_data: Dict[str, pd.DataFrame]):
        """初始化

        Args:
            daily_data: Dict[symbol, DataFrame]，从 get_stock_daily_batch 返回的数据
        """
        self._daily = daily_data

    def get_stock_daily(
        self,
        symbol: str,
        start_date=None,
        end_date=None,
        count=None,
        adjust="qfq",
    ) -> pd.DataFrame:
        """获取单只股票日线，从预加载数据返回"""
        if symbol not in self._daily:
            return pd.DataFrame()

        df = self._daily[symbol].copy()

        if df.empty:
            return df

        if df.index.name == "date":
            df = df.reset_index()

        if count is not None and count > 0:
            df = df.tail(count)

        return df

    def get_stock_daily_batch(
        self,
        symbols: List[str],
        start_date=None,
        end_date=None,
        count=None,
        adjust="qfq",
    ) -> Dict[str, pd.DataFrame]:
        """批量获取，直接返回预加载数据"""
        result = {}
        for symbol in symbols:
            if symbol in self._daily:
                result[symbol] = self.get_stock_daily(symbol, start_date, end_date, count, adjust)
        return result

    def get_valuation(self, symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """估值数据暂不支持"""
        return pd.DataFrame()

    def get_index_daily(self, index_symbol, start_date=None, end_date=None, count=None) -> pd.DataFrame:
        """指数日线暂不支持"""
        return pd.DataFrame()

    def get_index_valuation(self, index_symbol, start_date=None, end_date=None) -> pd.DataFrame:
        """指数估值暂不支持"""
        return pd.DataFrame()

    def get_industry_classification(self, symbols: List[str]) -> pd.DataFrame:
        """行业分类暂不支持"""
        return pd.DataFrame()


class FactorComputer:
    """因子计算器

    使用 FactorRegistry 批量计算因子。
    数据通过 CachedDataSource 预加载，避免重复 API 请求。
    """

    def __init__(
        self,
        factor_names: Optional[List[str]] = None,
        postprocess: Optional[dict] = None,
        lookback_days: int = 250,
    ):
        """初始化

        Args:
            factor_names: 要计算的因子列表，None 则使用 config 中的 ALL_FACTORS
            postprocess: 后处理配置
            lookback_days: 历史数据天数
        """
        from .config import ALL_FACTORS, POSTPROCESS

        self.factor_names = factor_names or ALL_FACTORS
        self.postprocess = postprocess or POSTPROCESS
        self.lookback_days = lookback_days
        self.preprocessor = Preprocessor()

    def compute(
        self,
        date: str,
        symbols: List[str],
        daily_data: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> pd.DataFrame:
        """计算所有因子

        Args:
            date: 目标日期 (YYYY-MM-DD)
            symbols: 股票列表
            daily_data: 预加载的日线数据，如果为 None 则从 API 实时拉取

        Returns:
            DataFrame: date, symbol, factor1, factor2, ...
        """
        logger.info("Computing %d factors for %d symbols on %s",
                    len(self.factor_names), len(symbols), date)

        cached_ds = None
        old_ds = None

        if daily_data:
            cached_ds = CachedDataSource(daily_data)
            from ..core.interface import DataSourceContext
            old_ds = DataSourceContext.get_data_source()
            DataSourceContext.set_data_source(cached_ds)

        try:
            results = FactorRegistry.compute_factors_batch(
                names=self.factor_names,
                symbols=symbols,
                end_date=date,
                count=self.lookback_days,
            )
        finally:
            if cached_ds and old_ds:
                DataSourceContext.set_data_source(old_ds)

        merged = self._merge_results(results, date)

        if merged.empty:
            logger.warning("No factor results computed")
            return merged

        if self.postprocess.get("winsorize", {}).get("enabled"):
            merged = self._winsorize(merged)

        if self.postprocess.get("standardize", {}).get("enabled"):
            merged = self._standardize(merged)

        logger.info("Factor computation complete: %d rows, %d columns",
                    len(merged), len(merged.columns))

        return merged

    def _merge_results(self, results: dict, date: str) -> pd.DataFrame:
        """将 FactorRegistry 返回的 dict 合并为一个 DataFrame

        FactorRegistry.compute_factors_batch 返回:
            {
                "ma_5": DataFrame(index=date, columns=symbols),
                "macd": DataFrame(index=date, columns=[dif, dea, hist]),
                ...
            }

        转换为:
            DataFrame: date, symbol, ma_5, macd_dif, macd_dea, macd_hist, ...
        """
        if not results:
            return pd.DataFrame()

        rows = []

        for factor_name, df in results.items():
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                continue

            if isinstance(df, pd.Series):
                df = df.to_frame(factor_name)

            if not isinstance(df, pd.DataFrame):
                continue

            cols = df.columns.tolist()

            for col in cols:
                factor_col_name = f"{factor_name}_{col}" if len(cols) > 1 else factor_name

                for symbol in df.index:
                    value = df.loc[symbol, col] if col in df.columns else None
                    rows.append({
                        "date": date,
                        "symbol": symbol,
                        factor_col_name: value,
                    })

        if not rows:
            return pd.DataFrame()

        result_df = pd.DataFrame(rows)

        result_df = result_df.groupby(["date", "symbol"]).first().reset_index()

        return result_df

    def _winsorize(self, df: pd.DataFrame) -> pd.DataFrame:
        """截面 winsorize"""
        if df.empty:
            return df

        factor_cols = self._get_factor_cols(df)
        if not factor_cols:
            return df

        df = df.copy()

        for col in factor_cols:
            series = df[["symbol", col]].set_index("symbol")[col]
            series = self.preprocessor.winsorize(series, n=3.0)
            df[col] = series.values

        return df

    def _standardize(self, df: pd.DataFrame) -> pd.DataFrame:
        """截面 standardize"""
        if df.empty:
            return df

        factor_cols = self._get_factor_cols(df)
        if not factor_cols:
            return df

        df = df.copy()

        for col in factor_cols:
            series = df[["symbol", col]].set_index("symbol")[col]
            series = self.preprocessor.standardize(series)
            df[col] = series.values

        return df

    def _get_factor_cols(self, df: pd.DataFrame) -> List[str]:
        """获取因子列（排除 date, symbol 和 raw_ 前缀列）"""
        return [
            c for c in df.columns
            if c not in ["date", "symbol"] and not c.startswith("raw_")
        ]
