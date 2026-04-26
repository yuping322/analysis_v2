"""因子计算器 - 使用 FactorRegistry 注册表

从天级别批量计算所有因子。
通过 DataLoader 预加载数据，避免重复 API 请求。
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import pandas as pd
import numpy as np

from ..factors.base import FactorRegistry
from ..factors.preprocess import Preprocessor, neutralize_cross_section

logger = logging.getLogger(__name__)

from analysis_v2.core.config import NEUTRALIZE_SKIP_FACTORS

# 申万一级28个行业因子名（不做后处理）
try:
    from ..factors.industry import get_industry_factor_names
    INDUSTRY_FACTORS = set(get_industry_factor_names())
except ImportError:
    INDUSTRY_FACTORS = set()


@dataclass
class FactorResult:
    """因子计算结果"""
    df: pd.DataFrame
    errors: List[dict] = field(default_factory=list)


class FactorComputer:
    """因子计算器

    使用 FactorRegistry 批量计算因子。
    数据通过 DataLoader 预加载，避免重复 API 请求。

    后处理标准流程:
        1. winsorize（去极值）
        2. neutralize（行业+市值中性化，size 因子自动跳过）
        3. standardize（标准化）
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
        data_loader=None,
    ) -> FactorResult:
        """计算所有因子

        Args:
            date: 目标日期 (YYYY-MM-DD)
            symbols: 股票列表
            data_loader: DataLoader 实例（已调用 load_all），如果为 None 则从 API 实时拉取

        Returns:
            FactorResult: 包含因子 DataFrame 和错误信息列表
        """
        logger.info("Computing %d factors for %d symbols on %s",
                    len(self.factor_names), len(symbols), date)

        old_ds = None

        if data_loader:
            from ..data.abstract_data_source import DataSourceContext
            old_ds = DataSourceContext.get_data_source()
            DataSourceContext.set_data_source(data_loader)

        errors = []
        try:
            results = FactorRegistry.compute_factors_batch(
                names=self.factor_names,
                symbols=symbols,
                end_date=date,
                count=self.lookback_days,
            )
        except Exception as e:
            logger.error("FactorRegistry.compute_factors_batch failed: %s", e)
            results = {}
            for name in self.factor_names:
                errors.append({"factor": name, "error": str(e)})
        finally:
            if data_loader and old_ds:
                from ..data.abstract_data_source import DataSourceContext
                DataSourceContext.set_data_source(old_ds)

        merged = self._merge_results(results, date, symbols)

        if merged.empty and not errors:
            logger.warning("No factor results computed")
        elif merged.empty and errors:
            logger.warning("All factors failed: %s", errors[:5])

        if not merged.empty:
            merged = self._apply_postprocess(merged, symbols, date)

        logger.info("Factor computation complete: %d rows, %d columns, %d errors",
                    len(merged), len(merged.columns), len(errors))

        return FactorResult(df=merged, errors=errors)

    def _merge_results(self, results: dict, date: str, symbols: List[str]) -> pd.DataFrame:
        """将 FactorRegistry 返回的 dict 合并为一个合并为一个 DataFrame

        FactorRegistry.compute_factors_batch 返回:
            {
                "ma_5": DataFrame(index=Date, columns=Symbols),
                "macd": DataFrame(index=Date, columns=["macd_dif_000001.SZ", ...]),
                ...
            }

        转换为:
            DataFrame: date, symbol, ma_5, macd_dif, macd_dea, macd_hist, ...
        """
        if not results:
            return pd.DataFrame()

        all_data = {}
        symbol_set = set(symbols)

        for factor_name, df in results.items():
            if df is None or (isinstance(df, pd.DataFrame) and df.empty):
                continue

            if isinstance(df, pd.Series):
                df = df.to_frame(factor_name)

            if not isinstance(df, pd.DataFrame):
                continue

            columns = df.columns.tolist()

            if len(columns) == 0:
                continue

            is_multi_col = self._detect_multi_column(columns, symbol_set)

            if len(df) == 0:
                continue

            last_row = df.iloc[-1]

            if is_multi_col:
                for col in columns:
                    subcol, symbol = self._parse_multi_column(col, symbol_set)
                    if symbol is None:
                        continue
                    key = (date, symbol)
                    if key not in all_data:
                        all_data[key] = {"date": date, "symbol": symbol}
                    all_data[key][subcol] = last_row[col]
            else:
                for col in columns:
                    if col not in symbol_set:
                        continue
                    key = (date, col)
                    if key not in all_data:
                        all_data[key] = {"date": date, "symbol": col}
                    all_data[key][factor_name] = last_row[col]

        if not all_data:
            return pd.DataFrame()

        return pd.DataFrame(list(all_data.values()))

    def _detect_multi_column(self, columns: List[str], symbol_set: set) -> bool:
        """判断是否为多列因子（如 macd → macd_dif, macd_dea, macd_hist）

        多列因子的列名格式为: {subcol}_{symbol}
        单列因子的列名格式为: {symbol}
        """
        if len(columns) <= 1:
            return False

        for col in columns:
            parts = col.rsplit("_", 1)
            if len(parts) == 2 and parts[1] in symbol_set:
                return True

        return False

    def _parse_multi_column(self, col: str, symbol_set: set):
        """解析多列因子的列名，返回 (subcol, symbol)

        例如: "macd_dif_000001.SZ" → ("macd_dif", "000001.SZ")
        """
        parts = col.rsplit("_", 1)
        if len(parts) == 2 and parts[1] in symbol_set:
            return parts[0], parts[1]
        return col, None

    def _apply_postprocess(
        self,
        df: pd.DataFrame,
        symbols: List[str],
        date: str,
    ) -> pd.DataFrame:
        """应用后处理（winsorize → neutralize → standardize）

        标准流程:
            1. winsorize（去极值，skip size和industry因子）
            2. neutralize（行业+市值中性化，skip size和industry因子）
            3. standardize（标准化，skip industry因子）
        """
        factor_cols = self._get_factor_cols(df)
        if not factor_cols:
            return df

        skip_postprocess = NEUTRALIZE_SKIP_FACTORS | INDUSTRY_FACTORS

        if self.postprocess.get("winsorize", {}).get("enabled"):
            winsorize_cols = [c for c in factor_cols if c not in skip_postprocess]
            if winsorize_cols:
                df = self._winsorize_cs(df, winsorize_cols)

        neutralize_cols = [c for c in factor_cols if c not in skip_postprocess]
        if neutralize_cols:
            df = self._neutralize_cs(df, neutralize_cols, symbols, date)

        if self.postprocess.get("standardize", {}).get("enabled"):
            standardize_cols = [c for c in factor_cols if c not in INDUSTRY_FACTORS]
            if standardize_cols:
                df = self._standardize_cs(df, standardize_cols)

        return df

    def _neutralize_cs(
        self,
        df: pd.DataFrame,
        factor_cols: List[str],
        symbols: List[str],
        date: str,
    ) -> pd.DataFrame:
        """截面中性化（行业+市值）"""
        # 获取行业分类
        industry_series = self._get_industry_data(symbols)
        if industry_series is None:
            logger.warning("Industry data not available, skipping neutralization")
            return df

        # 获取市值数据
        size_df = self._get_size_data(symbols)
        if size_df is None:
            logger.warning("Market cap data not available, skipping neutralization")
            return df

        # 转为宽表格式
        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = neutralize_cross_section(
                        wide[col], industry_series, size_df
                    )
        else:
            wide = neutralize_cross_section(wide, industry_series, size_df)

        long = wide.stack(dropna=False).reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long

    def _get_industry_data(self, symbols: List[str]) -> Optional[pd.Series]:
        """获取行业分类数据"""
        try:
            from ..data.abstract_data_source import DataSourceContext
            ds = DataSourceContext.get_data_source()
            industry = ds.get_industry_classification(symbols)
            if isinstance(industry, pd.DataFrame):
                if "symbol" in industry.columns and "industry" in industry.columns:
                    series = industry.set_index("symbol")["industry"]
                else:
                    series = industry.iloc[:, 0]
                series.index = series.index.astype(str)
                return series
            return industry
        except Exception as e:
            logger.warning("Failed to load industry classification: %s", e)
            return None

    def _get_size_data(self, symbols: List[str]) -> Optional[pd.DataFrame]:
        """获取市值数据"""
        try:
            from ..data.abstract_data_source import DataSourceContext
            ds = DataSourceContext.get_data_source()
            size_data = ds.get_valuation_batch(symbols)
            if isinstance(size_data, dict):
                size_matrix = {}
                for s, df in size_data.items():
                    if not df.empty and "market_cap" in df.columns:
                        size_matrix[s] = df["market_cap"]
                if size_matrix:
                    return pd.DataFrame(size_matrix)
            elif isinstance(size_data, pd.DataFrame):
                return size_data
            return None
        except Exception as e:
            logger.warning("Failed to load market cap data: %s", e)
            return None

    def _winsorize_cs(self, df: pd.DataFrame, factor_cols: List[str]) -> pd.DataFrame:
        """截面 winsorize，使用 Preprocessor.winsorize_cs 批量处理"""
        n = self.postprocess.get("winsorize", {}).get("n", 3.0)

        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = self.preprocessor.winsorize_cs(wide[col], n=n)
        else:
            wide = self.preprocessor.winsorize_cs(wide, n=n)

        long = wide.stack(dropna=False).reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long

    def _standardize_cs(self, df: pd.DataFrame, factor_cols: List[str]) -> pd.DataFrame:
        """截面 standardize，使用 Preprocessor.standardize_cs 批量处理"""
        method = self.postprocess.get("standardize", {}).get("method", "zscore")
        winsorize_first = self.postprocess.get("winsorize", {}).get("enabled", True)
        winsorize_n = self.postprocess.get("winsorize", {}).get("n", 3.0)

        wide = df.pivot(index="date", columns="symbol", values=factor_cols)

        if wide.columns.nlevels > 1:
            for col in factor_cols:
                if col in wide.columns:
                    wide[col] = self.preprocessor.standardize_cs(
                        wide[col], method=method,
                        winsorize_first=winsorize_first, winsorize_n=winsorize_n,
                    )
        else:
            wide = self.preprocessor.standardize_cs(
                wide, method=method,
                winsorize_first=winsorize_first, winsorize_n=winsorize_n,
            )

        long = wide.stack(dropna=False).reset_index()
        long.columns = ["date", "symbol"] + factor_cols

        meta_cols = [c for c in df.columns if c not in ["date", "symbol"] + factor_cols and not c.startswith("raw_")]
        if meta_cols:
            long = long.merge(df[["date", "symbol"] + meta_cols].drop_duplicates(),
                              on=["date", "symbol"], how="left")

        return long

    def _get_factor_cols(self, df: pd.DataFrame) -> List[str]:
        """获取因子列（排除 date, symbol 和 raw_ 前缀列）"""
        return [
            c for c in df.columns
            if c not in ["date", "symbol"] and not c.startswith("raw_")
        ]
