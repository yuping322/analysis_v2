"""
因子批处理引擎
"""
import pandas as pd
import numpy as np
import logging
from typing import List, Optional, Dict, Any
from .base import FactorRegistry, FactorCache
from .processors import CrossSectionalProcessor

logger = logging.getLogger(__name__)

class FactorBatchEngine:
    """
    因子批处理引擎：负责协调多股票、多因子的批量计算，并应用截面算子。
    这是提升性能的核心层。
    """

    def __init__(self, data_source=None):
        from ..core.interface import DataSourceContext
        self.data_source = data_source or DataSourceContext.get_data_source()

    def compute(
        self,
        names: List[str],
        symbols: List[str],
        end_date: Optional[str] = None,
        is_neutralize: bool = False,
        is_rank: bool = False,
        is_standardize: bool = False,
        **kwargs
    ) -> Dict[str, pd.DataFrame]:
        """
        一键式批量计算因子
        
        Args:
            names: 因子名称列表
            symbols: 股票列表
            end_date: 结束日期
            is_neutralize: 是否进行中性化
            is_rank: 是否进行截面排名
            is_standardize: 是否进行标准化
            
        Returns:
            字典: {factor_name: DataFrame(index=Date, columns=Symbols)}
        """
        # 1. 批量计算原子因子
        results = FactorRegistry.compute_factors_batch(names, symbols, end_date, **kwargs)
        
        # 2. 如果需要中性化，先准备好中性化所需的基础数据（行业、市值）
        industry_series = None
        size_df = None
        if is_neutralize:
            industry_series = self.data_source.get_industry_classification(symbols)
            # 简化：如果返回的是 DF，取第一列作为 Series
            if isinstance(industry_series, pd.DataFrame):
                industry_series = industry_series.iloc[:, 0]
            
            size_df = self.data_source.get_valuation_batch(symbols, end_date=end_date)
            # get_valuation_batch 可能返回 Dict[symbol, DF]，需要转为矩阵
            if isinstance(size_df, dict):
                size_matrix = {}
                for s, df in size_df.items():
                    if not df.empty and 'market_cap' in df.columns:
                        size_matrix[s] = df['market_cap']
                size_df = pd.DataFrame(size_matrix)

        # 3. 应用后处理算子
        processed_results = {}
        for name, df in results.items():
            temp_df = df.copy()
            
            # 去极值 (中性化前通常建议去极值)
            if is_neutralize or is_standardize:
                temp_df = CrossSectionalProcessor.winsorize(temp_df)
                
            if is_neutralize and industry_series is not None and size_df is not None:
                temp_df = CrossSectionalProcessor.neutralize(temp_df, industry_series, size_df)
                
            if is_standardize:
                temp_df = CrossSectionalProcessor.standardize(temp_df)
                
            if is_rank:
                temp_df = CrossSectionalProcessor.rank(temp_df)
                
            processed_results[name] = temp_df
            
        return processed_results
