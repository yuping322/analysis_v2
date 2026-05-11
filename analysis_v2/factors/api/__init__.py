"""
因子统一对外输出层

提供干净、整洁的 API 用于因子查询、预处理和输出。

使用示例:
    from analysis_v2.factors import FactorAPI

    api = FactorAPI()

    # 链式查询
    result = (
        api.query()
        .securities("000001.XSHE", "000002.XSHE")
        .factors("pe_ratio", "pb_ratio", "ma_5", "rsi_14")
        .date_range("2024-01-01", "2024-06-30")
        .winsorize()
        .standardize()
        .run()
    )

    # 多种输出格式
    df_wide = result.to_wide()
    df_long = result.to_long()
"""

from __future__ import annotations

from .cached import CachedFactorAPI, CachedQueryBuilder
from .core import FactorAPI
from .query import QueryBuilder
from .result import FactorResult

__all__ = [
    "CachedFactorAPI",
    "CachedQueryBuilder",
    "FactorAPI",
    "FactorResult",
    "QueryBuilder",
]
