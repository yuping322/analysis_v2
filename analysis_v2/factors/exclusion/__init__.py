"""Stock exclusion filters (ST, 退市, 停牌).

提供可被 backtest / factor pipeline 复用的硬过滤模块, 当前实现:
  - STFilter: 读取 data_cache/market_data/meta/st_history/* 提供 PIT-aware ST 过滤
"""

from .st_filter import STFilter, is_st, st_set_for_date

__all__ = ["STFilter", "is_st", "st_set_for_date"]
