"""market_data 包

行情数据接口校验模块，包含：
- get_stock_daily: 单只股票日线行情
- get_stock_daily_batch: 批量股票日线行情
- get_stock_minute: 单只股票分钟行情
- get_call_auction: 集合竞价数据
"""

from . import get_stock_daily

__all__ = ["get_stock_daily"]