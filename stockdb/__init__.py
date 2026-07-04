"""StockDB - 开源复刻版 A 股 K 线数据库。

与闭源 StockDB 保持 API 兼容：
    from stockdb import init, rd
    rd.get("日k:600633:20260625")
    rd.vals("日k", "600633", "20260620<20260626")

或高级 SDK：
    from stockdb import StockDBClient
    client = StockDBClient()
    client.get_data("600633", start="20260620", end="20260626", frequency="1d")
"""
from __future__ import annotations

from stockdb.client import StockDBClient
from stockdb.storage import StockDB, init

__all__ = ["StockDB", "StockDBClient", "init", "rd"]

# 默认全局实例（类似闭源版的 import 即用）
rd: StockDB = init()
