"""Shared constants for evaluation CLI.

This module is the single source of truth for META_COLUMNS and CSV_NON_FACTOR_COLUMNS.
Other modules import from here instead of maintaining duplicate copies.
"""

from __future__ import annotations

META_COLUMNS: dict[str, str] = {
    "date": "日期",
    "code": "证券代码",
    "symbol": "证券代码",
    "name": "证券名称",
    "industry": "行业",
    "market_cap": "总市值",
    "float_market_cap": "流通市值",
    "pe": "市盈率",
    "pb": "市净率",
    "total_assets": "总资产",
    "total_liabilities": "总负债",
    "net_profit": "净利润",
    "revenue": "营业收入",
    "roe": "净资产收益率",
    "roa": "总资产收益率",
    "gross_margin": "毛利率",
    "net_margin": "净利率",
    "eps": "每股收益",
    "bps": "每股净资产",
    "dividend_yield": "股息率",
    "volume": "成交量",
    "amount": "成交额",
    "turnover": "换手率",
    "free_turnover": "自由流通换手率",
    "pe_ttm": "市盈率(TTM)",
    "pb_mrq": "市净率(MRQ)",
    "market_cap_float": "流通市值",
}

CSV_NON_FACTOR_COLUMNS: frozenset[str] = frozenset(META_COLUMNS.keys())
