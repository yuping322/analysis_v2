"""Interfaces package.

Provides validation for various data interface APIs.
"""
from __future__ import annotations


from ._shared import (
    StockCodeFormatError,
    IndexCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
)

from ._quality import (
    check_not_empty,
    check_columns,
    check_numeric_columns,
    check_datetime_index,
    check_not_all_nan,
)

from .exceptions import InterfaceError

# Market data
from .market_data import (
    validate_get_stock_daily_params,
    validate_get_stock_daily_result,
    validate_get_stock_daily_params_and_result,
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_result,
    validate_get_stock_daily_batch_params_and_result,
    validate_get_stock_minute_params,
    validate_get_stock_minute_result,
    validate_get_stock_minute_params_and_result,
    validate_get_call_auction_params,
    validate_get_call_auction_result,
    validate_get_call_auction_params_and_result,
    validate_get_index_daily_params,
    validate_get_index_daily_result,
    validate_get_index_daily_params_and_result,
    validate_get_index_components_params,
    validate_get_index_components_result,
    validate_get_index_components_params_and_result,
    validate_get_industry_daily_params,
    validate_get_industry_daily_result,
    validate_get_industry_daily_params_and_result,
    validate_get_industry_list_params,
    validate_get_industry_list_result,
    validate_get_industry_list_params_and_result,
    validate_get_industry_classification_params,
    validate_get_industry_classification_result,
    validate_get_industry_classification_params_and_result,
)

# Macro
from .macro import (
    validate_get_bond_yield_params,
    validate_get_bond_yield_result,
    validate_get_bond_yield_params_and_result,
    validate_get_market_spot_params,
    validate_get_market_spot_result,
    validate_get_market_spot_params_and_result,
    validate_get_money_flow_params,
    validate_get_money_flow_result,
    validate_get_money_flow_params_and_result,
    validate_get_north_money_params,
    validate_get_north_money_result,
    validate_get_north_money_params_and_result,
    validate_get_north_money_holdings_params,
    validate_get_north_money_holdings_result,
    validate_get_north_money_holdings_params_and_result,
)

# Auxiliary
from .auxiliary import (
    validate_get_trading_calendar_params,
    validate_get_trading_calendar_result,
    validate_get_trading_calendar_params_and_result,
    validate_get_stock_info_params,
    validate_get_stock_info_result,
    validate_get_stock_info_params_and_result,
    validate_get_margin_trading_params,
    validate_get_margin_trading_result,
    validate_get_margin_trading_params_and_result,
    validate_get_analyst_forecast_params,
    validate_get_analyst_forecast_result,
    validate_get_analyst_forecast_params_and_result,
    validate_get_shareholder_data_params,
    validate_get_shareholder_data_result,
    validate_get_shareholder_data_params_and_result,
)

# Financial
from .financial import (
    validate_get_dividend_params,
    validate_get_dividend_result,
    validate_get_dividend_params_and_result,
    validate_get_finance_indicators_params,
    validate_get_finance_indicators_result,
    validate_get_finance_indicators_params_and_result,
    validate_get_financial_params,
    validate_get_financial_result,
    validate_get_financial_params_and_result,
)

# Valuation
from .valuation import (
    validate_get_index_valuation_params,
    validate_get_index_valuation_result,
    validate_get_index_valuation_params_and_result,
    validate_get_valuation_params,
    validate_get_valuation_result,
    validate_get_valuation_params_and_result,
    validate_get_valuation_batch_params,
    validate_get_valuation_batch_result,
    validate_get_valuation_batch_params_and_result,
)

__all__ = [
    # Shared exceptions
    "StockCodeFormatError",
    "IndexCodeFormatError",
    "DateFormatError",
    "DateRangeError",
    "ReturnTypeError",
    "RequiredColumnsError",
    "EmptyDataError",
    "InterfaceError",
    # Quality checks
    "check_not_empty",
    "check_columns",
    "check_numeric_columns",
    "check_datetime_index",
    "check_not_all_nan",
    # Market data
    "validate_get_stock_daily_params",
    "validate_get_stock_daily_result",
    "validate_get_stock_daily_params_and_result",
    "validate_get_stock_daily_batch_params",
    "validate_get_stock_daily_batch_result",
    "validate_get_stock_daily_batch_params_and_result",
    "validate_get_stock_minute_params",
    "validate_get_stock_minute_result",
    "validate_get_stock_minute_params_and_result",
    "validate_get_call_auction_params",
    "validate_get_call_auction_result",
    "validate_get_call_auction_params_and_result",
    "validate_get_index_daily_params",
    "validate_get_index_daily_result",
    "validate_get_index_daily_params_and_result",
    "validate_get_index_components_params",
    "validate_get_index_components_result",
    "validate_get_index_components_params_and_result",
    "validate_get_industry_daily_params",
    "validate_get_industry_daily_result",
    "validate_get_industry_daily_params_and_result",
    "validate_get_industry_list_params",
    "validate_get_industry_list_result",
    "validate_get_industry_list_params_and_result",
    "validate_get_industry_classification_params",
    "validate_get_industry_classification_result",
    "validate_get_industry_classification_params_and_result",
    # Macro
    "validate_get_bond_yield_params",
    "validate_get_bond_yield_result",
    "validate_get_bond_yield_params_and_result",
    "validate_get_market_spot_params",
    "validate_get_market_spot_result",
    "validate_get_market_spot_params_and_result",
    "validate_get_money_flow_params",
    "validate_get_money_flow_result",
    "validate_get_money_flow_params_and_result",
    "validate_get_north_money_params",
    "validate_get_north_money_result",
    "validate_get_north_money_params_and_result",
    "validate_get_north_money_holdings_params",
    "validate_get_north_money_holdings_result",
    "validate_get_north_money_holdings_params_and_result",
    # Auxiliary
    "validate_get_trading_calendar_params",
    "validate_get_trading_calendar_result",
    "validate_get_trading_calendar_params_and_result",
    "validate_get_stock_info_params",
    "validate_get_stock_info_result",
    "validate_get_stock_info_params_and_result",
    "validate_get_margin_trading_params",
    "validate_get_margin_trading_result",
    "validate_get_margin_trading_params_and_result",
    "validate_get_analyst_forecast_params",
    "validate_get_analyst_forecast_result",
    "validate_get_analyst_forecast_params_and_result",
    "validate_get_shareholder_data_params",
    "validate_get_shareholder_data_result",
    "validate_get_shareholder_data_params_and_result",
    # Financial
    "validate_get_dividend_params",
    "validate_get_dividend_result",
    "validate_get_dividend_params_and_result",
    "validate_get_finance_indicators_params",
    "validate_get_finance_indicators_result",
    "validate_get_finance_indicators_params_and_result",
    "validate_get_financial_params",
    "validate_get_financial_result",
    "validate_get_financial_params_and_result",
    # Valuation
    "validate_get_index_valuation_params",
    "validate_get_index_valuation_result",
    "validate_get_index_valuation_params_and_result",
    "validate_get_valuation_params",
    "validate_get_valuation_result",
    "validate_get_valuation_params_and_result",
    "validate_get_valuation_batch_params",
    "validate_get_valuation_batch_result",
    "validate_get_valuation_batch_params_and_result",
]
