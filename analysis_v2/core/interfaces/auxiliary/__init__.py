"""Auxiliary data interfaces.

Provides validators for auxiliary data related interfaces:
- get_trading_calendar: Trading calendar data
- get_stock_info: Stock basic information
- get_margin_trading: Margin trading data
- get_analyst_forecast: Analyst forecast data
- get_shareholder_data: Shareholder data
"""

from .get_trading_calendar import (
    validate_params as validate_get_trading_calendar_params,
    validate_result as validate_get_trading_calendar_result,
    validate_params_and_result as validate_get_trading_calendar_params_and_result,
    TradingCalendarValidationError,
)

from .get_stock_info import (
    validate_params as validate_get_stock_info_params,
    validate_result as validate_get_stock_info_result,
    validate_params_and_result as validate_get_stock_info_params_and_result,
    StockInfoValidationError,
)

from .get_margin_trading import (
    validate_params as validate_get_margin_trading_params,
    validate_result as validate_get_margin_trading_result,
    validate_params_and_result as validate_get_margin_trading_params_and_result,
    MarginTradingValidationError,
)

from .get_analyst_forecast import (
    validate_params as validate_get_analyst_forecast_params,
    validate_result as validate_get_analyst_forecast_result,
    validate_params_and_result as validate_get_analyst_forecast_params_and_result,
    AnalystForecastValidationError,
)

from .get_shareholder_data import (
    validate_params as validate_get_shareholder_data_params,
    validate_result as validate_get_shareholder_data_result,
    validate_params_and_result as validate_get_shareholder_data_params_and_result,
    ShareholderDataValidationError,
)

__all__ = [
    "validate_get_trading_calendar_params",
    "validate_get_trading_calendar_result",
    "validate_get_trading_calendar_params_and_result",
    "TradingCalendarValidationError",
    "validate_get_stock_info_params",
    "validate_get_stock_info_result",
    "validate_get_stock_info_params_and_result",
    "StockInfoValidationError",
    "validate_get_margin_trading_params",
    "validate_get_margin_trading_result",
    "validate_get_margin_trading_params_and_result",
    "MarginTradingValidationError",
    "validate_get_analyst_forecast_params",
    "validate_get_analyst_forecast_result",
    "validate_get_analyst_forecast_params_and_result",
    "AnalystForecastValidationError",
    "validate_get_shareholder_data_params",
    "validate_get_shareholder_data_result",
    "validate_get_shareholder_data_params_and_result",
    "ShareholderDataValidationError",
]