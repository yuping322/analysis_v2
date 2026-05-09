"""Auxiliary data interfaces."""
from __future__ import annotations

from .get_analyst_forecast import (
    AnalystForecastValidationError,
    validate_get_analyst_forecast_params,
    validate_get_analyst_forecast_params_and_result,
    validate_get_analyst_forecast_result,
)
from .get_margin_trading import (
    MarginTradingValidationError,
    validate_get_margin_trading_params,
    validate_get_margin_trading_params_and_result,
    validate_get_margin_trading_result,
)
from .get_shareholder_data import (
    ShareholderDataValidationError,
    validate_get_shareholder_data_params,
    validate_get_shareholder_data_params_and_result,
    validate_get_shareholder_data_result,
)
from .get_stock_info import (
    StockInfoValidationError,
    validate_get_stock_info_params,
    validate_get_stock_info_params_and_result,
    validate_get_stock_info_result,
)
from .get_trading_calendar import (
    TradingCalendarValidationError,
    validate_get_trading_calendar_params,
    validate_get_trading_calendar_params_and_result,
    validate_get_trading_calendar_result,
)

__all__ = [
    "AnalystForecastValidationError",
    "MarginTradingValidationError",
    "ShareholderDataValidationError",
    "StockInfoValidationError",
    "TradingCalendarValidationError",
    "validate_get_analyst_forecast_params",
    "validate_get_analyst_forecast_params_and_result",
    "validate_get_analyst_forecast_result",
    "validate_get_margin_trading_params",
    "validate_get_margin_trading_params_and_result",
    "validate_get_margin_trading_result",
    "validate_get_shareholder_data_params",
    "validate_get_shareholder_data_params_and_result",
    "validate_get_shareholder_data_result",
    "validate_get_stock_info_params",
    "validate_get_stock_info_params_and_result",
    "validate_get_stock_info_result",
    "validate_get_trading_calendar_params",
    "validate_get_trading_calendar_params_and_result",
    "validate_get_trading_calendar_result",
]
