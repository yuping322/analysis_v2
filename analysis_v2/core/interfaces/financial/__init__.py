"""Financial data interfaces."""
from __future__ import annotations

from .get_dividend import (
    GetDividendValidationError,
    validate_get_dividend_params,
    validate_get_dividend_params_and_result,
    validate_get_dividend_result,
)
from .get_finance_indicators import (
    GetFinanceIndicatorsValidationError,
    validate_get_finance_indicators_params,
    validate_get_finance_indicators_params_and_result,
    validate_get_finance_indicators_result,
)
from .get_financial import (
    GetFinancialValidationError,
    PeriodTypeError,
    TableTypeError,
    validate_get_financial_params,
    validate_get_financial_params_and_result,
    validate_get_financial_result,
)

__all__ = [
    "GetDividendValidationError",
    "GetFinanceIndicatorsValidationError",
    "GetFinancialValidationError",
    "PeriodTypeError",
    "TableTypeError",
    "validate_get_dividend_params",
    "validate_get_dividend_params_and_result",
    "validate_get_dividend_result",
    "validate_get_finance_indicators_params",
    "validate_get_finance_indicators_params_and_result",
    "validate_get_finance_indicators_result",
    "validate_get_financial_params",
    "validate_get_financial_params_and_result",
    "validate_get_financial_result",
]
