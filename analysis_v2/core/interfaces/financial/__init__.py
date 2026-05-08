"""Financial data interfaces."""
from __future__ import annotations


from .get_dividend import (
    validate_get_dividend_params,
    validate_get_dividend_result,
    validate_get_dividend_params_and_result,
    GetDividendValidationError,
)
from .get_finance_indicators import (
    validate_get_finance_indicators_params,
    validate_get_finance_indicators_result,
    validate_get_finance_indicators_params_and_result,
    GetFinanceIndicatorsValidationError,
)
from .get_financial import (
    validate_get_financial_params,
    validate_get_financial_result,
    validate_get_financial_params_and_result,
    GetFinancialValidationError,
    TableTypeError,
    PeriodTypeError,
)

__all__ = [
    "validate_get_dividend_params",
    "validate_get_dividend_result",
    "validate_get_dividend_params_and_result",
    "GetDividendValidationError",
    "validate_get_finance_indicators_params",
    "validate_get_finance_indicators_result",
    "validate_get_finance_indicators_params_and_result",
    "GetFinanceIndicatorsValidationError",
    "validate_get_financial_params",
    "validate_get_financial_result",
    "validate_get_financial_params_and_result",
    "GetFinancialValidationError",
    "TableTypeError",
    "PeriodTypeError",
]
