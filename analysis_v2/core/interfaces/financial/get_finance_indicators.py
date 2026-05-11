"""get_finance_indicators interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import GetFinanceIndicatorsValidationError

REQUIRED_COLUMNS = frozenset({
    "roe", "roa", "gross_profit_margin", "net_profit_margin",
    "debt_to_asset", "current_ratio", "quick_ratio",
    "asset_turnover", "inventory_turnover", "receivables_turnover",
})

_builder = InterfaceBuilder(
    name="get_finance_indicators",
    base_exception=GetFinanceIndicatorsValidationError,
    required_columns=REQUIRED_COLUMNS,
)

validate_get_finance_indicators_params = _builder.build_params()
validate_get_finance_indicators_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_finance_indicators_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_finance_indicators_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_finance_indicators_params_and_result = validate_params_and_result

__all__ = ["GetFinanceIndicatorsValidationError"]
