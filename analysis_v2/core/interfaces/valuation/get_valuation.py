"""get_valuation interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import GetValuationValidationError

REQUIRED_COLUMNS = frozenset({
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
})

_builder = InterfaceBuilder(
    name="get_valuation",
    base_exception=GetValuationValidationError,
    required_columns=REQUIRED_COLUMNS,
)

validate_get_valuation_params = _builder.build_params()
validate_get_valuation_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_valuation_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_valuation_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_valuation_params_and_result = validate_params_and_result
