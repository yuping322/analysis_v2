"""get_shareholder_data interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import ShareholderDataValidationError

REQUIRED_COLUMNS = frozenset({"num_shareholders", "num_shareholders_change", "avg_hold_shares"})

_builder = InterfaceBuilder(
    name="get_shareholder_data",
    base_exception=ShareholderDataValidationError,
    required_columns=REQUIRED_COLUMNS,
    nan_check_columns=("num_shareholders", "num_shareholders_change", "avg_hold_shares"),
)

validate_get_shareholder_data_params = _builder.build_params()
validate_get_shareholder_data_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_shareholder_data_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_shareholder_data_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_shareholder_data_params_and_result = validate_params_and_result
