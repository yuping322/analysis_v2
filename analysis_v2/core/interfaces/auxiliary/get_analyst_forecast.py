"""get_analyst_forecast interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import AnalystForecastValidationError

REQUIRED_COLUMNS = frozenset({"year", "num_analysts", "eps_mean", "eps_min", "eps_max"})

_builder = InterfaceBuilder(
    name="get_analyst_forecast",
    base_exception=AnalystForecastValidationError,
    required_columns=REQUIRED_COLUMNS,
    nan_check_columns=("num_analysts", "eps_mean", "eps_min", "eps_max"),
)

validate_get_analyst_forecast_params = _builder.build_params()
validate_get_analyst_forecast_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_analyst_forecast_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_analyst_forecast_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_analyst_forecast_params_and_result = validate_params_and_result
