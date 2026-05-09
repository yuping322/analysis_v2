"""get_money_flow interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import MoneyFlowValidationError

REQUIRED_COLUMNS = frozenset({
    "net_inflow", "net_inflow_small", "net_inflow_medium",
    "net_inflow_large", "net_inflow_super",
})

_builder = InterfaceBuilder(
    name="get_money_flow",
    base_exception=MoneyFlowValidationError,
    required_columns=REQUIRED_COLUMNS,
)

validate_get_money_flow_params = _builder.build_params()
validate_get_money_flow_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_money_flow_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_money_flow_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_money_flow_params_and_result = validate_params_and_result
