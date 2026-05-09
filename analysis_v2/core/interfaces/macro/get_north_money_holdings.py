"""get_north_money_holdings interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import NorthMoneyHoldingsValidationError

REQUIRED_COLUMNS = frozenset({"hold_shares", "hold_ratio", "hold_amount"})

_builder = InterfaceBuilder(
    name="get_north_money_holdings",
    base_exception=NorthMoneyHoldingsValidationError,
    required_columns=REQUIRED_COLUMNS,
)

validate_get_north_money_holdings_params = _builder.build_params()
validate_get_north_money_holdings_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_north_money_holdings_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_north_money_holdings_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_north_money_holdings_params_and_result = validate_params_and_result
