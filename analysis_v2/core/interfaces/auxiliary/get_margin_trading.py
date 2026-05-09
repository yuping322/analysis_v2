"""get_margin_trading interface."""
from __future__ import annotations

import pandas as pd

from analysis_v2.core.interfaces._shared import InterfaceBuilder
from analysis_v2.core.interfaces.exceptions import MarginTradingValidationError

REQUIRED_COLUMNS = frozenset({
    "margin_balance", "margin_buy", "margin_repay",
    "short_balance", "short_sell",
})

_builder = InterfaceBuilder(
    name="get_margin_trading",
    base_exception=MarginTradingValidationError,
    required_columns=REQUIRED_COLUMNS,
)

validate_get_margin_trading_params = _builder.build_params()
validate_get_margin_trading_result = _builder.build_result()


def validate_params(params: dict) -> dict:
    return validate_get_margin_trading_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result) -> pd.DataFrame:
    return validate_get_margin_trading_result(result)


def validate_params_and_result(params: dict, result) -> None:
    validate_params(params)
    validate_result(result)
validate_get_margin_trading_params_and_result = validate_params_and_result
