"""get_financial interface."""
from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    EmptyDataError,
    validate_not_all_nan,
    validate_return_type,
    validate_symbol,
)
from analysis_v2.core.interfaces.exceptions import (
    GetFinancialValidationError,
    PeriodTypeError,
    TableTypeError,
)

VALID_TABLE_TYPES = ("income", "balance", "cashflow")
VALID_PERIOD_TYPES = ("quarterly", "annual", "ttm")


def validate_table(table: Any) -> str:
    if table is None:
        return "income"
    if not isinstance(table, str):
        raise TableTypeError(f"table参数必须为字符串类型，实际：{type(table).__name__}")
    table = table.strip().lower()
    if not table:
        return "income"
    if table not in VALID_TABLE_TYPES:
        raise TableTypeError(f"table参数非法：{table}，可选：income/balance/cashflow")
    return table


def validate_period(period: Any) -> str:
    if period is None:
        return "quarterly"
    if not isinstance(period, str):
        raise PeriodTypeError(f"period参数必须为字符串类型，实际：{type(period).__name__}")
    period = period.strip().lower()
    if not period:
        return "quarterly"
    if period not in VALID_PERIOD_TYPES:
        raise PeriodTypeError(f"period参数非法：{period}，可选：quarterly/annual/ttm")
    return period


def validate_get_financial_params(
    symbol: Any,
    table: Any = "income",
    period: Any = "quarterly",
) -> dict:
    return {
        "symbol": validate_symbol(symbol),
        "table": validate_table(table),
        "period": validate_period(period),
    }


def validate_get_financial_result(result: Any) -> pd.DataFrame:
    df = validate_return_type(result)
    if df.empty:
        raise EmptyDataError("返回数据为空")
    if len(df.columns) > 0:
        validate_not_all_nan(df, list(df.columns))
    return df


def validate_params(params: dict) -> dict:
    return validate_get_financial_params(
        symbol=params.get("symbol"),
        table=params.get("table", "income"),
        period=params.get("period", "quarterly"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    return validate_get_financial_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_financial_params_and_result = validate_params_and_result

__all__ = ["GetFinancialValidationError", "PeriodTypeError", "TableTypeError"]
