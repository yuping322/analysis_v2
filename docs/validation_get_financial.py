"""get_financial 接口验证

验证财务报表数据接口的参数和返回值。
"""

import pandas as pd
from typing import Optional, Literal


FinancialTable = Literal["income", "balance", "cashflow"]
ReportPeriod = Literal["quarterly", "annual", "ttm"]


class ValidationError(Exception):
    pass


def validate_symbol(symbol: str) -> None:
    if not isinstance(symbol, str):
        raise ValidationError(f"symbol must be str, got {type(symbol).__name__}")
    if not symbol:
        raise ValidationError("symbol cannot be empty")
    if not symbol.replace(".", "").replace("_", "").isalnum():
        raise ValidationError(f"symbol contains invalid characters: {symbol}")
    if "." in symbol:
        parts = symbol.split(".")
        if len(parts) != 2 or parts[1] not in ("XSHG", "XSHE", "XBR", "XBD"):
            raise ValidationError(f"invalid symbol suffix: {symbol}")


def validate_table(table: str) -> None:
    valid_tables = {"income", "balance", "cashflow"}
    if table not in valid_tables:
        raise ValidationError(
            f"table must be one of {valid_tables}, got '{table}'"
        )


def validate_period(period: str) -> None:
    valid_periods = {"quarterly", "annual", "ttm"}
    if period not in valid_periods:
        raise ValidationError(
            f"period must be one of {valid_periods}, got '{period}'"
        )


def validate_date_str(date_str: Optional[str], param_name: str) -> None:
    if date_str is None:
        return
    if not isinstance(date_str, str):
        raise ValidationError(f"{param_name} must be str, got {type(date_str).__name__}")
    if not date_str:
        raise ValidationError(f"{param_name} cannot be empty string")
    try:
        pd.Timestamp(date_str)
    except Exception:
        raise ValidationError(f"{param_name} is not a valid date: {date_str}")


def validate_financial_result(df: pd.DataFrame, table: FinancialTable, period: ReportPeriod) -> None:
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(f"get_financial must return pd.DataFrame, got {type(df).__name__}")
    if df.empty:
        return
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValidationError(f"result DataFrame must have DatetimeIndex, got {type(df.index).__name__}")
    if df.index.isna().any():
        raise ValidationError("result DataFrame index contains NaT values")
    if period == "annual":
        invalid_months = df.index[~df.index.month.isin([12])]
        if len(invalid_months) > 0:
            raise ValidationError(
                f"annual period requires month=12, found months: {invalid_months.month.unique()}"
            )


def validate_is_delisted(symbol: str, df: pd.DataFrame) -> None:
    if df.empty:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(
            f"Possible delisted symbol: {symbol}, returned empty DataFrame. "
            "Consider checking if symbol is delisted or invalid."
        )


def get_financial_validate(
    symbol: str,
    table: FinancialTable,
    period: ReportPeriod = "quarterly",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    validate_symbol(symbol)
    validate_table(table)
    validate_period(period)
    validate_date_str(start_date, "start_date")
    validate_date_str(end_date, "end_date")


def get_financial_validate_result(
    df: pd.DataFrame,
    symbol: str,
    table: FinancialTable,
    period: ReportPeriod,
) -> None:
    validate_financial_result(df, table, period)
    validate_is_delisted(symbol, df)
