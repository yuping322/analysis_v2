"""get_dividend 接口验证

验证分红送转数据接口的参数和返回值。
"""

import pandas as pd
from typing import List


REQUIRED_DIVIDEND_COLUMNS = [
    "cash_dividend",
    "stock_dividend",
    "stock_split",
]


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


def validate_dividend_result(df: pd.DataFrame, symbol: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(f"get_dividend must return pd.DataFrame, got {type(df).__name__}")
    if df.empty:
        return
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValidationError(f"result DataFrame must have DatetimeIndex, got {type(df.index).__name__}")
    if df.index.isna().any():
        raise ValidationError("result DataFrame index contains NaT values")


def validate_dividend_columns(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return []
    for col in REQUIRED_DIVIDEND_COLUMNS:
        if col not in df.columns:
            raise ValidationError(f"missing required column: {col}")
    return list(df.columns)


def validate_dividend_values(df: pd.DataFrame) -> None:
    if df.empty:
        return
    numeric_cols = ["cash_dividend", "stock_dividend", "stock_split"]
    for col in numeric_cols:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValidationError(f"column {col} must be numeric dtype")


def validate_ex_date(df: pd.DataFrame) -> None:
    if df.empty:
        return
    if "date" in df.columns or df.index.name == "date":
        date_col = "date" if "date" in df.columns else df.index.name
        if date_col == "date" and df["date"].isna().any():
            raise ValidationError("date column contains NaT values")


def validate_is_delisted(symbol: str, df: pd.DataFrame) -> None:
    if df.empty:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(
            f"Possible delisted symbol: {symbol}, returned empty DataFrame. "
            "Consider checking if symbol is delisted or invalid."
        )


def get_dividend_validate(symbol: str) -> None:
    validate_symbol(symbol)


def get_dividend_validate_result(df: pd.DataFrame, symbol: str) -> None:
    validate_dividend_result(df, symbol)
    validate_dividend_columns(df)
    validate_dividend_values(df)
    validate_ex_date(df)
    validate_is_delisted(symbol, df)


def check_dividend_nan_handling(df: pd.DataFrame) -> dict:
    result = {
        "total_rows": len(df),
        "columns_with_nan": [],
        "columns_all_nan": [],
        "nan_percentage": {},
        "has_any_dividend": False,
    }
    if df.empty:
        return result
    for col in ["cash_dividend", "stock_dividend", "stock_split"]:
        if col in df.columns:
            nan_count = df[col].isna().sum()
            if nan_count > 0:
                result["columns_with_nan"].append(col)
                result["nan_percentage"][col] = round(nan_count / len(df) * 100, 2)
            if nan_count < len(df):
                result["has_any_dividend"] = True
        if nan_count == len(df):
            result["columns_all_nan"].append(col)
    return result
