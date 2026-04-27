"""get_finance_indicators 接口验证

验证财务指标数据接口的参数和返回值。
"""

import pandas as pd
from typing import Optional, List


REQUIRED_INDICATOR_COLUMNS = [
    "roe",
    "roa",
    "gross_profit_margin",
    "net_profit_margin",
    "debt_to_asset",
    "current_ratio",
    "quick_ratio",
    "asset_turnover",
    "inventory_turnover",
    "receivables_turnover",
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


def validate_date_range(start_date: Optional[str], end_date: Optional[str]) -> None:
    if start_date and end_date:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        if start > end:
            raise ValidationError(f"start_date ({start_date}) must be <= end_date ({end_date})")


def validate_indicator_columns(df: pd.DataFrame) -> List[str]:
    if df.empty:
        return []
    missing = [col for col in REQUIRED_INDICATOR_COLUMNS if col not in df.columns]
    if missing:
        raise ValidationError(f"missing required columns: {missing}")
    return list(df.columns)


def validate_indicator_values(df: pd.DataFrame) -> None:
    if df.empty:
        return
    for col in df.columns:
        if col in REQUIRED_INDICATOR_COLUMNS:
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValidationError(f"column {col} must be numeric dtype")


def validate_indicator_result(df: pd.DataFrame, symbol: str) -> None:
    if not isinstance(df, pd.DataFrame):
        raise ValidationError(f"get_finance_indicators must return pd.DataFrame, got {type(df).__name__}")
    if df.empty:
        return
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValidationError(f"result DataFrame must have DatetimeIndex, got {type(df.index).__name__}")
    if df.index.isna().any():
        raise ValidationError("result DataFrame index contains NaT values")


def validate_is_delisted(symbol: str, df: pd.DataFrame) -> None:
    if df.empty:
        import logging
        logger = logging.getLogger(__name__)
        logger.warning(
            f"Possible delisted symbol: {symbol}, returned empty DataFrame. "
            "Consider checking if symbol is delisted or invalid."
        )


def get_finance_indicators_validate(
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> None:
    validate_symbol(symbol)
    validate_date_str(start_date, "start_date")
    validate_date_str(end_date, "end_date")
    validate_date_range(start_date, end_date)


def get_finance_indicators_validate_result(
    df: pd.DataFrame,
    symbol: str,
) -> None:
    validate_indicator_result(df, symbol)
    validate_indicator_columns(df)
    validate_indicator_values(df)
    validate_is_delisted(symbol, df)


def check_nan_handling(df: pd.DataFrame) -> dict:
    result = {
        "total_rows": len(df),
        "columns_with_nan": [],
        "columns_all_nan": [],
        "nan_percentage": {},
    }
    if df.empty:
        return result
    for col in df.columns:
        nan_count = df[col].isna().sum()
        if nan_count > 0:
            result["columns_with_nan"].append(col)
            result["nan_percentage"][col] = round(nan_count / len(df) * 100, 2)
        if nan_count == len(df):
            result["columns_all_nan"].append(col)
    return result
