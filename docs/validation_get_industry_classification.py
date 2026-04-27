"""Validation code for get_industry_classification interface."""

from typing import List, Optional, Literal
import pandas as pd
import numpy as np

IndustryLevel = Literal["sw_l1", "sw_l2", "sw_l3"]
VALID_LEVELS: List[IndustryLevel] = ["sw_l1", "sw_l2", "sw_l3"]

REQUIRED_COLUMNS = ["symbol", "industry", "industry_code"]


def validate_level(level: str) -> IndustryLevel:
    if level not in VALID_LEVELS:
        raise ValueError(
            f"Invalid level: {level!r}. Must be one of {VALID_LEVELS}"
        )
    return level


def validate_symbols(symbols) -> Optional[List[str]]:
    if symbols is None:
        return None
    if not isinstance(symbols, list):
        raise TypeError(f"symbols must be List[str] or None, got {type(symbols).__name__}")
    if not all(isinstance(s, str) for s in symbols):
        raise TypeError("All symbols must be strings")
    if any(pd.isna(s) or s == "" for s in symbols):
        raise ValueError("symbols list cannot contain empty or NaN values")
    return symbols


def validate_return_type(result, method_name: str = "get_industry_classification") -> None:
    if not isinstance(result, pd.DataFrame):
        raise TypeError(
            f"{method_name} must return pd.DataFrame, got {type(result).__name__}"
        )


def validate_required_columns(df: pd.DataFrame, method_name: str = "get_industry_classification") -> None:
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"{method_name} missing required columns: {missing}. "
            f"Required: {REQUIRED_COLUMNS}"
        )


def validate_column_types(df: pd.DataFrame, method_name: str = "get_industry_classification") -> None:
    if "symbol" in df.columns:
        if not df["symbol"].dtype == object and not pd.api.types.is_string_dtype(df["symbol"]):
            raise TypeError(f"{method_name}['symbol'] must be string type")


def validate_no_all_null_rows(df: pd.DataFrame, method_name: str = "get_industry_classification") -> pd.DataFrame:
    if df.empty:
        return df
    all_null = df[REQUIRED_COLUMNS].isnull().all(axis=1)
    if all_null.any():
        raise ValueError(f"{method_name} contains rows where all required fields are null")
    return df


def validate_get_industry_classification_response(
    result,
    symbols: Optional[List[str]] = None,
    level: str = "sw_l1",
    allow_empty: bool = False,
) -> pd.DataFrame:
    validate_level(level)
    validate_symbols(symbols)
    validate_return_type(result, "get_industry_classification")
    validate_required_columns(result, "get_industry_classification")
    validate_column_types(result, "get_industry_classification")
    result = validate_no_all_null_rows(result, "get_industry_classification")

    if not allow_empty and result.empty:
        raise ValueError(
            f"get_industry_classification(symbols={symbols}, level={level!r}) "
            f"returned empty DataFrame"
        )

    return result


def get_expected_columns() -> List[str]:
    return REQUIRED_COLUMNS.copy()


def get_required_list_empty_value() -> pd.DataFrame:
    return pd.DataFrame(columns=REQUIRED_COLUMNS)


class MockGetIndustryClassification:
    def __init__(self):
        self._classifications = {
            "000001": {"industry": "银行", "industry_code": "801780"},
            "000002": {"industry": "房地产开发", "industry_code": "801710"},
            "000004": {"industry": "软件开发", "industry_code": "801720"},
            "600000": {"industry": "银行", "industry_code": "801780"},
            "600036": {"industry": "银行", "industry_code": "801780"},
        }

    def get_industry_classification(
        self,
        symbols: Optional[List[str]] = None,
        level: IndustryLevel = "sw_l1",
    ) -> pd.DataFrame:
        validate_level(level)
        if symbols is None:
            return pd.DataFrame(columns=REQUIRED_COLUMNS)

        rows = []
        for symbol in symbols:
            if symbol in self._classifications:
                info = self._classifications[symbol]
                rows.append({
                    "symbol": symbol,
                    "industry": info["industry"],
                    "industry_code": info["industry_code"],
                })
            else:
                rows.append({
                    "symbol": symbol,
                    "industry": None,
                    "industry_code": None,
                })
        return pd.DataFrame(rows)


if __name__ == "__main__":
    validator = MockGetIndustryClassification()

    print("Testing get_industry_classification validation...")

    symbols = ["000001", "000002", "600000"]
    result = validator.get_industry_classification(symbols, "sw_l1")
    validated = validate_get_industry_classification_response(result, symbols, "sw_l1")
    print(f"  symbols={symbols}: {len(validated)} rows")
    print(f"  columns: {list(validated.columns)}")

    result_none = validator.get_industry_classification(None, "sw_l1")
    validated_none = validate_get_industry_classification_response(result_none, None, "sw_l1", allow_empty=True)
    print(f"  symbols=None: {len(validated_none)} rows (expected empty)")

    try:
        validate_get_industry_classification_response(
            pd.DataFrame({"wrong": [], "cols": []}),
            symbols=["000001"],
            level="sw_l1"
        )
    except ValueError as e:
        print(f"  ValueError caught as expected: {e}")

    try:
        validate_get_industry_classification_response(
            ["not", "a", "dataframe"],
            symbols=["000001"],
            level="sw_l1"
        )
    except TypeError as e:
        print(f"  TypeError caught as expected: {e}")

    try:
        validate_symbols([123, "000002"])
    except TypeError as e:
        print(f"  TypeError for invalid symbol type: {e}")

    try:
        validate_symbols(["000001", ""])
    except ValueError as e:
        print(f"  ValueError for empty symbol: {e}")

    print("All tests passed.")
