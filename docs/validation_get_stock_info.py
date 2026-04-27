"""
Validation module for get_stock_info interface.

Symbol format: "600000.XSHG" or "000001.XSHE"
Return type: Dict (NOT pd.DataFrame)
Dict keys: name, industry, list_date, delist_date, special_name
"""

import pandas as pd
from typing import Optional, Dict, Any
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


REQUIRED_KEYS = {"name", "industry", "list_date", "delist_date", "special_name"}


def validate_stock_symbol(symbol: str) -> None:
    """
    Validate stock symbol format.

    Args:
        symbol: Stock symbol in format "600000.XSHG" or "000001.XSHE"

    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError(f"Stock symbol must be a string, got {type(symbol).__name__}")

    if not symbol:
        raise ValidationError("Stock symbol cannot be empty")

    pattern = r'^\d{6}\.(XSHG|XSHE)$'
    if not re.match(pattern, symbol):
        raise ValidationError(
            f"Invalid stock symbol format: '{symbol}'. "
            f"Expected format: '600000.XSHG' or '000001.XSHE' (6 digits + .XSHG/.XSHE)"
        )


def validate_date_str(date_str: Any, param_name: str, allow_none: bool = True) -> None:
    """
    Validate date string format YYYY-MM-DD or None.

    Args:
        date_str: Date string in YYYY-MM-DD format or None
        param_name: Parameter name for error messages
        allow_none: Whether None is allowed

    Raises:
        ValidationError: If date format is invalid
    """
    if date_str is None:
        if not allow_none:
            raise ValidationError(f"{param_name} cannot be None")
        return

    if not isinstance(date_str, str):
        raise ValidationError(f"{param_name} must be a string or None, got {type(date_str).__name__}")

    if not date_str:
        raise ValidationError(f"{param_name} cannot be empty string")

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValidationError(
            f"Invalid date format for {param_name}: '{date_str}'. Expected format: YYYY-MM-DD"
        )


def validate_stock_info_result(result: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate the return value of get_stock_info.

    CRITICAL: This function must return Dict, NOT pd.DataFrame.

    Args:
        result: Dict returned from get_stock_info

    Returns:
        Validated Dict

    Raises:
        ValidationError: If Dict structure is invalid
    """
    if result is None:
        raise ValidationError("get_stock_info returned None, expected Dict")

    if not isinstance(result, dict):
        raise ValidationError(
            f"get_stock_info must return dict, got {type(result).__name__}. "
            f"If you are returning a DataFrame, convert it using df.to_dict('index') or df.iloc[0].to_dict()"
        )

    if not result:
        raise ValidationError("get_stock_info returned empty dict")

    missing_keys = REQUIRED_KEYS - set(result.keys())
    if missing_keys:
        raise ValidationError(
            f"get_stock_info returned dict with missing keys: {missing_keys}. "
            f"Required keys: {REQUIRED_KEYS}"
        )

    for key in REQUIRED_KEYS:
        value = result.get(key)
        if key in ("list_date", "delist_date"):
            if value is not None and not isinstance(value, str):
                if not (isinstance(value, str) and re.match(r'^\d{4}-\d{2}-\d{2}$', value)):
                    pass

    name = result.get("name")
    if name is None or not isinstance(name, str) or not name.strip():
        raise ValidationError("stock_info dict must have non-empty 'name' field")

    industry = result.get("industry")
    if industry is None or not isinstance(industry, str):
        raise ValidationError("stock_info dict must have non-empty 'industry' field")

    return result


def validate_get_stock_info(symbol: str) -> Dict[str, Any]:
    """
    Complete validation for get_stock_info interface.

    Args:
        symbol: Stock symbol (e.g., "600000.XSHG")

    Returns:
        Validated Dict with keys: name, industry, list_date, delist_date, special_name

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_stock_symbol(symbol)
    return validate_stock_info_result(None)


if __name__ == "__main__":
    print("Validation module for get_stock_info")
    print("Usage: from validation_get_stock_info import validate_get_stock_info")
    print("CRITICAL: This interface returns Dict, NOT pd.DataFrame")
    print("Required dict keys:", REQUIRED_KEYS)