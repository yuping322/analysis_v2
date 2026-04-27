"""
Validation module for get_index_components interface.

Index symbol format: "000300.XSHG" (6 digits + .XSHG/.XSHE)
Return type: List[str] (list of stock symbols)
"""

import pandas as pd
from typing import Optional, List
import re


class ValidationError(Exception):
    """Custom validation error with specific message."""
    pass


def validate_index_symbol(symbol: str) -> None:
    """
    Validate index symbol format.

    Args:
        symbol: Index symbol in format "000300.XSHG" or "399001.XSHE"

    Raises:
        ValidationError: If symbol format is invalid
    """
    if not isinstance(symbol, str):
        raise ValidationError(f"Index symbol must be a string, got {type(symbol).__name__}")

    if not symbol:
        raise ValidationError("Index symbol cannot be empty")

    pattern = r'^\d{6}\.(XSHG|XSHE)$'
    if not re.match(pattern, symbol):
        raise ValidationError(
            f"Invalid index symbol format: '{symbol}'. "
            f"Expected format: '000300.XSHG' or '399001.XSHE' (6 digits + .XSHG/.XSHE)"
        )


def validate_date_format(date_str: Optional[str]) -> None:
    """
    Validate date format YYYY-MM-DD or None.

    Args:
        date_str: Date string in YYYY-MM-DD format or None

    Raises:
        ValidationError: If date format is invalid
    """
    if date_str is None:
        return

    if not isinstance(date_str, str):
        raise ValidationError(f"Date must be a string or None, got {type(date_str).__name__}")

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        raise ValidationError(
            f"Invalid date format: '{date_str}'. Expected format: YYYY-MM-DD (e.g., '2024-01-01')"
        )

    try:
        year, month, day = map(int, date_str.split('-'))
        if not (1 <= month <= 12 and 1 <= day <= 31):
            raise ValidationError(f"Invalid date values: {date_str}")
    except ValueError as e:
        raise ValidationError(f"Invalid date format: '{date_str}'. {str(e)}")


def validate_index_components_result(result: Optional[List[str]], allow_empty: bool = False) -> List[str]:
    """
    Validate the return value of get_index_components.

    Args:
        result: List of stock symbols returned from get_index_components
        allow_empty: Whether empty list is allowed

    Returns:
        Validated list of stock symbols

    Raises:
        ValidationError: If result structure is invalid
    """
    if result is None:
        raise ValidationError("get_index_components returned None, expected List[str]")

    if not isinstance(result, list):
        raise ValidationError(
            f"get_index_components must return list, got {type(result).__name__}"
        )

    if not allow_empty and len(result) == 0:
        raise ValidationError("get_index_components returned empty list")

    for i, item in enumerate(result):
        if not isinstance(item, str):
            raise ValidationError(
                f"get_index_components returned list containing non-string at index {i}: "
                f"{type(item).__name__}"
            )
        if not item:
            raise ValidationError(
                f"get_index_components returned list containing empty string at index {i}"
            )

    symbol_pattern = r'^\d{6}\.(XSHG|XSHE)$'
    for i, symbol in enumerate(result):
        if not re.match(symbol_pattern, symbol):
            raise ValidationError(
                f"Invalid stock symbol in components at index {i}: '{symbol}'. "
                f"Expected format: '000001.XSHE' or '600000.XSHG'"
            )

    return result


def validate_get_index_components_inputs(
    symbol: str,
    date: Optional[str] = None
) -> None:
    """
    Validate all inputs for get_index_components interface.

    Args:
        symbol: Index symbol (e.g., "000300.XSHG")
        date: Date in YYYY-MM-DD format

    Raises:
        ValidationError: If any input is invalid
    """
    validate_index_symbol(symbol)
    validate_date_format(date)


def validate_get_index_components(
    symbol: str,
    date: Optional[str] = None,
    allow_empty: bool = False
) -> List[str]:
    """
    Complete validation for get_index_components interface.

    Args:
        symbol: Index symbol (e.g., "000300.XSHG")
        date: Date in YYYY-MM-DD format
        allow_empty: Whether empty list is allowed

    Returns:
        Validated list of stock symbols

    Raises:
        ValidationError: If any input or output is invalid
    """
    validate_get_index_components_inputs(symbol, date)
    return validate_index_components_result(None, allow_empty)


if __name__ == "__main__":
    print("Validation module for get_index_components")
    print("Usage: from validation_get_index_components import validate_get_index_components")
