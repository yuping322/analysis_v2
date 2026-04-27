"""Validation module for get_valuation interface.

This module provides comprehensive validation for the get_valuation data source method,
following akshare patterns for parameter checking, return type validation, and data quality checks.
"""

import re
from typing import Optional, List, Tuple, Dict, Any
from datetime import datetime
import pandas as pd
import numpy as np


class ValidationError(Exception):
    """Custom exception for validation failures."""
    pass


class ValidationResult:
    """Container for validation results."""
    def __init__(self, passed: bool, errors: List[str] = None, warnings: List[str] = None):
        self.passed = passed
        self.errors = errors or []
        self.warnings = warnings or []

    def __repr__(self):
        status = "PASSED" if self.passed else "FAILED"
        return f"ValidationResult({status}, errors={len(self.errors)}, warnings={len(self.warnings)})"


def validate_symbol(symbol: Any) -> Tuple[bool, Optional[str]]:
    """Validate stock symbol parameter.

    Args:
        symbol: The symbol to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if symbol is None:
        return False, "symbol cannot be None"

    if not isinstance(symbol, str):
        return False, f"symbol must be a string, got {type(symbol).__name__}"

    if not symbol.strip():
        return False, "symbol cannot be empty or whitespace"

    symbol = symbol.strip()

    if "." in symbol:
        parts = symbol.split(".")
        if len(parts) != 2:
            return False, f"symbol format invalid: expected 'code.exchange', got '{symbol}'"
        code, exchange = parts
        if not re.match(r'^\d{6}$', code):
            return False, f"symbol code must be 6 digits, got '{code}'"
        exchange_upper = exchange.upper()
        if exchange_upper not in ("XSHE", "XSHG", "SZ", "SH"):
            return False, f"symbol exchange must be XSHE/XSHG/SZ/SH, got '{exchange}'"
    else:
        if not re.match(r'^\d{6}$', symbol):
            return False, f"symbol must be 6 digits, got '{symbol}'"

    return True, None


def validate_date_format(date_str: Any, param_name: str = "date") -> Tuple[bool, Optional[str]]:
    """Validate date string format (YYYY-MM-DD).

    Args:
        date_str: The date string to validate
        param_name: Name of the parameter for error messages

    Returns:
        Tuple of (is_valid, error_message)
    """
    if date_str is None:
        return True, None

    if not isinstance(date_str, str):
        return False, f"{param_name} must be a string, got {type(date_str).__name__}"

    if not re.match(r'^\d{4}-\d{2}-\d{2}$', date_str):
        return False, f"{param_name} must be in YYYY-MM-DD format, got '{date_str}'"

    try:
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        return False, f"{param_name} contains invalid date: '{date_str}'"

    return True, None


def validate_date_range(start_date: Optional[str], end_date: Optional[str]) -> Tuple[bool, Optional[str]]:
    """Validate that start_date <= end_date.

    Args:
        start_date: Start date string
        end_date: End date string

    Returns:
        Tuple of (is_valid, error_message)
    """
    if start_date is None or end_date is None:
        return True, None

    try:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date)
        if start > end:
            return False, f"start_date '{start_date}' must be <= end_date '{end_date}'"
    except Exception as e:
        return False, f"date comparison failed: {e}"

    return True, None


def validate_valuation_dataframe(df: pd.DataFrame, require_all_columns: bool = True) -> ValidationResult:
    """Validate a DataFrame returned from get_valuation.

    Args:
        df: The DataFrame to validate
        require_all_columns: If True, all required columns must be present

    Returns:
        ValidationResult with pass/fail status and error messages
    """
    errors = []
    warnings = []

    if df is None:
        errors.append("DataFrame is None")
        return ValidationResult(passed=False, errors=errors)

    if not isinstance(df, pd.DataFrame):
        errors.append(f"Expected pd.DataFrame, got {type(df).__name__}")
        return ValidationResult(passed=False, errors=errors)

    if df.empty:
        warnings.append("DataFrame is empty")
        return ValidationResult(passed=True, warnings=warnings)

    required_columns = ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"]

    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        if require_all_columns:
            errors.append(f"Missing required columns: {missing_cols}")
        else:
            warnings.append(f"Missing optional columns: {missing_cols}")

    present_cols = [col for col in required_columns if col in df.columns]

    if not isinstance(df.index, pd.DatetimeIndex):
        if isinstance(df.index, pd.RangeIndex):
            warnings.append("DataFrame index is RangeIndex, expected DatetimeIndex")
        else:
            warnings.append(f"DataFrame index is {type(df.index).__name__}, expected DatetimeIndex")

    for col in present_cols:
        if col in ["pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio"]:
            valid_values = df[col].replace([-1, -999, -1.0, -999.0], np.nan)
            negative_count = ((valid_values < 0) & (valid_values.notna())).sum()
            if negative_count > 0:
                warnings.append(f"{col} contains {negative_count} negative values (excluding -1/-999 for missing)")

            inf_count = np.isinf(df[col]).sum()
            if inf_count > 0:
                errors.append(f"{col} contains {inf_count} infinite values")

            nan_count = df[col].isna().sum()
            if nan_count > 0:
                total_rows = len(df)
                pct = (nan_count / total_rows) * 100
                warnings.append(f"{col} contains {nan_count} NaN values ({pct:.1f}% of data)")

    if "market_cap" in df.columns:
        invalid_mcap = (df["market_cap"] <= 0).sum()
        if invalid_mcap > 0:
            errors.append(f"market_cap contains {invalid_mcap} non-positive values (should be > 0)")

    if "circulating_market_cap" in df.columns:
        invalid_mcap = (df["circulating_market_cap"] <= 0).sum()
        if invalid_mcap > 0:
            warnings.append(f"circulating_market_cap contains {invalid_mcap} non-positive values")

    if len(df) > 1:
        if not df.index.is_monotonic_increasing:
            warnings.append("DataFrame index is not sorted in ascending order")

        duplicates = df.index.duplicated().sum()
        if duplicates > 0:
            warnings.append(f"DataFrame index has {duplicates} duplicate dates")

    for col in present_cols:
        if col in ["market_cap", "circulating_market_cap"]:
            continue
        dtype = df[col].dtype
        if not np.issubdtype(dtype, np.number):
            warnings.append(f"{col} has dtype {dtype}, expected numeric type")

    passed = len(errors) == 0
    return ValidationResult(passed=passed, errors=errors, warnings=warnings)


def validate_get_valuation_params(symbol: Any, start_date: Any = None, end_date: Any = None) -> ValidationResult:
    """Comprehensive parameter validation for get_valuation.

    Args:
        symbol: Stock symbol
        start_date: Optional start date
        end_date: Optional end date

    Returns:
        ValidationResult with pass/fail status and error messages
    """
    errors = []
    warnings = []

    valid, msg = validate_symbol(symbol)
    if not valid:
        errors.append(f"Invalid symbol: {msg}")

    valid, msg = validate_date_format(start_date, "start_date")
    if not valid:
        errors.append(msg)

    valid, msg = validate_date_format(end_date, "end_date")
    if not valid:
        errors.append(msg)

    if start_date is not None and end_date is not None:
        valid, msg = validate_date_range(start_date, end_date)
        if not valid:
            errors.append(msg)

    passed = len(errors) == 0
    return ValidationResult(passed=passed, errors=errors, warnings=warnings)


def validate_return_type(result: Any, method_name: str = "get_valuation") -> Tuple[bool, Optional[str]]:
    """Validate that the return type is correct.

    Args:
        result: The result to validate
        method_name: Name of the method for error messages

    Returns:
        Tuple of (is_valid, error_message)
    """
    if result is None:
        return False, f"{method_name} returned None, expected pd.DataFrame"

    if not isinstance(result, pd.DataFrame):
        return False, f"{method_name} returned {type(result).__name__}, expected pd.DataFrame"

    return True, None


def validate_get_valuation_result(result: Any, check_data_quality: bool = True) -> ValidationResult:
    """Full validation of get_valuation return value.

    Args:
        result: The return value from get_valuation
        check_data_quality: Whether to perform data quality checks

    Returns:
        ValidationResult with pass/fail status and detailed error/warning messages
    """
    errors = []
    warnings = []

    valid, msg = validate_return_type(result)
    if not valid:
        errors.append(msg)
        return ValidationResult(passed=False, errors=errors)

    if check_data_quality:
        df_result = validate_valuation_dataframe(result)
        errors.extend(df_result.errors)
        warnings.extend(df_result.warnings)

    passed = len(errors) == 0
    return ValidationResult(passed=passed, errors=errors, warnings=warnings)


def run_validation(symbol: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> Dict[str, Any]:
    """Run comprehensive validation for get_valuation parameters.

    Args:
        symbol: Stock symbol
        start_date: Optional start date
        end_date: Optional end date

    Returns:
        Dictionary with validation results
    """
    result = {
        "method": "get_valuation",
        "symbol": symbol,
        "start_date": start_date,
        "end_date": end_date,
        "parameter_validation": None,
        "warnings": [],
        "errors": []
    }

    param_result = validate_get_valuation_params(symbol, start_date, end_date)
    result["parameter_validation"] = {
        "passed": param_result.passed,
        "errors": param_result.errors,
        "warnings": param_result.warnings
    }

    if not param_result.passed:
        result["errors"].extend(param_result.errors)
        result["valid"] = False
        return result

    result["valid"] = True
    result["warnings"].extend(param_result.warnings)
    return result


if __name__ == "__main__":
    print("=== get_valuation Validation Module ===")
    print()

    test_cases = [
        ("000001", None, None, True),
        ("000001.XSHE", "2024-01-01", "2024-12-31", True),
        ("600000.SH", "2024-01-01", None, True),
        ("", None, None, False),
        (None, None, None, False),
        ("123", None, None, False),
        ("000001", "2024-12-31", "2024-01-01", False),
        ("000001", "invalid-date", None, False),
    ]

    for symbol, start, end, expected_pass in test_cases:
        print(f"Test: symbol={symbol!r}, start={start!r}, end={end!r}")
        result = run_validation(symbol, start, end)
        status = "PASS" if result["valid"] == expected_pass else "FAIL"
        print(f"  Expected: {expected_pass}, Got: {result['valid']} -> {status}")
        if result["errors"]:
            print(f"  Errors: {result['errors']}")
        print()