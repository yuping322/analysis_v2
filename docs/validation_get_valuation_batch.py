"""Validation module for get_valuation_batch interface.

This module provides comprehensive validation for the get_valuation_batch data source method,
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


class BatchValidationResult:
    """Container for batch validation results."""
    def __init__(
        self,
        passed: bool,
        total: int = 0,
        successful: int = 0,
        failed: int = 0,
        errors: Dict[str, List[str]] = None,
        warnings: Dict[str, List[str]] = None
    ):
        self.passed = passed
        self.total = total
        self.successful = successful
        self.failed = failed
        self.errors = errors or {}
        self.warnings = warnings or {}

    def __repr__(self):
        return (f"BatchValidationResult(total={self.total}, successful={self.successful}, "
                f"failed={self.failed}, passed={self.passed})")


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


def validate_symbol_list(symbols: Any) -> Tuple[bool, Optional[str]]:
    """Validate symbols parameter for batch operations.

    Args:
        symbols: The symbols list to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    if symbols is None:
        return False, "symbols cannot be None"

    if not isinstance(symbols, (list, tuple)):
        return False, f"symbols must be a list or tuple, got {type(symbols).__name__}"

    if len(symbols) == 0:
        return False, "symbols list cannot be empty"

    if len(symbols) > 500:
        return False, f"symbols list too large: {len(symbols)} (max 500)"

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


def validate_valuation_dataframe(df: pd.DataFrame, require_all_columns: bool = True) -> Tuple[bool, List[str], List[str]]:
    """Validate a DataFrame returned from get_valuation.

    Args:
        df: The DataFrame to validate
        require_all_columns: If True, all required columns must be present

    Returns:
        Tuple of (passed, errors, warnings)
    """
    errors = []
    warnings = []

    if df is None:
        errors.append("DataFrame is None")
        return False, errors, warnings

    if not isinstance(df, pd.DataFrame):
        errors.append(f"Expected pd.DataFrame, got {type(df).__name__}")
        return False, errors, warnings

    if df.empty:
        warnings.append("DataFrame is empty")
        return True, [], warnings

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
                warnings.append(f"{col} contains {negative_count} negative values")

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
            errors.append(f"market_cap contains {invalid_mcap} non-positive values")

    if "circulating_market_cap" in df.columns:
        invalid_mcap = (df["circulating_market_cap"] <= 0).sum()
        if invalid_mcap > 0:
            warnings.append(f"circulating_market_cap contains {invalid_mcap} non-positive values")

    passed = len(errors) == 0
    return passed, errors, warnings


def validate_get_valuation_batch_params(
    symbols: Any,
    start_date: Any = None,
    end_date: Any = None
) -> Tuple[bool, List[str], List[str]]:
    """Comprehensive parameter validation for get_valuation_batch.

    Args:
        symbols: List of stock symbols
        start_date: Optional start date
        end_date: Optional end date

    Returns:
        Tuple of (passed, errors, warnings)
    """
    errors = []
    warnings = []

    valid, msg = validate_symbol_list(symbols)
    if not valid:
        errors.append(f"Invalid symbols list: {msg}")
        return False, errors, warnings

    invalid_symbols = []
    for i, sym in enumerate(symbols):
        valid, msg = validate_symbol(sym)
        if not valid:
            invalid_symbols.append(f"symbols[{i}]={sym!r}: {msg}")

    if invalid_symbols:
        errors.append(f"Invalid symbols found: {invalid_symbols}")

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
    return passed, errors, warnings


def validate_return_type(result: Any, method_name: str = "get_valuation_batch") -> Tuple[bool, Optional[str]]:
    """Validate that the return type is correct for batch operations.

    Args:
        result: The result to validate
        method_name: Name of the method for error messages

    Returns:
        Tuple of (is_valid, error_message)
    """
    if result is None:
        return False, f"{method_name} returned None, expected Dict[str, pd.DataFrame]"

    if not isinstance(result, dict):
        return False, f"{method_name} returned {type(result).__name__}, expected Dict[str, pd.DataFrame]"

    return True, None


def validate_get_valuation_batch_result(
    result: Any,
    expected_symbols: List[str] = None,
    check_data_quality: bool = True
) -> BatchValidationResult:
    """Full validation of get_valuation_batch return value.

    Args:
        result: The return value from get_valuation_batch
        expected_symbols: List of symbols that should be in the result
        check_data_quality: Whether to perform data quality checks

    Returns:
        BatchValidationResult with pass/fail status and detailed results
    """
    errors = {}
    warnings = {}
    successful = 0
    failed = 0

    valid, msg = validate_return_type(result)
    if not valid:
        return BatchValidationResult(
            passed=False,
            total=len(expected_symbols) if expected_symbols else 0,
            successful=0,
            failed=len(expected_symbols) if expected_symbols else 0,
            errors={"_return_type": [msg]}
        )

    total = len(expected_symbols) if expected_symbols else len(result)

    for sym in result.keys():
        if check_data_quality:
            passed, errs, warns = validate_valuation_dataframe(result[sym])
            if passed:
                successful += 1
            else:
                failed += 1
                errors[sym] = errs
                warnings[sym] = warns
        else:
            successful += 1

    if expected_symbols:
        missing = set(expected_symbols) - set(result.keys())
        if missing:
            for sym in missing:
                errors[sym] = [f"Missing symbol in result: {sym}"]
                failed += 1
            successful = max(0, successful - len(missing))

    passed = len(errors) == 0
    return BatchValidationResult(
        passed=passed,
        total=total,
        successful=successful,
        failed=failed,
        errors=errors,
        warnings=warnings
    )


def run_batch_validation(
    symbols: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None
) -> Dict[str, Any]:
    """Run comprehensive validation for get_valuation_batch parameters.

    Args:
        symbols: List of stock symbols
        start_date: Optional start date
        end_date: Optional end date

    Returns:
        Dictionary with validation results
    """
    result = {
        "method": "get_valuation_batch",
        "symbol_count": len(symbols) if symbols else 0,
        "start_date": start_date,
        "end_date": end_date,
        "parameter_validation": None,
        "warnings": [],
        "errors": []
    }

    passed, errors, warnings = validate_get_valuation_batch_params(symbols, start_date, end_date)
    result["parameter_validation"] = {
        "passed": passed,
        "errors": errors,
        "warnings": warnings
    }

    if not passed:
        result["errors"].extend(errors)
        result["valid"] = False
        return result

    result["valid"] = True
    result["warnings"].extend(warnings)
    return result


if __name__ == "__main__":
    print("=== get_valuation_batch Validation Module ===")
    print()

    test_cases = [
        (["000001", "600000"], None, None, True),
        (["000001.XSHE", "600000.SH"], "2024-01-01", "2024-12-31", True),
        ([], None, None, False),
        (None, None, None, False),
        (["000001", "invalid"], None, None, False),
        (["000001", "600000"], "2024-12-31", "2024-01-01", False),
        (["000001"], "invalid-date", None, False),
        (["000001"] * 501, None, None, False),
    ]

    for symbols, start, end, expected_pass in test_cases:
        print(f"Test: symbols={symbols[:3]!r}{'...' if len(symbols) > 3 else ''}, len={len(symbols)}")
        result = run_batch_validation(symbols, start, end)
        status = "PASS" if result["valid"] == expected_pass else "FAIL"
        print(f"  Expected: {expected_pass}, Got: {result['valid']} -> {status}")
        if result["errors"]:
            print(f"  Errors: {result['errors']}")
        print()

    print("\n=== Example batch result validation ===")
    example_result = {
        "000001": pd.DataFrame({
            "pe_ratio": [10.5, 11.2, np.nan],
            "pb_ratio": [1.2, 1.3, 1.4],
            "ps_ratio": [2.1, 2.2, 2.3],
            "pcf_ratio": [8.5, 8.8, 9.0],
            "market_cap": [1e10, 1.1e10, 1.2e10],
            "circulating_market_cap": [8e9, 8.5e9, 9e9]
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])),
        "600000": pd.DataFrame({
            "pe_ratio": [-1, 12.5, 13.0],
            "pb_ratio": [1.1, 1.2, 1.3],
            "ps_ratio": [1.8, 1.9, 2.0],
            "pcf_ratio": [7.0, 7.5, 8.0],
            "market_cap": [5e10, 5.2e10, 5.5e10],
            "circulating_market_cap": [4e10, 4.2e10, 4.5e10]
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])),
    }

    batch_result = validate_get_valuation_batch_result(example_result, ["000001", "600000"])
    print(f"Batch result: {batch_result}")
    print(f"  Passed: {batch_result.passed}")
    print(f"  Total: {batch_result.total}, Successful: {batch_result.successful}, Failed: {batch_result.failed}")
    if batch_result.warnings:
        print(f"  Warnings: {batch_result.warnings}")