"""get_valuation_batch interface."""
from __future__ import annotations


from typing import Any, Dict, List

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    validate_return_type, validate_required_columns,
    validate_not_all_nan, EmptyDataError,
)
from analysis_v2.core.interfaces.exceptions import (
    GetValuationBatchValidationError, SymbolsFormatError,
    ReturnDictTypeError, ReturnDictItemError,
)

REQUIRED_COLUMNS = frozenset({
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap",
})


def validate_symbols(symbols: Any) -> List[str]:
    if not isinstance(symbols, (list, tuple)):
        raise SymbolsFormatError(f"symbols必须为list或tuple类型，实际：{type(symbols).__name__}")
    if len(symbols) == 0:
        raise SymbolsFormatError("symbols列表不能为空")
    validated = []
    for i, symbol in enumerate(symbols):
        if not isinstance(symbol, str) or not symbol.strip():
            raise SymbolsFormatError(f"symbols[{i}]必须为非空字符串")
        s = symbol.strip()
        if "." in s:
            code, suffix = s.split(".", 1)
            suffix = suffix.upper()
            if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
                raise SymbolsFormatError(f"不支持的交易所后缀：{suffix}")
            if not code.isdigit() or len(code) != 6:
                raise SymbolsFormatError(f"股票代码必须为6位数字，实际：{code}")
            validated.append(code)
        else:
            if not s.isdigit() or len(s) != 6 or not s.startswith(("0", "3", "6", "8")):
                raise SymbolsFormatError(f"股票代码格式非法：{s}")
            validated.append(s)
    return validated


def validate_get_valuation_batch_params(symbols: Any) -> dict:
    return {"symbols": validate_symbols(symbols)}


def validate_get_valuation_batch_result(result: Any) -> Dict[str, pd.DataFrame]:
    if not isinstance(result, dict):
        raise ReturnDictTypeError(f"返回类型必须为dict，实际：{type(result).__name__}")
    if not result:
        raise EmptyDataError("返回字典为空")
    for sym, df in result.items():
        if not isinstance(df, pd.DataFrame):
            raise ReturnDictTypeError(f"返回字典中 symbol={sym} 的值必须为pd.DataFrame，实际：{type(df).__name__}")
    non_empty = 0
    for sym, df in result.items():
        if df is None or df.empty:
            continue
        try:
            validate_required_columns(df, REQUIRED_COLUMNS)
            validate_not_all_nan(df, list(REQUIRED_COLUMNS))
            non_empty += 1
        except Exception as e:
            raise ReturnDictItemError(f"股票 {sym} 的返回数据验证失败：{e}")
    if non_empty == 0:
        raise EmptyDataError("所有股票返回数据均为空")
    return result


def validate_params(params: dict) -> dict:
    return validate_get_valuation_batch_params(symbols=params.get("symbols"))


def validate_result(result: Any) -> Dict[str, pd.DataFrame]:
    return validate_get_valuation_batch_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_valuation_batch_params_and_result = validate_params_and_result
