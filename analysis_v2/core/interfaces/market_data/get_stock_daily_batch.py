"""get_stock_daily_batch interface."""
from __future__ import annotations


from typing import Any, Dict, List

import pandas as pd

from analysis_v2.core.interfaces._shared import (
    validate_symbol, validate_date, validate_date_range,
    validate_return_type, validate_required_columns,
    validate_index_is_datetime, EmptyDataError,
)
from analysis_v2.core.interfaces.exceptions import StockDailyBatchValidationError
from analysis_v2.core.interfaces.market_data.get_stock_daily import (
    validate_adjust, validate_count, CountValueError, AdjustTypeError,
)

REQUIRED_COLUMNS = frozenset({"open", "high", "low", "close"})


class SymbolsTypeError(StockDailyBatchValidationError):
    pass


class SymbolsEmptyError(StockDailyBatchValidationError):
    pass


class SymbolsItemError(StockDailyBatchValidationError):
    pass


class ReturnDictTypeError(StockDailyBatchValidationError):
    pass


class ReturnDictItemError(StockDailyBatchValidationError):
    pass


def validate_symbols(symbols: Any) -> List[str]:
    if symbols is None:
        raise SymbolsTypeError("symbols 不能为 None")
    if not isinstance(symbols, (list, tuple)):
        raise SymbolsTypeError(f"symbols 必须为 list 或 tuple 类型，实际：{type(symbols).__name__}")
    if len(symbols) == 0:
        raise SymbolsEmptyError("symbols 列表不能为空")
    if len(symbols) > 100:
        raise SymbolsTypeError(f"symbols 列表长度不能超过100，实际：{len(symbols)}")
    validated, seen = [], set()
    for i, symbol in enumerate(symbols):
        try:
            v = validate_symbol(symbol)
            if v in seen:
                raise SymbolsItemError(f"symbols 列表中存在重复股票代码：{symbol}")
            validated.append(v)
            seen.add(v)
        except Exception as e:
            raise SymbolsItemError(f"symbols[{i}] 格式错误：{symbol}，错误：{e}")
    return validated


def validate_get_stock_daily_batch_params(
    symbols: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = "qfq",
) -> dict:
    validated_symbols = validate_symbols(symbols)
    validated_start = validate_date(start_date, "start_date")
    validated_end = validate_date(end_date, "end_date")
    validate_date_range(validated_start, validated_end)
    validated_count = validate_count(count)
    if validated_count is not None and (validated_start is not None or validated_end is not None):
        raise StockDailyBatchValidationError("count 参数与 start_date/end_date 互斥，不能同时指定")
    validated_adjust = validate_adjust(adjust)
    return {
        "symbols": validated_symbols,
        "start_date": validated_start,
        "end_date": validated_end,
        "count": validated_count,
        "adjust": validated_adjust,
    }


def validate_get_stock_daily_batch_result(result: Any) -> Dict[str, pd.DataFrame]:
    if not isinstance(result, dict):
        raise ReturnDictTypeError(f"返回类型必须为 dict，实际：{type(result).__name__}")
    if not result:
        raise EmptyDataError("返回字典为空")
    non_empty = 0
    for sym, df in result.items():
        if df is None or (hasattr(df, 'empty') and df.empty):
            continue
        try:
            validate_return_type(df)
            validate_required_columns(df, REQUIRED_COLUMNS)
            validate_index_is_datetime(df)
            for col in ["open", "high", "low", "close", "volume", "amount"]:
                if col in df.columns and df[col].isna().all():
                    raise EmptyDataError(f"股票 {sym} 的列 {col} 全部为NaN")
            non_empty += 1
        except Exception as e:
            raise ReturnDictItemError(f"股票 {sym} 的返回数据验证失败：{e}")
    if non_empty == 0:
        raise EmptyDataError("所有股票返回数据均为空")
    return result


def validate_params(params: dict) -> dict:
    return validate_get_stock_daily_batch_params(
        symbols=params.get("symbols"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
        count=params.get("count"),
        adjust=params.get("adjust", "qfq"),
    )


def validate_result(result: Any) -> Dict[str, pd.DataFrame]:
    return validate_get_stock_daily_batch_result(result)


def validate_params_and_result(params: dict, result: Any) -> None:
    validate_params(params)
    validate_result(result)
validate_get_stock_daily_batch_params_and_result = validate_params_and_result
