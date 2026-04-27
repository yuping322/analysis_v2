"""get_valuation_batch 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码列表验证
- 返回类型检查 (Dict[str, pd.DataFrame])
- 必需列检查
- NaN/空数据处理

必需列：pe_ratio, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap
"""

from typing import List, Dict, Any, Optional

import pandas as pd


class GetValuationBatchValidationError(Exception):
    """get_valuation_batch 接口验证错误"""
    pass


class SymbolsFormatError(GetValuationBatchValidationError):
    """股票代码列表格式错误"""
    pass


class ReturnTypeError(GetValuationBatchValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(GetValuationBatchValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(GetValuationBatchValidationError):
    """返回数据为空错误"""
    pass


REQUIRED_COLUMNS = {"pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio", "market_cap", "circulating_market_cap"}


def validate_symbols(symbols: Any) -> List[str]:
    """验证并标准化股票代码列表

    Args:
        symbols: 股票代码列表

    Returns:
        标准化的股票代码列表

    Raises:
        SymbolsFormatError: 股票代码列表格式非法

    Examples:
        >>> validate_symbols(["000001", "600000"])
        ['000001', '600000']
        >>> validate_symbols(["000001.XSHE", "600000.SH"])
        ['000001', '600000']
    """
    if not isinstance(symbols, (list, tuple)):
        raise SymbolsFormatError(f"symbols必须为list或tuple类型，实际：{type(symbols).__name__}")

    if len(symbols) == 0:
        raise SymbolsFormatError("symbols列表不能为空")

    validated_symbols = []
    for i, symbol in enumerate(symbols):
        if not isinstance(symbol, str):
            raise SymbolsFormatError(f"symbols[{i}]必须为字符串类型，实际：{type(symbol).__name__}")

        symbol = symbol.strip()

        if not symbol:
            raise SymbolsFormatError(f"symbols[{i}]不能为空")

        if "." in symbol:
            code, suffix = symbol.split(".", 1)
            suffix = suffix.upper()
            if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
                raise SymbolsFormatError(f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ")
            if not code.isdigit() or len(code) != 6:
                raise SymbolsFormatError(f"股票代码必须为6位数字，实际：{code}")
            validated_symbols.append(code)
        else:
            if not symbol.isdigit():
                raise SymbolsFormatError(f"股票代码必须为6位数字，实际：{symbol}")
            if len(symbol) != 6:
                raise SymbolsFormatError(f"股票代码必须为6位数字，实际长度：{len(symbol)}")
            if not symbol.startswith(("0", "3", "6", "8")):
                raise SymbolsFormatError(f"股票代码必须以0/3/6/8开头，实际：{symbol}")
            validated_symbols.append(symbol)

    return validated_symbols


def validate_return_type(result: Any) -> Dict[str, pd.DataFrame]:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的字典 {symbol: DataFrame}

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> import pandas as pd
        >>> df1 = pd.DataFrame({"pe_ratio": [1.0]})
        >>> df2 = pd.DataFrame({"pe_ratio": [2.0]})
        >>> validate_return_type({"000001": df1, "600000": df2})
        {'000001':    pe_ratio\\n0       1.0, '600000':    pe_ratio\\n0       2.0}
    """
    if not isinstance(result, dict):
        raise ReturnTypeError(
            f"返回类型必须为dict，实际：{type(result).__name__}"
        )

    if len(result) == 0:
        raise EmptyDataError("返回数据为空")

    for symbol, df in result.items():
        if not isinstance(df, pd.DataFrame):
            raise ReturnTypeError(
                f"返回字典中 symbol={symbol} 的值必须为pd.DataFrame，实际：{type(df).__name__}"
            )

    return result


def validate_required_columns(df: pd.DataFrame, symbol: str) -> None:
    """验证必需列是否存在

    Args:
        df: 待验证的 DataFrame
        symbol: 股票代码（用于错误信息）

    Raises:
        RequiredColumnsError: 必需列缺失
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise RequiredColumnsError(
            f"股票 {symbol} 返回数据缺少必需列：{missing_columns}，当前列：{list(df.columns)}"
        )


def validate_not_all_nan(df: pd.DataFrame, symbol: str, columns: List[str]) -> None:
    """验证指定列不全部为 NaN

    Args:
        df: 待验证的 DataFrame
        symbol: 股票代码（用于错误信息）
        columns: 需要检查的列名列表

    Raises:
        EmptyDataError: 所有值均为 NaN
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        raise EmptyDataError(f"股票 {symbol} 返回数据为空")

    all_nan_cols = []
    for col in columns:
        if col in df.columns:
            if df[col].isna().all():
                all_nan_cols.append(col)

    if all_nan_cols:
        raise EmptyDataError(
            f"股票 {symbol} 的列 {all_nan_cols} 全部为NaN或空值"
        )


def validate_get_valuation_batch_params(
    symbols: Any,
) -> Dict[str, Any]:
    """验证 get_valuation_batch 接口参数

    Args:
        symbols: 股票代码列表

    Returns:
        验证通过的参数字典

    Examples:
        >>> result = validate_get_valuation_batch_params(
        ...     symbols=["000001.XSHE", "600000.SH"]
        ... )
        >>> result["symbols"]
        ['000001', '600000']
    """
    validated_symbols = validate_symbols(symbols)

    return {
        "symbols": validated_symbols,
    }


def validate_get_valuation_batch_result(result: Any) -> Dict[str, pd.DataFrame]:
    """验证 get_valuation_batch 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典 {symbol: DataFrame}

    Raises:
        ReturnTypeError: 返回类型非法
        RequiredColumnsError: 必需列缺失
        EmptyDataError: 数据为空或全部为NaN
    """
    result_dict = validate_return_type(result)

    for symbol, df in result_dict.items():
        if df.empty:
            raise EmptyDataError(f"股票 {symbol} 返回数据为空")

        validate_required_columns(df, symbol)

        validate_not_all_nan(df, symbol, list(REQUIRED_COLUMNS))

    return result_dict


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_valuation_batch_params(
        symbols=params.get("symbols"),
    )


def validate_result(result: Any) -> Dict[str, pd.DataFrame]:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典
    """
    return validate_get_valuation_batch_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        GetValuationBatchValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)