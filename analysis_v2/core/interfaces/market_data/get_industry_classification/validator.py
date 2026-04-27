"""get_industry_classification 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码列表非空验证
- 枚举值验证 (level)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理
"""

import re
from typing import List, Dict, Any, Optional

import pandas as pd


class IndustryClassificationValidationError(Exception):
    """get_industry_classification 接口验证错误"""
    pass


class SymbolsFormatError(IndustryClassificationValidationError):
    """symbols 参数格式错误"""
    pass


class LevelError(IndustryClassificationValidationError):
    """level 参数错误"""
    pass


class ReturnTypeError(IndustryClassificationValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(IndustryClassificationValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(IndustryClassificationValidationError):
    """返回数据为空错误"""
    pass


VALID_LEVELS = ("sw_l1", "sw_l2", "sw_l3")

STOCK_CODE_PATTERN = re.compile(r"^\d{6}$")

REQUIRED_COLUMNS = {"symbol", "industry", "industry_code"}


def validate_symbols(symbols: Any) -> List[str]:
    """验证并标准化股票代码列表

    Args:
        symbols: 股票代码列表

    Returns:
        验证通过的股票代码列表

    Raises:
        SymbolsFormatError: symbols 参数格式非法

    Examples:
        >>> validate_symbols(["000001", "600000"])
        ['000001', '600000']
        >>> validate_symbols(["000001.XSHE", "600000.SH"])
        ['000001', '600000']
    """
    if not isinstance(symbols, list):
        raise SymbolsFormatError(
            f"symbols必须为List[str]类型，实际：{type(symbols).__name__}"
        )

    if not symbols:
        raise SymbolsFormatError("symbols列表不能为空")

    validated_symbols = []
    for symbol in symbols:
        if not isinstance(symbol, str):
            raise SymbolsFormatError(
                f"symbols列表元素必须为字符串类型，实际：{type(symbol).__name__}"
            )

        symbol = symbol.strip()

        if not symbol:
            raise SymbolsFormatError("symbols列表中包含空字符串")

        if "." in symbol:
            code, suffix = symbol.split(".", 1)
            suffix = suffix.upper()
            if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
                raise SymbolsFormatError(
                    f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ"
                )
            if not code.isdigit() or len(code) != 6:
                raise SymbolsFormatError(
                    f"股票代码必须为6位数字，实际：{code}"
                )
            validated_symbols.append(code)
        else:
            if not symbol.isdigit():
                raise SymbolsFormatError(
                    f"股票代码必须为6位数字，实际：{symbol}"
                )
            if len(symbol) != 6:
                raise SymbolsFormatError(
                    f"股票代码必须为6位数字，实际长度：{len(symbol)}"
                )
            validated_symbols.append(symbol)

    return validated_symbols


def validate_level(level: Any) -> str:
    """验证 level 参数

    Args:
        level: 行业级别

    Returns:
        验证通过的 level 值

    Raises:
        LevelError: level 参数非法

    Examples:
        >>> validate_level("sw_l1")
        'sw_l1'
        >>> validate_level("sw_l2")
        'sw_l2'
        >>> validate_level("sw_l3")
        'sw_l3'
        >>> validate_level(None)
        'sw_l1'
        >>> validate_level("")
        'sw_l1'
    """
    if level is None:
        return "sw_l1"

    if not isinstance(level, str):
        raise LevelError(
            f"level参数必须为字符串类型，实际：{type(level).__name__}"
        )

    level = level.strip()

    if level == "":
        return "sw_l1"

    if level not in VALID_LEVELS:
        raise LevelError(
            f"level参数非法：{level}，可选：sw_l1/sw_l2/sw_l3"
        )

    return level


def validate_return_type(result: Any) -> pd.DataFrame:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({"symbol": ["000001"], "industry": ["银行"]})
        >>> validate_return_type(df)
        symbol industry
        0  000001      银行
    """
    if not isinstance(result, pd.DataFrame):
        raise ReturnTypeError(
            f"返回类型必须为pd.DataFrame，实际：{type(result).__name__}"
        )

    return result


def validate_required_columns(df: pd.DataFrame) -> None:
    """验证必需列是否存在

    Args:
        df: 待验证的 DataFrame

    Raises:
        RequiredColumnsError: 必需列缺失

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "symbol": ["000001"],
        ...     "industry": ["银行"],
        ...     "industry_code": ["801780"]
        ... })
        >>> validate_required_columns(df)
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise RequiredColumnsError(
            f"返回数据缺少必需列：{missing_columns}，当前列：{list(df.columns)}"
        )


def validate_not_all_nan(df: pd.DataFrame, columns: List[str]) -> None:
    """验证指定列不全部为 NaN

    Args:
        df: 待验证的 DataFrame
        columns: 需要检查的列名列表

    Raises:
        EmptyDataError: 所有值均为 NaN

    Examples:
        >>> import pandas as pd
        >>> df = pd.DataFrame({
        ...     "symbol": ["000001", float('nan')],
        ...     "industry": ["银行", float('nan')]
        ... })
        >>> validate_not_all_nan(df, ["symbol", "industry"])
        Traceback (most recent call last):
            ...
        EmptyDataError: 列 symbol, industry 全部为NaN或空值
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        raise EmptyDataError("返回数据为空")

    all_nan_cols = []
    for col in columns:
        if col in df.columns:
            if df[col].isna().all():
                all_nan_cols.append(col)

    if all_nan_cols:
        raise EmptyDataError(
            f"列 {all_nan_cols} 全部为NaN或空值"
        )


def validate_get_industry_classification_params(
    symbols: Any,
    level: Any = "sw_l1",
) -> Dict[str, Any]:
    """验证 get_industry_classification 接口参数

    Examples:
        >>> result = validate_get_industry_classification_params(
        ...     symbols=["000001.XSHE", "600000.SH"],
        ...     level="sw_l1"
        ... )
        >>> result["symbols"]
        ['000001', '600000']
        >>> result["level"]
        'sw_l1'
    """
    validated_symbols = validate_symbols(symbols)

    validated_level = validate_level(level)

    return {
        "symbols": validated_symbols,
        "level": validated_level,
    }


def validate_get_industry_classification_result(result: Any) -> pd.DataFrame:
    """验证 get_industry_classification 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame

    Raises:
        ReturnTypeError: 返回类型非法
        RequiredColumnsError: 必需列缺失
        EmptyDataError: 数据为空或全部为NaN
    """
    df = validate_return_type(result)

    if df.empty:
        raise EmptyDataError("返回数据为空")

    validate_required_columns(df)

    validate_not_all_nan(df, list(REQUIRED_COLUMNS))

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_industry_classification_params(
        symbols=params.get("symbols"),
        level=params.get("level", "sw_l1"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_industry_classification_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        IndustryClassificationValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)
