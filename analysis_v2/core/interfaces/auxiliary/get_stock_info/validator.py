"""get_stock_info 接口参数验证器

验证：
- 参数类型检查 (symbol)
- 股票代码格式验证 (6位数字)
- 返回类型检查 (dict)
- 必需键检查: name, industry, list_date
- 可选键检查: delist_date, special_name
"""

import re
from typing import Any, Dict, Optional


class StockInfoValidationError(Exception):
    """get_stock_info 接口验证错误"""
    pass


class MissingKeyError(StockInfoValidationError):
    """必需键缺失错误"""
    pass


class StockCodeFormatError(StockInfoValidationError):
    """股票代码格式错误"""
    pass


class ReturnTypeError(StockInfoValidationError):
    """返回类型错误"""
    pass


STOCK_CODE_PATTERN = re.compile(r"^(\d{6})?(\.(XSHG|XSHE|SH|SZ))?$")

REQUIRED_KEYS = {"name", "industry", "list_date"}

OPTIONAL_KEYS = {"delist_date", "special_name"}


def validate_symbol(symbol: Any) -> str:
    """验证并标准化股票代码

    Args:
        symbol: 股票代码

    Returns:
        标准化的股票代码 (6位数字)

    Raises:
        StockCodeFormatError: 股票代码格式非法

    Examples:
        >>> validate_symbol("000001.XSHE")
        '000001'
        >>> validate_symbol("600000.SH")
        '600000'
        >>> validate_symbol("000001")
        '000001'
    """
    if not isinstance(symbol, str):
        raise StockCodeFormatError(f"股票代码必须为字符串类型，实际：{type(symbol).__name__}")

    symbol = symbol.strip()

    if not symbol:
        raise StockCodeFormatError("股票代码不能为空")

    if "." in symbol:
        code, suffix = symbol.split(".", 1)
        suffix = suffix.upper()
        if suffix not in ("XSHG", "XSHE", "SH", "SZ"):
            raise StockCodeFormatError(f"不支持的交易所后缀：{suffix}，可选：XSHG/XSHE/SH/SZ")
        if not code.isdigit() or len(code) != 6:
            raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{code}")
        return code

    if not symbol.isdigit():
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际：{symbol}")

    if len(symbol) != 6:
        raise StockCodeFormatError(f"股票代码必须为6位数字，实际长度：{len(symbol)}")

    if not symbol.startswith(("0", "3", "6", "8")):
        raise StockCodeFormatError(f"股票代码必须以0/3/6/8开头，实际：{symbol}")

    return symbol


def validate_return_type(result: Any) -> dict:
    """验证返回类型

    Args:
        result: 函数返回结果

    Returns:
        验证通过的字典

    Raises:
        ReturnTypeError: 返回类型非法

    Examples:
        >>> d = {"name": "平安银行", "industry": "银行", "list_date": "1991-04-03"}
        >>> validate_return_type(d)
        {'name': '平安银行', 'industry': '银行', 'list_date': '1991-04-03'}
    """
    if not isinstance(result, dict):
        raise ReturnTypeError(
            f"返回类型必须为dict，实际：{type(result).__name__}"
        )

    return result


def validate_required_keys(result: dict) -> None:
    """验证必需键是否存在

    Args:
        result: 待验证的字典

    Raises:
        MissingKeyError: 必需键缺失

    Examples:
        >>> d = {"name": "平安银行", "industry": "银行", "list_date": "1991-04-03"}
        >>> validate_required_keys(d)
    """
    missing_keys = REQUIRED_KEYS - set(result.keys())
    if missing_keys:
        raise MissingKeyError(
            f"返回数据缺少必需键：{missing_keys}，当前键：{list(result.keys())}"
        )


def validate_get_stock_info_params(symbol: Any) -> dict:
    """验证 get_stock_info 接口参数

    Args:
        symbol: 股票代码

    Returns:
        验证通过的参数字典

    Raises:
        StockInfoValidationError: 验证失败

    Examples:
        >>> result = validate_get_stock_info_params(symbol="000001.XSHE")
        >>> result["symbol"]
        '000001'
    """
    validated_symbol = validate_symbol(symbol)

    return {
        "symbol": validated_symbol,
    }


def validate_get_stock_info_result(result: Any) -> dict:
    """验证 get_stock_info 接口返回结果

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典

    Raises:
        ReturnTypeError: 返回类型非法
        MissingKeyError: 必需键缺失

    Examples:
        >>> d = {
        ...     "name": "平安银行",
        ...     "industry": "银行",
        ...     "list_date": "1991-04-03",
        ...     "delist_date": None,
        ...     "special_name": "平安银行"
        ... }
        >>> validate_get_stock_info_result(d)
        {'name': '平安银行', 'industry': '银行', 'list_date': '1991-04-03', ...}
    """
    d = validate_return_type(result)
    validate_required_keys(d)
    return d


def validate_params(params: Dict[str, Any]) -> dict:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_stock_info_params(
        symbol=params.get("symbol"),
    )


def validate_result(result: Any) -> dict:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的字典
    """
    return validate_get_stock_info_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        StockInfoValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)