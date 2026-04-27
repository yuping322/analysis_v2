"""get_finance_indicators 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 日期格式验证 (YYYY-MM-DD)
- 股票代码格式验证 (6位数字)
- 日期范围验证 (start_date <= end_date)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理

必需列：roe, roa, gross_profit_margin, net_profit_margin, debt_to_asset,
       current_ratio, quick_ratio, asset_turnover, inventory_turnover, receivables_turnover
"""

import re
from typing import Optional, List, Dict, Any

import pandas as pd


class GetFinanceIndicatorsValidationError(Exception):
    """get_finance_indicators 接口验证错误"""
    pass


class StockCodeFormatError(GetFinanceIndicatorsValidationError):
    """股票代码格式错误"""
    pass


class DateFormatError(GetFinanceIndicatorsValidationError):
    """日期格式错误"""
    pass


class DateRangeError(GetFinanceIndicatorsValidationError):
    """日期范围错误"""
    pass


class ReturnTypeError(GetFinanceIndicatorsValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(GetFinanceIndicatorsValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(GetFinanceIndicatorsValidationError):
    """返回数据为空错误"""
    pass


DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

STOCK_CODE_PATTERN = re.compile(r"^(\d{6})?(\.(XSHG|XSHE|SH|SZ))?$")

REQUIRED_COLUMNS = {
    "roe", "roa", "gross_profit_margin", "net_profit_margin",
    "debt_to_asset", "current_ratio", "quick_ratio",
    "asset_turnover", "inventory_turnover", "receivables_turnover"
}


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


def validate_date(date_str: Any, param_name: str) -> Optional[str]:
    """验证日期格式

    Args:
        date_str: 日期字符串
        param_name: 参数名称（用于错误信息）

    Returns:
        验证通过的日期字符串

    Raises:
        DateFormatError: 日期格式非法

    Examples:
        >>> validate_date("2024-01-01", "start_date")
        '2024-01-01'
        >>> validate_date(None, "start_date") is None
        True
    """
    if date_str is None:
        return None

    if not isinstance(date_str, str):
        raise DateFormatError(f"{param_name}必须为字符串类型，实际：{type(date_str).__name__}")

    date_str = date_str.strip()

    if not date_str:
        return None

    if not DATE_PATTERN.match(date_str):
        raise DateFormatError(
            f"{param_name}格式非法，应为YYYY-MM-DD，实际：{date_str}"
        )

    try:
        pd.Timestamp(date_str)
    except Exception:
        raise DateFormatError(f"{param_name}日期值非法：{date_str}")

    return date_str


def validate_date_range(
    start_date: Optional[str],
    end_date: Optional[str],
) -> None:
    """验证日期范围

    Args:
        start_date: 开始日期
        end_date: 结束日期

    Raises:
        DateRangeError: 日期范围非法

    Examples:
        >>> validate_date_range("2024-01-01", "2024-12-31")
        >>> validate_date_range("2024-12-31", "2024-01-01")
        Traceback (most recent call last):
            ...
        DateRangeError: start_date 2024-12-31 不能大于 end_date 2024-01-01
    """
    if start_date and end_date:
        start_ts = pd.Timestamp(start_date)
        end_ts = pd.Timestamp(end_date)
        if start_ts > end_ts:
            raise DateRangeError(
                f"start_date {start_date} 不能大于 end_date {end_date}"
            )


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
        >>> df = pd.DataFrame({"roe": [0.1], "roa": [0.05]})
        >>> validate_return_type(df)
        roe  roa
        0  0.1  0.05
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
        ...     "roe": [0.1],
        ...     "roa": [0.05],
        ...     "gross_profit_margin": [0.3],
        ...     "net_profit_margin": [0.15],
        ...     "debt_to_asset": [0.5],
        ...     "current_ratio": [2.0],
        ...     "quick_ratio": [1.5],
        ...     "asset_turnover": [0.8],
        ...     "inventory_turnover": [3.0],
        ...     "receivables_turnover": [5.0]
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
        ...     "roe": [0.1, float('nan')],
        ...     "roa": [0.05, float('nan')]
        ... })
        >>> validate_not_all_nan(df, ["roe", "roa"])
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


def validate_index_is_datetime(df: pd.DataFrame) -> None:
    """验证 DataFrame index 是否为 DatetimeIndex

    Args:
        df: 待验证的 DataFrame

    Raises:
        ReturnTypeError: index 类型非法
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return

    if not isinstance(df.index, pd.DatetimeIndex):
        raise ReturnTypeError(
            f"DataFrame index 必须为 pd.DatetimeIndex，实际：{type(df.index).__name__}"
        )


def validate_get_finance_indicators_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
) -> Dict[str, Any]:
    """验证 get_finance_indicators 接口参数

    Args:
        symbol: 股票代码
        start_date: 开始日期
        end_date: 结束日期

    Returns:
        验证通过的参数字典

    Examples:
        >>> result = validate_get_finance_indicators_params(
        ...     symbol="000001.XSHE",
        ...     start_date="2024-01-01",
        ...     end_date="2024-12-31",
        ... )
        >>> result["symbol"]
        '000001'
    """
    validated_symbol = validate_symbol(symbol)

    validated_start_date = validate_date(start_date, "start_date")
    validated_end_date = validate_date(end_date, "end_date")

    validate_date_range(validated_start_date, validated_end_date)

    return {
        "symbol": validated_symbol,
        "start_date": validated_start_date,
        "end_date": validated_end_date,
    }


def validate_get_finance_indicators_result(result: Any) -> pd.DataFrame:
    """验证 get_finance_indicators 接口返回结果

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

    validate_index_is_datetime(df)

    validate_not_all_nan(df, list(REQUIRED_COLUMNS))

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_finance_indicators_params(
        symbol=params.get("symbol"),
        start_date=params.get("start_date"),
        end_date=params.get("end_date"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_finance_indicators_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        GetFinanceIndicatorsValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)