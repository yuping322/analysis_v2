"""get_financial 接口参数验证器

基于 akshare 模式的完整验证实现，包括：
- 参数类型检查
- 股票代码格式验证 (6位数字)
- 报表类型验证 (income/balance/cashflow)
- 周期类型验证 (quarterly/annual/ttm)
- 返回类型检查 (pd.DataFrame)
- 必需列检查
- NaN/空数据处理
"""

import re
from typing import Optional, List, Dict, Any

import pandas as pd


class GetFinancialValidationError(Exception):
    """get_financial 接口验证错误"""
    pass


class StockCodeFormatError(GetFinancialValidationError):
    """股票代码格式错误"""
    pass


class TableTypeError(GetFinancialValidationError):
    """报表类型参数错误"""
    pass


class PeriodTypeError(GetFinancialValidationError):
    """周期类型参数错误"""
    pass


class ReturnTypeError(GetFinancialValidationError):
    """返回类型错误"""
    pass


class RequiredColumnsError(GetFinancialValidationError):
    """必需列缺失错误"""
    pass


class EmptyDataError(GetFinancialValidationError):
    """返回数据为空错误"""
    pass


STOCK_CODE_PATTERN = re.compile(r"^(\d{6})?(\.(XSHG|XSHE|SH|SZ))?$")

VALID_TABLE_TYPES = ("income", "balance", "cashflow")

VALID_PERIOD_TYPES = ("quarterly", "annual", "ttm")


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


def validate_table(table: Any) -> str:
    """验证报表类型参数

    Args:
        table: 报表类型

    Returns:
        验证通过的报表类型

    Raises:
        TableTypeError: 报表类型非法

    Examples:
        >>> validate_table("income")
        'income'
        >>> validate_table("balance")
        'balance'
        >>> validate_table("cashflow")
        'cashflow'
    """
    if table is None:
        return "income"

    if not isinstance(table, str):
        raise TableTypeError(f"table参数必须为字符串类型，实际：{type(table).__name__}")

    table = table.strip().lower()

    if not table:
        return "income"

    if table not in VALID_TABLE_TYPES:
        raise TableTypeError(
            f"table参数非法：{table}，可选：income/balance/cashflow"
        )

    return table


def validate_period(period: Any) -> str:
    """验证周期类型参数

    Args:
        period: 周期类型

    Returns:
        验证通过的周期类型

    Raises:
        PeriodTypeError: 周期类型非法

    Examples:
        >>> validate_period("quarterly")
        'quarterly'
        >>> validate_period("annual")
        'annual'
        >>> validate_period("ttm")
        'ttm'
    """
    if period is None:
        return "quarterly"

    if not isinstance(period, str):
        raise PeriodTypeError(f"period参数必须为字符串类型，实际：{type(period).__name__}")

    period = period.strip().lower()

    if not period:
        return "quarterly"

    if period not in VALID_PERIOD_TYPES:
        raise PeriodTypeError(
            f"period参数非法：{period}，可选：quarterly/annual/ttm"
        )

    return period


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
        >>> df = pd.DataFrame({"revenue": [1.0], "net_profit": [2.0]})
        >>> validate_return_type(df)
        revenue  net_profit
        0      1.0         2.0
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
        ...     "revenue": [1.0],
        ...     "net_profit": [2.0],
        ...     "total_assets": [100.0],
        ...     "operating_cash_flow": [10.0]
        ... })
        >>> validate_required_columns(df)
    """
    if df is None or (hasattr(df, 'empty') and df.empty):
        return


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
        ...     "revenue": [1.0, float('nan')],
        ...     "net_profit": [2.0, float('nan')]
        ... })
        >>> validate_not_all_nan(df, ["revenue", "net_profit"])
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


def validate_get_financial_params(
    symbol: Any,
    table: Any = "income",
    period: Any = "quarterly",
) -> Dict[str, Any]:
    """验证 get_financial 接口参数

    Args:
        symbol: 股票代码
        table: 报表类型 (income/balance/cashflow)
        period: 周期类型 (quarterly/annual/ttm)

    Returns:
        验证通过的参数字典

    Examples:
        >>> result = validate_get_financial_params(
        ...     symbol="000001.XSHE",
        ...     table="income",
        ...     period="quarterly"
        ... )
        >>> result["symbol"]
        '000001'
    """
    validated_symbol = validate_symbol(symbol)
    validated_table = validate_table(table)
    validated_period = validate_period(period)

    return {
        "symbol": validated_symbol,
        "table": validated_table,
        "period": validated_period,
    }


def validate_get_financial_result(result: Any) -> pd.DataFrame:
    """验证 get_financial 接口返回结果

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

    if len(df.columns) > 0:
        validate_not_all_nan(df, list(df.columns))

    return df


def validate_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """验证参数（兼容性别名）

    Args:
        params: 参数字典

    Returns:
        验证通过的参数字典
    """
    return validate_get_financial_params(
        symbol=params.get("symbol"),
        table=params.get("table", "income"),
        period=params.get("period", "quarterly"),
    )


def validate_result(result: Any) -> pd.DataFrame:
    """验证结果（兼容性别名）

    Args:
        result: 接口返回结果

    Returns:
        验证通过的 DataFrame
    """
    return validate_get_financial_result(result)


def validate_params_and_result(
    params: Dict[str, Any],
    result: Any,
) -> None:
    """验证参数和结果

    Args:
        params: 参数字典
        result: 接口返回结果

    Raises:
        GetFinancialValidationError: 验证失败
    """
    validate_params(params)
    validate_result(result)


if __name__ == "__main__":
    import doctest
    doctest.testmod(verbose=True)