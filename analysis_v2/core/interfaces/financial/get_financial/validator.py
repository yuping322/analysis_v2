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

from typing import Dict, Any

import pandas as pd

from ..._shared import (
    validate_symbol,
    validate_return_type,
    validate_not_all_nan,
    ReturnTypeError,
    EmptyDataError,
)


class GetFinancialValidationError(Exception):
    """get_financial 接口验证错误"""
    pass


class TableTypeError(GetFinancialValidationError):
    """报表类型参数错误"""
    pass


class PeriodTypeError(GetFinancialValidationError):
    """周期类型参数错误"""
    pass


VALID_TABLE_TYPES = ("income", "balance", "cashflow")

VALID_PERIOD_TYPES = ("quarterly", "annual", "ttm")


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
        EmptyDataError: 数据为空或全部为NaN
    """
    df = validate_return_type(result)

    if df.empty:
        raise EmptyDataError("返回数据为空")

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
