"""自定义异常模块

定义数据源接口校验中的所有异常类型，层次结构如下：

ValidationError (基础异常)
├── ParameterError (参数类异常)
│   ├── ParameterTypeError     # 类型错误
│   ├── ParameterFormatError   # 格式错误
│   ├── ParameterValueError    # 值范围错误
│   └── ParameterConstraintError  # 约束冲突
├── ReturnError (返回类异常)
│   ├── ReturnTypeError        # 返回类型错误
│   ├── ReturnStructureError   # 数据结构错误
│   └── ReturnValueError       # 返回值范围错误
└── DataSourceError (数据源类异常)
    ├── ConnectionError        # 连接错误
    ├── TimeoutError          # 超时错误
    └── ApiError               # API错误
"""

from typing import Any, List, Optional


class ValidationError(Exception):
    """校验基础异常

    所有校验相关异常的基类。
    """

    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

    def __repr__(self) -> str:
        if self.details:
            return f"{self.__class__.__name__}({self.message!r}, details={self.details})"
        return f"{self.__class__.__name__}({self.message!r})"


# =============================================================================
# 参数类异常
# =============================================================================

class ParameterError(ValidationError):
    """参数错误基类"""
    pass


class ParameterTypeError(ParameterError):
    """参数类型错误

    触发条件：
    - 参数类型与预期不符（如期望str但传入int）
    - 传入None但参数不允许为空

    示例：
        validate_symbol(12345)  # 传入int而非str
        validate_count("100")   # 传入str而非int
    """

    def __init__(
        self,
        param_name: str,
        expected_type: str,
        actual_type: str,
        details: Optional[dict] = None
    ):
        message = f"参数 '{param_name}' 类型错误：期望 {expected_type}，实际 {actual_type}"
        super().__init__(message, details)
        self.param_name = param_name
        self.expected_type = expected_type
        self.actual_type = actual_type


class ParameterFormatError(ParameterError):
    """参数格式错误

    触发条件：
    - 日期格式不符合 YYYY-MM-DD
    - 股票代码格式非法
    - 字符串格式不符合预期

    示例：
        validate_date("2024-1-1")      # 缺少前导零
        validate_symbol("12345")      # 不足6位
        validate_date("2024/01/01")    # 使用斜杠分隔
    """

    def __init__(
        self,
        param_name: str,
        expected_format: str,
        actual_value: Any,
        details: Optional[dict] = None
    ):
        message = f"参数 '{param_name}' 格式错误：期望 {expected_format}，实际值 {actual_value!r}"
        super().__init__(message, details)
        self.param_name = param_name
        self.expected_format = expected_format
        self.actual_value = actual_value


class ParameterValueError(ParameterError):
    """参数值超出范围

    触发条件：
    - count <= 0 或 count > 10000
    - 日期 start_date > end_date
    - 枚举值不在合法集合中
    - 数值超出合理范围

    示例：
        validate_count(0)              # 必须 > 0
        validate_count(-100)           # 不能为负
        validate_adjust("invalid")     # 不在合法值中
    """

    def __init__(
        self,
        param_name: str,
        message: str,
        expected_range: Optional[str] = None,
        actual_value: Any = None,
        details: Optional[dict] = None
    ):
        if expected_range:
            full_message = f"参数 '{param_name}' 值非法：{message}，期望 {expected_range}，实际 {actual_value!r}"
        else:
            full_message = f"参数 '{param_name}' 值非法：{message}"
        super().__init__(full_message, details)
        self.param_name = param_name
        self.expected_range = expected_range
        self.actual_value = actual_value


class ParameterConstraintError(ParameterError):
    """参数约束冲突

    触发条件：
    - count 与 start_date/end_date 同时指定（互斥）
    - 两个互斥参数同时提供
    - 必需参数缺失

    示例：
        validate_params(count=100, start_date="2024-01-01")
        # count和start_date/end_date不能同时指定
    """

    def __init__(
        self,
        message: str,
        conflicting_params: Optional[List[str]] = None,
        details: Optional[dict] = None
    ):
        super().__init__(message, details)
        self.conflicting_params = conflicting_params or []


# =============================================================================
# 返回类异常
# =============================================================================

class ReturnError(ValidationError):
    """返回错误基类"""
    pass


class ReturnTypeError(ReturnError):
    """返回类型错误

    触发条件：
    - 返回不是预期的 pd.DataFrame/Dict/List 等类型
    - 返回 None（而非空DataFrame）

    示例：
        def get_stock_daily() -> str: ...  # 返回str而非DataFrame
    """

    def __init__(
        self,
        expected_type: str,
        actual_type: str,
        details: Optional[dict] = None
    ):
        message = f"返回类型错误：期望 {expected_type}，实际 {actual_type}"
        super().__init__(message, details)
        self.expected_type = expected_type
        self.actual_type = actual_type


class ReturnStructureError(ReturnError):
    """返回数据结构错误

    触发条件：
    - 缺少必需列
    - Index类型不符合预期（如需要DatetimeIndex但不是）
    - DataFrame为空但不应该为空
    - Dict缺少必需的key

    示例：
        df.columns = ["open", "close"]  # 缺少 high, low
        df.index = [1, 2, 3]           # 不是 DatetimeIndex
    """

    def __init__(
        self,
        message: str,
        missing_columns: Optional[List[str]] = None,
        expected_index_type: Optional[str] = None,
        actual_index_type: Optional[str] = None,
        details: Optional[dict] = None
    ):
        super().__init__(message, details)
        self.missing_columns = missing_columns or []
        self.expected_index_type = expected_index_type
        self.actual_index_type = actual_index_type


class ReturnValueError(ReturnError):
    """返回值超出合理范围

    触发条件：
    - 数值列包含非法值（如负数但应为正）
    - 比率超出合理范围（如换手率 > 100）
    - 日期不在合理范围内

    示例：
        df["turnover_rate"] = 150  # 超出 [0, 100]
        df["pe_ratio"] = -999      # 异常标记值
    """

    def __init__(
        self,
        column: str,
        message: str,
        expected_range: Optional[str] = None,
        actual_values: Optional[List[Any]] = None,
        details: Optional[dict] = None
    ):
        message = f"列 '{column}' 值异常：{message}"
        if expected_range:
            message += f"，期望范围 {expected_range}"
        super().__init__(message, details)
        self.column = column
        self.expected_range = expected_range
        self.actual_values = actual_values or []


# =============================================================================
# 数据源类异常
# =============================================================================

class DataSourceError(ValidationError):
    """数据源错误基类"""
    pass


class ConnectionError(DataSourceError):
    """连接错误

    触发条件：
    - 无法连接到数据源服务器
    - 网络不可达
    - DNS解析失败
    """

    def __init__(
        self,
        message: str,
        host: Optional[str] = None,
        port: Optional[int] = None,
        details: Optional[dict] = None
    ):
        super().__init__(message, details)
        self.host = host
        self.port = port


class TimeoutError(DataSourceError):
    """超时错误

    触发条件：
    - 请求超时
    - 数据源响应过慢
    """

    def __init__(
        self,
        message: str,
        timeout_seconds: Optional[float] = None,
        details: Optional[dict] = None
    ):
        super().__init__(message, details)
        self.timeout_seconds = timeout_seconds


class ApiError(DataSourceError):
    """API错误

    触发条件：
    - API返回错误码
    - API返回格式错误
    - API返回数据为空但不应该为空

    示例：
        {"error_code": "10001", "error_msg": "权限不足"}
    """

    def __init__(
        self,
        message: str,
        error_code: Optional[str] = None,
        error_data: Optional[Any] = None,
        details: Optional[dict] = None
    ):
        super().__init__(message, details)
        self.error_code = error_code
        self.error_data = error_data


# =============================================================================
# 便捷函数
# =============================================================================

def raise_param_type_error(
    param_name: str,
    expected_type: type,
    actual_value: Any
) -> None:
    """便捷函数：抛出参数类型错误"""
    raise ParameterTypeError(
        param_name=param_name,
        expected_type=expected_type.__name__,
        actual_type=type(actual_value).__name__
    )


def raise_param_format_error(
    param_name: str,
    expected_format: str,
    actual_value: Any
) -> None:
    """便捷函数：抛出参数格式错误"""
    raise ParameterFormatError(
        param_name=param_name,
        expected_format=expected_format,
        actual_value=actual_value
    )


def raise_param_value_error(
    param_name: str,
    message: str,
    expected_range: Optional[str] = None,
    actual_value: Any = None
) -> None:
    """便捷函数：抛出参数值错误"""
    raise ParameterValueError(
        param_name=param_name,
        message=message,
        expected_range=expected_range,
        actual_value=actual_value
    )