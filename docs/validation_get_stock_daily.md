# get_stock_daily 接口验证文档

## 接口概述

```python
def get_stock_daily(
    self,
    symbol: str,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
) -> pd.DataFrame
```

获取单只股票的日线行情数据。

**数据来源**：新浪 API（主）+ 腾讯 API（备用）

**返回字段**：date(index), open, high, low, close, volume, amount, turnover_rate

---

## 参数验证规则

### 1. symbol - 股票代码

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 必须为字符串类型 | `StockCodeFormatError` | 股票代码必须为字符串类型 |
| 不能为空 | `StockCodeFormatError` | 股票代码不能为空 |
| 6位数字或带交易所后缀 | `StockCodeFormatError` | 股票代码格式非法 |
| 后缀必须为 XSHG/XSHE/SH/SZ | `StockCodeFormatError` | 不支持的交易所后缀 |
| 必须以 0/3/6/8 开头 | `StockCodeFormatError` | 股票代码必须以0/3/6/8开头 |

**支持的格式**：
- `000001` - 6位纯数字
- `000001.XSHE` - 6位数字 + 深交所后缀
- `600000.SH` - 6位数字 + 上交所后缀

**标准化**：自动去除后缀，返回6位纯数字

### 2. start_date - 开始日期

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 可选，None 表示不限制 | - | - |
| 必须为字符串类型 | `DateFormatError` | start_date必须为字符串类型 |
| 格式必须为 YYYY-MM-DD | `DateFormatError` | start_date格式非法，应为YYYY-MM-DD |
| 必须为有效日期值 | `DateFormatError` | start_date日期值非法 |

### 3. end_date - 结束日期

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 可选，None 表示不限制 | - | - |
| 必须为字符串类型 | `DateFormatError` | end_date必须为字符串类型 |
| 格式必须为 YYYY-MM-DD | `DateFormatError` | end_date格式非法，应为YYYY-MM-DD |
| 必须为有效日期值 | `DateFormatError` | end_date日期值非法 |

### 4. count - 数据条数

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 可选，None 表示不限制 | - | - |
| 必须为整数类型 | `CountValueError` | count参数必须为整数类型 |
| 必须大于 0 | `CountValueError` | count必须大于0 |
| 不能超过 10000 | `CountValueError` | count不能超过10000 |
| 与 start_date/end_date 互斥 | `StockDailyValidationError` | count 参数与 start_date/end_date 互斥 |

### 5. adjust - 复权类型

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 默认值为 "qfq" | - | - |
| 可选值：qfq, hfq, none | `AdjustTypeError` | adjust参数非法 |
| 空字符串自动转为 "qfq" | - | - |

**可选值说明**：
- `qfq`：前复权（推荐）
- `hfq`：后复权
- `none`：不复权

---

## 日期范围验证

当 `start_date` 和 `end_date` 同时提供时：

```
start_date <= end_date
```

否则抛出 `DateRangeError`：
```
start_date 2024-12-31 不能大于 end_date 2024-01-01
```

---

## 返回值验证规则

### 返回类型

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 必须为 pd.DataFrame | `ReturnTypeError` | 返回类型必须为pd.DataFrame |

### 必需列

| 列名 | 类型 | 说明 |
|------|------|------|
| open | float64 | 开盘价 |
| high | float64 | 最高价 |
| low | float64 | 最低价 |
| close | float64 | 收盘价 |
| volume | float64 | 成交量（股） |
| amount | float64 | 成交额（元） |
| turnover_rate | float64 | 换手率（小数格式） |

**必需列检查**：
```
Missing: {'open', 'high', 'low', 'close'}
```

### Index 要求

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 必须为 DatetimeIndex | `ReturnTypeError` | DataFrame index 必须为 pd.DatetimeIndex |

### 空值检查

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| DataFrame 不能为空 | `EmptyDataError` | 返回数据为空 |
| 数值列不能全部为 NaN | `EmptyDataError` | 列 [...] 全部为NaN或空值 |

---

## 异常类层次

```
StockDailyValidationError (BaseException)
├── StockCodeFormatError
├── DateFormatError
├── AdjustTypeError
├── CountValueError
├── DateRangeError
├── ReturnTypeError
├── RequiredColumnsError
└── EmptyDataError
```

---

## 使用示例

### 正确用法

```python
from validation_get_stock_daily import (
    validate_get_stock_daily_params,
    validate_get_stock_daily_result,
)

# 参数验证
params = validate_get_stock_daily_params(
    symbol="000001.XSHE",
    start_date="2024-01-01",
    end_date="2024-12-31",
    adjust="qfq"
)
# params = {'symbol': '000001', 'start_date': '2024-01-01', 'end_date': '2024-12-31', 'count': None, 'adjust': 'qfq'}

# 返回结果验证
result = validate_get_stock_daily_result(df)
```

### 错误用法示例

```python
# 股票代码格式错误
validate_get_stock_daily_params(symbol="12345")
# StockCodeFormatError: 股票代码必须为6位数字，实际长度：5

# 日期格式错误
validate_get_stock_daily_params(symbol="000001", start_date="2024/01/01")
# DateFormatError: start_date格式非法，应为YYYY-MM-DD，实际：2024/01/01

# adjust 参数错误
validate_get_stock_daily_params(symbol="000001", adjust="invalid")
# AdjustTypeError: adjust参数非法：invalid，可选：qfq/hfq/none

# count 超出范围
validate_get_stock_daily_params(symbol="000001", count=0)
# CountValueError: count必须大于0，实际：0

# 日期范围错误
validate_get_stock_daily_params(symbol="000001", start_date="2024-12-31", end_date="2024-01-01")
# DateRangeError: start_date 2024-12-31 不能大于 end_date 2024-01-01

# 返回类型错误
validate_get_stock_daily_result(None)
# ReturnTypeError: 返回类型必须为pd.DataFrame，实际：NoneType

# 必需列缺失
validate_get_stock_daily_result(df_with_missing_columns)
# RequiredColumnsError: 返回数据缺少必需列：{'open'}
```

---

## 参考

- 参考 akshare 模式：`stock_zh_a_daily`, `stock_zh_a_hist_tx`
- 实现类：`AKShareDataSource.get_stock_daily`
- 抽象接口：`AbstractDataSource.get_stock_daily`