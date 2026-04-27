# get_stock_daily_batch 接口验证文档

## 接口概述

```python
def get_stock_daily_batch(
    self,
    symbols: List[str],
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    count: Optional[int] = None,
    adjust: AdjustType = "qfq",
) -> Dict[str, pd.DataFrame]
```

批量获取多只股票的日线行情数据。

**数据来源**：内部调用 `get_stock_daily`

**返回格式**：`Dict[str, pd.DataFrame]`，key 为股票代码

**返回字段**：同 `get_stock_daily`

---

## 参数验证规则

### 1. symbols - 股票代码列表

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 不能为 None | `SymbolsTypeError` | symbols 不能为 None |
| 必须为 list 或 tuple 类型 | `SymbolsTypeError` | symbols 必须为 list 或 tuple 类型 |
| 不能为空列表 | `SymbolsEmptyError` | symbols 列表不能为空 |
| 列表长度不超过 100 | `SymbolsTypeError` | symbols 列表长度不能超过100 |
| 每项必须为6位数字格式 | `SymbolsItemError` | symbols[i] 格式错误 |
| 不能包含重复股票代码 | `SymbolsItemError` | symbols 列表中存在重复股票代码 |

**支持格式**：
```python
["000001", "600000"]                    # 纯数字列表
["000001.XSHE", "600000.SH"]           # 带后缀列表
["000001", "600000.XSHE", "000002"]     # 混合格式
```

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

---

## 日期范围验证

当 `start_date` 和 `end_date` 同时提供时：

```
start_date <= end_date
```

---

## 返回值验证规则

### 返回类型

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 必须为 dict | `ReturnDictTypeError` | 返回类型必须为 dict |
| 不能为空字典 | `EmptyDataError` | 返回字典为空 |

### 字典 key

- 股票代码（6位纯数字）

### 字典 value (DataFrame)

每个 DataFrame 的验证规则与 `get_stock_daily` 相同：

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 必须为 pd.DataFrame | `ReturnDictItemError` | 股票 {symbol} 的返回数据验证失败 |
| 必需列：open/high/low/close | `ReturnDictItemError` | 股票 {symbol} 的返回数据验证失败 |
| index 必须为 DatetimeIndex | `ReturnDictItemError` | 股票 {symbol} 的返回数据验证失败 |
| 数值列不能全部为 NaN | `EmptyDataError` | 股票 {symbol} 的列 {col} 全部为NaN |

### 全局检查

| 规则 | 错误类型 | 错误信息 |
|------|----------|----------|
| 至少有一个非空 DataFrame | `EmptyDataError` | 所有股票返回数据均为空 |

---

## 异常类层次

```
StockDailyValidationError (BaseException)
├── SymbolsTypeError
├── SymbolsEmptyError
├── SymbolsItemError
├── StockCodeFormatError
├── DateFormatError
├── AdjustTypeError
├── CountValueError
├── DateRangeError
├── ReturnDictTypeError
├── ReturnDictItemError
├── ReturnTypeError
├── RequiredColumnsError
└── EmptyDataError
```

---

## 使用示例

### 正确用法

```python
from validation_get_stock_daily_batch import (
    validate_get_stock_daily_batch_params,
    validate_get_stock_daily_batch_result,
)

# 参数验证
params = validate_get_stock_daily_batch_params(
    symbols=["000001.XSHE", "600000.SH"],
    start_date="2024-01-01",
    end_date="2024-12-31",
    adjust="qfq"
)
# params = {
#     'symbols': ['000001', '600000'],
#     'start_date': '2024-01-01',
#     'end_date': '2024-12-31',
#     'count': None,
#     'adjust': 'qfq'
# }

# 返回结果验证
result = validate_get_stock_daily_batch_result(result_dict)
```

### 错误用法示例

```python
# symbols 类型错误
validate_get_stock_daily_batch_params(symbols="000001")
# SymbolsTypeError: symbols 必须为 list 或 tuple 类型，实际：str

# symbols 为空列表
validate_get_stock_daily_batch_params(symbols=[])
# SymbolsEmptyError: symbols 列表不能为空

# symbols 包含无效代码
validate_get_stock_daily_batch_params(symbols=["000001", "12345"])
# SymbolsItemError: symbols[1] 格式错误：12345，错误：股票代码必须为6位数字，实际长度：5

# symbols 包含重复
validate_get_stock_daily_batch_params(symbols=["000001", "000001"])
# SymbolsItemError: symbols 列表中存在重复股票代码：000001

# symbols 数量超限
validate_get_stock_daily_batch_params(symbols=[f"{i:06d}" for i in range(150)])
# SymbolsTypeError: symbols 列表长度不能超过100，实际：150

# 返回类型错误
validate_get_stock_daily_batch_result([...])
# ReturnDictTypeError: 返回类型必须为 dict，实际：list

# 所有数据为空
validate_get_stock_daily_batch_result({"000001": pd.DataFrame(), "600000": pd.DataFrame()})
# EmptyDataError: 所有股票返回数据均为空
```

---

## 与 get_stock_daily 的差异

| 特性 | get_stock_daily | get_stock_daily_batch |
|------|------------------|----------------------|
| symbol/symbols | 单个股票代码 (str) | 股票代码列表 (List[str]) |
| 返回类型 | pd.DataFrame | Dict[str, pd.DataFrame] |
| 必需列检查 | 必需 | 每个 DataFrame 都必需 |
| 空数据检查 | 单个 DataFrame | 至少一个非空 |

---

## 参考

- 参考 akshare 模式：批量接口通用验证
- 实现类：`AKShareDataSource.get_stock_daily_batch`
- 抽象接口：`AbstractDataSource.get_stock_daily_batch`
- 依赖验证器：`validation_get_stock_daily`