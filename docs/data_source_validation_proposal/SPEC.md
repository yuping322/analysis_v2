# 数据源接口校验提案

## 提案概述

为 `AbstractDataSource` 的 21 个接口建立完整的校验框架，支持：
1. **多格式兼容性** - 股票代码等字段支持多种合法格式
2. **输入参数校验** - 类型、格式、范围、业务规则
3. **输出结果校验** - DataFrame结构、必需列、NaN处理
4. **Pytest测试用例** - 每个接口独立测试文件

## 提案状态

- **版本**: 2.0
- **状态**: 细化完成
- **创建日期**: 2026-04-27

---

## 目录结构

```
data_source_validation_proposal/
├── SPEC.md                          # 本文档 - 详细规格说明
├── CHANGELOG.md                     # 变更记录
│
├── common/                          # 通用校验工具
│   ├── __init__.py                  # 导出所有公共API
│   ├── validators.py                # 通用校验函数（完整实现）
│   ├── exceptions.py                # 异常类层次（完整实现）
│   └── constants.py                # 常量定义（完整实现）
│
├── interfaces/                      # 各接口校验实现
│   ├── __init__.py
│   ├── market_data/                 # 行情数据 (4个接口)
│   │   ├── __init__.py
│   │   ├── get_stock_daily/         # ✅ 已实现
│   │   │   ├── __init__.py
│   │   │   ├── validator.py         # 完整校验逻辑
│   │   │   └── test_validator.py    # 完整pytest测试
│   │   ├── get_stock_daily_batch/   # 📋 待实现
│   │   ├── get_stock_minute/        # 📋 待实现
│   │   └── get_call_auction/        # 📋 待实现
│   │
│   ├── valuation/                  # 估值数据 (3个接口)
│   │   ├── get_valuation/           # 📋 待实现
│   │   ├── get_valuation_batch/     # 📋 待实现
│   │   └── get_index_valuation/    # 📋 待实现
│   │
│   ├── financial/                   # 财务数据 (3个接口)
│   │   ├── get_financial/          # 📋 待实现
│   │   ├── get_finance_indicators/ # 📋 待实现
│   │   └── get_dividend/          # 📋 待实现
│   │
│   ├── index_industry/             # 指数与行业 (5个接口)
│   │   ├── get_index_daily/        # 📋 待实现
│   │   ├── get_index_components/   # 📋 待实现
│   │   ├── get_industry_daily/     # 📋 待实现
│   │   ├── get_industry_list/      # 📋 待实现
│   │   └── get_industry_classification/  # 📋 待实现
│   │
│   ├── macro_sentiment/            # 宏观与情绪 (7个接口)
│   │   ├── get_bond_yield/         # 📋 待实现
│   │   ├── get_market_spot/        # 📋 待实现
│   │   ├── get_money_flow/         # 📋 待实现
│   │   ├── get_north_money/        # 📋 待实现
│   │   ├── get_north_money_holdings/  # 📋 待实现
│   │   ├── get_analyst_forecast/   # 📋 待实现
│   │   └── get_shareholder_data/   # 📋 待实现
│   │
│   └── auxiliary/                   # 辅助数据 (4个接口)
│       ├── get_trading_calendar/   # 📋 待实现
│       ├── get_stock_info/         # 📋 待实现
│       ├── get_margin_trading/     # 📋 待实现
│       ├── get_ah_premium/         # 📋 待实现
│       └── get_limit_list/         # 📋 待实现
│
└── tests/                           # 综合测试
    ├── __init__.py
    ├── conftest.py                  # pytest fixtures
    ├── test_integration.py          # 集成测试
    └── test_compatibility.py        # 兼容性测试
```

---

## 已实现模块

### common/ 模块

#### constants.py - 常量定义

```python
# 枚举值定义
VALID_ADJUST_TYPES = frozenset({"qfq", "hfq", "none"})
VALID_MINUTE_FREQ = frozenset({"1min", "5min", "15min", "30min", "60min"})
VALID_FINANCIAL_TABLE = frozenset({"income", "balance", "cashflow"})
VALID_REPORT_PERIOD = frozenset({"quarterly", "annual", "ttm"})
VALID_INDUSTRY_LEVEL = frozenset({"sw_l1", "sw_l2", "sw_l3"})

# 股票代码格式映射
EXCHANGE_SUFFIX_MAP = {
    ".SH": ".XSHG", ".SZ": ".XSHE", ".BJ": ".BJ",
    ".sh": ".XSHG", ".sz": ".XSHE", ".bj": ".BJ",
    ".XSHG": ".XSHG", ".XSHE": ".XSHE",
}
SINA_PREFIX_MAP = {"sh": ".XSHG", "sz": ".XSHE", "bj": ".BJ"}
EM_MARKET_CODE_MAP = {"1": ".XSHG", "0": ".XSHE", "116": ".HK"}
STOCK_CODE_PREFIX_MAP = {"6": ".XSHG", "0": ".XSHE", "3": ".XSHE", "8": ".BJ", "4": ".BJ"}

# 必需列定义
REQUIRED_COLUMNS_MARKET = frozenset({"open", "high", "low", "close"})
# ... 更多列定义
```

#### exceptions.py - 异常类层次

```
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
    ├── ConnectionError
    ├── TimeoutError
    └── ApiError
```

#### validators.py - 校验函数

**股票代码校验（支持多格式）：**

```python
parse_stock_code(symbol: Any) -> StockCodeParseResult
normalize_stock_code(symbol: Any) -> str
validate_stock_code(symbol: Any) -> Tuple[str, str]
is_valid_stock_code_format(symbol: str) -> bool

# 支持格式：
# 1. 纯数字: "600519" → (600519, .XSHG)
# 2. Sina格式: "sh600519" → (600519, .XSHG)
# 3. 大写后缀: "600519.SH" → (600519, .XSHG)
# 4. 标准后缀: "600519.XSHG" → (600519, .XSHG)
# 5. 东方财富格式: "1.600519" → (600519, .XSHG)
```

**日期校验：**

```python
validate_date_format(date_str: Any, param_name: str) -> Optional[str]
validate_date_range(start_date, end_date, allow_same_day=True) -> None
```

**枚举校验：**

```python
validate_enum(value, valid_values, param_name, default_value=None) -> str
```

**数值校验：**

```python
validate_count(count: Any) -> Optional[int]
validate_range(value, param_name, min_value=None, max_value=None) -> Optional[float]
```

**DataFrame校验：**

```python
validate_dataframe_type(result: Any, expected_type: str) -> pd.DataFrame
validate_required_columns(df, required_columns, param_name) -> None
validate_index_type(df, expected_index_type, param_name) -> None
validate_not_all_nan(df, columns, allow_empty=True) -> List[str]
validate_dataframe_values(df, column_ranges, allow_nan=True) -> List[Tuple[str, List[float]]]
```

**便捷函数：**

```python
validate_symbols_list(symbols, max_count=500) -> List[str]
validate_mutually_exclusive(param1, param1_name, param2, param2_name) -> None
validate_list_elements(elements, validator, param_name, max_count=None) -> List[Any]
```

### interfaces/market_data/get_stock_daily/ 模块

#### validator.py - 校验逻辑

```python
def validate_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = DEFAULT_ADJUST,
) -> Dict[str, Any]:
    """验证参数，返回标准化后的参数字典"""
    # 1. 解析股票代码（支持多格式）
    # 2. 验证日期格式
    # 3. 验证日期范围 (start_date <= end_date)
    # 4. 验证 count 参数
    # 5. 检查 count 与 start_date/end_date 互斥
    # 6. 验证 adjust 枚举值

def validate_result(result: Any) -> pd.DataFrame:
    """验证返回结果"""
    # 1. 检查类型为 DataFrame
    # 2. 检查必需列存在
    # 3. 检查 index 为 DatetimeIndex
    # 4. 检查核心列不全部为 NaN

def validate_result_with_ranges(result: Any) -> pd.DataFrame:
    """验证返回结果并检查数值范围"""
    # 调用 validate_result + 额外检查数值范围

def validate_params_and_result(...) -> Dict[str, Any]:
    """完整校验：参数 + 结果"""
```

#### test_validator.py - pytest测试

```python
class TestStockCodeFormatCompatibility:
    """股票代码格式兼容性测试"""
    # ✅ 28 种合法格式测试
    # ✅ 12 种非法格式测试

class TestParameterValidation:
    """参数校验测试"""
    # ✅ 日期格式测试
    # ✅ count 参数测试
    # ✅ adjust 枚举测试
    # ✅ 互斥约束测试

class TestReturnValidation:
    """返回值校验测试"""
    # ✅ 有效数据测试
    # ✅ 空 DataFrame 测试
    # ✅ 缺列测试
    # ✅ index 类型测试

class TestNaNHandling:
    """NaN 处理测试"""
    # ✅ 部分 NaN 可接受
    # ✅ 全部 NaN 抛异常

class TestValueRanges:
    """数值范围测试"""
    # ✅ 有效值测试
    # ✅ 负价格测试
    # ✅ 换手率超出范围测试

class TestBoundaryConditions:
    """边界条件测试"""
    # ✅ 最大 count 测试
    # ✅ 列数测试

class TestIntegration:
    """集成测试"""
    # ✅ 完整流程测试
```

---

## 股票代码多格式兼容性详解

### 支持格式一览表

| 格式类型 | 示例输入 | 标准化输出 | 来源/说明 |
|---------|---------|-----------|----------|
| 纯数字(上海) | `"600519"` | `("600519", ".XSHG")` | 6开头 → 上海 |
| 纯数字(深圳) | `"000001"` | `("000001", ".XSHE")` | 0开头 → 深圳 |
| 纯数字(创业板) | `"300001"` | `("300001", ".XSHE")` | 3开头 → 深圳 |
| 纯数字(北京) | `"430001"` | `("430001", ".BJ")` | 4/8开头 → 北京 |
| Sina小写(上海) | `"sh600519"` | `("600519", ".XSHG")` | Sina格式 |
| Sina小写(深圳) | `"sz000001"` | `("000001", ".XSHE")` | Sina格式 |
| Sina小写(北京) | `"bj430001"` | `("430001", ".BJ")` | Sina格式 |
| 大写后缀(上海) | `"600519.SH"` | `("600519", ".XSHG")` | 通用格式 |
| 大写后缀(深圳) | `"000001.SZ"` | `("000001", ".XSHE")` | 通用格式 |
| 大写后缀(北京) | `"430001.BJ"` | `("430001", ".BJ")` | 通用格式 |
| 标准后缀(上海) | `"600519.XSHG"` | `("600519", ".XSHG")` | 标准格式 |
| 标准后缀(深圳) | `"000001.XSHE"` | `("000001", ".XSHE")` | 标准格式 |
| 标准后缀(北京) | `"430001.BJ"` | `("430001", ".BJ")` | 标准格式 |
| 东方财富(上海) | `"1.600519"` | `("600519", ".XSHG")` | 市场码1=上海 |
| 东方财富(深圳) | `"0.000001"` | `("000001", ".XSHE")` | 市场码0=深圳 |
| 带空格 | `"  sh600519  "` | `("600519", ".XSHG")` | 自动trim |

### 非法格式及错误类型

| 非法输入 | 错误类型 | 错误信息 |
|---------|---------|---------|
| `"12345"` | ParameterFormatError | 不足6位 |
| `"1234567"` | ParameterFormatError | 超过6位 |
| `""` | ParameterFormatError | 空字符串 |
| `"abcdef"` | ParameterFormatError | 非数字 |
| `"712345"` | ParameterValueError | 非法前缀(7不存在) |
| `123456` (int) | ParameterTypeError | 非字符串类型 |
| `None` | ParameterTypeError | 不能为None |
| `"2.600519"` | ParameterFormatError | 市场码2不存在 |

### 交易所推断规则

```
代码首位 → 交易所
─────────────────
6 → .XSHG (上海)
0 → .XSHE (深圳)  (注意：000开头是指数，但仍是深圳)
3 → .XSHE (深圳创业板)
4 → .BJ   (北京)
8 → .BJ   (北京)
9 → ? (保留，如北交所)
```

---

## 接口校验清单

### 市场数据接口 (4个)

| 接口 | symbol | date/date_range | count | adjust | 返回类型 | 必需列 |
|-----|--------|-----------------|-------|--------|---------|-------|
| get_stock_daily | ✅ | start_date/end_date | ✅ | ✅ | DataFrame | open,high,low,close |
| get_stock_daily_batch | symbols | start_date/end_date | ✅ | ✅ | Dict[str,DF] | 同上 |
| get_stock_minute | ✅ | date | - | - | DataFrame | open,high,low,close,volume,amount |
| get_call_auction | ✅ | date | - | - | DataFrame | price,volume,amount,bid_vol,ask_vol |

### 估值数据接口 (3个)

| 接口 | symbol | date_range | 返回类型 | 必需列 |
|-----|--------|-----------|---------|-------|
| get_valuation | ✅ | start/end | DataFrame | pe_ratio,pb_ratio,ps_ratio,pcf_ratio,market_cap,circulating_market_cap |
| get_valuation_batch | symbols | start/end | Dict[str,DF] | 同上 |
| get_index_valuation | index_symbol | start/end | DataFrame | pe,pb |

### 财务数据接口 (3个)

| 接口 | symbol | table | period | 返回类型 | 必需列 |
|-----|--------|-------|--------|---------|-------|
| get_financial | ✅ | income/balance/cashflow | quarterly/annual/ttm | DataFrame | 动态(因table而异) |
| get_finance_indicators | ✅ | - | - | DataFrame | roe,roa,gross_profit_margin,... |
| get_dividend | ✅ | - | - | DataFrame | cash_dividend,stock_dividend,stock_split,ex_date |

### 指数与行业接口 (5个)

| 接口 | symbol | date | 返回类型 | 必需列 |
|-----|--------|------|---------|-------|
| get_index_daily | index_symbol | - | DataFrame | open,high,low,close,volume,amount |
| get_index_components | index_symbol | date | List[str] | - |
| get_industry_daily | industry_name | - | DataFrame | open,high,low,close,volume,amount,change_pct |
| get_industry_list | level | - | List[str] | - |
| get_industry_classification | symbols | level | DataFrame | symbol,industry,industry_code |

### 宏观与情绪接口 (7个)

| 接口 | 参数 | 返回类型 | 必需列 |
|-----|------|---------|-------|
| get_bond_yield | start/end | DataFrame | yield_1y,yield_5y,yield_10y,yield_30y |
| get_market_spot | date | DataFrame | name,close,change_pct,volume,amount,market_cap,pe_ratio,pb_ratio,turnover_rate |
| get_money_flow | symbol,start/end | DataFrame | net_inflow,net_inflow_small,net_inflow_medium,net_inflow_large,net_inflow_super |
| get_north_money | start/end | DataFrame | net_inflow,buy_amount,sell_amount |
| get_north_money_holdings | symbol,start/end | DataFrame | hold_shares,hold_ratio,hold_amount |
| get_analyst_forecast | symbol,start/end | DataFrame | year,num_analysts,eps_mean,eps_min,eps_max |
| get_shareholder_data | symbol,start/end | DataFrame | num_shareholders,num_shareholders_change,avg_hold_shares |
| get_macro_indicator | indicator_type,start/end | DataFrame | 动态(因indicator_type而异) |

### 辅助数据接口 (4个)

| 接口 | 参数 | 返回类型 | 必需列/键 |
|-----|------|---------|----------|
| get_trading_calendar | start/end | DatetimeIndex | - |
| get_stock_info | symbol | Dict | name,industry,list_date,delist_date,special_name |
| get_margin_trading | symbol,start/end | DataFrame | margin_balance,margin_buy,margin_repay,short_balance,short_sell |
| get_ah_premium | symbol,start/end | DataFrame | a_price,h_price,exchange_rate,premium_rate |
| get_limit_list | symbol,start/end | DataFrame | limit_type,limit_count,open_times,limit_amount |

---

## NaN/空值处理策略

| 场景 | 处理方式 | 代码行为 |
|------|---------|---------|
| API无数据返回空DF | 空DataFrame合法 | `if df.empty: return df` |
| 部分列为NaN | 警告但继续 | `validate_not_all_nan()` 只在**全部**为NaN时抛异常 |
| 必需列全为NaN | 抛ReturnStructureError | `validate_not_all_nan()` |
| index类型错误 | 抛ReturnStructureError | `validate_index_type()` |
| 返回类型错误 | 抛ReturnTypeError | `validate_dataframe_type()` |

---

## 异常类设计

所有异常继承自 `ValidationError`，包含以下信息：

```python
class ParameterValueError(ParameterError):
    def __init__(
        self,
        param_name: str,
        message: str,
        expected_range: Optional[str] = None,  # 如 "0 < count <= 10000"
        actual_value: Any = None               # 如 10001
    ):
        # message 格式: "参数 'count' 值非法：必须大于 0，期望 0 < count <= 10000，实际 10001"
```

**异常使用示例：**

```python
try:
    result = parse_stock_code(symbol)
except ParameterFormatError as e:
    # 处理格式错误，如 "股票代码格式错误：期望 6位股票代码，实际 12345"
except ParameterValueError as e:
    # 处理值错误，如 "股票代码首位 '7' 非法，期望首位必须是 0/1/2/3/6/8/9"
```

---

## 测试设计

### 测试文件结构

每个接口的测试文件 (`test_validator.py`) 包含以下测试类：

1. **TestStockCodeFormatCompatibility** - 股票代码格式兼容性
   - parametrize 测试所有合法格式
   - parametrize 测试所有非法格式
   - 验证错误信息包含有用内容

2. **TestParameterValidation** - 参数校验
   - 日期格式测试 (合法/非法)
   - count 参数测试 (边界值)
   - 枚举值测试 (合法/非法)
   - 互斥约束测试

3. **TestReturnValidation** - 返回值校验
   - 有效数据测试
   - 空 DataFrame 测试
   - 缺列测试
   - index 类型测试
   - 类型错误测试

4. **TestNaNHandling** - NaN 处理
   - 部分 NaN 可接受
   - 全部 NaN 抛异常

5. **TestValueRanges** - 数值范围
   - 有效值测试
   - 负值测试
   - 超出范围测试

6. **TestBoundaryConditions** - 边界条件
   - 最大/最小值测试

7. **TestIntegration** - 集成测试
   - 完整流程测试

### Pytest 配置 (conftest.py)

```python
@pytest.fixture
def valid_dataframe():
    """创建有效的测试 DataFrame"""
    return pd.DataFrame({
        "open": [1.0, 2.0],
        "high": [2.0, 3.0],
        "low": [0.5, 1.5],
        "close": [1.5, 2.5],
        "volume": [1000.0, 2000.0],
        "amount": [10000.0, 20000.0],
    }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

@pytest.fixture
def stock_code_test_cases():
    """股票代码测试用例"""
    return [
        ("600519", "600519", ".XSHG"),
        ("sh600519", "600519", ".XSHG"),
        # ... 更多用例
    ]
```

---

## 实施计划

### Phase 1: ✅ 已完成
- [x] 创建目录结构
- [x] 实现 `common/` 模块（validators, exceptions, constants）
- [x] 实现 `get_stock_daily` 接口作为示例

### Phase 2: 待执行
- [ ] 实现 `market_data/` 其余接口
  - get_stock_daily_batch
  - get_stock_minute
  - get_call_auction
- [ ] 实现 `valuation/` 所有接口
- [ ] 实现 `financial/` 所有接口
- [ ] 实现 `index_industry/` 所有接口
- [ ] 实现 `macro_sentiment/` 所有接口
- [ ] 实现 `auxiliary/` 所有接口

### Phase 3: 待执行
- [ ] 实现综合测试 (`tests/test_integration.py`)
- [ ] 实现兼容性测试 (`tests/test_compatibility.py`)

---

## Changelog

| 版本 | 日期 | 变更 |
|------|------|------|
| 1.0 | 2026-04-27 | 初始提案 |
| 2.0 | 2026-04-27 | 细化实现，添加多格式兼容性、完整测试、异常层次结构 |