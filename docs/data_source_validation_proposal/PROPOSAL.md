# 数据源接口校验提案

## 提案概述

为 `AbstractDataSource` 的 21 个接口建立完整的校验框架，支持：
1. **多格式兼容性** - 股票代码等字段支持多种合法格式
2. **输入参数校验** - 类型、格式、范围、业务规则
3. **输出结果校验** - DataFrame结构、必需列、NaN处理
4. **Pytest测试用例** - 每个接口独立测试文件

## 目录结构

```
docs/data_source_validation_proposal/
├── SPEC.md                          # 提案规格说明
├── CHANGELOG.md                     # 变更记录
│
├── common/                          # 通用校验工具
│   ├── __init__.py
│   ├── validators.py                 # 通用校验函数
│   ├── exceptions.py                # 自定义异常类
│   └── constants.py                 # 常量定义(枚举值、格式等)
│
├── interfaces/                      # 各接口校验实现
│   ├── __init__.py
│   ├── market_data/                # 行情数据 (4个接口)
│   │   ├── get_stock_daily/
│   │   │   ├── __init__.py
│   │   │   ├── validator.py        # 校验逻辑
│   │   │   └── test_validator.py   # pytest测试
│   │   ├── get_stock_daily_batch/
│   │   ├── get_stock_minute/
│   │   └── get_call_auction/
│   │
│   ├── valuation/                  # 估值数据 (3个接口)
│   │   ├── get_valuation/
│   │   ├── get_valuation_batch/
│   │   └── get_index_valuation/
│   │
│   ├── financial/                  # 财务数据 (3个接口)
│   │   ├── get_financial/
│   │   ├── get_finance_indicators/
│   │   └── get_dividend/
│   │
│   ├── index_industry/             # 指数与行业 (5个接口)
│   │   ├── get_index_daily/
│   │   ├── get_index_components/
│   │   ├── get_industry_daily/
│   │   ├── get_industry_list/
│   │   └── get_industry_classification/
│   │
│   ├── macro_sentiment/            # 宏观与情绪 (7个接口)
│   │   ├── get_bond_yield/
│   │   ├── get_market_spot/
│   │   ├── get_money_flow/
│   │   ├── get_north_money/
│   │   ├── get_north_money_holdings/
│   │   ├── get_analyst_forecast/
│   │   └── get_shareholder_data/
│   │
│   └── auxiliary/                  # 辅助数据 (4个接口)
│       ├── get_trading_calendar/
│       ├── get_stock_info/
│       ├── get_margin_trading/
│       ├── get_ah_premium/
│       └── get_limit_list/
│
└── tests/                           # 综合测试
    ├── __init__.py
    ├── conftest.py                  # pytest配置
    ├── test_integration.py          # 集成测试
    └── test_compatibility.py        # 兼容性测试
```

## 核心设计原则

### 1. 多格式股票代码兼容性

股票代码支持以下所有合法格式：

| 格式类型 | 示例 | 来源 | 标准化规则 |
|---------|------|------|-----------|
| 纯数字 | `600519` | 通用 | 直接使用 |
| Sina格式 | `sh600519`, `sz000001`, `bj8xxxxx` | Sina | 小写前缀+6位代码 → 纯数字 |
| 大写后缀 | `600519.SH`, `000001.SZ` | 多数据源 | 转为`.XSHG`/`.XSHE` |
| XSHG/XSHE | `000300.XSHG`, `399673.XSHE` | ETF.net | 直接使用 |
| 东方财富码 | `1.600519`, `0.000001` | 东方财富 | 需分离市场码和代码 |

**验证规则：**
- 必须为6位数字
- 首字母必须是 `0`, `1`, `2`, `3`, `6`, `8`, `9` (对应不同市场和板块)
- 后缀必须是 `XSHG`, `XSHE`, `SH`, `SZ`, `BJ` 或空

### 2. 日期格式

- 标准格式：`YYYY-MM-DD` (如 `2024-01-01`)
- 正则：`^\d{4}-\d{2}-\d{2}$`
- 可选值：`None` 表示不限制

### 3. 枚举值校验

| 参数 | 合法值 |
|------|-------|
| `adjust` | `qfq`, `hfq`, `none` |
| `freq` (分钟频率) | `1min`, `5min`, `15min`, `30min`, `60min` |
| `table` (报表类型) | `income`, `balance`, `cashflow` |
| `period` (报告周期) | `quarterly`, `annual`, `ttm` |
| `level` (行业级别) | `sw_l1`, `sw_l2`, `sw_l3` |

### 4. 返回值校验规则

| 检查项 | 规则 |
|-------|------|
| 类型 | 必须是 `pd.DataFrame`, `Dict`, `List`, `DatetimeIndex` |
| Index | 行情/财务数据必须是 `DatetimeIndex` |
| 必需列 | 核心列缺失则抛异常 |
| 空值 | 全部为NaN的列需警告 |
| 数值范围 | 特定字段需在合理范围内 |

### 5. NaN/空值处理策略

| 场景 | 处理方式 |
|------|---------|
| API无数据返回 | 返回空DataFrame，不抛异常 |
| 某列全为NaN | 警告但不阻断，返回数据仍可用 |
| 必需列全为空 | 抛 `RequiredColumnsError` |
| 网络错误 | 抛对应异常，不返回空DataFrame |

## 异常类设计

```python
# 基础异常
class ValidationError(Exception):
    """校验基础异常"""
    pass

# 参数类异常
class ParameterTypeError(ValidationError):
    """参数类型错误"""
    pass

class ParameterFormatError(ValidationError):
    """参数格式错误(如日期格式)"""
    pass

class ParameterValueError(ValidationError):
    """参数值超出范围"""
    pass

class ParameterConstraintError(ValidationError):
    """参数约束冲突(如count与start/end互斥)"""
    pass

# 返回类异常
class ReturnTypeError(ValidationError):
    """返回类型错误"""
    pass

class ReturnStructureError(ValidationError):
    """返回数据结构错误(缺列、index类型错误)"""
    pass

class ReturnValueError(ValidationError):
    """返回值超出合理范围"""
    pass
```

## 测试设计

### Pytest 测试结构

```python
# tests/test_integration.py 示例
import pytest
import pandas as pd
from datetime import datetime

class TestStockCodeCompatibility:
    """股票代码多格式兼容性测试"""

    @pytest.mark.parametrize("symbol,expected_normalized", [
        ("600519", "600519"),
        ("sh600519", "600519"),
        ("600519.SH", "600519"),
        ("600519.XSHG", "600519"),
        ("1.600519", "600519"),  # 东方财富格式
    ])
    def test_symbol_normalization(self, symbol, expected_normalized):
        from common.validators import normalize_stock_code
        assert normalize_stock_code(symbol) == expected_normalized

class TestDateValidation:
    """日期格式校验测试"""

    @pytest.mark.parametrize("date_str,is_valid", [
        ("2024-01-01", True),
        ("2024-12-31", True),
        ("2024-1-1", False),      # 不合法
        ("2024/01/01", False),    # 不合法
        (None, True),              # 可选
    ])
    def test_date_format(self, date_str, is_valid):
        from common.validators import validate_date_format
        assert validate_date_format(date_str) == is_valid

class TestReturnValidation:
    """返回值校验测试"""

    def test_required_columns_missing(self):
        df = pd.DataFrame({"open": [1.0], "high": [2.0]})  # 缺少 low, close
        from common.validators import validate_required_columns
        with pytest.raises(ReturnStructureError):
            validate_required_columns(df, REQUIRED_COLUMNS)
```

### 测试覆盖矩阵

| 接口 | 正常路径 | 异常路径 | 边界条件 | 兼容性 |
|------|---------|---------|---------|-------|
| get_stock_daily | ✅ | ✅ | ✅ | ✅ |
| get_stock_daily_batch | ✅ | ✅ | ✅ | ✅ |
| get_stock_minute | ✅ | ✅ | ✅ | ✅ |
| ... | ... | ... | ... | ... |

## 实施计划

### Phase 1: 基础设施 (1-2天)
1. 创建目录结构
2. 实现 `common/` 模块：
   - `constants.py` - 所有枚举值和格式定义
   - `exceptions.py` - 异常类层次结构
   - `validators.py` - 通用校验函数(股票代码、日期、枚举)

### Phase 2: 接口实现 (3-5天)
3. 按类别实现各接口校验模块
4. 每个接口包含：
   - `validator.py` - 校验逻辑
   - `test_validator.py` - pytest测试用例

### Phase 3: 测试与集成 (1-2天)
5. 实现综合测试
6. 验证兼容性测试

## 文件模板

### validator.py 模板

```python
"""[接口名称] 校验器

校验规则：
- 参数类型和格式
- 返回值结构和内容
- 多格式兼容性
"""

from typing import Optional, List, Dict, Any, Tuple
from datetime import datetime
import pandas as pd

from common.exceptions import (
    ParameterTypeError,
    ParameterFormatError,
    ParameterValueError,
    ReturnTypeError,
    ReturnStructureError,
)
from common.validators import (
    normalize_stock_code,
    validate_date_format,
    validate_date_range,
    validate_enum,
)
from common.constants import (
    VALID_ADJUST_TYPES,
    VALID_MINUTE_FREQ,
    REQUIRED_COLUMNS_MARKET,
)


def validate_params(
    symbol: Any,
    start_date: Any = None,
    end_date: Any = None,
    count: Any = None,
    adjust: Any = "qfq",
) -> Dict[str, Any]:
    """验证 [接口名] 参数

    Returns:
        验证后的参数字典

    Raises:
        ParameterTypeError: 参数类型错误
        ParameterFormatError: 参数格式错误
        ParameterValueError: 参数值超出范围
    """
    # 1. 股票代码校验 (支持多格式)
    try:
        normalized_symbol = normalize_stock_code(symbol)
    except ValueError as e:
        raise ParameterFormatError(f"股票代码格式错误: {e}")

    # 2. 日期格式校验
    validated_start = validate_date_format(start_date, "start_date")
    validated_end = validate_date_format(end_date, "end_date")

    # 3. 日期范围校验
    if validated_start and validated_end:
        validate_date_range(validated_start, validated_end)

    # 4. count参数校验
    if count is not None:
        if not isinstance(count, int):
            raise ParameterTypeError(f"count必须为整数，实际：{type(count).__name__}")
        if count <= 0:
            raise ParameterValueError(f"count必须大于0，实际：{count}")

    # 5. 枚举值校验
    validated_adjust = validate_enum(adjust, VALID_ADJUST_TYPES, "adjust")

    return {
        "symbol": normalized_symbol,
        "start_date": validated_start,
        "end_date": validated_end,
        "count": count,
        "adjust": validated_adjust,
    }


def validate_result(result: Any) -> pd.DataFrame:
    """验证 [接口名] 返回结果

    Returns:
        验证通过的DataFrame

    Raises:
        ReturnTypeError: 返回类型错误
        ReturnStructureError: 数据结构错误
    """
    if not isinstance(result, pd.DataFrame):
        raise ReturnTypeError(f"必须返回pd.DataFrame，实际：{type(result).__name__}")

    if result.empty:
        return result  # 空DataFrame是可接受的

    # 验证必需列
    missing = REQUIRED_COLUMNS_MARKET - set(result.columns)
    if missing:
        raise ReturnStructureError(f"缺少必需列：{missing}")

    # 验证index类型
    if not isinstance(result.index, pd.DatetimeIndex):
        raise ReturnStructureError(f"index必须为DatetimeIndex，实际：{type(result.index).__name__}")

    return result
```

### test_validator.py 模板

```python
"""[接口名称] 校验器测试"""

import pytest
import pandas as pd
from datetime import datetime
from typing import List

from common.exceptions import (
    ParameterTypeError,
    ParameterFormatError,
    ParameterValueError,
    ReturnTypeError,
    ReturnStructureError,
)
from common.validators import normalize_stock_code

from validator import validate_params, validate_result


class TestSymbolNormalization:
    """股票代码格式兼容性测试"""

    @pytest.mark.parametrize("symbol,expected", [
        # 纯数字
        ("600519", "600519"),
        ("000001", "000001"),
        # Sina格式
        ("sh600519", "600519"),
        ("sz000001", "000001"),
        # 大写后缀
        ("600519.SH", "600519"),
        ("000001.SZ", "000001"),
        # XSHG/XSHE
        ("600519.XSHG", "600519"),
        ("000001.XSHE", "000001"),
        # 东方财富格式
        ("1.600519", "600519"),
        ("0.000001", "000001"),
    ])
    def test_symbol_variants(self, symbol, expected):
        """测试股票代码各种合法格式"""
        result = normalize_stock_code(symbol)
        assert result == expected

    @pytest.mark.parametrize("invalid_symbol", [
        "12345",      # 不足6位
        "1234567",    # 超过6位
        "abcdef",     # 非数字
        "",           # 空字符串
        "712345",     # 非法前缀(7开头)
    ])
    def test_invalid_symbol(self, invalid_symbol):
        """测试非法股票代码格式"""
        with pytest.raises((ParameterFormatError, ParameterValueError)):
            normalize_stock_code(invalid_symbol)


class TestParameterValidation:
    """参数校验测试"""

    @pytest.mark.parametrize("valid_date", [
        "2024-01-01",
        "2024-12-31",
        None,
    ])
    def test_valid_date_formats(self, valid_date):
        """测试合法日期格式"""
        result = validate_params(
            symbol="600519",
            start_date=valid_date,
        )
        assert result["start_date"] == valid_date

    @pytest.mark.parametrize("invalid_date", [
        "2024-1-1",      # 缺少前导零
        "2024/01/01",    # 斜杠分隔
        "24-01-01",      # 两位年份
        "2024-13-01",    # 无效月份
    ])
    def test_invalid_date_formats(self, invalid_date):
        """测试非法日期格式"""
        with pytest.raises(ParameterFormatError):
            validate_params(symbol="600519", start_date=invalid_date)

    def test_date_range_constraint(self):
        """测试日期范围约束(start_date <= end_date)"""
        with pytest.raises(ParameterValueError):
            validate_params(
                symbol="600519",
                start_date="2024-12-31",
                end_date="2024-01-01",
            )

    def test_count_and_date_mutually_exclusive(self):
        """测试count与start_date/end_date互斥"""
        with pytest.raises(ParameterValueError):
            validate_params(
                symbol="600519",
                start_date="2024-01-01",
                count=100,
            )


class TestAdjustEnum:
    """复权类型枚举测试"""

    @pytest.mark.parametrize("adjust,expected", [
        ("qfq", "qfq"),
        ("hfq", "hfq"),
        ("none", "none"),
        (None, "qfq"),        # 默认值
        ("", "qfq"),          # 空字符串转默认
    ])
    def test_valid_adjust_types(self, adjust, expected):
        """测试合法复权类型"""
        result = validate_params(symbol="600519", adjust=adjust)
        assert result["adjust"] == expected

    @pytest.mark.parametrize("invalid_adjust", [
        "qfq1",    # 变体
        "NONE",    # 大写
        "front",   # 非标准值
    ])
    def test_invalid_adjust_types(self, invalid_adjust):
        """测试非法复权类型"""
        with pytest.raises(ParameterValueError):
            validate_params(symbol="600519", adjust=invalid_adjust)


class TestReturnValidation:
    """返回值校验测试"""

    def test_valid_result(self):
        """测试有效返回数据"""
        df = pd.DataFrame({
            "open": [1.0, 2.0],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        result = validate_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_empty_dataframe_acceptable(self):
        """测试空DataFrame可接受"""
        df = pd.DataFrame()
        result = validate_result(df)
        assert result.empty

    def test_missing_columns_raise_error(self):
        """测试缺少必需列抛异常"""
        df = pd.DataFrame({
            "open": [1.0],
            "close": [2.0],
            # 缺少 high, low
        }, index=pd.to_datetime(["2024-01-01"]))

        with pytest.raises(ReturnStructureError):
            validate_result(df)

    def test_wrong_index_type_raise_error(self):
        """测试错误index类型抛异常"""
        df = pd.DataFrame({
            "open": [1.0],
            "high": [2.0],
            "low": [0.5],
            "close": [1.5],
            "volume": [1000.0],
            "amount": [10000.0],
        }, index=[0])  # 整数index，不是DatetimeIndex

        with pytest.raises(ReturnStructureError):
            validate_result(df)


class TestNaNHandling:
    """NaN值处理测试"""

    def test_all_nan_column_warning(self):
        """测试全部为NaN的列"""
        df = pd.DataFrame({
            "open": [1.0, float('nan')],
            "high": [2.0, 3.0],
            "low": [0.5, 1.5],
            "close": [1.5, 2.5],
            "volume": [1000.0, 2000.0],
            "amount": [10000.0, 20000.0],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        # 部分NaN应该警告但不阻断
        result = validate_result(df)
        assert pd.isna(result.loc["2024-01-02", "open"])

    def test_all_columns_nan_raise_error(self):
        """测试所有核心列全为NaN"""
        df = pd.DataFrame({
            "open": [float('nan'), float('nan')],
            "high": [float('nan'), float('nan')],
            "low": [float('nan'), float('nan')],
            "close": [float('nan'), float('nan')],
            "volume": [float('nan'), float('nan')],
            "amount": [float('nan'), float('nan')],
        }, index=pd.to_datetime(["2024-01-01", "2024-01-02"]))

        with pytest.raises(ReturnStructureError):
            validate_result(df)
```

## 提案状态

- **状态**: 待审核
- **版本**: 1.0
- **创建日期**: 2026-04-27