# 变更记录

## [2.0] - 2026-04-27

### 细化完成

#### 新增
- **common/validators.py** - 完整的通用校验函数实现
  - `parse_stock_code()` - 支持5种股票代码格式解析
  - `normalize_stock_code()` - 标准化为6位纯数字
  - `validate_stock_code()` - 返回(code, exchange)元组
  - `is_valid_stock_code_format()` - 快速格式检查
  - `validate_date_format()` - YYYY-MM-DD格式校验
  - `validate_date_range()` - 日期范围校验
  - `validate_enum()` - 枚举值校验（支持默认值）
  - `validate_count()` / `validate_range()` - 数值范围校验
  - `validate_dataframe_type()` - 返回类型校验
  - `validate_required_columns()` - 必需列校验
  - `validate_index_type()` - Index类型校验
  - `validate_not_all_nan()` - 全NaN检查
  - `validate_dataframe_values()` - 数值范围校验
  - `validate_symbols_list()` - 股票列表校验
  - `validate_mutually_exclusive()` - 互斥参数校验
  - `validate_list_elements()` - 列表元素校验

- **common/exceptions.py** - 完整的异常类层次
  - 基础异常: `ValidationError`
  - 参数类异常: `ParameterTypeError`, `ParameterFormatError`, `ParameterValueError`, `ParameterConstraintError`
  - 返回类异常: `ReturnTypeError`, `ReturnStructureError`, `ReturnValueError`
  - 数据源异常: `ConnectionError`, `TimeoutError`, `ApiError`
  - 便捷函数: `raise_param_type_error()`, `raise_param_format_error()`, `raise_param_value_error()`

- **common/constants.py** - 完整的常量定义
  - 枚举值: VALID_ADJUST_TYPES, VALID_MINUTE_FREQ, 等
  - 股票代码格式映射: EXCHANGE_SUFFIX_MAP, SINA_PREFIX_MAP, EM_MARKET_CODE_MAP, STOCK_CODE_PREFIX_MAP
  - 必需列定义: REQUIRED_COLUMNS_MARKET, REQUIRED_COLUMNS_VALUATION, 等
  - 数值范围: MAX_COUNT, TURNOVER_RATE_MIN/MAX, 等
  - 默认值: DEFAULT_ADJUST, DEFAULT_MINUTE_FREQ, 等

- **interfaces/market_data/get_stock_daily/validator.py** - 完整校验器实现
  - `validate_params()` - 参数校验（支持多格式symbol）
  - `validate_result()` - 返回结果校验
  - `validate_result_with_ranges()` - 结果+数值范围校验
  - `validate_params_and_result()` - 完整校验流程

- **interfaces/market_data/get_stock_daily/test_validator.py** - 完整pytest测试
  - 28种股票代码合法格式测试
  - 12种股票代码非法格式测试
  - 日期格式测试
  - count参数测试
  - adjust枚举测试
  - 互斥约束测试
  - 返回值校验测试
  - NaN处理测试
  - 数值范围测试
  - 边界条件测试
  - 集成测试

#### 修改
- **SPEC.md** - 从概要升级为完整规格说明文档
  - 添加股票代码多格式兼容性详解
  - 添加接口校验清单
  - 添加NaN/空值处理策略
  - 添加测试设计说明
  - 添加实施计划

## [1.0] - 2026-04-27

### 初始提案

- 创建目录结构
- 编写提案概要
- 定义基本设计原则