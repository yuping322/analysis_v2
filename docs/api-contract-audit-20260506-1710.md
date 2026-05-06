# API 契约与类型安全审计报告 (2026-05-06 17:10)

## 审计范围与方向

本次审计覆盖了以下方向:

1. **数据源契约**: 验证所有 AbstractDataSource 实现类是否完全遵循接口定义
2. **方法签名一致性**: 检查实现类的方法签名是否与抽象接口兼容
3. **测试用例补充**: 新增了全面的参数化测试覆盖所有适配器和所有抽象方法

## 代码库结构

主要模块位置:

- `analysis_v2/data/abstract_data_source.py`: 定义 AbstractDataSource 抽象基类和 Mixins
- `analysis_v2/data/*_adapter.py`: 各数据源的具体实现类
- `tests/contract/test_datasource_signature_contract.py`: 契约测试文件

## 发现的问题

### 问题 1: JoinQuantAdapter 和 JoinQuantCLIAdapter 的参数限制

- **文件**:
  - `analysis_v2/data/joinquant_adapter.py`
  - `analysis_v2/data/joinquant_cli_adapter.py`
- **问题描述**: `get_stock_daily` 和 `get_valuation` 方法的 `symbol` 参数仅接受 `str` 类型，但抽象接口 `AbstractDataSource` 声明接受 `str | List[str]`
- **优先级**: P0
- **影响**: 违反 Liskov 替换原则，无法用这两个适配器替换 AbstractDataSource 处理批量查询
- **修复建议**: 更新方法签名以支持 `str | List[str]`，并实现相应的批量查询逻辑

### 问题 2: 历史遗留问题 (来自 git status)

根据 git status，以下文件有未提交的修改，可能包含正在修复的问题:

- `analysis_v2/data/eastmoney_adapter.py`
- `analysis_v2/data/session_cache.py`
- `analysis_v2/factor_compute/config.py`
- `analysis_v2/factors/run_validation_v2.py`
- `analysis_v2/factors/volatility_extended.py`

## 测试覆盖改进

已更新 `tests/contract/test_datasource_signature_contract.py` 以包含:

1. **自动收集适配器**: `get_all_data_source_adapters()` 函数动态发现所有 AbstractDataSource 的实现类
2. **自动收集抽象方法**: `get_all_abstract_methods()` 函数提取所有标记为 @abstractmethod 的方法
3. **参数化测试**: `test_all_adapters_implement_all_abstract_methods` 测试所有适配器的所有抽象方法

## 建议修复优先级

| 优先级 | 问题 | 预期修复时间 |
|--------|------|--------------|
| P0     | JoinQuant 适配器的 symbol 参数限制 | 1-2 小时 |
| P1     | 检查所有适配器的 get_valuation 方法签名 | 30 分钟 |
| P2     | 运行 mypy 检查整个项目的类型注解 | 2-3 小时 |

## 下一步行动

1. 修复 JoinQuantAdapter 和 JoinQuantCLIAdapter 的批量查询支持
2. 运行 mypy --ignore-missing-imports analysis_v2/ 进行全局类型检查
3. 补充返回类型一致性的测试用例
4. 补充错误类型一致性的测试用例
