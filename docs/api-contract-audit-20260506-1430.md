# API 契约与类型安全审计报告

**审计日期**: 2026-05-06  
**审计范围**: AbstractDataSource 契约一致性, 参数完整性  
**审计员**: Claude Code  

---

## 1. 审计方向

本次审计选择的方向:
- 数据源契约: AbstractDataSource 实现类方法参数完整性

---

## 2. 发现的问题

### 问题 1: TushareDataSource.get_trading_calendar 缺少 count 参数

**严重性**: P1  
**位置**: `analysis_v2/data/tushare_adapter.py:687`  
**描述**: AbstractDataSource.get_trading_calendar 声明了 count 参数, 但 TushareDataSource 的实现缺少该参数。  
**影响**: 当代码依赖 count 参数获取最近 N 个交易日时, TushareDataSource 会抛出 TypeError。  
**建议修复**: 添加 `count: Optional[int] = None` 参数并实现相应逻辑。

### 问题 2: AutoDataSource.get_trading_calendar 缺少 count 参数

**严重性**: P1  
**位置**: `analysis_v2/data/router.py:501`  
**描述**: AutoDataSource 的 get_trading_calendar 方法缺少 count 参数。  
**建议修复**: 与 AbstractDataSource 保持一致, 添加 count 参数并委托给底层适配器。

---

## 3. 已更新的测试文件

已在 `tests/contract/test_datasource_signature_contract.py` 中新增测试 `test_all_adapters_have_get_trading_calendar_count_param`, 用于验证所有适配器的 get_trading_calendar 方法都包含 count 参数。

---

## 4. 修复优先级

| 优先级 | 问题 | 预估修复时间 |
|--------|------|--------------|
| P1     | Tushare & AutoDataSource get_trading_calendar 缺少 count | 30分钟 |

---

## 5. 后续审计建议

- 对所有 AbstractDataSource 方法进行全量签名一致性检查
- 验证返回类型是否严格符合接口声明
- 检查参数验证逻辑在所有适配器中是否一致
