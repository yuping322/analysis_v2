# API 契约与类型安全审计报告

**审计日期**: 2026-05-02 03:12  
**审计范围**: AbstractDataSource 接口、数据源适配器实现、类型注解、接口兼容性

---

## 1. 执行摘要

本次审计对代码库的 API 契约一致性进行了检查，主要发现：

- **高优先级问题**: 6 个适配器的方法签名与 AbstractDataSource 不一致
- **中优先级问题**: 缺少 mypy 类型检查结果
- **低优先级问题**: 额外的非接口方法（不影响功能）

---

## 2. 审计方法与范围

### 2.1 审计范围

- **数据源契约**: `analysis_v2/data/abstract_data_source.py` 和所有适配器
- **类型注解**: 整个 `analysis_v2/` 目录（mypy 检查）
- **Git 历史**: 近期变更对 API 兼容性的影响
- **测试覆盖**: 现有的 API 契约测试

### 2.2 审计方法

1. **接口契约检查**: 编写脚本对比 AbstractDataSource 的抽象方法和实现类的方法
2. **类型检查**: 使用 mypy 进行静态类型分析（因环境限制未完成）
3. **Git 历史分析**: 查看 commit 记录中的 API 变更
4. **测试验证**: 检查 tests/ 目录下的契约测试覆盖

---

## 3. 数据源契约检查结果

### 3.1 AbstractDataSource 接口概览

接口定义了 **69 个抽象方法**，涵盖：

- 行情数据 (4 个): `get_stock_daily`, `get_stock_minute`, `get_call_auction`, `get_index_daily`
- 估值数据 (2 个): `get_valuation`, `get_index_valuation`
- 财务数据 (3 个): `get_financial`, `get_finance_indicators`, `get_dividend`
- 指数与行业 (5 个): `get_index_components`, `get_industry_daily`, `get_industry_list`, `get_industry_classification`, `get_stock_industry`
- 宏观与情绪 (N 个): `get_bond_yield`, `get_market_spot`, `get_money_flow`, `get_north_money`, `get_analyst_forecast`, `get_macro_indicator`, etc.
- 辅助数据 (3 个): `get_trading_calendar`, `get_stock_info`, `get_ah_premium`, `get_margin_trading`
- 交易事件 (7 个): `get_dragon_tiger_list`, `get_limit_up_pool`, `get_limit_down_pool`, etc.
- 公司事件 (7 个): `get_equity_pledge`, `get_restricted_release`, etc.
- 板块与概念 (5 个): `get_concept_list`, `get_concept_constituents`, etc.
- 基金与可转债 (7 个): `get_etf_list`, `get_etf_hist`, etc.
- 宏观扩展 (12 个): `get_cpi_data`, `get_ppi_data`, `get_pmi_index`, etc.
- 股东深度 (4 个): `get_top_shareholders`, `get_top10_float_shareholders`, etc.
- 可用性检查: `is_available`

### 3.2 适配器检查结果

共检查了 **12 个适配器**（因依赖缺失跳过 2 个）:

| 适配器 | 状态 | 缺失方法 | 签名不匹配 | 额外方法 |
|--------|------|----------|------------|----------|
| THSQuantDataSource | ❌ 失败 | 0 | 2 | 17 |
| BaoStockDataSource | ✅ 通过 | 0 | 0 | 0 |
| RiceQuantDataSource | ❌ 失败 | 0 | 1 | 0 |
| TushareDataSource | ❌ 失败 | 0 | 2 | 0 |
| LixingerDataSource | ✅ 通过 | 0 | 0 | 2 |
| MockDataSource | ✅ 通过 | 0 | 0 | 0 |
| JoinQuantDataSource | ❌ 失败 | 0 | 2 | 0 |
| JoinQuantCLIAdapter | ❌ 失败 | 0 | 1 | 0 |
| TickFlowDataSource | ✅ 通过 | 0 | 0 | 0 |
| Jk2btDataAdapter | ✅ 通过 | 0 | 0 | 0 |
| BigQuantDataSource | ❌ 失败 | 0 | 1 | 0 |
| EFinanceDataSource | ✅ 通过 | 0 | 0 | 0 |

**总体统计**:
- 通过: **6/12** (50%)
- 失败: **6/12** (50%)

### 3.3 具体问题详解

#### 问题 1: `get_etf_hist` 缺少 `count` 参数

- **影响适配器**: THSQuant, RiceQuant, Tushare, JoinQuant, JoinQuantCLI, BigQuant
- **抽象方法签名**:
  ```python
  def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, 
                   end_date: Optional[str] = None, count: Optional[int] = None) -> pd.DataFrame:
  ```
- **实现签名**:
  ```python
  def get_etf_hist(self, symbol: str, start_date: Optional[str] = None, 
                   end_date: Optional[str] = None) -> pd.DataFrame:
  ```
- **问题**: 缺少 `count` 可选参数
- **修复建议**: 为 `count` 添加默认值 `None`，或实现相应逻辑（使用 Mock 数据源作为参考）
- **优先级**: 🔴 高 (破坏接口一致性)

#### 问题 2: `get_trading_calendar` 缺少 `count` 参数

- **影响适配器**: THSQuant, Tushare, JoinQuant
- **抽象方法签名**:
  ```python
  def get_trading_calendar(self, start_date: Optional[str] = None, 
                          end_date: Optional[str] = None, count: Optional[int] = None) -> pd.DatetimeIndex:
  ```
- **实现签名**:
  ```python
  def get_trading_calendar(self, start_date: Optional[str] = None, 
                          end_date: Optional[str] = None) -> pd.DatetimeIndex:
  ```
- **修复建议**: 同上
- **优先级**: 🔴 高

### 3.4 额外方法说明

一些适配器有额外的非接口方法（如 THSQuant 的 `check_login`, `create_strategy`, `get_backtest_detail` 等），这些是适配器特有的功能，**不影响** 接口契约一致性，属于正常扩展。

---

## 4. 类型注解检查结果

### 4.1 配置情况

项目在 `pyproject.toml` 中有 mypy 配置，设置了严格的检查选项:
- `disallow_untyped_defs = true`
- `disallow_incomplete_defs = true`
- `check_untyped_defs = true`
- `no_implicit_optional = true`
- `warn_redundant_casts = true`
- `warn_unused_ignores = true`

### 4.2 执行结果

因环境限制（mypy 未安装），**本次未执行 mypy 检查**。

**建议**: 在 CI/CD 中集成 mypy，确保类型注解一致性。

---

## 5. 接口兼容性检查结果

### 5.1 Git 历史分析

查看近期 20 条 commit，主要变更集中在:
- 修复数值稳定性问题（除零、归一化等）
- 修复因子计算问题
- 修复 safe_divide 死代码
- 限制 NumPy 暴露范围（表达式上下文）

这些变更都是**向后兼容**的，没有破坏性 API 修改。

### 5.2 MockDataSource 作为参考实现

MockDataSource 完整实现了所有 69 个抽象方法，是其他适配器的最佳参考。

---

## 6. 测试覆盖情况

`tests/` 目录已有大量 API 契约测试:
- `test_api_contract.py`: 主要契约测试
- `test_api_contract_*.py`: 各种场景的测试
- `test_all_interfaces.py`: 完整接口测试
- `test_all_sources.py`: 多数据源测试

---

## 7. 修复建议与优先级

### 7.1 高优先级 (立即修复)

1. **修复 `get_etf_hist` 的 `count` 参数缺失**
   - 影响 6 个适配器
   - 参考 MockDataSource 的实现
   - 确保参数有默认值 None

2. **修复 `get_trading_calendar` 的 `count` 参数缺失**
   - 影响 3 个适配器
   - 同上

### 7.2 中优先级 (近期修复)

3. **在 CI 中集成 mypy 类型检查**
   - 确保类型注解准确性
   - 防止类型错误

4. **编写自动化契约测试**
   - 定期检查所有适配器
   - 防止未来变更破坏契约

### 7.3 低优先级 (可选)

5. **移除或统一额外方法**
   - 或在文档中明确哪些是适配器特有

---

## 8. 结论

本次审计发现了 6 个适配器的 2 个方法签名与 AbstractDataSource 不一致的问题，这些问题会导致在使用这些适配器时，若调用带 `count` 参数的方法会出现兼容性问题。

建议优先修复这些问题，并将自动化契约检查集成到 CI/CD 流程中，以防止未来出现类似问题。

---

## 9. 附录

### 9.1 审计脚本

本次审计使用的脚本位于: `check_data_source_contract.py`

### 9.2 参考文档

- `analysis_v2/data/abstract_data_source.py` - 接口定义
- `analysis_v2/data/mock_adapter.py` - 参考实现
- 历史审计报告: `docs/api-contract-audit-*.md`

