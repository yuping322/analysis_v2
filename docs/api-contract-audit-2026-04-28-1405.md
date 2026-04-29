# API 契约与类型安全审计报告

**日期:** 2026-04-28
**审计范围:** data/ 层和 factors/ 层
**审计方向:** 数据源契约、返回类型一致性、参数校验与错误处理

---

## 审计摘要

本次审计聚焦于三个方向：（1）AbstractDataSource 接口与实现类的一致性，（2）因子返回类型注解与实际行为的一致性，（3）公开 API 的参数校验与错误类型一致性。审计使用 AST 分析 + 运行时检查对 9 个数据源适配器、40+ 因子模块进行了系统性验证。

---

## 1. 数据源契约审计（AbstractDataSource 实现合规性）

### 1.1 接口完整性

AbstractDataSource 定义了 **70 个抽象方法**，覆盖 12 大类数据域：

| 类别 | 方法数 | 示例 |
|------|--------|------|
| 行情数据 | 4 | get_stock_daily, get_stock_minute |
| 估值数据 | 3 | get_valuation, get_index_valuation |
| 财务数据 | 3 | get_financial, get_finance_indicators, get_dividend |
| 指数与行业 | 5 | get_index_daily, get_industry_classification |
| 宏观与情绪 | 5 | get_market_spot, get_north_money |
| 辅助数据 | 3 | get_trading_calendar, get_stock_info |
| 交易事件 | 8 | get_dragon_tiger_list, get_limit_up_pool |
| 公司事件 | 7 | get_equity_pledge, get_performance_forecast |
| 板块与概念 | 5 | get_concept_list, get_st_stocks |
| 基金与可转债 | 7 | get_etf_list, get_fund_nav |
| 宏观扩展 | 12 | get_cpi_data, get_gold_price |
| 股东深度 | 4 | get_top_shareholders, get_institution_holdings |

### 1.2 各适配器合规情况

| 适配器 | 总方法数 | 公共方法 | 缺失方法 | 签名不匹配 |
|--------|---------|---------|---------|-----------|
| AKShareDataSource | 85 | 71 | 0 | 0 |
| BaoStockDataSource | 76 | 70 | 0 | 0 |
| TushareDataSource | 74 | 70 | 0 | 0 |
| EastMoneyDataSource | 80 | 71 | 0 | 0 |
| EFinanceDataSource | 75 | 70 | 0 | 0 |
| TickFlowDataSource | 78 | 71 | 0 | **1** |
| LixingerDataSource | 83 | 73 | 0 | 0 |
| Jk2btDataAdapter | 93 | 71 | 0 | 0 |
| MockDataSource | 77 | 71 | 0 | 0 |

### 1.3 发现的签名不匹配

**问题 1: TickFlowDataSource.get_etf_hist 额外参数 `count`**

AbstractDataSource 签名：`get_etf_hist(self, symbol, start_date, end_date)`
TickFlow 签名：`get_etf_hist(self, symbol, start_date, end_date, count)`

额外参数 `count` 不会破坏兼容性（可选参数），但破坏了 Liskov 替换原则——通过基类引用调用时，调用方不知道可以传 `count`。

**严重度: 低（P3）**

### 1.4 与历史审计对比

上一次审计报告 (`api_contract_consistency_audit.md`) 指出的以下问题**已修复**：

- `AbstractDataSource` 缺失 `get_ah_premium` 和 `get_limit_list` — 现已补全
- `DataSourceContext` 的 `__new__` 单例模式 — 已移除，简化为纯类方法
- `lazy_init` 逻辑 — 已移除，数据源必须显式初始化

---

## 2. 返回类型一致性审计

### 2.1 FactorBase.compute() 返回类型

**当前状态：已修复**

AbstractDataSource.compute() 的返回类型注解现为 `Union[pd.Series, pd.DataFrame]`，与多列因子（MACD、KDJ、Boll 等返回 DataFrame）的实际行为一致。

### 2.2 因子模块返回注解覆盖率

| 模块 | 带注解方法 / 总方法 | 覆盖率 |
|------|-------------------|--------|
| qlib_alpha.py | 317/323 | 98% |
| financials.py | 93/93 | 100% |
| style_quality.py | 83/83 | 100% |
| technical.py | 50/53 | 94% |
| momentum.py | 25/32 | 78% |
| volume.py | 23/24 | 96% |
| sentiment.py | 16/16 | 100% |
| risk.py | 12/29 | 41% |
| barra.py | 1/15 | 7% |
| custom.py | 0/7 | 0% |
| candlestick.py | 6/6 | 100% |
| 其他 intraday 模块 | 1/21 | 5% |

### 2.3 低覆盖率模块列表

以下因子模块返回类型注解覆盖率低于 50%，建议补充：

- `custom.py` — 0/7（0%）
- `barra.py` — 1/15（7%）
- `intraday_autocorr.py` — 0/6（0%）
- `intraday_price_volume.py` — 0/6（0%）
- `intraday_volatility.py` — 0/6（0%）
- `intraday_distribution.py` — 0/4（0%）
- `intraday.py` — 0/2（0%）
- `pipeline.py` — 1/9（11%）
- `risk.py` — 12/29（41%）

**严重度: 中（P2）** — 低覆盖率降低静态类型检查有效性，IDE 提示不完整。

---

## 3. 参数校验与错误处理审计

### 3.1 参数校验覆盖率

| 模块 | 有校验的公共方法 / 总公共方法 | 覆盖率 |
|------|---------------------------|--------|
| AKShareDataSource | 60/71 | 85% |
| TushareDataSource | 24/70 | 34% |
| EFinanceDataSource | 4/70 | 6% |
| BaoStockDataSource | 1/70 | 1% |

### 3.2 严重问题：参数校验不足

**问题 2: EFinanceDataSource 和 BaoStockDataSource 参数校验严重不足**

- EFinance 仅 4/70 方法有参数校验（6%）
- BaoStock 仅 1/70 方法有参数校验（1%）

这些适配器对 `symbol`、`date` 等必需参数没有做任何校验，无效输入会直接穿透到下游 API 调用，产生难以调试的错误。

**严重度: 中（P2）**

### 3.3 fetcher.py 缺少参数校验

`fetcher.py` 的 71 个公共函数中，39 个（55%）缺少对必需参数（symbol、symbols、index_symbol）的非空校验。虽然 AbstractDataSource 层的部分实现会校验，但依赖实现层的校验意味着：

1. 直接调用 `fetcher.py` 函数的用户无法获得一致的校验行为
2. 如果某个适配器不校验（如 EFinance），错误会穿透到 API 层

### 3.4 错误类型一致性

Router 层的 `AutoDataSource` 正确捕获 `NotImplementedError`，跳过不支持的方法。但以下问题存在：

- EFinanceDataSource 有 **63 个方法** 直接抛 `NotImplementedError`（90% 的方法），说明该适配器功能不完整
- BaoStockDataSource 有 20 个方法抛 `NotImplementedError`
- EastMoneyDataSource 仅 1 个方法抛 `NotImplementedError`

Router 在处理大量 `NotImplementedError` 时能正确跳过，但调用方如果直接使用 EFinanceDataSource 而非通过 Router，会遇到大量不可用方法。

---

## 4. 跨层接口一致性

### 4.1 get_market_spot 日期参数

| 层 | 参数签名 |
|----|---------|
| AbstractDataSource | `date: str`（必填） |
| fetcher.py | `date: Optional[str] = None`（可选） |
| DataLoader | `date: str` |

fetcher.py 允许 `date=None`，但 AbstractDataSource 要求必填。这是一个潜在的契约破坏。

**严重度: 中（P2）**

### 4.2 DataLoader.get_stock_daily 的 adjust 参数

已验证：DataLoader 当前对 `adjust != "qfq"` 发出 warning，不会静默返回错误数据。此问题在历史审计中已修复。

### 4.3 DataLoader.get_index_components 的 date 参数

已验证：date 参数在实现中被使用（与历史审计报告的"被忽略"不同）。此问题已修复。

---

## 5. DataSourceContext 设计改进

DataSourceContext 在最近一次提交中进行了简化：

- 移除了 `__new__` 单例模式（不再需要实例化）
- 移除了 `_lazy_init`（不再自动根据配置初始化）
- 简化为纯类方法：`set_data_source()` / `get_data_source()` / `reset()`

这是一个良好的改进，减少了隐式行为的复杂度。

---

## 6. 发现汇总

| # | 问题 | 严重度 | 优先级 | 状态 |
|---|------|--------|--------|------|
| 1 | TickFlow.get_etf_hist 额外 count 参数 | 低 | P3 | 待修复 |
| 2 | EFinance/BaoStock 参数校验严重不足 | 中 | P2 | 待修复 |
| 3 | fetcher.py 55% 函数缺少参数校验 | 中 | P2 | 待修复 |
| 4 | get_market_spot 日期参数跨层不一致 | 中 | P2 | 待修复 |
| 5 | 因子模块返回注解覆盖率低（custom/barra/intraday） | 中 | P2 | 待修复 |
| 6 | EFinance 63/70 方法 NotImplementedError | 低 | P3 | 已知 |

**无 P0 破坏性 API 变更发现。**

---

## 7. 修复建议

### P2（中优先级）

1. **统一参数校验策略：** 在 AbstractDataSource 基类中提供 `_validate_symbol(symbol)` 等工具方法，让各适配器统一调用。

2. **修复 get_market_spot 跨层不一致：** 将 fetcher.py 的 `date` 参数改为必填，或在 AbstractDataSource 中改为 `Optional[str]`。

3. **补充低覆盖率模块的类型注解：** 优先处理 custom.py、barra.py、intraday_* 模块。

### P3（低优先级）

4. **TickFlow.get_etf_hist：** 移除多余的 `count` 参数，或在 AbstractDataSource 中统一为可选参数。

5. **EFinance 适配器：** 评估是否需要完整实现所有 70 个方法，或考虑从优先级列表中移除。

---

## 8. 已编写测试

已创建 `analysis_v2/tests/test_api_contract_audit.py`，包含 8 个测试用例：

1. MockDataSource 实现完整性验证
2. MockDataSource 方法签名匹配验证
3. 所有适配器必需参数校验
4. FactorBase.compute() 返回类型注解验证
5. FactorRegistry.compute_batch 返回类型验证
6. DataSourceContext.get_data_source 返回类型验证
7. 未初始化数据源 RuntimeError 验证
8. Router NotImplementedError 处理验证

运行方式：
```bash
python -m pytest analysis_v2/tests/test_api_contract_audit.py -v
```
