# API 契约与类型安全审计报告

**日期：** 2026-04-28 04:08
**审计范围：** data/ 层和 factors/ 层的接口契约、类型注解、错误一致性

---

## 审计方向

本次审计选择了以下三个方向：

1. **数据源契约** — `AbstractDataSource` 的抽象方法在各实现类（`MockDataSource`、`AKShareDataSource`、`EastMoneyDataSource`）中的实现完整性与签名一致性
2. **缓存接口契约** — `FactorCacheManager` / `FactorStore` 的接口一致性与功能覆盖
3. **返回类型一致性** — 因子 `compute()` 的返回类型声明与实际行为是否匹配

---

## 发现的契约问题

### P0 — `is_available()` 未声明在 AbstractDataSource 中

**文件：** `analysis_v2/data/abstract_data_source.py`

所有已知的数据源实现（`MockDataSource`、`AKShareDataSource`、`EastMoneyDataSource`、`LixingerDataSource`、`TushareDataSource`）都实现了 `is_available() -> bool` 方法，但该方法**未在 `AbstractDataSource` 中声明为抽象方法**。

**影响：**
- 新数据源开发者不知道需要实现此方法
- 调用方无法在编译期确认数据源是否支持可用性检查
- `DataSourceContext._lazy_init()` 中没有对 `is_available()` 的调用，导致不可用的数据源可能被设置

**修复：**
```python
@abstractmethod
def is_available(self) -> bool:
    """检查数据源是否可用"""
    ...
```

### P0 — `get_financial()` 列名约定不一致

**文件：** `analysis_v2/data/mock_adapter.py` vs `analysis_v2/data/akshare_adapter.py`

MockDataSource 使用**中文列名**（`"营业收入"`, `"营业成本"`, `"利润总额"`），而 AKShareDataSource 使用**英文列名**（`"total_revenue"`, `"operating_cost"`, `"total_profit"`）。

`AbstractDataSource.get_financial()` 的文档仅说"具体列名因 table 类型而异"，没有约定列名标准。

**影响：**
- 使用 MockDataSource 编写的因子测试，切换到真实数据源后列名匹配失败
- 因子代码中硬编码列名（如 `df["营业收入"]`）在真实数据源上抛 KeyError
- 这是导致测试通过但生产失败的高风险问题

**修复：** 在 `AbstractDataSource` 中为每种 table 类型定义标准列名列表，或使用 `NamedTuple` / `dataclass` 定义返回值结构。

### P1 — `FactorBase.compute()` 返回类型注解与实际不一致

**文件：** `analysis_v2/factors/base.py:96-119`

基类声明：
```python
@abstractmethod
def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
    """Returns: 因子值序列，索引为日期"""
```

但 `MACDFactor`、`KDJFactor`、`BollFactor` 的 `compute()` 方法**显式声明并实际返回 `pd.DataFrame`**：

```python
def compute(self, symbol: str, ...) -> pd.DataFrame:  # technical.py:118
```

**影响：**
- Liskov 替换原则违反：子类收紧了返回类型（从 Series 到 DataFrame），这在静态类型检查器（mypy）中会报错
- 调用方如果只信任基类类型注解，会误用返回值
- `compute_batch()` 中需要特殊处理多列因子（`isinstance(result, pd.DataFrame)` 分支），增加了复杂度

**修复：** 将基类返回类型改为 `Union[pd.Series, pd.DataFrame]`，或引入 `multi_column: bool` 类属性明确标识。

### P1 — 财务指标单位转换不一致

**文件：** `analysis_v2/data/akshare_adapter.py:858-864` vs `analysis_v2/data/mock_adapter.py:931-942`

AKShareDataSource 的 `get_finance_indicators()` 将百分比值从**百分制转换为小数制**（15.2 → 0.152）：
```python
pct_cols = ["roe", "roa", "gross_profit_margin", "net_profit_margin", "debt_to_asset"]
for col in pct_cols:
    df[col] = df[col] / 100.0
```

MockDataSource 直接使用**百分制**（15.2 保持为 15.2）：
```python
return pd.DataFrame({
    "roe": np.round(roe, 2),  # roe 已经是百分制值
    ...
})
```

**影响：** 同一因子在 Mock 和真实数据源上计算出的数值相差 100 倍，导致测试无法覆盖真实的数值范围。

### P1 — `FactorCacheManager.invalidate()` 与 `FactorStore.invalidate()` 逻辑完全重复

**文件：** `analysis_v2/core/cache/manager.py:130-165` vs `analysis_v2/core/cache/store.py:485-520`

两个方法的代码完全相同（都是 glob 匹配 `.parquet`、`_tmp_*`、`_done_*` 文件并删除）。这是违反 DRY 原则的契约冗余。

**影响：**
- 如果一方修复了 bug（如处理 `.atomic` 临时文件），另一方会遗漏
- 维护者需要同时修改两处

**修复：** `FactorCacheManager.invalidate()` 应直接委托给 `self.store.invalidate()`。

### P2 — `get_stock_info()` 在 MockDataSource 中对不存在股票返回模拟数据

**文件：** `analysis_v2/data/mock_adapter.py:1529-1602`

MockDataSource 的 `get_stock_info("999999.XSHE")` 不区分"股票不存在"和"股票存在"，总是返回包含模拟值的字典：
```python
return {
    "name": "模拟股票999999",
    "industry": "电子",  # 随机分配
    "list_date": "2015-03-15",  # 随机生成
    ...
}
```

**影响：** 测试无法验证"股票不存在"场景的处理逻辑。使用 MockDataSource 的测试永远走不到"不存在"分支。

### P2 — `compute_batch()` 多列因子列名展开规则不透明

**文件：** `analysis_v2/factors/base.py:193-199`

```python
df.columns = [f"{col_name}_{c}" for c in df.columns]
```

使用 `_` 作为分隔符，但股票代码可能包含 `_`（如 `000001_SZ`），导致解析冲突。

**影响：** `FactorComputer._parse_multi_column` 用 `rsplit("_", 1)` 反向解析，在含 `_` 的代码上可能产生错误结果。

### P2 — `FactorStore` 存在未暴露给 `FactorCacheManager` 的方法

`FactorStore` 有 `write()` 和 `delete()` 方法，但 `FactorCacheManager` 没有对应的封装方法。这打破了 Facade 模式的封装性，调用方可能绕过 Manager 直接调用 Store。

---

## 历史问题修复状态（对照 `api_contract_consistency_audit.md`）

| 历史问题 | 状态 | 说明 |
|---------|------|------|
| `get_ah_premium` / `get_limit_list` 缺失 | **已修复** | 两个方法已在 AbstractDataSource 中声明 |
| `get_market_spot` date 参数不一致 | **已修复** | 两边现在都要求 `date: str` |
| DataLoader 忽略 adjust 参数 | **仍存在** | DataLoader 的 `get_stock_daily` 仍忽略 adjust |
| DataLoader.get_index_components 忽略 date | **仍存在** | 仍使用缓存的同一份数据 |
| FactorBase 三种数据获取路径 | **部分修复** | `FetchMixin.fetch_ohlcv` 仍存在但使用减少 |
| DataSourceContext 单例冗余 | **未修复** | 仍存在 `__new__` + classmethod 混合模式 |

---

## 类型注解问题列表

| 位置 | 问题 | 严重程度 |
|------|------|---------|
| `AbstractDataSource` 全部 84 个抽象方法 | 未声明 `-> pd.DataFrame` 返回类型注解 | 中 |
| `FactorBase.compute()` | 声明 `-> pd.Series` 但实现返回 DataFrame | 中 |
| `AbstractDataSource.get_macro_indicator` | `indicator_type: str` 应为 Literal | 低 |
| `AbstractDataSource.get_stock_info` | 声明 `-> Dict` 应具体化为 `-> Dict[str, Optional[str]]` | 低 |
| `ExpressionFactor.compute` | 未声明返回类型 | 低 |

---

## 修复优先级和建议

| 优先级 | 问题 | 建议操作 |
|--------|------|---------|
| **P0** | `get_financial()` 列名不一致 | 定义标准列名映射表，Mock 和真实数据源统一 |
| **P0** | `is_available()` 未声明 | 在 AbstractDataSource 中加 `@abstractmethod` |
| **P1** | `FactorBase.compute()` 返回类型 | 改为 `Union[pd.Series, pd.DataFrame]` |
| **P1** | 财务指标单位转换不一致 | MockDataSource 统一为小数制 |
| **P1** | `invalidate()` 代码重复 | Manager 直接委托给 Store |
| **P2** | `get_stock_info()` Mock 行为 | 对不存在的股票代码返回 None 或空 dict |
| **P2** | 多列因子列名分隔符 | 改用 `\|\|` 或 `::` 等不与股票代码冲突的分隔符 |
| **P2** | 抽象方法缺少返回类型注解 | 批量添加 `-> pd.DataFrame` |
