# 补充数据脚本合并方案

## 一、背景

根目录存在 14 个 `supplement_*.py` 临时脚本，用于补充缺失数据。这些脚本本质上是 data_fetch 架构未完善时的临时 workaround。

**根本原因**：Adapter 返回格式与 Schema 定义不匹配，导致标准化管道无法正确处理数据。

---

## 二、问题根因分析

### 2.1 Adapter 列名 ≠ Schema 列名（核心问题，占 80%）

每个 Adapter 定义了自己的英文列名，但与 Schema 定义的标准列名不一致。Normalizer 只做中文→英文映射，不做 Adapter 列名→Schema 列名的映射。

| 数据表 | Schema 列名 | AKShare Adapter 返回 | EastMoney Adapter 返回 |
|--------|------------|-------------------|---------------------|
| money_flow | `super_large_net_inflow` | `net_inflow_super` | `net_inflow_super` |
| money_flow | `large_net_inflow` | `net_inflow_large` | `net_inflow_large` |
| money_flow | `medium_net_inflow` | `net_inflow_medium` | `net_inflow_medium` |
| institution_holdings | `holding_shares` | `hold_shares` | `hold_shares` |
| institution_holdings | `holding_ratio` | `hold_ratio` | `hold_ratio` |
| institution_holdings | `institution_code` | **缺失** | **缺失** |

### 2.2 `get_macro_indicator` 指标不全（占 15%）

| 指标 | akshare_adapter 支持 | EastMoney Adapter 支持 |
|------|---------------------|---------------------|
| shibor | ✅ | ✅ |
| cpi | ✅ | ✅ |
| ppi | ✅ | ✅ |
| m2 | ✅ | ✅ |
| pmi | ✅ | ✅ |
| **gdp** | ❌（有独立方法未接入） | ❌ |
| **usd_cny** | ❌ | ❌ |
| **foreign_trade** | ❌ | ❌ |
| **gold** | ❌ | ❌ |
| **crude_oil** | ❌ | ❌ |

### 2.3 `institution_holdings` 语义不匹配（占 5%）

`get_institution_holdings()` 返回的是**聚合数据**（每只股票每期一条汇总记录），但 Schema 定义的 primary_key 是 `["symbol", "report_date", "institution_code"]`，语义上是分机构明细数据。

---

## 三、解决方案

### 3.1 Normalizer 增加 Adapter 列名别名映射

**文件**: `analysis_v2/data_fetch/normalizers.py`

在中文→英文映射之后，增加 Adapter 返回列名→Schema 标准列名的别名映射：

```python
_ADAPTER_ALIASES = {
    "hold_shares": "holding_shares",
    "hold_ratio": "holding_ratio",
    "net_inflow_super": "super_large_net_inflow",
    "net_inflow_large": "large_net_inflow",
    "net_inflow_medium": "medium_net_inflow",
    "net_inflow_small": "small_net_inflow",
}
```

### 3.2 Goodwill 中文列名映射补全

**文件**: `analysis_v2/data_fetch/normalizers.py`

补充缺失的中文→英文映射：

```python
# goodwill 商誉
"商誉": "goodwill",
"商誉占净资产比例": "goodwill_ratio",
"商誉减值": "goodwill_impairment",
"上年商誉": "goodwill_prior",
```

### 3.3 institution_holdings 默认值注入

**文件**: `analysis_v2/data_fetch/normalizers.py`

由于 Adapter 返回聚合数据而非分机构数据，在标准化时补全缺失字段：

```python
if table_name == "institution_holdings":
    for col, default in [
        ("institution_code", "TOTAL"),
        ("institution_name", "机构汇总"),
        ("change", 0.0),
    ]:
        if col in schema_def.schema and (col not in result.columns or result[col].isna().all()):
            result[col] = default
```

### 3.4 扩展 `get_macro_indicator` 路由

**文件**: `analysis_v2/data/akshare_adapter.py` 和 `analysis_v2/data/eastmoney_adapter.py`

在 `get_macro_indicator` 的 if/elif 链中增加新指标分支：

```python
elif indicator_type.lower() == "gdp":
    return self.get_gdp(start_date, end_date)
elif indicator_type.lower() == "usd_cny":
    return self.get_currency_exchange_rate(start_date, end_date)
elif indicator_type.lower() == "foreign_trade":
    return self.get_foreign_trade(start_date, end_date)
elif indicator_type.lower() == "gold":
    return self.get_gold_price(start_date, end_date)
elif indicator_type.lower() == "crude_oil":
    return self.get_crude_oil(start_date, end_date)
```

### 3.5 money_flow Handler 改为并发模式

**文件**: `analysis_v2/data_fetch/fetcher.py`

原 handler 是串行循环，改为使用 `_fetch_and_store` 实现自动并发：

```python
@register_handler("money_flow")
def _fetch_money_flow(self, ctx: FetchContext) -> int:
    if self._should_skip("money_flow", ctx):
        return 0
    return self._fetch_and_store(
        "money_flow",
        lambda s, sd, ed: self._ds.get_money_flow(s, start_date=sd, end_date=ed),
        ctx.symbols,
        start_date=ctx.start_date,
        end_date=ctx.end_date,
    )
```

---

## 四、已删除的临时脚本

共删除 14 个 `supplement_*.py` 临时脚本：

| 脚本 | 替代方式 |
|------|---------|
| `supplement_money_flow.py` | Normalizer 别名映射 + 并发 Handler |
| `supplement_institution_holdings.py` | Normalizer 默认值注入 |
| `supplement_top_shareholders.py` | Normalizer 已有处理 |
| `supplement_shareholders.py` | Normalizer date→report_date 映射 |
| `supplement_shareholder_akshare.py` | 同上 |
| `supplement_shareholder_goodwill.py` | 同上 |
| `supplement_shareholder_only.py` | 同上 |
| `supplement_goodwill_batch.py` | Goodwill 中文映射补全 |
| `supplement_goodwill_only.py` | 同上 |
| `supplement_macro_bond.py` | `get_macro_indicator` 扩展 |
| `supplement_data.py` | DataFetcher range/backfill 模式 |
| `supplement_data_v2.py` | 同上 |
| `supplement_final.py` | 同上 |
| `supplement_simple.py` | 同上 |

---

## 五、使用方式

所有数据获取统一通过 `DataFetcher`：

```bash
# 全量回填（所有表）
python -m analysis_v2.data_fetch.cli --backfill --years 5

# 自动增量更新（探测缺失日期并补全）
python -m analysis_v2.data_fetch.cli

# 范围模式获取
python -m analysis_v2.data_fetch.cli --start 2023-01-01 --end 2026-05-08

# 单表补充
python -m analysis_v2.data_fetch.cli --backfill --table money_flow
python -m analysis_v2.data_fetch.cli --backfill --table institution_holdings
python -m analysis_v2.data_fetch.cli --backfill --table macro_indicator

# 指定日期
python -m analysis_v2.data_fetch.cli --date 2026-05-08
```

---

## 六、涉及文件清单

| 文件 | 改动类型 | 行数 |
|------|---------|------|
| `analysis_v2/data_fetch/normalizers.py` | 新增别名映射 + Goodwill 中文映射 + institution_holdings 默认值 | ~25 行新增 |
| `analysis_v2/data/akshare_adapter.py` | 扩展 `get_macro_indicator` | ~20 行新增 |
| `analysis_v2/data/eastmoney_adapter.py` | 扩展 `get_macro_indicator` | ~20 行新增 |
| `analysis_v2/data_fetch/fetcher.py` | 重写 `_fetch_money_flow` Handler | ~15 行改动 |
| 14 个 `supplement_*.py` 根目录脚本 | 删除 | ~2000 行删除 |

---

## 七、验证方式

```bash
# 语法检查
python -m py_compile analysis_v2/data_fetch/normalizers.py
python -m py_compile analysis_v2/data_fetch/fetcher.py
python -m py_compile analysis_v2/data/akshare_adapter.py
python -m py_compile analysis_v2/data/eastmoney_adapter.py

# 模块导入验证
python -c "from analysis_v2.data_fetch.fetcher import DataFetcher, _table_handlers; print(sorted(_table_handlers.keys()))"

# Lint 检查（忽略已有问题）
ruff check analysis_v2/data_fetch/normalizers.py analysis_v2/data_fetch/fetcher.py
```
