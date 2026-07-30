# 数据质量修复方案

> 基于 2026-07-08 全量扫描结果（114 张表，102 张有问题）的完整修复计划。
>
> 扫描报告：`data_cache/temp/audit/data_quality_report.json`
> 扫描摘要：`data_cache/temp/audit/data_quality_final_report.md`
>
> **2026-07-29 复核更新**：代码层复核确认六类问题中，二/三/五已修，一/四
> 半修（一走了写侧回溯而非计划的读侧防御；四合并脚本已建但写侧
> `_cleanup_stale_files` 缺失，碎片会复发），六（10 张无数据表）未动。
> 计划中的三个新测试文件从未建立。详情见
> `docs/plans/data_layer_workplan_20260729.md` §1.2（含逐条证据）。

---

## 目录

1. [总体策略](#一总体策略)
2. [问题一：Schema 不一致（23 张表）](#二问题一schema-不一致23-张表)
3. [问题二：注册列名不匹配（10 张表）](#三问题二注册列名不匹配10-张表)
4. [问题三：高空值列（5 张需关注）](#四问题三高空值列5-张需关注)
5. [问题四：Dual-Write 碎片（17 张）](#五问题四dual-write-碎片17-张)
6. [问题五：游离 Parquet 文件（15 张）](#六问题五游离-parquet-文件15-张)
7. [问题六：无数据表（10 张）](#七问题六无数据表10-张)
8. [实施计划](#八实施计划)
9. [附录：文件清单与代码引用](#九附录文件清单与代码引用)

---

## 一、总体策略

### 1.1 处理优先级

| 优先级 | 标准 | 对应任务 |
|---|---|---|
| **P0 — 止血** | 不修则数据读取报错/返回值错误 | 读侧 schema-normalize、5 张表字段映射修复 |
| **P1 — 根因** | 影响正确性或性能，需一次性处理 | dual-write 合并、游离文件清理 |
| **P2 — 预止** | 不影响现有功能，但需建立机制防止复发 | 读侧防御单元测试、CI audit 检查 |
| **P3 — 补全** | 需要用户决策后执行 | 无数据表补下载、冷门表 backfill |

### 1.2 三条原则

1. **读侧防御优先于写侧回溯**：在读路径上加一层 schema-normalize，比逐表 backfill 高效。Read-side 修复后所有 CLI / API / FactorCache 读数据都能自动对齐，无须改调用方。
2. **不改注册行不通**：字段映射不匹配的表（`fund_portfolio` 等），读侧防御无效，必须修 adapter。
3. **旧分区不动原则**：2019 年之前的冷分区不做 backfill，只保读侧兼容。只有仍在使用中的表（最近 6 个月有写入的）走 backfill。

### 1.3 修复范围图

```
                    ┌─────────────┐
                    │  数据读取点   │
                    │ (CLI/API/    │
                    │  FactorCache)│
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │ schema-     │ ← 阶段 1：读侧防御
                    │ normalize   │   单点改，下游全受益
                    └──────┬──────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │ 注册schema│ │ adapter  │ │ 磁盘文件  │
        │ 修正补漏  │ │ 字段映射  │ │ 合并/清理 │
        └──────────┘ └──────────┘ └──────────┘
          阶段 3       阶段 1       阶段 2
```

---

## 二、问题一：Schema 不一致（23 张表）

### 2.1 问题定义

同一张表的不同分区使用了不同的列集合。CLI/api 跨日期读数据时，`pd.concat` 会导致：
- 缺分区键列的分区 → 对应列被填 NaN
- 缺业务列的分区 → `df["col"]` 抛 `KeyError`
- DataFrame dtype 被隐式转换（float → object）

### 2.2 影响分级

| 严重度 | 表名 | 根源 |
|---|---|---|
| **高** | `analyst_report`（259/960 分区缺 pub_date） | 旧分区未存分区键列 |
| **高** | `financial_balance`（41/102 分区缺 pub_date） | 同上 |
| **高** | `financial_income`（31/130 分区缺 pub_date） | 同上 |
| **高** | `financial_cashflow`（4/100 分区缺 pub_date） | 同上 |
| **高** | `finance_indicators`（25/129 分区缺 pub_date） | 同上 |
| **中** | `dividend`（28/3803 分区多 ex_date） | schema 升级后新增 |
| **中** | `institution_holdings`（2/42 分区多 num_institutions） | 同上 |
| **中** | `index_components`（1/137 分区多 date） | 同上 |
| **中** | `commodity_futures_daily`（547/2061 分区多 date） | 数据源升级 |
| **中** | `limit_up_pool`（18/105 分区空文件 / 7 分区多 6 列） | 空分区残留 + 字段升级 |
| **中** | `limit_down_pool`（7/118 分区多 6 列） | 字段升级 |
| **低** | `etf_list`（3/4 分区空文件） | 写入时 df.empty 走错路径 |
| **低** | `fund_list`（2/5 分区 9 列 vs 3 分区 27 列） | 不同数据源字段集不同 |
| **低** | `fund_nav`（3 种 schema 共存） | 同 \\
| **低** | `industry`（1/3 分区缺 `_source`） | 旧版本无 `_source` |
| **低** | `name_history`（1/351 分区多 2 列） | 单次 API 升级回填 |
| **低** | `shareholder_changes`（1/11 分区多 announce_date） | 同 \\
| **低** | `stock_announcement`（1/2 分区多 name） | 同 \\
| **低** | `stock_info`（1/2 分区多 4 列） | 同 \\
| **低** | `trading_calendar`（1/6 分区多 fetch_date） | 同 \\
| **低** | `pmi_index`（88/354 分区不同日期格式） | 数据源变体 |
| **低** | `index_weight`（20/179 分区顺序不同） | 写入时列顺序不稳定 |

### 2.3 根因

**根因 A（占 70%）**：早期 schema 设计把分区键（`date`/`pub_date`/`fetch_date` 等）作为 Hive 分区列写在文件路径上，但 DataFrame 中未回填该列。后期 `normalize_for_storage` 增加了列路径回填逻辑，但旧分区并未回溯。

**根因 B（占 20%）**：apapter 升级增加了字段，写新分区时自然带新列，旧分区无新列。

**根因 C（占 10%）**：写入路径 bug 导致空分区或悬空文件。

### 2.4 修复方案

#### 方案 2-A：读侧 schema-normalize（P0，单点改造）

在 `StorageDataSource._read_table` / `StorageDataSource._read_partition` 上加一层 `_align_to_schema`，对所有从磁盘读出的 DataFrame 做：

```python
def _align_to_schema(
    df: pd.DataFrame,
    table_reg: CacheTable,
    partition_value: str | None = None,
    partition_by: str | None = None,
) -> pd.DataFrame:
    """对齐 DataFrame 到注册 schema，注入缺失的分区键列和业务列。"""
    if df.empty:
        return df

    # 1. 注入缺失的分区键列（从路径中恢复）
    if partition_by and partition_value and partition_by not in df.columns:
        df[partition_by] = partition_value

    # 2. 注入注册 schema 中磁盘缺失的列（填 NaN）
    schema = table_reg.schema
    for col in schema:
        if col not in df.columns and col != partition_by:
            df[col] = _get_default_value(schema[col])

    # 3. 类型强转（按注册 schema 的 type 字符串）
    for col, dtype_str in schema.items():
        if col in df.columns:
            df[col] = _cast_column(df[col], dtype_str)

    # 4. 只保留注册 schema 定义的列（剔除磁盘多余的列）
    #    多余列未必有错，warn 后保留（否则影响 future adapter 升级）
    extra_cols = [c for c in df.columns if c not in schema and c != partition_by]
    if extra_cols:
        logger.debug("Extra columns in %s: %s", table_reg.name, extra_cols)
        # 保留，不做删除（兼容 adapter 新增字段过渡期）

    return df
```

**落点**：`analysis_v2/core/store/parquet.py`，新增 `_align_to_schema` 函数。
**调用点**：`StorageDataSource._read_parquet` 或 `StorageDataSource.get_table_data` 的返回前。

#### 方案 2-B：写侧回溯背填（P2，选择性执行）

对仍处于**活跃使用**的表做一次性 backfill：

```bash
# 回填 pub_date（财务表和研报表）
analysis-v2 data backfill --table analyst_report --re-download --start 2017-01-01 --end 2019-12-31
analysis-v2 data backfill --table financial_balance --re-download --start 2018-01-01 --end 2020-12-31
analysis-v2 data backfill --table financial_income --re-download --start 2018-01-01 --end 2020-12-31
analysis-v2 data backfill --table financial_cashflow --re-download --start 2018-01-01 --end 2020-12-31
analysis-v2 data backfill --table finance_indicators --re-download --start 2018-01-01 --end 2020-12-31

# 回填全量（表小，全量重下）
analysis-v2 data backfill --table dividend --all
analysis-v2 data backfill --table industry --all
analysis-v2 data backfill --table stock_info --all
analysis-v2 data backfill --table trading_calendar --all

# meta 表的小幅 schema 漂移（当前 adapter 已稳定，补一次）
analysis-v2 data backfill --table etf_list --all
analysis-v2 data backfill --table limit_up_pool --all
analysis-v2 data backfill --table limit_down_pool --all
analysis-v2 data backfill --table commodity_futures_daily --all
```

**不回溯的表**（满足任一条件）：
- 最近 2 年无写入的冷分区（`name_history` 2019 年前的分区）
- 已废弃的表（`fina_indicator`、`balance_detailed`、`cashflow_detailed`、`income_detailed` 等 detailed 系列）
- 只需读侧防御即可

#### 方案 2-C：写入路径保护（P2，预防）

`AtomicWriter.write` 进入路径时加固：

```python
# 在 AtomicWriter.write 返回前，清理残留同名旧文件
self._cleanup_stale_files(partition_path, keep=filename)
```

新增的方法：

```python
def _cleanup_stale_files(self, partition_path: Path, keep: str) -> None:
    """清理分区目录中除 keep 外的所有 .parquet 文件。"""
    for f in partition_path.glob("*.parquet"):
        if f.name != keep and not f.name.endswith(".tmp"):
            f.unlink(missing_ok=True)
```

### 2.5 验证标准

1. 读侧修复后，读任意历史分区 + 最新分区，`pd.concat` 的 DataFrame 列数 = 注册 schema 列数
2. `pytest tests/test_schema_consistency.py` 全部通过（新加测试，见实施计划）
3. 对 backfill 的表，扫描结果中 schema_inconsistent 警告归零

---

## 三、问题二：注册列名不匹配（10 张表）

### 3.1 问题定义

注册 `CacheTable` 中 `schema` 定义的字段名与实际 adapter 返回后写入磁盘的字段名不一致。

这种不一致有两种情况：

| 类型 | 涉及表数 | 影响 |
|---|---|---|
| **注册有但磁盘无** — API 读到该列全是 NaN | 10 张 | 策略/因子无声失效 |
| **磁盘有但注册缺** — 注册 schema 未设计这些字段 | ~20 张 | 读侧防御默认丢弃，数据丢失 |

### 3.2 各表详细情况

#### 3.2.1 `fund_portfolio` — **高严重度**

注册 schema（7 列）：
```
fund_code, date, symbol, weight, shares, market_value, _source
```

但 tushare adapter（`tushare_adapter.py:1976`）返回的数据列：
```
ann_date, fund_code, hold_amount, hold_ratio, hold_shares, stk_float_ratio, symbol
```

即：注册的 `weight` → 实际是 `hold_ratio`（占净值比），注册的 `*shares/market_value` → `hold_amount`/`hold_shares`。

**影响**：所有基于 `fund_portfolio.weight` 的因子计算返回 NaN（因为该列不存在），基金持仓信号无效。

**修复方式**：在 `tushare_adapter.get_fund_portfolio` 输出前加 rename 映射：

```python
# tushare_adapter.py:get_fund_portfolio 末尾
col_map = {
    "hold_ratio": "weight",
    "hold_amount": "market_value",
    "ann_date": "date",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
```

同样修复 akshare adapter（`akshare_adapter.py:3426`）的 `fund_portfolio_hold_em` 返回值映射。

#### 3.2.2 `dividend_detail` — **高严重度**

注册 schema：
```
symbol, ex_date, record_date, cash_div, stock_div, transfer_div, bonus_distribution, div_describe, _source
```

磁盘实际列（tushare `pro.dividend()` 返回）：
```
ann_date, cash_div_tax, div_listdate, end_date, imp_ann_date, pay_date, ts_code
```

几乎所有业务列都不同名。`ts_code` 也没有被 normalize 成 `symbol`。

**修复方式**：

```python
# tushare_adapter.py:get_dividend_detail 末尾
col_map = {
    "ann_date": "ex_date",
    "stk_div": "stock_div",
    "stk_bo_rate": "transfer_div",
    "stk_co_rate": "bonus_distribution",
    "div_proc": "div_describe",
    "cash_div": "cash_div",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
# normalize ts_code → symbol
if "ts_code" in df.columns:
    df["symbol"] = df["ts_code"].apply(normalize_symbol)
if "ann_date" in df.columns and "ex_date" not in df.columns:
    df = df.rename(columns={"ann_date": "ex_date"})
```

#### 3.2.3 `stock_pledge_detail` — **中严重度**

注册 schema：
```
symbol, announce_date, pledgor, pledgee, pledge_shares, pledge_ratio, total_shares_pledged, total_shares
```

磁盘实际列（tushare `pro.pledge_stat()`）：
```
end_date, pledge_count, rest_pledge, total_share, ts_code, unrest_pledge
```

`ts_code` 未标准化为 `symbol`，`pledgor`/`pledgee` 不存在。

**修复方式**：

```python
# tushare_adapter.py:get_pledge_detail 末尾
# 先确认 tushare 实际返回哪些列；若 pledge_stat 无 pledgor/pledgee 明细
# 需要改用 pro.pledge_detail() 接口
# 若数据源不支持，在 schema 中标记 custom_storage=False 以示不可用
col_map = {
    "ts_code": "symbol",
    "total_share": "total_shares",
    "rest_pledge": "total_shares_pledged",
}
df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
```

#### 3.2.4 `share_structure` — **中严重度**

注册 schema：
```
symbol, share_count, share_ratio, share_type, _source
```

磁盘实际列（tushare `pro.share_float()` 或类似）：
```
ann_date, float_share, float_ratio, holder_name, listed_shares, ...
```

字段完全对不上。

**修复方式**：注册 schema 重设计，与 tushare 返回字段对齐。

#### 3.2.5 `stock_minute` — **低严重度**

注册 schema 定义了 `_source, amount, close, freq, high, low, open, symbol, time, volume`，但 disk 目录根本不存在（无数据，参见问题六）。实际上该表从未写入成功，需先确认是否继续使用再决定。

#### 3.2.6 剩余注册缺列的表（磁盘有但注册缺）

| 表 | 磁盘多出的列 | 处理方式 |
|---|---|---|
| `daily_basic` | `circulating_shares` | schema 加列 |
| `finance_indicators` | `roe` | 加列（高价值因子） |
| `financial_balance` | `total_assets` | 加列 |
| `financial_cashflow` | `operating_cf` | 加列 |
| `financial_income` | `operating_revenue` | 加列 |
| `fina_indicator` | `eps` | 该表 used 已废弃，无视 |
| `institution_holdings` | `num_institutions` | 加列（高价值因子） |
| `limit_down_pool` | 6 列涨停指标 | 加列 |
| `stock_valuation` | `pe_ratio` | 加列（最高价值因子！已入 flatten 列表但 schema 缺） |
| `index_daily_basic` | 7 列行情 | 加列 |

其中 `stock_valuation` 的 `pe_ratio` 已在 `flatten_fields` 中但注册 schema 未定义，**这是最高优先级**：

```python
# daily.py:STOCK_VALUATION.schema 加
"pe_ratio": "float64",
"pe_ttm": "float64",
```

### 3.3 修复清单（按文件分）

#### 修改 `analysis_v2/data/tushare_adapter.py`

| 函数 | 修改内容 | 优先级 |
|---|---|---|
| `get_fund_portfolio`（~L1976） | 加 col_map rename：`hold_ratio→weight`，`hold_amount→market_value` | P0 |
| `get_dividend_detail`（~L3326） | 加 col_map rename：5 个字段映射 + ts_code→symbol | P0 |
| `get_pledge_detail`（~L3356） | 加 col_map rename：ts_code→symbol 等 | P1 |
| `get_share_structure`（~L3360+） | 注册 schema 重构或 rename | P2 |

#### 修改 `analysis_v2/data/akshare_adapter.py`

| 函数 | 修改内容 | 优先级 |
|---|---|---|
| `get_fund_portfolio`（~L3426） | `fund_portfolio_hold_em` 返回列映射 | P1 |

#### 修改 `analysis_v2/core/schemas/daily.py`

| 表 | 修改内容 | 优先级 |
|---|---|---|
| `STOCK_VALUATION` | schema 加 `pe_ratio: float64`，`pe_ttm: float64` | P0 |
| `DAILY_BASIC` | schema 加 `circulating_shares: float64` | P1 |

#### 修改 `analysis_v2/core/schemas/quarterly.py`

| 表 | 修改内容 | 优先级 |
|---|---|---|
| `FINANCE_INDICATORS` | schema 加 `roe: float64` | P1 |
| `FINANCIAL_INCOME` | schema 加 `operating_revenue: float64` | P1 |
| `FINANCIAL_BALANCE` | schema 加 `total_assets: float64` | P1 |
| `FINANCIAL_CASHFLOW` | schema 加 `operating_cf: float64` | P1 |

#### 修改 `analysis_v2/core/schemas/event.py`

| 表 | 修改内容 | 优先级 |
|---|---|---|
| `LIMIT_DOWN_POOL` | schema 加 6 列（`first_time`, `float_mkt_cap`, `last_time`, `limit_times`, `limit_type`, `open_times`） | P1 |
| `STOCK_PLEDGE_DETAIL` | 根据 adapter 实际字段调整 schema | P2 |

#### 修改 `analysis_v2/core/schemas/meta.py`

| 表 | 修改内容 | 优先级 |
|---|---|---|
| `INSTITUTION_HOLDINGS` | schema 加 `num_institutions: float64` | P1 |

### 3.4 验证方案

1. 对修 adapter 的每张表，运行 `pytest tests/test_data_consistency.py -k <table>`（需先新建该测试），验证 adapter 输出列 = 注册 schema 列
2. `analysis-v2 data quality check --table fund_portfolio` — 新建 CLI 子命令检查单表
3. `analysis-v2 doctor data_cache/market_data/daily/fund_portfolio/` — 借助已有 doctor 功能看 schema 对齐

---

## 四、问题三：高空值列（5 张需关注）

### 4.1 问题定义

扫描发现每张表都有大量 >50% 空值的列。大多数（分区键列、财务细分科目）无害。真正需要处理的只有 5 张：

### 4.2 各表处理

#### 4.2.1 `analyst_report` — schema 减字段

`target_price`（100% 空）和 `author`（99.7% 空）是注册时预留但 adapter 从未填值的字段。

**修复**：从 `CacheTable.schema` 中删除该字段：

```python
# event.py analyst_report 的 target_price, author 从 schema 字典移除
```

#### 4.2.2 `block_deal_summary` — schema 修正

`index_close`、`index_change_pct`、`total_amount`、`premium_amount`、`premium_ratio`、`discount_amount` 等 11 列 100% 空。

这些字段是从 `block_trade` adapter 写入 `block_deal_summary` 路径时列名未映射导致。确认实际列名后：

```python
# 写侧：检查 eastmoney_adapter.get_block_trade 返回列名
# 将空列对应的字段名重映射或删除
```

#### 4.2.3 `block_trade` — 同上

`close`、`change_pct`、`amount_to_float_ratio` 空值比 78%。

回读原 adapter（`eastmoney_adapter.py` 或 `akshare_adapter.py`）确认字段映射，按实际写入列修正。

#### 4.2.4 `daily_basic` — 删注册字段

`pe_lyr`、`pcf_ttm`、`float_share` 100% 空。这些字段在 tushare 中属于 `stock_valuation` 表，`daily_basic` 返回字段不包含它们。

**修复**：从 `daily_basic` schema 中移除这 3 列，改为从 `stock_valuation` 统一读取。

```python
# daily.py:DAILY_BASIC.schema 删除 pe_lyr, pcf_ttm, float_share
```

#### 4.2.5 `stock_valuation` — 不修（已 NaN-safe）

`peg_ratio`（79%）和 `pcf_ratio`（69%）高空值是因为 A 股部分股票无 PCF 和 PEG 数据。这不是数据问题，是天然稀疏性。

- 下游 `FactorEval` 在计算 IC 时已处理 NaN（`min_periods` 控制）
- 因子注册表里 `pe_ratio`、`pb_ratio`、`market_cap` 等主要字段空值率 < 3%

### 4.3 修复清单

| 文件 | 修改内容 | 优先级 |
|---|---|---|
| `analysis_v2/core/schemas/event.py` | `analyst_report` schema 删除 `target_price`, `author` | P1 |
| `analysis_v2/core/schemas/daily.py` | `daily_basic` schema 删除 `pe_lyr`, `pcf_ttm`, `float_share` | P1 |
| `analysis_v2/core/schemas/event.py` | `block_deal_summary` schema 重审字段名 | P2 |
| `analysis_v2/core/schemas/daily.py` | `block_trade` schema 重审字段名 | P2 |

### 4.4 验证方案

在 `data_quality_report.json` 中重新扫描，expect：
- `analyst_report``target_price` 和 `author` 不再出现（字段已被删除）
- `daily_basic` 不再有高空值列
- `stock_valuation.peg_ratio`/`pcf_ratio` 空值率不变但标记为"expected_normal"

---

## 五、问题四：Dual-Write 碎片（17 张）

### 5.1 问题定义

同一个 Hive 分区目录下有多个 `.parquet` 文件。这是旧版 `AtomicWriter` 的 bug：

```
data_cache/market_data/daily/stock_valuation/date=2026-01-04/
├── part_2026-01-04.parquet    # 新写入文件
└── part_2026-01-04.parquet.old.17438  # 旧 bug 残留
```

pyarrow 读目录时 union 所有文件，数据无重复（旧文件和新文件写互补字段），所以**不影响正确性**。但：
- 读 I/O 量放大 2~3x（`stock_valuation` 平均 2.6 文件/分区）
- inode 占用 ~2 倍

### 5.2 受影响表

非零比例：

| 表 | 碎片分区数 | 总分区数 | 碎片占比 | 平均文件数 |
|---|---|---|---|---|
| `stock_valuation` | 2,432 | 3,275 | **74%** | **2.6** |
| `stock_daily` | 1,069 | 3,274 | 33% | 1.3 |
| 其他 15 张 | < 5 | — | < 1% | 1.0-1.1 |

### 5.3 修复方案

#### 方案 5-A：一次性合并脚本（P1）

`scripts/migrate/consolidate_partitions.py`：

```python
"""合并 dual-write 多文件分区为一个 data.parquet 文件。

用法：
    uv run python scripts/migrate/consolidate_partitions.py
    uv run python scripts/migrate/consolidate_partitions.py --table stock_valuation
    uv run python scripts/migrate/consolidate_partitions.py --dry-run
"""

import argparse
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

TABLE_REGISTRY = {
    "stock_valuation": {"layer": "daily", "pk": ["symbol", "date"]},
    "stock_daily": {"layer": "daily", "pk": ["symbol", "date"]},
    # 其余碎片表 < 5 分区可增量添加
}

def consolidate_partitions(table: str, dry_run: bool = False) -> dict:
    base = Path("data_cache/market_data") / TABLE_REGISTRY[table]["layer"] / table
    partitions = sorted(base.iterdir()) if base.exists() else []
    stats = {"checked": 0, "merged": 0, "skipped": 0, "errors": 0}

    for part_dir in partitions:
        if not part_dir.is_dir():
            continue
        parquet_files = list(part_dir.glob("*.parquet"))
        if len(parquet_files) <= 1:
            stats["skipped"] += 1
            continue

        stats["checked"] += 1
        if dry_run:
            logger.info("[DRY] %s: %d files", part_dir.name, len(parquet_files))
            stats["merged"] += 1
            continue

        # 读所有文件、去重、写回
        try:
            dfs = [pq.read_table(str(f)).to_pandas() for f in parquet_files]
            merged = pd.concat(dfs, ignore_index=True)
            if TABLE_REGISTRY[table]["pk"]:
                merged = merged.drop_duplicates(
                    subset=TABLE_REGISTRY[table]["pk"], keep="last"
                )
            # 写入 temp 文件
            tmp = part_dir / "data.parquet.tmp"
            merged.to_parquet(tmp, index=False)
            # 删除旧文件
            for f in parquet_files:
                f.unlink()
            # 重命名 temp → data.parquet
            tmp.rename(part_dir / "data.parquet")
            stats["merged"] += 1
        except Exception as e:
            logger.error("Failed %s: %s", part_dir, e)
            stats["errors"] += 1

    return stats

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--table", help="仅合并指定表")
    parser.add_argument("--dry-run", action="store_true", help="预览不执行")
    args = parser.parse_args()

    mkt_dir = Path("data_cache/market_data")

    if args.table:
        tables = [args.table]
    else:
        # 自动扫描所有 multi_file 表
        from analysis_v2.core.schemas.base import TABLES
        tables = list(TABLES.list_all().keys())

    for table in tables:
        print(f"\n=== {table} ===")
        stats = consolidate_partitions(table, dry_run=args.dry_run)
        print(f"  检查: {stats['checked']}, 合并: {stats['merged']}, "
              f"跳过: {stats['skipped']}, 错误: {stats['errors']}")

if __name__ == "__main__":
    main()
```

**预期耗时**：

| 表 | 碎片分区数 | 平均每条数据 | 预计耗时 |
|---|---|---|---|
| `stock_valuation` | 2,432 | 6,683,089 行 | ~25 分钟 |
| `stock_daily` | 1,069 | ~20,000,000 行 | ~15 分钟 |

合计 ~40 分钟，磁盘 IO bound。建议在 IO 低峰期跑。

#### 方案 5-B：写路径保护（P1，预防）

在 `AtomicWriter.write` 末尾加固：

```python
# analysis_v2/core/store/parquet.py 的 AtomicWriter.write 末尾加
self._cleanup_stale_files(partition_path, keep=filename)
```

`_cleanup_stale_files` 实现：

```python
def _cleanup_stale_files(self, partition_path: Path, keep_name: str) -> None:
    """清理分区目录中除 keep_name 外的 .parquet 文件。"""
    if not partition_path.exists():
        return
    for f in partition_path.iterdir():
        if f.is_file() and f.suffix == ".parquet" and f.name != keep_name:
            f.unlink(missing_ok=True)
```

#### 方案 5-C：单测（P2，预防）

`tests/test_store_parquet.py`（新增）：

```python
def test_write_partition_idempotent(temp_dir):
    """同分区写两次，分区内文件数必须 = 1。"""
    writer = AtomicWriter(temp_dir)
    df = pd.DataFrame({"symbol": ["000001.SZ"], "value": [1.0]})

    # 第一次写
    writer.write("test_table", "daily", df,
                 partition_by="date", partition_value="2026-01-04")

    # 第二次写（更新）
    writer.write("test_table", "daily", df,
                 partition_by="date", partition_value="2026-01-04")

    part_path = temp_dir / "daily" / "test_table" / "date=2026-01-04"
    files = list(part_path.glob("*.parquet"))
    assert len(files) == 1, f"Expected 1, got {len(files)}: {files}"
```

### 5.4 验证标准

1. 合并后 `stock_valuation` 全分区文件数 ≤ 1
2. `stock_daily` 全分区文件数 ≤ 1
3. 合并前后行数一致（`pytest tests/test_migration_consolidate.py` 对比分区级行数计数）

---

## 六、问题五：游离 Parquet 文件（15 张）

### 6.1 问题定义

`meta` 层目录下有旧版本直接 `df.to_parquet()` 落下的单文件：

```
data_cache/market_data/meta/concept_list/concept_list.parquet  ← 游离文件
data_cache/market_data/meta/concept_list/fetch_date=2026-07-01/  ← 正确分区目录
```

### 6.2 文件清单

| 路径 | 来源 |
|---|---|
| `meta/concept_list/concept_list.parquet` | 旧版全量快照 |
| `meta/concept_member/concept_member.parquet` | 同 \\
| `meta/convert_bond_list/convert_bond_list.parquet` | 同 \\
| `meta/dividend/dividend.parquet` | 同 \\
| `meta/equity_pledge/data.parquet` | 同 \\
| `meta/etf_list/etf_list.parquet` | 同 \\
| `meta/fund_list/fund_list.parquet` | 同 \\
| `meta/industry/industry.parquet` | 同 \\
| `meta/insider_trade/data.parquet` | 同 \\
| `meta/lof_list/lof_list.parquet` | 同 \\
| `meta/name_history/name_history.parquet` | 同 \\
| `meta/news_sources/data.parquet` | 同 |
| `meta/st_history/st_history.parquet` | 同 |
| `meta/stock_info/stock_info.parquet` | 同 |
| `meta/trading_calendar/trading_calendar.parquet` | 同 |

### 6.3 修复方案

**极安全** — 解析器 `list_all_partitions` 只读 `*.parquet` 在 `partition_by=` 子目录下，根目录文件被自动忽略，不影响任何读取路径。

#### 步骤 1：备份（`mv` 到临时目录）

```bash
BACKUP_DIR="data_cache/tmp/legacy_free_parquet_backup"
mkdir -p "$BACKUP_DIR"

targets=(
  "meta/concept_list/concept_list.parquet"
  "meta/concept_member/concept_member.parquet"
  "meta/convert_bond_list/convert_bond_list.parquet"
  "meta/dividend/dividend.parquet"
  "meta/etf_list/etf_list.parquet"
  "meta/equity_pledge/data.parquet"
  "meta/fund_list/fund_list.parquet"
  "meta/industry/industry.parquet"
  "meta/insider_trade/data.parquet"
  "meta/lof_list/lof_list.parquet"
  "meta/name_history/name_history.parquet"
  "meta/news_sources/data.parquet"
  "meta/st_history/st_history.parquet"
  "meta/stock_info/stock_info.parquet"
  "meta/trading_calendar/trading_calendar.parquet"
)

for target in "${targets[@]}"; do
  full="data_cache/market_data/$target"
  if [ -f "$full" ]; then
    parent_dir=$(dirname "$full")
    relative=$(echo "$full" | sed 's|data_cache/market_data/||')
    safe_name=$(echo "$relative" | tr '/' '_')
    cp "$full" "$BACKUP_DIR/$safe_name"
    rm "$full"
    echo "moved: $full → $BACKUP_DIR/$safe_name"
  fi
done
```

#### 步骤 2：观察期（7 天）

- 确认所有 CLI 命令正常运行：`analysis-v2 data meta`、`analysis-v2 factor list`、`analysis-v2 assess-run`
- 确认 `data_quality_report.json` 中游离文件警告清零

#### 步骤 3：删除备份

```bash
rm -rf "data_cache/tmp/legacy_free_parquet_backup"
```

### 6.4 验证标准

1. `ls data_cache/market_data/meta/concept_list/concept_list.parquet` 返回 `No such file`
2. `analysis-v2 factor list --json` 不受影响（因子数量和路径不变）
3. `analysis-v2 data meta` 输出无异常

---

## 七、问题六：无数据表（10 张）

### 7.1 问题定义

注册有但磁盘无数据结构（目录不存在或无文件）：

| 表 | 注册层 | 磁盘层 | 状态说明 |
|---|---|---|---|
| `call_auction` | daily | — | 集合竞价历史，从未下载 |
| `index_minute` | daily | — | 指数分钟线，数据源未覆盖 |
| `interactive_qa` | news_event | — | 互动问答，adapter 未实现 |
| `macro_series` | macro_daily | — | 宏观序列，数据源未覆盖 |
| `news_flash` | news_event | — | 快讯，adapter 未实现 |
| `policy_news` | news_event | — | 政策新闻，adapter 未实现 |
| `stock_hot_rank` | daily | — | 热度榜，adapter 未实现 |
| `stock_news` | news_event | — | 个股新闻，adapter 未实现 |
| `theme_meta` | theme | 目录存在无文件 | 主题元数据，下载失败 |
| `theme_stock` | theme | 目录存在无文件 | 主题成分，下载失败 |

### 7.2 决策矩阵

需要用户决定：

| 表 | 业务价值 | adapter 实现难度 | 建议 |
|---|---|---|---|
| `call_auction` | **高**（开盘价因子、高频 alpha） | 中 — 已有开盘竞价数据源（tushare/akshare） | **补下载** |
| `stock_hot_rank` | **高**（资金流因子、舆情 alpha） | 低 — akshare 已有 | **补下载** |
| `stock_news` | **高**（舆情因子） | 中 — eastmoney adapter 需扩 | **补 adapter** |
| `index_minute` | 中 | 高 — 分钟线量大 | 暂缓 |
| `news_flash` | 中 | 中 | 暂缓 |
| `policy_news` | 低 — 数据稀疏 | 高 | 取消注册 |
| `interactive_qa` | 低 | 高 — 需 NLP 管线 | 取消注册 |
| `macro_series` | 中 | 中 — 确认数据源 | 暂缓 |
| `theme_meta/stock` | 中（已有主题策略） | 低 — 修复 download pipeline | **修复下载** |

### 7.3 修复方案

#### 立即执行的（theme 修复）：

```bash
# 排查 theme 写入失败原因
analysis-v2 data sync --category theme --verbose
```

查看 theme adapter 日志，修复后手动触发一次下载：

```bash
analysis-v2 data fetch --table theme_meta
analysis-v2 data fetch --table theme_stock
```

#### 补 adapter（stock_hot_rank + call_auction）：

```python
# akshare_adapter.py 新增
def get_stock_hot_rank(self, date: str) -> pd.DataFrame:
    """热度榜：东方财富热榜"""
    df = ak.stock_hot_rank_em(date=date)
    # df 列映射
    return df
```

```python
# akshare_adapter.py 或 eastmoney_adapter.py 新增
def get_call_auction(self, date: str) -> pd.DataFrame:
    """集合竞价数据"""
    # 数据源：akshare.stock_zh_a_tick_tx_js 或 tushare.weekly
    return df
```

#### 取消注册（policy_news, interactive_qa）：

```python
# 在 core/schemas/__init__.py 的 TABLES.register 调用中删除这两条
# 或在 news_event.py 中删除对应的 CacheTable 定义
```

### 7.4 验证标准

- 修复后 `analysis-v2 data meta` 显示 `call_auction` 表有 >=1 分区
- `analysis-v2 data meta --table theme_meta` 显示文件存在
- `pytest tests/test_data_availability.py` 新增单测验证

---

## 八、实施计划

### 8.1 阶段时间线

```
阶段 1（止血）：2 天
   Day 1: 读侧 schema-normalize + _cleanup_stale_files
   Day 2: 5 张 adapter 字段映射修复 + 注册 schema 补漏

阶段 2（根因修复）：5 天
   Day 3-4: dual-write 合并脚本 + 游离文件清理
   Day 5-6: 高空值列 schema 修正 + 无数据表决策与修复
   Day 7: 写路径单测 + CI audit 检查

阶段 3（预防，持续）：
   每次 CI 跑 data_quality scan
   新 adapter 强制过 _rename_to_schema
```

### 8.2 任务分解

#### 阶段 1：止血（P0，2 天）

| 任务 ID | 任务 | 负责人 | 文件改动 | 验证 |
|---|---|---|---|---|
| 1.1 | 读侧 `_align_to_schema` 实现 | — | `core/store/parquet.py` 新增 | `pytest tests/test_schema_consistency.py` |
| 1.2 | 耦合到 `StorageDataSource._read_parquet` | — | `data/storage.py` | 读任意分区无警示 |
| 1.3 | `AtomicWriter._cleanup_stale_files` | — | `core/store/parquet.py` | 单测通过 |
| 1.4 | `fund_portfolio` 字段映射 | — | `tushare_adapter.py`, `akshare_adapter.py` | `get_fund_portfolio` 返回列含 `weight` |
| 1.5 | `dividend_detail` 字段映射 | — | `tushare_adapter.py` | `get_dividend_detail` 返回列含 `symbol` |
| 1.6 | `STOCK_VALUATION` 补 `pe_ratio` | — | `core/schemas/daily.py` | `FactorCache.get("pe_ratio")` 可用 |
| 1.7 | `DAILY_BASIC` 删 `pe_lyr` 等 | — | `core/schemas/daily.py` | schema 扫描不再报高空值 |

#### 阶段 2：根因修复（P1-P2，5 天）

| 任务 ID | 任务 | 估算 | 验证 |
|---|---|---|---|
| 2.1 | `consolidate_partitions.py` 脚本 | 1 天 | `stock_valuation` 全分区文件数 ≤ 1 |
| 2.2 | 清理 15 张游离文件 | 0.5 天 | report 中的游离文件警告清零 |
| 2.3 | 高空值列 schema 删除（analyst_report, daily_basic） | 0.5 天 | 扫描无高空值 |
| 2.4 | `analyst_report` / `finance_indicators` 等 backfill | 1 天 | schema 不一致清零 |
| 2.5 | 无数据表决策 + 补 adapter | 1 天 | 10 张表状态解决 |
| 2.6 | 写路径单测 | 0.5 天 | `pytest tests/test_store_parquet.py` |
| 2.7 | CI audit 检查 | 0.5 天 | `pre-commit` 中加 `data_quality scan` |

### 8.3 风险与回退

| 风险 | 可能性 | 影响 | 缓解 |
|---|---|---|---|
| `_align_to_schema` 破坏了已有的 NaN-safe 路径 | 低 | 中 | 先在一个 staging 环境扫描跑。加 `warn` level 开关 |
| dual-write 合并时 `drop_duplicates` 误删数据 | 低 | 高 | 合并前每个分区计行数，合并后 assert 行数不变 |
| 删除游离文件后发现仍有读取路径依赖根目录 .parquet | 极低 | 中 | 先 `mv` 后 `rm`，观察期 7 天 |
| backfill 触发 API 限流 | 中 | 低 | tushare 限流 200 次/分，backfill 加 `--rate-limit 150` |

### 8.4 恢复计划

在任何一步执行中，如果出现预期外的错误：

```bash
# 通用回退：git checkout 回改前
git stash

# dual-write 合并回退（如果有备份目录）
mv data_cache/market_data/daily/stock_valuation_bak data_cache/market_data/daily/stock_valuation

# 游离文件回退（备份还在）
cp data_cache/tmp/legacy_free_parquet_backup/* data_cache/market_data/meta/<table>/
```

---

## 九、附录：文件清单与代码引用

### 9.1 需修改文件清单

| 文件 | 修改类型 | 涉及问题 |
|---|---|---|
| `analysis_v2/core/store/parquet.py` | 新增函数 + 修改 | 问题一、四 |
| `analysis_v2/core/schemas/base.py` | 可能需要改（扩展） | 问题一 |
| `analysis_v2/core/schemas/daily.py` | 加/删字段 | 问题二、三 |
| `analysis_v2/core/schemas/quarterly.py` | 加字段 | 问题二 |
| `analysis_v2/core/schemas/event.py` | 加/删/改字段 | 问题二、三 |
| `analysis_v2/core/schemas/meta.py` | 加字段 | 问题二 |
| `analysis_v2/data/tushare_adapter.py` | 字段映射 rename | 问题二 |
| `analysis_v2/data/akshare_adapter.py` | 字段映射 rename + 新增函数 | 问题二、六 |
| `analysis_v2/data/eastmoney_adapter.py` | 可能需改 | 问题六 |
| `analysis_v2/data/storage.py` | 耦合 `_align_to_schema` | 问题一 |
| `analysis_v2/core/__init__.py` | 无修改（如需要扩展导出） | — |
| `scripts/migrate/consolidate_partitions.py` | 新建 | 问题四 |
| `tests/test_store_parquet.py` | 新建 | 问题四 |
| `tests/test_schema_consistency.py` | 新建 | 问题一、二 |
| `tests/test_data_availability.py` | 新建 | 问题六 |

### 9.2 关键代码引用

| 符号 | 文件行 | 用途 |
|---|---|---|
| `AtomicWriter.write` | `parquet.py:358` | 写侧入口，加 `_cleanup_stale_files` |
| `AtomicWriter._validate_and_prepare` | `parquet.py:427` | 现有对齐逻辑，可复用 |
| `write_atomic_parquet` | `parquet.py:27` | 底层写入，已含 type normalization |
| `PartitionManager.list_all_partitions` | `parquet.py:211` | 读侧入口，可关联 schema 对齐 |
| `StorageDataSource.get_table_data` | `storage.py:~L350` | 读侧耦合点 |
| `CacheTable` | `schemas/base.py:7` | 注册表元数据 |
| `TABLES.register` | `schemas/*.py` | 注册点 |
| `normalize_for_storage` | `store/normalize.py` | 写入前 normalize，已含列路径回填 |
| `normalize_symbol` | `data/normalize.py` | 符号标准化 |

### 9.3 无数据表 adapter 查询表

| 表名 | 已有 adapter | 待实现 | 预计行数 |
|---|---|---|---|
| `call_auction` | akshare `stock_zh_a_tick_tx_js` 含竞价 | adapter 包装 | ~400 万/年 |
| `stock_hot_rank` | akshare `stock_hot_rank_em` | 直接调 | 200 条/天 |
| `stock_news` | akshare `stock_news_em` | 包装 + sentime | 每天几千 |
| `theme_meta` | akshare `fund_etf_theme_em` | 已实现但下载失败 | ~50 条 |
| `theme_stock` | akshare `fund_etf_theme_em` 内联 | 已实现但下载失败 | ~5000 条 |

### 9.4 与现有 CLI 的集成

修复完成后，新增以下 CLI 子命令：

```bash
analysis-v2 data quality            # 运行数据质量扫描（等价于本次调研脚本）
analysis-v2 data quality --table X  # 单表扫描
analysis-v2 data consolidate        # dual-write 合并
analysis-v2 doctor data_cache/      # 扫描已修复后的反模式归零
```

这些与 `cli_commands/` 中已有的 `doctor` 子命令（验证脚本反模式）互补。
`data quality` 将永久化审计能力，避免问题复现。
