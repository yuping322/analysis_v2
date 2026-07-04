# Scripts/data 补数据脚本根因分析

## 概览

`scripts/data/` 下有 **72+ 个补数据脚本**。这些脚本的存在说明系统存在系统性漏洞，每次数据出问题都需要写一个新脚本来"救火"。

## 根因分类（10 类）

### 1. 管线覆盖不全（**核心问题**）

**发现有 26/51 个表不在自动数据同步管线中（占 51%）**

不在管线的关键表：
| 表 | 多少分区 | 说明 |
|---|---|---|
| `adj_factor` | 3276 | ✅ 今天更新 | 
| `daily_basic` | 2052 | ✅ 今天更新 |
| `stk_limit_price` | 3275 | ✅ 今天更新 |
| `money_flow` | 1571 | ✅ 今天更新 |
| `margin_trading` | 281 | ✅ 今天更新 |
| `north_holdings` | 2043 | ✅ 今天更新 |
| `north_money` | 2718 | ✅ 今天更新 |
| `bond_yield` | 9290 | ✅ 今天更新 |
| `macro_indicator` | 8106 | ❌ 2026-05-08 过期 |
| `convert_bond_hist` | 4805 | ❌ 2015 年过期 |

这些表每天在更新，但不是通过 `analysis-v2 data sync` 管线，而是通过定时脚本或手动运行。如果某天脚本没跑，数据就断了。

**后续还会出现：** 是的。每次新加一个表类型，但没有加到管线计划中，就需要写一个新脚本。

### 2. 脚本绕过 StoreManager（**加剧问题**）

几乎所有 fix 脚本都直接用 `pd.to_parquet()` 或 `Path.write_bytes()`，而不是走 `StoreManager.write()` / `write_atomic_parquet()`。

后果：
- **无 `normalize_for_storage()`** → symbol 格式不统一（`000001.SZ` vs `000001.XSHE` vs `SZ000001`）
- **无 `write_atomic_parquet()`** → 不处理 `large_string→string`、`null→string`
- **无 schema 一致性** → 不同分区的 parquet schema 不一样
- **无主键去重** → 同一分区内有重复行

**当前代码还存在吗：** `write_atomic_parquet()` 修复了写入侧，但旧 fix 脚本仍在用旧方式写。如果未来再跑这些脚本，问题会重现。

**后续还会出现：** 任何新加的 fix 脚本如果没走 StoreManager，就会引入同样的 schema 漂移问题。

### 3. 写入后无验证（**最危险的缺失**）

数据管线在写入后从不验证：
- API 返回 0 行 → 写入 0 行分区 → 无声失败
- 部分 symbol 缺失 → 不检测
- 重复行 → 不检测
- 写入文件损坏 → 不检测

### 4. 历史 schema 漂移

| 漂移类型 | 影响范围 | 当前是否致命 |
|---|---|---|
| `large_string` vs `string` | fund_nav, index_daily, index_valuation, index_weight, limit_down_pool（旧分区） | **不致命** — DuckDB `union_by_name=true` 自动处理 |
| 缺少 `date` 列 | stock_daily 2013-03+（3000+ 分区） | **不致命** — DuckDB `hive_partitioning=true` 从目录名获取 |
| `_source:null` | stock_daily 1 个分区 | 不影响读取 |
| `date_1:null` 多余列 | stock_daily 少量 2013-02 分区 | legacy，不影响 |

`write_atomic_parquet()` 中的修复（commit `adbfbdd8`）可以防止新写入出现问题。**现有数据**中的 `large_string` 不会导致 DuckDB 读取错误。

### 5. 数据源 API 变化

Tushare Pro API：
- `pro.moneyflow()` (旧) vs `pro.moneyflow_hsgt()` (新) — endpoint 变了
- 列名变化：`pct_chg` vs `change_pct`
- 限速：200 calls/min（basic 套餐），回补巨量数据需要数小时

### 6. 多版本 fix 脚本

```
fix_all_data_v3.py     # 最新版（908 行，4 个阶段）
fix_all_data.py        # 旧版 1
fix_all_data_comprehensive.py  # 旧版 2
fix_remaining_issues.py  # 更多增量修复
fix_remaining_schema_issues.py  # 等等
```

每个新版本"修复更多"，但旧版本没有删除。新问题 → 新脚本 → 数量膨胀。

**当前还存在吗：** 是，旧脚本仍在仓库里，可能再次使用。

### 7. schema 变更未自动回填

当 `schema.py` 添加新列时（例如后来添加了 `_source`），旧分区没有这些列，需要通过 `StoreManager.ensure_schema()` 手动修复。

### 8. 垃圾数据

`stock_minute` — 43 个分区，127 行，`time` 值全部为 `"nan"` 或 `"__NULL__"`（字符串形式，非真实数据）。

### 9. 多数据源冲突

- Tushare 使用 `ts_code`
- akshare 使用不同的列名和 symbol 格式
- 中文列名（来自 akshare 的列名需要映射到英文）
- 数值单位不统一（元 vs 万元，手 vs 股）

### 10. 并发写入残留

`part_*.parquet` 文件（旧版双写 bug 产生的残余文件），`StoreManager.write()` 中的清理逻辑可以处理。

## 当前哪些是真的 BUG vs 哪些已修复

### 已修复（不会被再次引入）

| Bug | 修复提交 | 证明 |
|---|---|---|
| `large_string` 写入 | `adbfbdd8` — `write_atomic_parquet()` 会在写入时转为 `string` | 不会再创建新的 `large_string` 分区 |
| `null` 类型写入 | `adbfbdd8` — `write_atomic_parquet()` 处理 `null→string` | schema 要求的 string 列不会再变成 null |
| symbol 格式混乱 | `normalize_for_storage()` 中的 `_FIELD_ALIASES` | 所有写入路径都会标准化 |
| 日期类型混乱 | `write_atomic_parquet()` 中的 `timestamp→date32` 转换 | 所有写入路径都会统一日期类型 |
| 旧 `part_*.parquet` 残留 | `StoreManager.write()` 中的清理逻辑 | 新写入会清理旧文件 |
| DuckDB 跨分区崩溃 | `duckdb.py` 中的 `union_by_name=true, hive_partitioning=true` | 即使是混合 schema 也可安全读取 |

### 仍然存在的问题

| 问题 | 严重程度 | 说明 |
|---|---|---|
| 无效的 no-op 分区 | **中** | `stock_minute` 43 个垃圾分区 |
| 过期表 | **低** | 12 个表最后更新 > 30 天前（大多是宏观数据） |
| 未经 StoreManager 的 fix 脚本 | **高** | 如果再次运行旧脚本，会引入已修复的 bug |
| 写入后无验证 | **高** | 数据间隙无声出现 |

### 后续可能会出现什么

1. **新数据字段 → 管线不覆盖** → 另一个 fix 脚本。例如如果添加新的情感数据表，它不会有管线计划
2. **Tushare API 变化** → 数据无声失败 → 另一个 fix 脚本
3. **Schema 变化** → 列被添加到 `schema.py` → 旧分区没有该列 → 手动回填
4. **定时脚本意外停止** → 每日管线 OK（5 个核心表），但其余 26 个表会过期

## 系统里缺少什么

按优先级排序：

### P0 — 缺少的东西
- **`StoreManager` 中的写入后验证**：每次 `write()` / `upsert_write()` 后，检查写入行数，与预期行数进行比较
- **`analysis-v2 data validate`** CLI：检查所有表是否有缺失日期、零行分区、schema 漂移

### P1 — 应该由 fix 脚本做但缺少的东西  
- **数据新鲜度监控**：夜跑后的检查（哪个表今天没更新）
- **自动数据间隙回填**：检测 + 回填缺失日期的一键 CLI 命令

### P2 — 架构上应该修复的东西
- **所有 26 个不在管线的表**，分类（P0-核心/P1-重要/P2-次要），逐步添加到管线
- **健康检查端点的清理包装**：`analysis-v2 data health`

## 建议的修复方案

### 第一阶段：写入后验证（P0 关键）

在 `StoreManager` 中添加验证钩子，创建 `analysis-v2 data validate` 命令：

```bash
# 验证所有表
analysis-v2 data validate

# 仅验证特定表
analysis-v2 data validate --table stock_daily

# 验证 + 自动修复
analysis-v2 data validate --fix
```

**写入时验证的内容：**
1. 写入文件存在且 > 0 字节
2. 各分区间的 schema 一致性（column names + types）
3. 与预期行数相比的完整度（api call 返回了 X 行，实际写入了 Y 行）

### 第二阶段：修复现有问题（P1）

创建一个一次性修复脚本，使用 StoreManager 修复：

1. **清除 `stock_minute` 垃圾**（43 个分区，127 行伪造数据）
2. **修复所有表中的 `large_string`**（使用 `write_atomic_parquet()`）
3. **修复 `_source:null` 和 `date_1:null`** 残留问题
4. **评估 `convert_bond_hist`**（确定是历史死表还是需要恢复）
5. **验证所有 12 个过期表**的 freshness

### 第三阶段：管线扩展（P2）

将 26 个不在管线的表添加到管线计划中，根据使用频率分组：

**P0-核心（立即添加）：** daily_basic, stk_limit_price, adj_factor, money_flow, margin_trading, north_money, north_holdings

**P1-重要（下次迭代中添加）：** bond_yield, block_trade, limit_data, dragon_tiger, market_spot, industry_daily

**P2-次要（按需添加）：** macro_indicator, index_daily_basic, index_monthly, index_weekly, stock_monthly, stock_weekly, news_sentiment_daily, eco_calendar

### 第四阶段：预防性措施（P2）

1. **添加健康检查命令** → `analysis-v2 data health`
2. **添加自动数据间隙回填** → `analysis-v2 data gaps --backfill`
3. **清理旧版 fix 脚本**（确定哪些可以安全删除）

## 关于存在多少个"真正"的 bug

**当前代码中没有严重 bug。** 最大的问题已经通过 `adbfbdd8` 在写入侧修复，DuckDB 引擎通过 `union_by_name=true` 和 `hive_partitioning=true` 在读取侧具有健壮的 schema 处理能力。

剩下的问题主要是：

1. **运维层面的** — 数据管线不覆盖足够多的表；一些表会过期
2. **流程层面的** — 修复脚本存放在仓库中但绕过 StoreManager，制造问题
3. **可观测性层面的** — 没有写入后验证，无声故障不会及时发现

**这不是一个"代码有 bug"的问题。而是一个"系统不自我监控"的问题。**
