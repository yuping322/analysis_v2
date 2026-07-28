# 因子缓存中毒事件：事后分析报告

**日期**：2026-07-27  
**发现者**：趋势评估脚本 (`scripts/debug/_full_eval_v5.py`) 发现 `emac_60` 等因子在新日期异常 NaN  
**严重等级**：P0 — 44% 日期 × 14 核心文件组受损，影响 2026-01 ~ 2026-07 全量因子质量  

---

## 1. 事件概述

2026-07-25 趋势评估脚本扫描发现 `emac_60`（及大量其他因子）在 2026-06-01 日期文件里仅 88/5543 非空，怀疑因子缓存被薄文件覆盖（"中毒"）。全量扫描验证：2026 全年 328 个日期 × ~40 个文件组中，**44% 的日期-文件组合列数/行数严重退化**，部分日期文件从正常 ~122 列骤降到 ~6 列（90%+ 列丢失）。

根本原因：`scripts/data/compute_factors_june.py` 的 `write_factor_file()` 使用 `pd.concat + drop_duplicates(keep='last')` 合并新旧文件。当新 df 来自小宇宙运行（部分 symbol），concat 后 drop_duplicates 仅保留新行，**将旧行中不存在于新 df 的列全冲成 NaN**，导致薄文件覆盖全量文件。

---

## 2. 时间线

| 时间 | 事件 |
|------|------|
| 2026-07-04 | `compute_factors_june.py` 为 6 月缺失日期写因子，使用 concat+dedup 合并逻辑 |
| 2026-07-05~07 | 6 月/7 月趋势评估期，`_filter_existing_factors` 检测到异常 NaN 率但误判为"已计算"（全 NaN 列才算，稀疏列不算） |
| 2026-07-22 | `stock_daily` 三复权修复落地，factor_cache 读侧去重生效 |
| 2026-07-25 | 趋势脚本发现 emac_60 异常，启动全面扫描 → 确认中毒 |
| 2026-07-25 | 开始修复：备份 → 代码修复 → 重算 → OOM（2次）→ 诊断根因 → 根因修复 → 重启重算（进行中） |

---

## 3. 影响矩阵

### 3.1 受损组排序（按日期×文件组数量）

| 排名 | 文件组 | 受损日期数 | 说明 |
|:---:|--------|:---------:|------|
| 1 | `factors_technical` | 14 | 核心组，emac_60 等指标丢失 |
| 2 | `factors_financial` | 12 | 基本面因子 |
| 3 | `factors_cross_sectional` | 12 | 跨截面因子 |
| 4 | `factors_sentiment` | 11 | 情绪因子 |
| 5 | `factors_momentum` | 10 | 动量因子 |
| 6 | `factors_volume` | 9 | 量能因子 |
| 7 | `factors_volatility` | 8 | 波动率因子 |
| 8 | `factors_risk_factors` | 7 | 风险因子 |
| 9 | `factors_macro` | 6 | 宏观因子 |
| 10 | `factors_gs_quant` | 5 | GS 量化因子 |
| 11 | `factors_raw`/`_raw_daily` | 4 | 原始滞后期因子 |
| 12 | `factors_alpha` | 3 | Alpha 因子 |
| 13 | `factors_valuation` | 2 | 估值因子 |
| 14 | `factors_production` | 1 | 生产因子 |

**总计**：~779 个受损日期-文件组合（共 ~430 个独立单元格评估）

### 3.2 H1/H2 分布

| 区间 | 占比 | 说明 |
|------|:----:|------|
| H1 (2026-01-05 ~ 2026-03-31) | 23% | 早期部分受损 |
| H2 (2026-04-01 ~ 2026-07-24) | 77% | 主要受损区间 |

### 3.3 典型受损样例

```
2026-06-01 factors_technical.parquet:
  - 受损前: ~86 cols × 5543 rows (12 non-NaN rows)
  - 受损后: ~86 cols (emac_60 仅 88/5543 non-NaN ≈ 1.6%)
```

---

## 4. 根因分析（四层）

### 4.1 直接原因：concat+dedup 合并逻辑

`compute_factors_june.py:358-369` 的 `write_factor_file()`：

```python
# 旧版（错误）
existing = pd.read_parquet(fn)
merged = pd.concat([existing, df], ignore_index=True)
merged = merged.drop_duplicates(subset=["date", "symbol"], keep="last")
merged.to_parquet(fn, index=False)
```

当 `df` 只包含部分 symbol（如小宇宙运行的 500 symbol），concat 后 `drop_duplicates` 仅保留新行的 symbol → **旧行中只有 date/symbol 列被保留，其他 80+ 列全 NaN**。

### 4.2 防护缺失：过滤逻辑只看全 NaN

`_phase_write.py:_get_existing_cols` 的 `_detect_nan_columns` 仅检测全 NaN 列。稀疏列（如 emac_60 剩 1.6% 非空）不被视为"未计算"，导致后续运行跳过重算，使中毒状态持续。

### 4.3 写入侧缺少行数护栏

`_write_factors_merge` 在目标文件不存在时，直接写入任何大小的 df。小宇宙运行（~500 行）直写会让该日期文件看起来"完整"，后续运行把它当全量数据跳过。

### 4.4 根因：session_cache 记忆放大

即使修复写入逻辑，运行时内存 OOM 是另一个独立根因：
- `SessionDataSource` 在 `_validate_config` **之前**构建，获得未过滤的 11047 symbol 列表（含 5536 无效/退市）
- `_preload_daily` + `_load_daily_fallback` 缓存 **全部 3 个复权变体** (none/qfq/hfq)，hfq 无用但占 1/3 内存
- 5536 无效 symbol 在 lazy-load 中永远"未缓存"（空 DataFrame 占位），每次 reload 风暴都重新纳入 `uncached` 名单
- 累计效果：11047 × 3 variant × 2× reload storm → 远超 128GB 物理内存 → macOS OOM kill

---

## 5. 修复方案

### Phase 0：代码防护（已完成）

| # | 修复 | 位置 | 效果 |
|---|------|------|------|
| 0.1 | `write_factor_file()` 改用 `outer merge(on=[date,symbol])` 替代 concat+dedup | `scripts/data/compute_factors_june.py:350-380` | 从源头消除中毒路径 |
| 0.2 | `_detect_sparse_columns` 新增：非空率 < 30% 的列视为"未计算" | `factor_batch/_audit.py` + `_phase_write.py` | 后续运行自动重算稀疏中毒列 |
| 0.3 | `_write_factors_merge` 小宇宙护栏：新文件行数 < 1000 时重定向到 `_partial_<ts>.parquet` | `factor_batch/_phase_write.py:465-478` | 防止小宇宙直写污染主缓存 |

### Phase 1：备份（已完成）

779 个受损文件移至 `data_cache/tmp/factor_repair_backup_20260725/`（375MB），含 MANIFEST.txt 清单。备份仅 move（rename），零额外空间。

### Phase 2：重算（进行中）

使用 `factor-batch --force` 重算受损日期窗口（2026-01-05 ~ 2026-07-24）。按组分批：

| 批次 | 类别 | 状态 |
|------|------|------|
| P1 | technical, candlestick, momentum, volatility, volume | 进行中（2026-07-27 09:26 启动） |
| P2 | sentiment, signal, news, events, northbound, risk_factors, macro, gs_quant | 待 P1 完成 |
| P3 | financial, quality, growth, guosheng, valuation, barra | 待 P1 完成（另一 session 的 valuation 04-01~07-21 已部分覆盖） |
| P4 | alpha (qlib, alpha101, alpha191, champion) | 最后执行（计算量大） |

### Phase 4：长效机制（已完成）

| # | 修复 | 效果 |
|---|------|------|
| 4.1 | doctor 新增 2 条规则：`to_parquet into factor cache` + `concat+drop_duplicates(merge on date+symbol)` | CI gate 拦截反模式 |
| 4.2 | `_write_factor_result` 写入 audit log (`factor_write` 事件) | 全量写入可追溯 |

### 根因修复（OOM 预防）

| # | 修复 | 效果 |
|---|------|------|
| R1 | `cli.py` 在 SessionDataSource 构建前过滤无效 symbol | universe 11047→5511 (~2× 内存) |
| R2 | `session_cache.py` lazy-load/preload 跳过 hfq 变体 | 复权变体 3→2 (省 ~1/3) |
| R3 | `session_cache.py` _preload_index_daily 增加 symbol/date 列缺失护栏 | 防止 DuckDB 读取失败时 KeyError crash |

---

## 6. 当前修复状态

### 已修复文件

| 日期 | 文件 | 列数 | 行数 | 修复时间 |
|------|------|------:|------:|---------|
| 2026-01-05 | factors_technical.parquet | 122 | 5773 | 07-27 09:37 |
| 2026-01-15 | factors_technical.parquet | 122 | 5773 | 07-27 09:37 |
| 2026-01-30 | factors_technical.parquet | 122 | 5773 | 07-27 09:41 |
| 2026-05-20 | factors_technical.parquet | 122 | 5779 | 07-22 14:50 (旧) |
| 2026-05-20 | factors_technical.parquet | 122 | 5773 | 07-26 14:50 (新) |

### 尚未修复（等待重算完成）

2026-02-15 ~ 2026-07-24 的大部分日期文件仍缺失（factor-batch P1 v2 运行中，被多次 OOM kill 中断）。其他受损文件组（financial/valuation/alpha 等）尚未启动重算。

---

## 7. 关键教训

1. **写入侧 merge 必须用 outer merge on key，绝不能用 concat+dedup**：concat+drop_duplicates 在部分新数据场景下会将旧数据的非 key 列冲为 NaN。
2. **稀疏列 ≠ 全 NaN 列**：过滤"已计算"状态时，非空率 < 30% 的列也应视为未计算，否则中毒列永远不被重算。
3. **session_cache 的 universe 必须在验证后过滤**：在 `_validate_config` 之前构建 SessionDataSource 会将 5536 个无效 symbol 全部加载进缓存，浪费 50% 内存。
4. **三复权变体不能全缓存**：hfq 变体无实际用途（cross-sectional 因子从不使用），但占 1/3 session 内存。应只缓存 qfq + none。
5. **并发写同一 output_dir 风险**：两台机器/session 同时跑 factor-batch 到同一目录会触发 OOM（叠加 SessionDataSource 内存）。使用 `--output-dir` 隔离或串行执行。
6. **备份必须先于修复**：375MB 的 move 备份花了 0 秒，但若直接修复后数据出错，没有回滚路径。

---

## 8. 后续行动

| 优先级 | 行动 | 状态 |
|:------:|------|------|
| P0 | 等 P1 factor-batch 重算完成（技术/动量/波动率/量能/蜡烛图） | 进行中 |
| P0 | 重算 financial/valuation/alpha 组 | 待 P1 完成 |
| P1 | 跑趋势评估脚本验证 emac_60 恢复 | 待重算完成 |
| P1 | 全量重新扫描确认无中毒列残留 | 待重算完成 |
| P2 | 考虑 `stock_daily` 三复权写入侧修复（写入时只写单变体） | 设计阶段 |
| P2 | 评估 `data sync daily` 运行中并发读取导致 DuckDB 读取空的防护 | 设计阶段 |
| P3 | 为 factor-batch CLI 增加 `--output-dir` 文档化支持 | 已有参数，需文档 |

---

## 9. 引用

- 诊断扫描输出：`/tmp/group_scan_2026.csv`, `/tmp/damage_summary.csv`, `/tmp/emac60_check.csv`
- 备份清单：`data_cache/tmp/factor_repair_backup_20260725/MANIFEST.txt`
- 修复代码：`factor_batch/_audit.py`（_detect_sparse_columns）, `factor_batch/_phase_write.py`（merge 逻辑 + 小宇宙护栏）, `cli_commands/doctor.py`（2 条新规则）, `scripts/data/compute_factors_june.py`（merge 修复）
- OOM 根因修复：`factor_batch/cli.py`（pre-filter symbols）, `data/session_cache.py`（skip hfq + 列缺失护栏）
