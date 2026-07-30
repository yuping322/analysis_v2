# data_download 业务逻辑泄漏审计 — 复审

**初次审计**: 2026-07-30（`data_download_business_leak_audit_20260730.md`，9 项违规）
**复审日期**: 2026-07-30（PR #41 合入后）
**复审结论**: ⚠️ **9 项违规全部未修复**。最近 PR #41 只动了 import 路径（`core.schemas` → `analysis_v2.schemas`）和 adapter bug 修复，**业务逻辑违规一项都没碰**。

---

## 复审结果对照表

| # | 严重度 | 文件 / 行号 | 违规内容 | 当前状态 | 复审证据 |
|---|---|---|---|---|---|
| 1 | 🔴 P0 | `compute_derived_columns.py` 342 行 | PEG/PCF/dv_ratio/dv_ttm 自算 | ❌ 仍在 | L5-16 docstring 描述 PEG/PCF/dv 自算口径；L72-75 SQL 列含 `peg_ratio/pcf_ratio/dv_ratio/dv_ttm` |
| 2 | 🔴 P0 | `compute_index_valuation.py` 395 行 | harmonic mean 指数估值 + validate() | ❌ 仍在 | L177 `harmonic mean (Total MCap / Total Earnings)`；L239 `def validate(`；L314 `--validate` CLI flag |
| 3 | 🟠 P1 | `fetcher.py:1519-1816` ~310 行 | 涨跌停自算 + 交易规则硬编码 | ❌ 仍在 | L1519 `_limit_ratio`；L1524 `创业板 20%`；L1526 `北交所 30%`；L1542 `ST 5%` |
| 4 | 🟠 P1 | `fetcher.py:133-172` ~40 行 | ST 集合加载 | ❌ 仍在 | L1537 `_is_st`；L1540 `_limit_ratio_with_st` |
| 5 | 🟠 P1 | `data_writer.py:231-449` ~220 行 | schema drift 检测/修复 4 函数 | ❌ 仍在 | L231 `detect_schema_drift`；L289 `fix_partition_schema`；L351 `fix_all_schema_drift`；L409 `repair_partition_date_types` |
| 6 | 🟡 P2 | `normalizers.py:130-285` ~150 行 | 派生字段 + 业务枚举映射 + 业务默认值 | ❌ 仍在 | L138 `result["stock_count"] = up + down`；L146 `net_profit_upper = net_profit_lower`；L252 `report_type` 映射；L272 `("institution_code", "TOTAL")` |
| 7 | 🟡 P2 | `consensus_snapshot.py:103-122` | 业务筛选最新年份 | ❌ 仍在 | L109 `forecast.sort_values("year", ascending=False)`；L110 `forecast.iloc[0]` |
| 8 | 🟢 P3 | `downloader.py:14-16, 260-281` | post-sync 自动跑业务计算 | ❌ 仍在 | L14 `from .compute_derived_columns import run as compute_derived_columns`；L268 `Post-processing: computing index valuation`；L273 `compute_index_valuation(start, end)`；L279 `compute_derived_columns()` |
| 9 | 🟢 P3 | `fetcher.py:3340, 3454` ~230 行 | clean/migrate 运维方法 | ❌ 仍在 | L3340 `def clean(self, dry_run=False)`；L3454 `def migrate(self, dry_run=False)` |

---

## 最近相关 PR 实际改了什么

PR #41 (`bb24041a` + `6d00f85a` + `2b078b0c`) 仅修复 **adapter 层 bug** 与 **import 路径**：

| PR | 实际改动 | 是否触及业务违规 |
|---|---|---|
| #41 (db6b7c9) | adapter ts_code/pe_ttm/qfq anchor/retry 覆盖率 | ❌ 否 |
| (bb24041a) | 资金流单位、换手率单位、PCF TTM、财务字段映射、北交所前缀 | ❌ 否（adapter 内） |
| (6d00f85a) | 6 个 tushare/akshare adapter 数据缺陷 | ❌ 否（adapter 内） |
| (2b078b0c) | 6 个 data_download 缺陷（异常分级、daemon 线程、路由表漂移、注册清理） | ⚠️ 边缘触及，但未拆业务 |
| (aedd375e) | schemas 从 core 提到独立 0-依赖层 | ❌ 否（路径迁移） |

`compute_derived_columns.py` 在 PR #41 中**反而加了 117 行**（dcf 单位修复 + 北交所前缀修复），违规规模略增。

---

## 行号变化追踪

| 文件 | 初审行号 | 复审行号 | 备注 |
|---|---|---|---|
| `compute_derived_columns.py` | 283 行 | 342 行 | +59 行（新增 dcf/前缀修复，未拆出） |
| `compute_index_valuation.py` | 395 行 | 395 行 | 未变 |
| `fetcher.py` | 3855 行 | 3867 行 | +12 行（涨跌停 + ST 仍在 L1519-1816） |
| `data_writer.py` | 460 行 | 461 行 | 4 个修复函数仍在 L231-449 |
| `normalizers.py` | 354 行 | 354 行 | 业务字段映射仍在 |
| `consensus_snapshot.py` | 147 行 | 165 行 | +18 行（最新年份筛选仍在 L109-110） |
| `downloader.py` | 296 行 | 300 行 | post-sync 调用仍在 L268-281 |

**总计**：6664 行 vs 初审 6570 行（+94 行），**业务违规占比 19% 升至约 20%**。

---

## 与 AGENTS.md "已知修复" 的对应关系

AGENTS.md 变更历史中提到的 3 项 data 相关修复，**全部是数据质量修复，不是分层违规修复**：

| AGENTS 标注 | 实际改动位置 | 是否消解审计违规 |
|---|---|---|
| Bug 23 (dv_ratio/dv_ttm 补齐) | `scripts/data/backfill_dv_from_daily_basic.py` + `compute_derived_columns.py` 内新增 backfill 逻辑 | ❌ 反而把 dv 自算**更深地嵌入** data_download |
| Bug 29/30 (schema 一致性) | `core/store/manager.py` + `core/store/normalize.py` 读侧防御 | ❌ `data_writer.py` 的 `fix_all_schema_drift` 仍在 |
| Bug 22 (full-scan 评估链) | `scripts/debug/_full_eval_*.py` | ❌ 与 data_download 无关 |

结论：这些**数据质量补丁**和**分层违规清理**是两类问题，前者做完不等于后者解决。AGENTS.md 没有声称修复分层违规，与复审结果一致。

---

## 复审建议

### 短期（低风险，可独立 PR）

1. **拆分 `data_writer.py`**：把 L231-449 的 4 个 schema 修复函数移到 `core/store/schema_drift.py` 或新建 `data_governance/schema_drift.py`，`data_writer.py` 仅留 `write_aligned` / `write_batch` / `extract_partition_value`。
2. **拆分 `fetcher.py` 的 clean/migrate**：L3340 / L3454 两个方法移到 `core/store/maintain.py`，CLI 入口独立（`analysis-v2 data clean` / `analysis-v2 data migrate`）。

### 中期（需评估下游影响）

3. **post-sync hook 解耦**：`downloader.py` 删 L14-16 / L260-281，`data sync daily` 不再自动跑 `compute_derived_columns` / `compute_index_valuation`。改用 hook 注册机制：`core/hooks.py::register_post_sync_hook(name, fn)`，由 `factor_batch` 或 CLI 显式注册。
4. **涨跌停自算移走**：`fetcher.py:1519-1816` 整段移到 `signals/limit_pool.py`，fetcher 仅在 adapter 拿不到时留空分区。

### 长期（结构性）

5. **整文件业务模块移走**：
   - `compute_derived_columns.py` → `factor_batch/post_processors/valuation_derived.py`
   - `compute_index_valuation.py` → `factors/index_valuation.py` + `evaluation/validators/index_valuation.py`
   - `consensus_snapshot.py` 业务筛选（L109-110）移到 `factors/analyst_consensus.py`，下载器只存原始
6. **normalizer 收敛**：派生字段计算（`stock_count`、`net_profit_upper = lower`、`report_type` 映射、"机构汇总"中文常量）移到 factors 或各 adapter 内 `post_process`。

---

## 验证清单

修复后跑下面检查（全部应通过）：

```bash
# 1. data_writer 不再含 schema 修复函数
! grep -qE "^def (fix|repair|detect_schema)" analysis_v2/data_download/data_writer.py

# 2. fetcher 不含交易规则硬编码
! grep -qE "BJ.*30%|创业板.*20%|ST.*5%" analysis_v2/data_download/fetcher.py

# 3. downloader 不再 post-sync 跑业务计算
! grep -qE "compute_derived_columns|compute_index_valuation" analysis_v2/data_download/downloader.py

# 4. compute_derived_columns.py 已移走
! test -f analysis_v2/data_download/compute_derived_columns.py

# 5. normalizers 不含派生计算
! grep -qE 'stock_count = up \+ down|net_profit_upper.*=.*net_profit_lower' analysis_v2/data_download/normalizers.py

# 6. consensus_snapshot 不含业务筛选
! grep -qE "sort_values.*year.*ascending|iloc\[0\]" analysis_v2/data_download/consensus_snapshot.py

# 7. fetcher 不含 clean/migrate 运维方法
! grep -qE "^    def (clean|migrate)\(" analysis_v2/data_download/fetcher.py
```

---

## 关联文档

- `docs/data_download_business_leak_audit_20260730.md` — 初审报告（保留作为基线）
- `AGENTS.md` — 架构分层原则与已知修复
- `docs/data_quality_remediation_plan.md` — 数据质量修复（与本审计互补，不冲突）
- `docs/bug_summary_20260728.md` — Bug 29/30 schema 一致性
