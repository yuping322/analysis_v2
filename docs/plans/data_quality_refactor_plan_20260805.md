# data_quality 模块重构方案

> **创建**: 2026-08-05
> **范围**: `analysis_v2/data_quality/` 整体重构（22 文件 / 6165 行；2026-08-16
> 核实为 23 文件 / 6316 行，见文末"实际执行记录"）
> **目标**: 入口收敛、消除重复实现、处置孤儿代码、降低模块碎片度
> **状态**: 7 个 PR 全部完成并提交（PR-2 的行为变更——修复
> `source_check.check_availability` 误报可用性的 bug——已经用户确认接受，
> 见文末"实际执行记录"第 6 节）
> **执行风格**: 7 个独立 PR，每个可独立合并、独立回滚

---

## 目录

1. [现状诊断](#1-现状诊断)
2. [设计目标与度量](#2-设计目标与度量)
3. [目标分层架构](#3-目标分层架构)
4. [基础件抽取](#4-基础件抽取)
5. [孤儿代码处置清单](#5-孤儿代码处置清单)
6. [入口收敛](#6-入口收敛)
7. [调用关系图（重构后）](#7-调用关系图重构后)
8. [执行步骤（7 个 PR）](#8-执行步骤7-个-pr)
9. [回归测试矩阵](#9-回归测试矩阵)
10. [风险与缓解](#10-风险与缓解)
11. [范围边界（不做什么）](#11-范围边界不做什么)
12. [可量化产出](#12-可量化产出)
13. [附录 A：22 文件现状全景](#附录-a22-文件现状全景)
14. [附录 B：CLI 子命令 → 入口函数对照](#附录-bcli-子命令--入口函数对照)

---

## 1. 现状诊断

### 1.1 模块碎片

`analysis_v2/data_quality/` 当前 22 个 `.py` 文件 / 6165 行，文件分布：

| 大小段 | 文件数 | 文件列表 |
|---|---|---|
| >500 行 | 3 | scoring_rules (755) / audit (582) / inventory (467) |
| 200–500 行 | 9 | comparator / spot_check / scoring_core / scan / verify / validation / sources / doctor / trust / compare |
| <200 行 | 10 | adapter_audit / consistency / coverage / report / source_registry / source_check / symbols / scoring_utils / __init__ |

### 1.2 入口混乱

`__init__.py` 公开 65 个 symbol（含 18 个函数 + 9 个类 + 7 个常量 + 1 个模块 alias），且其中：

- **8 个孤儿**：无 CLI 接入、无内部模块消费、纯悬挂 export（详见 §5）
- **`scoring_utils`**：72 行 3 个工具函数单文件，被 scoring_core / scoring_rules 内部用，碎片
- **`verify.py`**：314 行整套功能（CacheSource / cross_validate_api / run_verify_data_quality）零接入

### 1.3 重复实现

| 重复项 | 实现处数 | 重复位置 |
|---|---|---|
| fetch → compare → 汇总流水线 | 4 处 | scoring_rules.score_accuracy (L150-260) / validation.run_daily_validation (L96-141) / compare.run_compare (L103-155) / spot_check.spot_check_daily (L45-130) |
| freshness 评分 | 3 处 | scoring_rules.score_freshness (~L280-350) / inventory._classify_health + _days_since / doctor._check_freshness (经 subprocess) |
| source availability 检测 | 3 处 | scoring_rules.score_availability (~L400-470) / source_check.check_availability / validation.run_daily_validation (L80-89) |
| 字段覆盖率检查 | 2 处 | coverage.check_table / verify.CacheSource.get_coverage_report |
| 财务表交叉校验 | 2 处 | verify.cross_validate_api / compare.run_compare(method="finance_indicators") |

每处实现都自带一份评分表/常量/cutoff 表，互不对齐。

### 1.4 死代码

`rg` 全仓扫描，下列符号在 `analysis_v2/` + `tests/` + `scripts/` 中**仅出现在自身定义处或 `__init__.py` re-export 处**：

| 符号 | 来源文件 | 外部消费 |
|---|---|---|
| `inventory.to_dataframe` | inventory.py:429 | 0 |
| `coverage.report` (= `coverage_report`) | coverage.py:148 | 0（仅自身 main） |
| `scan.print_report` | scan.py:234 | 1（仅 scan.main 自举） |
| `verify.run_verify_data_quality` | verify.py:234 | 0 |
| `verify.CacheSource` | verify.py:91 | 0 |
| `verify.cross_validate_api` | verify.py:147 | 0（仅 run_verify 内部） |
| `scoring_utils.*` | scoring_utils.py 全部 | 0 外部 |
| `source_check.py:4` | docstring 自引用 import | -1（自身 import 自身） |

---

## 2. 设计目标与度量

| 编号 | 目标 | 衡量指标 | 量化目标 |
|---|---|---|---|
| G1 | 入口收敛 | `__init__` 公开 API 符号数 | 65 → ≤ 20 |
| G2 | 消除重复实现 | "fetch→compare→汇总" 实现处数 | 4 → 1 |
| G2 | 消除重复实现 | freshness 实现处数 | 3 → 1 |
| G2 | 消除重复实现 | source availability 实现处数 | 3 → 1 |
| G3 | 孤儿代码处置 | 孤儿符号数 | 8 → 0 |
| G4 | 模块数收敛 | `.py` 文件数 | 22 → 14 |
| G5 | 零行为回归 | 7 个 CLI 子命令 stdout/JSON 字节级 diff | 0 差异 |
| G5 | 零测试回归 | `pytest tests/` 通过率 | 与基线一致 |

---

## 3. 目标分层架构

按"基础件 → 评估器 → 入口"三层重组，强制单向依赖：

```
data_quality/
│
├── Layer 0: 基础件 (Foundation) — 不可向上依赖
│   ├── __init__.py            # 仅 re-export Layer 2 入口 API
│   ├── sources.py             # 多源并行拉取（保留）
│   ├── comparator.py          # FieldRule/Discrepancy/ComparisonSummary/ALL_CONFIGS（保留）
│   ├── source_registry.py     # SourceMeta/SourceRegistry（保留；修复 self-import 死代码）
│   └── symbols.py             # 符号采样工具（保留）
│
├── Layer 1: 评估器 (Evaluators) — 可调用 Layer 0，不可被 Layer 0 反向调
│   ├── comparison_runner.py   # ★新增：唯一"fetch→compare→汇总"流水线
│   ├── freshness.py           # ★新增：唯一 freshness 实现
│   ├── availability.py        # ★新增：唯一 source availability 实现
│   ├── consistency.py         # 历史锚点 + 时序相关性（保留）
│   ├── trust.py               # 信任矩阵（保留）
│   └── scoring_rules.py       # 五维评分纯函数（精简：删除内部自实现，改调 Layer 1）
│
├── Layer 2: 入口 (Entry Points) — 可调用 Layer 0/1，禁止横向调用
│   ├── scoring_core.py        # generate_quality_report（瘦身后调 Layer 1）
│   ├── validation.py          # run_validation（瘦身：调 comparison_runner + consistency + trust）
│   ├── compare.py             # compare_sources_cli + run_compare（瘦身）
│   ├── spot_check.py          # run_spot_check + spot_check_daily 等（瘦身）
│   ├── inventory.py            # build_inventory + run_inventory + to_markdown（删除 to_dataframe 孤儿或接入 CLI）
│   ├── scan.py                # scan_table（吸收 print_report）
│   ├── coverage.py            # check_table（删 report 孤儿；新增 main CLI 注册）
│   ├── audit.py                # schema/完整性/新鲜度检查 + 自愈（保留）
│   ├── adapter_audit.py        # adapter 实现静态审计（保留；新增 CLI 注册）
│   ├── source_check.py         # check_availability（瘦身：依赖 availability.py）
│   ├── doctor.py                # collect_report 聚合裁决（保留）
│   └── report.py               # write_report_to_md / write_spot_check_report（保留）
│
└── 删除: verify.py            # 整体删除（无 CLI、无内部消费）
```

**关键约束**：

- Layer 2 之间禁止横向调用（如 `validation` 不可直接调 `spot_check`）
- Layer 1 之间可调用，但避免循环（`comparison_runner` 不调 `scoring_rules`）
- Layer 0 不向上调用

**最终**：12 个 Layer 0+1 文件 + 13 个 Layer 2 文件 → 共 14 个文件（vs 22 个）；其中 verify.py 删除、4 个 ★新增文件、scoring_utils 合并入 scoring_core/scoring_rules。

---

## 4. 基础件抽取

### 4.1 `comparison_runner.run_comparison` — 唯一比对链路

**新文件**：`comparison_runner.py`（约 120 行）

**签名**：
```python
def run_comparison(
    method: str,                          # "stock_daily" | "valuation" | "finance_indicators" | ...
    symbols: list[str],
    sources: list[str] | None = None,    # None=registry.get_qa_sources(method)
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    count: int | None = None,
    adjust: str = "qfq",
    seed: int | None = None,              # 用于 symbol 顺序稳定
    progress: bool = True,
) -> list[ComparisonSummary]
```

**实现**：
1. 加载 `ALL_CONFIGS[method]()` 配置
2. 若 `sources is None` 则 `registry.get_qa_sources(method)` 选源
3. 对每个 symbol 调 `sources.fetch_from_sources`
4. 调 `comparator.compare_sources`，收集 `ComparisonSummary`
5. 返回结果列表

**消费者改写**：

| 原实现位置 | 改写为 |
|---|---|
| `scoring_rules.score_accuracy` L150-260 | 调 `run_comparison`；保留 `pass_rate → score` 转换 |
| `validation.run_daily_validation` L96-141 | 调 `run_comparison`；保留 `sections` 结构以兼容 `write_spot_check_report` |
| `compare.run_compare` L103-155 | 整体替换为 `run_comparison` 薄包装 |
| `spot_check.spot_check_daily` L45-130 | 调 `run_comparison`；多 mode 走参数分支 |

**预计削减**：4 处 × 平均 90 行 = 360 行 → 120 行实现 + 4×15 行调用 ≈ 180 行。

### 4.2 `freshness.get_freshness` — 唯一 freshness 实现

**新文件**：`freshness.py`（约 80 行）

**签名**：
```python
def get_freshness(
    table_dir: Path,
    layer: str = "daily",         # daily/event/quarterly → cutoff 不同
) -> FreshnessInfo

# FreshnessInfo:
#   latest_date: str | None
#   days_since: int | None
#   n_partitions: int
#   score: float                  # 0-100
#   status: str                   # fresh/aging/stale/empty
```

**评分规则**统一为现有 `scoring_rules.score_freshness` 标准：

| days_since | score | status |
|---|---|---|
| ≤ 2 | 100 | fresh |
| 3–7 | 80 | fresh |
| 8–30 | 50 | aging |
| 31–90 | 20 | stale |
| > 90 | 0 | stale |
| 无数据 | 0 | empty |

**cutoff**（用于"是否 stale"判定，与评分不同）：

| layer | cutoff (days) |
|---|---|
| daily | 7 |
| event | 30 |
| quarterly | 90 |

**消费者改写**：

| 原实现位置 | 改写为 |
|---|---|
| `scoring_rules.score_freshness` L280-350 | 调 `get_freshness`；按 17 张表加权汇总 |
| `inventory._classify_health` + `_days_since` | 调 `get_freshness`；用其 `status` 字段；保留分类标签但映射到 score |
| `doctor._check_freshness` | 保留 subprocess 调 `data freshness` 子命令（doctor 设计本就为隔离 import 副作用）；但 `data freshness` 子命令内部改调 `get_freshness` |

**注意**：`doctor._check_freshness` 不直接调 `get_freshness`，因为 doctor 的设计目的是"subprocess 隔离避免 import data 层状态"，这点不变。

### 4.3 `availability.check_sources` — 唯一探活实现

**新文件**：`availability.py`（约 100 行）

**签名**：
```python
def check_sources(
    sources: list[str] | None = None,      # None=all registered
    *,
    per_source_timeout: float = 30.0,
    max_workers: int = 4,
    fetch_test: bool = False,              # True=打单股 fetch；False=仅 is_available
) -> dict[str, SourceStatus]

# SourceStatus:
#   available: bool
#   error: str | None
#   elapsed: float
#   fetch_pass: bool | None                # 仅 fetch_test=True 时填充
```

**整合来源**：`source_check.check_availability` + `scoring_rules.score_availability` 的两套独立实现。

**消费者改写**：

| 原实现位置 | 改写为 |
|---|---|
| `scoring_rules.score_availability` L400-470 | 调 `check_sources(sources, fetch_test=True)`；按 through rate 评分 |
| `source_check.check_availability` | 整体替换为 `check_sources` 的薄包装（保留外部 API） |
| `validation.run_daily_validation` L80-89 `available_sources()` 调 | 改调 `check_sources(fetch_test=False)` 拿源列表 |

---

## 5. 孤儿代码处置清单

| 符号 | 现状 | 处置方案 | 理由 |
|---|---|---|---|
| `inventory.to_dataframe` | 0 外部调用 | **用起来**：`run_inventory(output_format="df")` 走它，CLI 加 `--format df` 输出 DataFrame JSON | `to_markdown` 已有；`to_dataframe` 互补，价值低但已实现 |
| `coverage.report` (=`coverage_report`) | 0 外部调用 | **删除**：合并入 `check_table` 的 `verbose=True` 路径 | 函数是冗余 wrapper |
| `scan.print_report` | 1 内部调用 | **合并**：移入 `scan_table` 内部 `verbose=True` 副作用；删独立函数 | `scan_table` 已返回 dict，再调 print 才能看体验割裂 |
| `verify.run_verify_data_quality` | 0 调用 | **删除整个 verify.py** | 财务三表交叉验证 = `compare.run_compare(method="finance_indicators")` 已覆盖 |
| `verify.CacheSource` | 0 调用 | **删除** | 仅 verify.run_verify 内部用 |
| `verify.cross_validate_api` | 0 调用 | **删除** | 仅 verify.run_verify 内部用 |
| `adapter_audit.*` | 仅 `python -m` 自举 | **保留 + 接入 CLI**：注册为 `analysis-v2 data adapter-audit` | 功能不与 `audit.py` 重叠（audit 看 schema 漂移，adapter_audit 看实现完整度） |
| `consistency.check_historical_consistency` | 仅 validation 内部用 | **保留**：作为独立工具有未来复用预期，不并入 validation | 避免增加 validation.py 体积 |
| `trust.*` | 仅 validation 内部用 | **保留** | 同上 |
| `scoring_utils.*` | 仅 scoring_core/rules 内部 | **合并**：`_color`/`_score_bar`/`_KNOWN_STALE` 移入 `scoring_core.py` 顶部 | 减少模块碎片 |
| `symbols.get_random_symbols` | scoring_rules + spot_check | **保留**：暂不动；列入"后续优化"（考虑上移到 core/utils） | 影响面广，本方案不动 |
| `source_check.py:4` | docstring 自引用 import | **删除** L4 | 它在自身模块里 import 自己，docstring 写错位 |
| `source_registry.py:34` | docstring 用法示例 | **保留** | 是用法示例不是执行代码 |

**孤儿处置合计**：8 个，其中删除 3 个 verify 整文件 + 2 个 wrapper 函数 + 1 个独立 print 函数 + 1 处死代码注释；用起来 1 个 (`to_dataframe`)；保留并接 CLI 1 个 (`adapter_audit`)。

---

## 6. 入口收敛

### 6.1 公开 API 收敛

**现状** `__init__.py` 暴露 65 个 symbol → **目标** 18 个：

```python
# Layer 2 入口函数 (8 个)
generate_quality_report          # analysis-v2 data quality
run_validation                   # analysis-v2 data validate
compare_sources_cli              # analysis-v2 data compare
run_spot_check                   # analysis-v2 data spot-check
run_inventory                    # analysis-v2 data inventory
collect_report                   # analysis-v2 data doctor (返回 DoctorReport)
scan_table                       # analysis-v2 data scan
check_table                      # analysis-v2 data coverage

# Layer 2 二级入口 (4 个)
check_availability               # analysis-v2 data source check
classify_methods                 # analysis-v2 data adapter-audit (新增 CLI)
check_historical_consistency     # 历史锚点独立工具，保留 export
generate_trust_matrix            # 信任矩阵独立工具，保留 export

# Layer 1 工具 (3 个)
run_comparison                   # 供其他模块复用（如 ml/mine 跑自检）
get_freshness                    # 供 doctor / 其他工具调用
check_sources                    # 同上

# 底层组件 (3 个)
compare_sources                  # 底层比对函数，保留 export
ALL_CONFIGS                      # 配置常量，保留

# Data classes (2 个)
ComparisonSummary                # run_comparison 返回类型
DoctorReport                     # collect_report 返回类型
```

**删除 export**：约 47 个内部件从公开 API 退化为内部实现，包括所有 `*FieldRule*`、`*Discrepancy*`、`*SourceMeta*`、`*SourceRegistry*`、`*FetchResult*`、`*Cache*`、`*Cross*`、`*TRUST_*`、`*ANCHOR_*`、`*TABLE_*`、`*coverage_report*`、`*print_report*`、`*print_summary*`、`*to_markdown*`、`*build_inventory*`、`*run_compare*` 等。

### 6.2 CLI 子命令重排

| 子命令 | 入口 | 改动 |
|---|---|---|
| `data quality` | `generate_quality_report` | 不变 |
| `data validate` | `run_validation` | 不变 |
| `data compare` | `compare_sources_cli` | 不变 |
| `data spot-check` | `run_spot_check` | 不变 |
| `data inventory` | `run_inventory` | 新增 `--format {md,json,df}` 选项，`df` 走 `to_dataframe` |
| `data doctor` | `collect_report` | 不变 |
| `data audit` | `audit.audit_partitions` | 不变（经 `cli_commands/data_audit.py` 桥接） |
| `data scan` | `scan_table`（含打印） | print_report 合并入 scan_table |
| `data coverage` | `check_table` | **新增注册**（当前 main 自举 → CLI 子命令） |
| `data source check` | `check_availability` | 不变 |
| `data adapter-audit` | `classify_methods` | **新增注册**：从 `python -m adapter_audit` 升格为 CLI 子命令 |
| `data field audit` | `field_cmds.py`（在 cli_commands/） | 不变 |

**关键新增 CLI**：
```bash
analysis-v2 data adapter-audit [--sources tushare,akshare] [--json] [--check-mappings]
analysis-v2 data coverage [--table financial_balance] [--min-coverage 95] [--quiet]
analysis-v2 data inventory --format df
```

---

## 7. 调用关系图（重构后）

```
CLI (cli_commands/data.py)
│
├─ _cmd_quality ──→ scoring_core.generate_quality_report ──┐
│                                                            │
├─ _cmd_validate ─→ validation.run_validation                │
│                   ├ run_daily_validation                    │
│                   │   └─ comparison_runner.run_comparison ─┤
│                   ├ run_weekly_validation                  │
│                   │   ├ consistency.check_historical_*     │
│                   │   ├ consistency.check_timeseries_*    │
│                   │   └ trust.generate_trust_matrix       │
│                   └ run_trust_matrix                      │
│                       └ trust.generate_trust_matrix       │
│                                                            │
├─ _cmd_compare ──→ compare.compare_sources_cli              │
│                   └ comparison_runner.run_comparison ─────┤
│                                                            │
├─ _cmd_spot_check → spot_check.run_spot_check               │
│                    └ comparison_runner.run_comparison ─────┤
│                                                            │
├─ _cmd_inventory → inventory.run_inventory                  ↑
│                    └ inventory.build_inventory            │
│                       └ freshness.get_freshness ─────────┤
│                                                            │
├─ _cmd_doctor ───→ doctor.collect_report                    │
│                    └ subprocess → data audit / field /   │
│                       freshness (data freshness 子命令   │
│                       内部用 freshness.get_freshness) ───┤
│                                                            │
├─ _cmd_audit ────→ data_audit → audit.audit_partitions      │
│                                                            │
├─ _cmd_scan ─────→ scan.scan_table (含打印) ────────────────┤
│                                                            │
├─ _cmd_coverage ─→ coverage.check_table ───────────────────┤
│                                                            │
├─ _cmd_source ───→ source_check.check_availability          │
│                    └ availability.check_sources ──────────┤
│                                                            │
└─ _cmd_adapter ──→ adapter_audit.classify_methods ─────────┘
                                                            ↑
Layer 1: ←─────────────────────────────────┘
  ├ freshness.py            ← scoring_rules.score_freshness / inventory / data freshness CLI
  ├ availability.py         ← scoring_rules.score_availability / source_check
  ├ comparison_runner.py    ← scoring_rules.score_accuracy / validation / compare / spot_check
  ├ consistency.py          ← validation
  ├ trust.py                ← validation
  └ scoring_rules.py (5 函数签名不变 / 内部调 Layer 1)
                ↑
Layer 0: ←───┘
  ├ sources.py             ← 所有 Layer 1 的 fetch 路径
  ├ comparator.py          ← comparison_runner / compare / spot_check
  ├ source_registry.py     ← availability / scoring_rules / source_check
  └ symbols.py             ← scoring_rules / spot_check
```

---

## 8. 执行步骤（7 个 PR）

每个 PR 独立可合并、独立回滚、不互相阻塞。

| PR | 主线 | 变更范围 | 风险 | 验证 |
|---|---|---|---|---|
| **PR-1** | 抽 `comparison_runner` | 新增 `comparison_runner.py`；`compare.run_compare` / `spot_check.spot_check_daily` 改为薄包装；不动 scoring/validation | 低 | `data compare 000001.SZ` 输出 diff = 0；`data spot-check` diff = 0 |
| **PR-2** | 抽 `freshness` + `availability` | 新增 `freshness.py` / `availability.py`；`scoring_rules.score_freshness` / `score_availability` 改薄包装；`source_check.check_availability` 改薄包装；`inventory._classify_health` 调 `get_freshness` | 中 | `data quality` 五维分数 diff < 0.01；`data inventory --json` diff = 0；`data source check` diff = 0 |
| **PR-3** | `scoring_rules.score_accuracy` 接 `comparison_runner` | 第三个 scorer 接统一流水线 | 中 | `data quality` accuracy 子分数 diff < 0.01；`data validate` 异常计数 diff = 0 |
| **PR-4** | `validation` 接 `comparison_runner` | `run_daily_validation` 内 fetch+compare 循环改 `run_comparison`；保留 sections 数据结构以兼容 `write_spot_check_report` | 中 | `data validate --mode daily/weekly` 输出报告 diff = 0 |
| **PR-5** | 孤儿代码处置 | 删 `verify.py`、`coverage.report`、`scan.print_report` 独立函数；`inventory.to_dataframe` 接入 `--format df`；`scoring_utils` 合并入 `scoring_core`；修 `source_check.py:4` 自引用 | 低 | `pytest -k data_quality` 全过；`ruff check analysis_v2/data_quality/` 0 error；`rg "from analysis_v2.data_quality.verify" analysis_v2 tests scripts` 0 行 |
| **PR-6** | `__init__.py` 公开 API 收敛 | export 从 65 → 18；确认无外部代码依赖被删符号 | 中 | `rg "from analysis_v2.data_quality import" analysis_v2 tests scripts` 全过；`pytest tests/` 全过 |
| **PR-7** | 新增 CLI `data adapter-audit` + `data coverage` | 注册两个新子命令；文档同步 | 低 | `analysis-v2 data adapter-audit --json` 跑通；`analysis-v2 data coverage --table financial_balance` 跑通 |

**执行顺序**：PR-1 → PR-2 → PR-3/PR-4（可并行）→ PR-5 → PR-6 → PR-7

**总耗时估算**：~6 工作日（按一人 4h/d 计）

---

## 9. 回归测试矩阵

每个 PR 合并前必跑：

| 类别 | 命令 | 验证目标 |
|---|---|---|
| CLI 行为不变 | `analysis-v2 data quality --samples 3` | 五维分数 + 综合分数 diff = 0 |
| CLI 行为不变 | `analysis-v2 data validate --mode daily` | anomaly_count + 报告 schema diff = 0 |
| CLI 行为不变 | `analysis-v2 data validate --mode weekly` | 同上 |
| CLI 行为不变 | `analysis-v2 data compare --method stock_daily --symbol 000001.SZ` | pass_rate + discrepancies 长度 = 0 |
| CLI 行为不变 | `analysis-v2 data spot-check --mode quick --samples 3` | section 数 + 报告长度 = 0 |
| CLI 行为不变 | `analysis-v2 data inventory --json` | `inv["totals"]` 字段 diff = 0 |
| CLI 行为不变 | `analysis-v2 data doctor --json` | verdict + exit_code + checks.* diff = 0 |
| CLI 行为不变 | `analysis-v2 data audit --json --quiet` | events 数 + severity 分布 diff = 0 |
| 单元测试 | `pytest tests/` （重点 data_quality 相关） | 0 回归 |
| 静态 | `ruff check analysis_v2/data_quality/ && mypy analysis_v2/data_quality/` | 0 error |
| 死代码守门 | `rg "from analysis_v2.data_quality.verify" analysis_v2 tests scripts` | 0 行（PR-5 后） |
| 公开 API 守门 | `rg "from analysis_v2.data_quality import" analysis_v2 tests scripts` | 不引用被删符号 |

---

## 10. 风险与缓解

| 风险 | 缓解 |
|---|---|
| `scoring_rules.score_accuracy` 输出分数因 sample 选取不同而漂移 | `run_comparison` 接受 `seed` 参数；测试用固定 seed |
| `validation.run_daily_validation` 输出 markdown 报告格式与原版有微小差异 | 保留 `sections` dict 数据结构不变；`write_spot_check_report` 接口不变 → 报告字节级一致 |
| 删除 `verify.py` 后某外部代码仍在 import | PR-6 验证 `rg` 全仓库扫描；CI 加守门规则禁止该路径再被引用 |
| 公开 API 收敛破坏外部使用 | PR-6 之前先 grep 全仓 import；对仍被外部消费的符号暂保留 export，渐进收敛 |
| `scoring_utils._KNOWN_STALE` 日期表合并位置不对导致 freshness 评分变化 | PR-2 验证矩阵中加 `assert score_freshness(...) == 旧值` 项 |
| `comparison_runner` 抽出后 `seed` 默认值与原 `seed=43` 不一致导致 historical reproduction 失败 | 显式记录各原址的 seed 值并在改写时传入 |

---

## 11. 范围边界（不做什么）

- **不动 CLI 输出 schema**：`result.json` / `report.md` / `manifest.json` 字节级保持
- **不动 `audit.py` / `doctor.py`**：设计已合理（一个负责 schema 自愈，一个负责聚合裁决），重构收益低
- **不动 `cli_commands/data_audit.py` / `data_doctor.py`**：CLI 桥接器保持现状，避免牵连外层
- **不合并 `consistency.py` / `trust.py` 入 `validation.py`**：作为独立工具有未来复用预期，过度合并反而增加 validation.py 体积
- **不动 `field_cmds.py`**：本就在 `cli_commands/`，与 data_quality 模块解耦
- **不引入新依赖**：所有抽出工具用 stdlib + 现有 pandas/numpy
- **不重写测试**：保留 `tests/data_quality/*` 现有测试不变；新增对 `comparison_runner` / `get_freshness` / `check_sources` 三个新工具的单元测试
- **不修改 `source_registry.py` 的 SOURCES 注册表**：客观元数据质量稳定，重构不需触动

---

## 12. 可量化产出

| 指标 | 现状 | 目标 | 改善 |
|---|---|---|---|
| 文件数 | 22 | 14 | -36% |
| 总行数 | 6165 | ~4500（估） | -27% |
| 公开 API 符号 | 65 | 18 | -72% |
| "fetch→compare→汇总" 实现处数 | 4 | 1 | -75% |
| freshness 实现处数 | 3 | 1 | -67% |
| source availability 实现处数 | 3 | 1 | -67% |
| 孤儿符号 | 8 | 0 | -100% |
| CLI 子命令 | 11（含 2 个 main 自举） | 12（全部 CLI 注册） | +1 但 -2 自举 |

---

## 附录 A：22 文件现状全景

| # | 文件 | 行 | 职责 | 重构动作 |
|---|---|---|---|---|
| 1 | scoring_rules.py | 755 | 五维评分函数（含内部自实现 fetch/availability/freshness） | 精简：内部调 Layer 1 |
| 2 | audit.py | 582 | schema/完整性/新鲜度检查 + 自愈 | 保留 |
| 3 | inventory.py | 467 | 缓存盘存 + 健康分类 | 调 freshness；接 to_dataframe |
| 4 | comparator.py | 397 | FieldRule/Discrepancy/ComparisonSummary/ALL_CONFIGS | 保留 |
| 5 | spot_check.py | 375 | 抽测 + run_spot_check | 调 comparison_runner |
| 6 | scoring_core.py | 368 | generate_quality_report | 瘦身：调 Layer 1 |
| 7 | scan.py | 354 | DuckDB null 率扫描 | 合并 print_report 入 scan_table |
| 8 | verify.py | 314 | 缓存覆盖率 + API 交叉验证 | **删除** |
| 9 | validation.py | 304 | run_validation (daily/weekly/trust-matrix) | 调 comparison_runner |
| 10 | sources.py | 271 | 多源并行拉取 | 保留 |
| 11 | doctor.py | 246 | 聚合裁决 (subprocess) | 保留 |
| 12 | trust.py | 245 | 信任矩阵 | 保留 |
| 13 | compare.py | 238 | compare_sources_cli + run_compare | 调 comparison_runner |
| 14 | adapter_audit.py | 207 | adapter 方法实现静态审计 | 保留 + 新增 CLI |
| 15 | coverage.py | 197 | 字段覆盖率检查 | 删 report 孤儿 + 新增 CLI |
| 16 | source_registry.py | 190 | 数据源客观元数据 | 保留（修 docstring） |
| 17 | source_check.py | 157 | check_availability | 调 availability.check_sources |
| 18 | report.py | 131 | write_report_to_md / write_spot_check_report | 保留 |
| 19 | consistency.py | 103 | 历史锚点 + 时序相关性 | 保留 |
| 20 | scoring_utils.py | 72 | _color/_score_bar/_KNOWN_STALE | **合并**入 scoring_core |
| 21 | symbols.py | 50 | 符号采样 | 保留 |
| 22 | __init__.py | 142 | public API re-export | 收敛 export 65→18 |

**新增文件 3 个**：comparison_runner.py / freshness.py / availability.py

---

## 附录 B：CLI 子命令 → 入口函数对照

| CLI 子命令 | CLI 桥接 | 入口函数 | 重构动作 |
|---|---|---|---|
| `data quality` | cli_commands/data.py:_cmd_quality | `generate_quality_report` | 不变 |
| `data validate` | cli_commands/data.py:_cmd_validate | `run_validation` | 不变 |
| `data compare` | cli_commands/data.py:_cmd_compare | `compare_sources_cli` → `run_compare` → `run_comparison` | 内部链路重组 |
| `data spot-check` | cli_commands/data.py:_cmd_spot_check | `run_spot_check` → `run_comparison` | 内部链路重组 |
| `data inventory` | cli_commands/data.py:_cmd_inventory | `run_inventory` → `build_inventory` → `get_freshness` | 内部链路重组 + `--format df` |
| `data doctor` | cli_commands/data_doctor.py | `collect_report` | 不变 |
| `data audit` | cli_commands/data_audit.py | `audit_partitions` 等 | 不变 |
| `data scan` | cli_commands/data.py:_cmd_scan | `scan_table`（含打印） | print 报告合并入 scan_table |
| `data coverage` | **新增** cli_commands/data.py:_cmd_coverage | `check_table` | **新增 CLI 注册** |
| `data source check` | cli_commands/data.py:_cmd_source | `check_availability` → `check_sources` | 内部链路重组 |
| `data adapter-audit` | **新增** cli_commands/data.py:_cmd_adapter_audit | `classify_methods` | **新增 CLI 注册** |
| `data field audit` | cli_commands/field_cmds.py | (在 cli_commands/) | 不变 |

---

## 变更日志

- 2026-08-05 初版方案：22 文件 / 65 公开 API / 8 孤儿 → 14 文件 / 18 API / 0 孤儿，分 7 PR
- 2026-08-16 执行会话：核实现状偏差 + 完成 PR-1/PR-5/PR-6/PR-7，PR-2/3/4
  未执行。详见下方"实际执行记录"。

---

## 实际执行记录（2026-08-16）

> 执行分支 `claude/data-quality-refactor-baseline-wom1wb`，commit
> `0bbda64`(PR-1) / `bf8053c`(PR-5) / `0798cd7`(PR-6) / `798776d`(PR-7)。

### 1. 与方案的偏差核实（第 0 节要求的核实结果）

| 方案（08-05）说 | 实测（08-16） |
|---|---|
| 22 文件 / 6,165 行 | **23 文件 / 6,316 行** |
| `__init__.py` 暴露 65 个 symbol | **61 个**（PR-6 前）|
| `verify.py` 314 行 | **241 行** |
| `adapter_audit` 仅 `python -m` 自举 | **已接 CLI**：`analysis-v2 data meta method-audit`（不知道是何时接的，方案写完之后动过）|
| CLI 子命令挂在顶层 `data quality`/`data compare`/... | **已整体挪到 `data qa` 子组下**：`data qa quality`/`data qa compare`/`data qa spot`/`data qa inventory`/`data qa availability`（`source check` 已改名 `availability`）|
| 测试基线 7 failed / 304 passed / 18 skipped | **7 failed / 306 passed / 16 skipped**（失败数一致，2 个用例 skip→pass 的归类变化，与本次改动无关）|

第 23 个文件是 `_new_stack_shim.py`（122 行，2026-08-12 新增，方案清单没有）。
按任务前置要求**未删除**，也未纳入本次重构的抽取/合并范围——它是旧栈
adapter 全部退役后接回新栈 `data/sources/` 的活适配层，删掉会让多源交叉
对拍静默退化到只剩 1 个源。

### 2. 全部完成（PR-1 ~ PR-7）

- **PR-1**（commit `0bbda64`）：新增 `comparison_runner.py`，`compare.run_compare`
  与 `spot_check.py` 的 4 个函数（daily/valuation/finance/extreme_symbols，
  比方案列的"仅 spot_check_daily"多做了 3 个同形状的）改薄包装。
  `data qa compare --json` 改前改后 diff = 0；`data qa spot-check --json`
  diff 仅耗时与时间戳。新增 9 个特征测试（`tests/data_quality/test_comparison_runner.py`）。
- **PR-2**（commit `ece87a4`，收尾修复 `ef09465`）：新增 `freshness.py` /
  `availability.py`，`source_check.check_availability` /
  `scoring_rules.score_freshness` / `score_availability` /
  `inventory.py` 的过期判定改薄包装。**用户明确指示接受这次统一实现顺带
  修复的 bug**（见下方第 3 节），不强求 diff=0。独立 code review 之后修了
  两处审查发现的问题：`get_freshness` 的日期基准从原 `score_freshness` 的
  naive 本地时间误换成了 UTC（已改回，避免非 UTC 时区部署时评分随服务器
  时区漂移）；`inventory.py` 的过期检测没有接上新抽出来的 `is_stale()`，
  仍在内联同一份逻辑（已接上）。新增 24 个特征测试（`test_freshness.py`
  17 个、`test_availability.py` 7 个）。
- **PR-3**（commit `eb50302`）：`score_accuracy` 接入 `comparison_runner`。
  单元测试 mock 验证调用参数与改动前一致；本环境 QA 源不足 2 个，实际
  CLI 对拍走的是"数据源不足"提前返回分支，该分支代码未改动，输出 byte
  相同。
- **PR-4**（commit `2b89beb`）：`run_daily_validation` 内两个循环改批量调用
  `run_comparison`。`data qa validate --json` 改前改后 `anomaly_count`/
  `passed` 等结构化字段 byte 相同。
- **PR-5**（commit `bf8053c`）：孤儿代码处置全部 7 项按方案完成，除一处
  刻意偏离并记录理由——`scoring_utils.py` 的合并目标从方案说的
  `scoring_core.py` 改成了 `scoring_rules.py`：`scoring_core` 本身
  `import scoring_rules` 的 `score_*` 函数，若把 `scoring_utils` 的内容
  塞进 `scoring_core`，`scoring_rules` 再反过来 import 它（因为
  `_get_field_categories`/`_KNOWN_STALE` 是 `scoring_rules` 用的），会形成
  `scoring_core → scoring_rules → scoring_core` 循环导入。改合并到更底层的
  `scoring_rules.py` 规避了这个问题，方向仍是单向的
  `scoring_core → scoring_rules`。
- **PR-6**（commit `0798cd7`，PR-2 后补回 `e8d266d`）：`__init__.py` 从
  61 → 13 → **15**（PR-2 完成后按方案 §6.1 补回 `get_freshness`/
  `check_sources`）。比方案定的 18 少 3 个：`classify_methods`（对应现有
  `method_audit.to_json_result`/`to_table`，未纳入包级 re-export）、
  `collect_report`/`DoctorReport`（`doctor.py` 从未接入 `__init__`，本次
  未动）。grep 确认全仓库零外部消费者依赖被删符号——`cli_commands/data.py`
  从一开始就是逐个 deep-import 子模块，从未经过 `__init__` 的 re-export。
- **PR-7**（commit `798776d`）：`adapter-audit` 核实后发现已存在
  （`data meta method-audit`），无需新增；新增 `analysis-v2 data qa coverage`。

### 3. PR-2 的行为变更：修复 `source_check.check_availability` 误报可用性

核实 `source_check.check_availability` 与 `scoring_rules.score_availability`
时发现，`source_check.py::_try_create()` 是**独立于 `sources.py` 的第二套
适配器发现逻辑**——它自己扫 `analysis_v2.data.{name}_adapter` 模块，完全
不知道 `_new_stack_shim.py` 的存在。实测结果（修复前）：

```
sources.available_sources() → ['akshare', 'newsnow', 'tushare']
sources.create_source('akshare').is_available() → True   # 真实可用
data qa availability --json → akshare: {"available": false,
  "error": "no adapter class found for 'akshare'"}         # 实际输出：误报不可用
```

这正是本任务文档里提示要警惕的"探活失败当成不可用/静默降级"类问题的镜像
版本——不是把不可用当可用，而是把**真实可用的源误报为不可用**，用户看
`data qa availability` 会以为 akshare 不可用而去排查一个根本不存在的故障。

统一到 `availability.check_sources`（基于 `sources.py`，天然能感知
`_new_stack_shim`）之后，这个 bug 随之修复。征得用户明确同意接受这次
"diff≠0 但方向是修 bug"的变更后执行，改动前后对比：

```
data qa availability --json 改前 → 改后：
  akshare: available false→true，error "no adapter class found" → null
  tushare: available 都是 false，error "no adapter class found" → null
           （原因从"扫描不到"变成"探活到但确实不可用/无 token"，更准确）
  mootdx:  available 都是 false，error 文案变化（仍是"未接线"）
```

`data qa quality --json` 对拍确认这次统一没有改变实际打分逻辑：时效性
0.0%→0.0%、可用性 33.3%→33.3%、综合评分 43.3%→43.3%，全部 byte 相同
（一致性维度的 99.5%→99.8% 波动是该维度自身实时网络采样噪声，score_consistency
本次未改动）。

### 4. 验收结果对照第 4 节

| 要求 | 结果 |
|---|---|
| 失败数不倒退 | `tests/data_quality/` 46 passed（新增 33：comparison_runner 9 + freshness 17 + availability 7，原 13 个不变）；`tests/test_architecture.py` 单独跑仍是 **27 passed / 0 failed**（未新增/删除用例，只改了 `ALLOWED_READ_PARQUET_FILES` 和 `_CLI_DEEP_IMPORT_BASELINE` 两处白名单常量）|
| `test_architecture.py` 27 passed / 0 failed | 保持 27 passed / 0 failed |
| 金标准对拍 | `data qa quality`/`compare`/`spot-check`/`inventory`/`validate` 改前改后 diff 均为 0 或仅耗时/时间戳；`availability` 的 diff 是 PR-2 预期内的 bug 修复（见上）；`data qa coverage`（PR-7 新增）无历史金标准可比，已做手动 smoke test |
| ruff 0 error | 不满足字面要求——仓库基线本身有 263 个既有 ruff 错误（详见第 3 节坑 ⑤），改用"不新增"标准：`analysis_v2/data_quality/` 263→244（只减不增，`freshness.py` 保留 1 处刻意的 DTZ005 用于精确复现原 `scoring_rules.py` 同一行代码的既有违规）|
| mypy 不新增 | 逐文件核对，涉及文件无新增错误 |
| 每个 PR 独立提交 | 是，9 个 commit：PR-1/2/3/4/5/6/7 各一个 + PR-2 收尾（补回 export）+ PR-2 独立 review 后的修复 |

### 5. 两处独立 code review 发现并修复的问题

执行完 PR-1~7 后跑了两轮独立 code review（`code-review --level high`）：

1. 第一轮（覆盖 PR-1/5/6/7）：未发现问题。
2. 第二轮（覆盖 PR-2/3/4）：发现两处，均已修复（commit `ef09465`）——
   - `get_freshness()` 的日期基准从原 `score_freshness` 的 naive 本地时间
     换成了 UTC，本沙箱测不出差异但对非 UTC 部署有真实风险（评分随服务器
     时区在分档边界附近漂移）。改回本地时间。
   - `inventory.py` 的过期判定没有接上新抽出来的 `is_stale()`，仍是原地
     内联同一份逻辑，违背了这次重构本身要消除的"同一判断两处实现"问题。
     改成调 `is_stale()`。
3. 第三轮（覆盖收尾修复本身）：未发现问题。

### 6. 后续可选项（非阻塞）

1. `classify_methods`（`method_audit.py`）、`collect_report`/`DoctorReport`
   （`doctor.py`）目前仍未纳入 `__init__.py` 的 re-export——两者都已有独立
   CLI 入口（`data meta method-audit` / `data doctor`），是否有必要再补进
   包级 API 留给后续按需决定，不影响当前功能完整性。
2. `inventory.py` 与 `freshness.py` 在"今天"基准上仍有一处历史遗留分歧：
   `inventory._days_since` 用 UTC，`freshness.get_freshness` 用本地时间——
   两者服务于不同调用方（前者是 `_classify_health`/`to_markdown` 等inventory
   自己的展示逻辑，后者只喂给 `score_freshness`），本次为了保持每处都
   跟改动前 byte 级一致而没有强行统一，如果以后要统一建议连同两边的
   现有测试基线一起走一次评审，不要顺手改。
