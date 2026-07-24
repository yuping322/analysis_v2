# 接线漂移盘点与清理方案 — 代码/文档/脚本治理

> 日期: 2026-07-24 | 状态: 调研 v1（未实施）
> 前置文档: `docs/design/cli_capability_alignment_20260715.md`（CLI 域梳理的相邻主题，
> 本文是其后续工作的接线漂移切片）、`docs/design/architecture_cleanup_plan_20260702.md`
> （同主题的早期归档）、`CLAUDE.md` §脚本开发规范 & §Scripts 治理规范

---

## 0. 结论摘要（TL;DR）

`analysis_v2/` 仓库长期累积出 5 类"代码存在但没接线"或"声明但代码不存在"的
漂移问题，按"用户视角"严重度排序：

1. **CLI 模块注册漂移** — 14 个模块实现了 `register()` 但未出现在
   `_DOMAIN_SPECS`，其中 7 个真·死代码、2 个被测试当 fixture 占用（不是 CLI
   而是 test source）、5 个 internal（被父域内联调用，命名误导）。
2. **CLAUDE.md 与设计文档的清单过期** — `scripts/` 子目录（CLAUDE.md 写 3 个、
   实际 30+）、`docs/tasks/` 模板数（CLAUDE.md 写 7、实际 14+1 子目录）、
   `docs/design/cli_capability_alignment_20260715.md` 写的 23 域（实际 24）
   等多处数字与代码不一致。
3. **`scripts/` 脚本治理失序** — 根目录 357 个 `.py` + 5 个 `.bak` +
   56 个文件名带 `_v\d+\.py` 增量后缀 + 30 个子目录，其中仅 3 个符合
   CLAUDE.md 规范。`technical_spec_for_missing_capabilities.md` 等设计文档
   也错落在 `scripts/` 根。
4. **测试夹具型"假死代码"反模式** — `cli_commands/research.py` 和
   `cli_commands/evaluation.py` 既不是真死代码也不是 CLI 模块，而是被测试
   当 AST 源码读取器使用；它们在 CLI 模块目录里出现让人误判。
5. **强引用耦合** — `test_architecture.py:635,642` 白名单硬编码 `evaluation.py`
   `research.py` 必须存在；`test_integration_e2e.py:11` 硬导入
   `FactorEvaluationCertificate`。删除前必须联动修改。

本文给出：
- 第 2 节详尽清单（每项含证据：git commit / grep / file:line）
- 第 3 节按 P0/P1/P2 分级的修复计划（每项含具体改动清单）
- 第 4 节**守护机制建议**（如何让这类漂移自动暴露，避免下次再积累）

不实施，只盘点与给方案。

---

## 1. 调研方法

- AST 解析 `analysis_v2/cli_commands/__init__.py` 提取 `_DOMAIN_SPECS` 实际清单
  （24 条），正则提取 `f"{_PACKAGE}.xxx"` 中的模块名
- `grep -c "def register("` 对每个 `cli_commands/*.py` 做有/无 register 判定
- 对每个候选模块跑 `git log --oneline -- <file> | head -10` 看最近改动，
  `grep -rln` 在 `tests/` 与全仓找 import 引用
- 让 Explore 子 agent 做批量分类（详见附录 B 报告原文）
- 抽样读取可疑模块的源前 30 行与 module docstring，理解其真实用途
- `ls scripts/` 递归统计，识别 `.bak` 文件、`_v\d+` 后缀文件、未授权子目录

---

## 2. 漂移详细清单

### 2.1 CLI 模块注册漂移（14 个有 `register()` 但未注册）

| 模块 | 分类 | 证据 | 处理建议 |
|------|------|------|----------|
| `backtest_trace.py` | **真·死代码** | 7b263c96 (07-07) 唯一提交"er"；grep 0 外部引用；新 sub-parser `trace` 在 `backtest:` 命令下未注册 | 删 |
| `market_report.py` | **真·死代码** | 6f970eae (07-23) 后只"we"动；0 外部引用；`market` 域已聚合到 `score`/`sentiment` | 删 |
| `pipeline_cli.py` | **真·死代码** | 0cd926b7 (07-16) 后被 P1 重构剥离；`pipeline/` 包代替；0 外部引用 | 删 |
| `report_commands.py` | **真·死代码** | f295842c (07-20) 仅跟随一次 PR 同步；0 外部引用；`report` CLI 已在 `market/` 与 `eval_cmds` 内落地 | 删 |
| `schema_cmds.py` | **真·死代码** | c0335a48 (07-13)；0 外部引用；功能已迁入 `doctor` | 删 |
| `signal_dt.py` | **真·死代码** | 73615e15 (07-13) 后无错；grep 仅同名变量（非模块）；`signal.py` 自身的 `register()` 不导入它；命令名 `signal dt` 现不可达 | 删 |
| `pool.py` | **真·死代码** | 用 `register_into` 而非 `register`；0 外部引用；最后动 07-03；`symbol pool` 子命令在 `data.py` 内已存在 | 删 |
| `evaluation.py` | **测试 fixture 占用** | 4ac62d2b (07-20) 已删顶部重导出；但 `tests/test_integration_e2e.py:11` 仍 `from …evaluation import FactorEvaluationCertificate`；`tests/test_architecture.py:635` 白名单；`tests/evaluation/test_verdict_vocabulary.py:55` 断言不含 'watch' | 收口到 `tests/fixtures/` 或迁入 `eval_cmds` 后删文件 + 改 3 处引用 |
| `research.py` | **测试 fixture 占用** | 无 `register()`；`tests/test_code_changes_comprehensive.py:33,38,45,66,75,326,358` 全部 `importlib.import_module` + AST 源码读取，验证 DuckDB 替换、固定种子 42、移除 `market_cap` 过滤等 refactor 行为 | 同上：移到 `tests/fixtures/` 或保留但加注释 |
| `data_audit.py` | **Internal（命名误导）** | `cli_commands/data.py:2821` 显式 `from .data_audit import register as _register_audit` 在 `register()` 内调用，已落地到 `data audit` 子命令 | 保留（建议重命名为 `_data_audit.py` 加前导下划线） |
| `external.py` | **Internal** | `cli_commands/factor/__init__.py:23` 显式 `from …external import register as _register_external` 在 `factor:` 下注册成功 | 保留（同上重命名） |
| `market_4d.py` | **Internal** | `cli_commands/market/__init__.py:28` `from …market_4d … register as _register_dims` | 保留（重命名） |
| `market_assessment.py` | **Internal** | 同上 `__init__.py:30` | 保留（重命名） |
| `market_state.py` | **Internal** | 同上 `__init__.py:31` | 保留（重命名） |
| `_weekly_cmds.py` | **Internal（已加下划线但仍在扫描视野）** | 无外部引用；前导下划线本意是私有但暴露在 grep 视野；命令入口在 `eval_cmds.py` 内 | 保留（已合规） |

**统计**：14 个里 7 个真死代码、2 个 fixture 反模式、5 个 internal。
**注**：还有 5 个未注册且**无** `register()` 的模块——3 个 internal
（`_discover_groups.py`, `_shared.py`, `market_run_all.py`），2 个死
（`pool.py` 已归入上表，`research.py` 已归入上表）。

### 2.2 文档与代码不同步

| 文档声明 | 实际 | 漂移类型 |
|----------|------|----------|
| `CLAUDE.md` §目录：`docs/tasks/` 7 个 task 模板 | 实际 14 个 `.md` + `migration_specs/` 子目录（含 A1–A5 + 更多） | 数量过期 |
| `CLAUDE.md` §Scripts 治理规范：子目录白名单 `data/`, `debug/`, `migrate/` | 实际 30+ 个未授权子目录（见 2.3） | 白名单过期且未执行 |
| `docs/design/cli_capability_alignment_20260715.md:12` "23 个域" | 当前 `_DOMAIN_SPECS` 24 个 | 设计 doc snapshot 过期 |
| 同 doc 第 30 行："`attribution/cli.py` 是平行 CLI 入口未收编" | `attribution/cli.py` 不存在（attribution 已并入 `attribution` 域） | 历史诊断失效 |
| 同 doc 第 34 行："CLAUDE.md 说文档在 `analysis_v2/docs/`，实际在根 `docs/`" | 仍然未改（CLAUDE.md 顶层目录注释指向 `analysis_v2/docs/`，实际目录在 `docs/`） | 未跟进 |

### 2.3 `scripts/` 脚本治理失序

**规模**：
- 根目录 `.py`：**357** 个
- 根目录 `.bak`：**5** 个
- 根目录文件名带 `_v\d+\.py` 后缀：**56** 个（典型如 `best_strategy.py`
  系列的 7 个变体：`best_strategy.py`, `best_strategy_definitive.py`,
  `best_strategy_final.py`, `best_strategy_ultimate.py`, `best_strategy_v2.py`,
  `best_strategy_v3.py`, `best_strategy_v4.py`）
- 子目录：**30+** 个，其中仅 3 个符合 `CLAUDE.md` 规范

**未授权子目录清单**（应按 CLAUDE.md 治理规范处置）：
```
adhoc/  archive/  audit/  cond_ic/  cron/  data_cache/
diag/  evaluation/  factor_verification/  factors_custom/
fix/  fix_data/  generated/  monitor/  output/
parity/  regime_gate_ammo/  research/  research_eval/
sentiment/  strategy/  strategy_a/  strategy_b/
training/  validation/  verify/
```

**位置错落**：`scripts/technical_spec_for_missing_capabilities.md`（设计
文档落在 `scripts/` 根目录，违反 CLAUDE.md "根目录写入需确认"与目录职责）。

### 2.4 测试夹具型"假死代码"反模式

- `cli_commands/research.py`：被 `tests/test_code_changes_comprehensive.py`
  6 处 `importlib.import_module` + AST 源码读取，作为 refactor 行为守护
  fixture（验证 DuckDB 替换、固定种子 42、移除 `market_cap` 过滤等）
- `cli_commands/evaluation.py`：被 `tests/test_integration_e2e.py:11` 真导入
  `FactorEvaluationCertificate`；被 `tests/test_architecture.py:635` 白名单
  列入（直读 parquet 走 bypass 路径）；被 `tests/evaluation/test_verdict_vocabulary.py:55`
  当 fixture 断言不含 'watch'

**问题**：CLI 模块目录应只放 CLI 域；测试 fixture 应放 `tests/fixtures/`。
当前的安排让"清理死代码"工具（`git grep` 0 引用）把它们误判成死代码，
实际是"测试必需但位置错"。

### 2.5 强引用耦合（删除前必须联动）

- `tests/test_architecture.py:635` `cli_commands/evaluation.py` 在白名单
  `ALLOWED_READ_PARQUET_FILES`
- `tests/test_architecture.py:642` `cli_commands/research.py` 在同一白名单
- `tests/test_integration_e2e.py:11` `from analysis_v2.cli_commands.evaluation import FactorEvaluationCertificate`
- `tests/test_code_changes_comprehensive.py:33,38,45,66,75,326,358` 7 处引用
  `cli_commands/research`
- `tests/evaluation/test_verdict_vocabulary.py:55` 读 `cli_commands/evaluation.py` 源码

---

## 3. 修复计划（按 P0/P1/P2 分级）

### P0 — 一致性纯清理（建议最先做，2-3 小时，PR 1 个）

P0 的入选标准：删的都是**明确不再被任何代码或测试引用的**文件，
零功能行为变更风险。

**P0.1 删 7 个真·死代码 CLI 模块**
删除清单（按风险从低到高）：
- `analysis_v2/cli_commands/backtest_trace.py`
- `analysis_v2/cli_commands/market_report.py`
- `analysis_v2/cli_commands/pipeline_cli.py`
- `analysis_v2/cli_commands/report_commands.py`
- `analysis_v2/cli_commands/schema_cmds.py`
- `analysis_v2/cli_commands/signal_dt.py`
- `analysis_v2/cli_commands/pool.py`

执行前必做的二次验证（每个文件 30 秒）：
```bash
git grep -n "\b<module_name>\b" -- ':!analysis_v2/cli_commands/<module_name>.py'
```

**P0.2 删 `scripts/*.bak`**
- `scripts/best_strategy.py.bak`
- `scripts/defensive_fixed_income_backtest.py.bak`
- `scripts/eval_goal_factors.py.bak`
- `scripts/merge_factor_parquets.py.bak`
- `scripts/ml_walkforward_validation.py.bak`

**P0.3 删 `scripts/` 下 27 个未授权子目录**

按 CLAUDE.md §Scripts 治理规范的"临时调试脚本需删除"原则批量处置。
处置前先检查每个子目录内文件 `git log --since=60.days.ago` 是否仍有
功能性提交——有的话单独评估，否则按规则删除：

| 子目录 | 处置理由 |
|--------|----------|
| `adhoc/` | 一次性脚本，无规范归属 |
| `archive/` | 历史归档，可移到 `data_cache/archive/` 或直接删 |
| `audit/` | 临时审计，已被 `data_audit` 域覆盖 |
| `cond_ic/` | 一次性 IC 计算实验 |
| `cron/` | 调度脚本，与 CLAUDE.md 调度职责不符 |
| `data_cache/` | 严重错位（重复了 `data_cache/` 主目录） |
| `diag/` | 调试用，应归 `scripts/debug/` |
| `evaluation/` | 与 `analysis_v2/evaluation/` 重名 |
| `factor_verification/` | 一次性验证 |
| `factors_custom/` | 一次性实验 |
| `fix/` / `fix_data/` | 一次性数据修复 |
| `generated/` | 应为输出而非脚本 |
| `monitor/` | 监控脚本，与生产职责脱节 |
| `output/` | 应为输出而非脚本 |
| `parity/` | 一次性对账实验 |
| `regime_gate_ammo/` | 一次性实验 |
| `research/` / `research_eval/` | 一次性研究 |
| `sentiment/` | 一次性实验 |
| `strategy/` / `strategy_a/` / `strategy_b/` | 一次性策略对比 |
| `training/` | 模型训练实验，与 `ml/` 域冲突 |
| `validation/` / `verify/` | 一次性验证 |

**P0.4 挪 `technical_spec_for_missing_capabilities.md`**
从 `scripts/` 根 → `docs/design/`（按设计文档职责归属）

### P1 — 文档同步 + 收口（1-2 天，PR 2 个）

**P1.1 收口 `cli_commands/evaluation.py` 与 `cli_commands/research.py`**

目标：让 fixture 不再藏在 `cli_commands/` 下。两种路径择一：

- **路径 A（推荐）：移到 `tests/fixtures/cli_modules/`**
  - 移动两个文件
  - 修改 6 处引用：`test_architecture.py:635,642`、
    `test_integration_e2e.py:11`、`test_code_changes_comprehensive.py:33-358`、
    `test_verdict_vocabulary.py:55`
  - 风险：路径变了，`pytest` 配置可能需调整 `pythonpath`

- **路径 B（保守）：保留位置但加注释**
  - 在两个文件顶部加 `# NOT A REAL CLI MODULE — used as AST fixture by tests`
  - 优点：零代码改动，只动注释
  - 缺点：仍然违反 §目录职责，让下次清理更易误删

**P1.2 更新 `CLAUDE.md`**
- §目录：`docs/tasks/` 模板数从 "7" 改为 "14（核心 8 + 补充 6）" 或列出全部
- §Scripts 治理规范：把当前实际 30+ 子目录的真实状态写明，或明确"仅 3 个
  授权子目录，其余均为历史遗留待清理（P0.3 之后会执行）"

**P1.3 更新 `docs/design/cli_capability_alignment_20260715.md`**
- 顶部"23 个域" → "24 个域"
- 第 30 行的 `attribution/cli.py` 描述改注脚（说明已不存在）
- 第 34 行 CLAUDE.md 文档路径问题：要么改 CLAUDE.md，要么删这一条

**P1.4 重命名 4 个 internal CLI 模块（加下划线）**
- `data_audit.py` → `_data_audit.py`
- `external.py` → `_external.py`
- `market_4d.py` → `_market_4d.py`
- `market_assessment.py` → `_market_assessment.py`
- `market_state.py` → `_market_state.py`

改 5 个 import 引用（已在 §2.1 列出位置），让"internal"性质一目了然，
避免下次被当成孤儿清理。

### P2 — 长期治理（视必要性，可独立排期）

**P2.1 `scripts/` 357 个 `.py` 的 `_v\d+` 增量脚本去重**

执行前先 `git log --since=90.days.ago` 每个文件，按引用热度排序。
对仍在被引用的脚本做对比分析：找出"被替代"与"并存"两类。
不在被引用范围的批量删。

**P2.2 加 pytest 守护测试**

新增 `tests/test_cli_registration_consistency.py`，固化以下断言：
- `_DOMAIN_SPECS` 中的每个模块都存在并导出 `register`
- `cli_commands/` 下每个有 `register()` 的模块都在 `_DOMAIN_SPECS` 中
  （防止 §2.1 类型的漂移再发生）
- `ALLOWED_READ_PARQUET_FILES` 白名单中的所有路径真实存在

**P2.3 子目录白名单治理**

在 `CLAUDE.md` 加一条：
"任何 `scripts/<new_dir>/` 必须先在 PR 中申请并加入白名单，否则视为未授权
目录（P0.3 批量清理对象）"

---

## 4. 守护机制建议（避免下次再积累）

漂移的根本原因是 **"代码与声明各改一处，无一致性校验"**。建议从 3 个
层面建守护：

### 4.1 静态校验层（最便宜）

- `tests/test_cli_registration_consistency.py`（P2.2）：机械化校验
  `_DOMAIN_SPECS` ↔ `cli_commands/*.py` 的 register 有/无双向一致
- `tests/test_white_list_files_exist.py`：把 `test_architecture.py` 的
  `ALLOWED_READ_PARQUET_FILES` 提取为独立测试，任何白名单条目被删就
  立刻报错

### 4.2 文档生成层（不写新文档，让代码生成声明）

- `scripts/dev/audit_cli_specs.py`（长期脚本，归 `scripts/data/`）：每次
  自动生成 `cli_commands/__init__.py` 顶部的"已注册域清单" markdown 片段，
  供 CLAUDE.md / 设计文档引用。声明永远从代码生成，不存在过期问题

### 4.3 PR 评审规范层（流程而非工具）

CLAUDE.md §开发规范增补一条：
"任何修改 `cli_commands/` 或 `scripts/` 子目录清单的 PR，必须同时更新
CLAUDE.md §目录树；任何修改 `cli_commands/_DOMAIN_SPECS` 的 PR，必须
保证 `test_cli_registration_consistency` 通过"

---

## 附录 A：本文档数据快照（2026-07-24 调研当日）

- `_DOMAIN_SPECS` 实际条目数：**24**
- `cli_commands/` 下文件数（不含 `__init__.py`）：**47**（其中 1 个目录 `factor/`）
- 有 `register()` 但未注册：**14**
- 无 `register()` 模块：**5**
- `scripts/` 根目录 `.py` 数：**357**
- `scripts/` 根目录 `.bak` 数：**5**
- `scripts/` 子目录数：**30+**（仅 3 个合规）
- `docs/tasks/` `.md` 数：**14**
- `docs/tasks/` 子目录数：**1**（`migration_specs/`）
- `tests/` 中引用 `cli_commands.evaluation` 的文件数：**3**
- `tests/` 中引用 `cli_commands.research` 的文件数：**1**

## 附录 B：分类依据来源

本清单的"分类"结论由 Explore 子 agent 批量调研得出，方法：
`git log --oneline -- <file>` 看历史 + `git grep` 看引用 + 读 module docstring
与前 30 行理解意图。详细分类原表见 `analysis_v2/docs/notes/cli_orphan_classification_20260724.md`
（若落地）。

---

## 附录 C：与 `cli_capability_alignment_20260715.md` 的关系

后者关注的是"CLI 域 × 下层包"的能力对齐（接口、根/深导入、命令去重），
本文关注的是"CLI 域 × 注册清单"的接线对齐（模块存在但没接线、声明但
代码不存在）。两者在第 5 条"文档漂移"上有交集，本文是其在 2026-07-24
的增量盘点。

下一步建议：本文 P0（纯清理）先行，P1（文档同步 + fixture 收口）单独
排期，避免与 P2（脚本去重）混合成巨型 PR。