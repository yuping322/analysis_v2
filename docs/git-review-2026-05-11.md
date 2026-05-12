# Git 提交分析报告

**分析日期**: 2026-05-12  
**分析时间段**: 2026-05-11 13:36 ~ 2026-05-11 21:56 (约 8.5 小时)  
**提交数量**: 10  
**作者**: Agent (`agent@local`) × 10

---

## 总体概况

| 指标 | 数值 |
|------|------|
| 总变更行数 | +67,052 / -38,214 |
| 涉及文件 | ~549 个（去重后） |
| 新增文件 | 56 个 |
| 删除文件 | 113 个 |
| 重命名文件 | 27 个 |
| 涉及模块 | core, data, backtesting, evaluation, ml, factor_compute, cli_commands, pipeline, mining, scripts, tests |

### 风险等级说明
- **P0 (紧急)**: 可能导致系统不可用或数据丢失
- **P1 (高风险)**: 可能导致功能异常或性能明显下降
- **P2 (中等风险)**: 潜在问题，可能影响特定场景
- **P3 (低风险)**: 代码质量/规范问题

---

## 各提交详细分析

### Commit 1: `676e9d5` — 21:56
- **文件**: 16 | **变更**: +505 / -141
- **涉及模块**: backtesting, data, factor_compute, ml/v2/v3, pipeline, scripts

**变更内容**:
- `backtesting/data_prep.py`: 优化 close 数据处理，增加 forward-fill 和 symbol 对齐逻辑
- `data/router.py`: 多数据源合并时保留 symbol 信息；增加 `_merge_symbol` 列机制
- `scripts/eval_2026.py`: 重构数据加载流程，改为单遍读取 + close 列过滤
- `scripts/mining_from_ml_factors.py`: **新增** 286 行遗传算法挖掘脚本

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 代码逻辑 | P2 | data_prep.py 中 `result = ohlcv[["close"]]` 后续 ffill() 返回 DataFrame，但该行 result 被重新赋值为 df 视图，可能引发链式赋值警告 |
| 提交信息 | P3 | 提交信息为 "dr"，无实际描述 |
| 性能 | P2 | `mining_from_ml_factors.py` 通过 year>1000 过滤文件，逻辑脆弱；循环中调用 `time.sleep(0.05)` 可能导致长延迟 |

---

### Commit 2: `6328dd7` — 21:20
- **文件**: 10 | **变更**: +466 / -16
- **涉及模块**: backtesting, cli_commands, ml/v2, pyproject.toml, uv.lock

**变更内容**:
- `pyproject.toml`: 新增依赖
- `uv.lock`: 413 行变更（依赖锁定文件更新）
- `backtesting/sparse_signal.py`: 小幅修改
- `scripts/eval_2026.py`: 小幅修改

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 提交信息 | P3 | 无实际描述 |
| 依赖管理 | P2 | uv.lock 大变更但未说明新增了哪些依赖、版本变更原因 |

---

### Commit 3: `18f1e85` — 21:15
- **文件**: 21 | **变更**: +1,598 / -1,354
- **涉及模块**: backtesting, cli_commands, core, data, ml, scripts, docs

**变更内容**:
- `cli_commands/backtest.py` 和 `research.py`: 大幅重构（+304 行）
- `ml/v3/train.py`: 改进列存在性检查，对缺失的 future_return_Nd 列做 graceful fallback
- `ml/v2/data/pit_panel.py`: 重构（+108/-134）
- `docs/CLI_COMMANDS_EXAMPLES.md` 和 `docs/CLI_COMMANDS_FULL.md`: 大幅更新
- `scripts/fix_2026_fast.py`: **新增** 91 行

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 代码逻辑 | P2 | `backtesting/engine.py` 将 `Total Trades` 改为 `Total Closed Trades`，两个指标含义不同，可能导致回测统计指标发生变化 |
| 代码质量 | P2 | `pyproject.toml` 新增 2+ 依赖但未在 commit message 中说明用途 |
| 提交信息 | P3 | 无实际描述 |
| 文档 | P3 | docs 文件被大幅修改（+891/-703），可能与 CLI 重构联动但无说明 |

---

### Commit 4: `877d4a4` — 20:27
- **文件**: 28 | **变更**: +1,024 / -907
- **涉及模块**: core, data, cli_commands, ml/v2, scripts

**变更内容**:
- `core/schemas/quarterly.py`: **大幅扩展** +282 行
- `core/schemas/daily.py`: +116 行
- `core/schemas/event.py`: **新增** 46 行
- `data/abstract_data_source.py`: +72 行 (现在继承结构重构中)
- `data/full_data_source.py`: **删除** 335 行（整个文件）
- `data/__init__.py`: 重构重导出（-27/+16）
- `data/provider_registry.py`: 大幅精简（-102 行）
- `data_fetch/` 目录: **整体删除**（`__init__.py` + `schemas/__init__.py`）

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 架构变更 | P1 | 删除 `full_data_source.py` 和整个 `data_fetch/` 目录是破坏性变更，需确认所有引用已迁移 |
| 架构变更 | P1 | `data/provider_registry.py` 从 ~102 行精简，删除了注册逻辑——需确认是否存在遗留引用 |
| 向后兼容 | P1 | `data/__init__.py` 重构重导出，任何外部依赖此模块的代码都可能 break |
| 提交信息 | P3 | 无实际描述 |
| 数据模式 | P2 | 新增的 event schema 可能引入新的数据模型但缺少迁移说明 |

---

### Commit 5: `a7607c9` — 19:01
- **文件**: 37 | **变更**: +2,769 / -892
- **涉及模块**: backtesting, core, data_quality, evaluation, ml/v3, timing_engine

**变更内容**:
- `evaluation/` 模块新增大量文件：
  - `capacity_analysis.py` (218行): AUM衰减分析
  - `evaluation_backtest_bridge.py` (244行): 评估-回测桥接
  - `factor_correlation.py` (327行): 因子相关性分析
  - `factor_quality.py` (207行): 因子质量校验
- `backtesting/attribution.py`: **新增** 271行（归因分析）
- `backtesting/execution.py`: **新增** 78行（执行分析）
- `backtesting/market_impact.py`: **新增** 31行（市场冲击）
- `backtesting/walk_forward.py`: **新增** 268行（滚动回测）
- `core/config.py`: **新增** 336行（配置模块）
- `core/utils.py`: +106行
- `data_quality/verify.py`: **删除** 204行

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 代码规模 | P1 | 单 commit 新增 2769 行，跨越 37 个文件，review 负担极大 |
| 数据质量 | P1 | `data_quality/verify.py` 被删除，原本的校验逻辑需要确认是否已有替代方案 |
| 新模块风险 | P2 | `evaluation/` 下新增 4 个大模块无对应测试文件 |
| 提交信息 | P3 | 无实际描述 |

---

### Commit 6: `85522ac` — 18:25 ⚠️ **高风险**
- **文件**: 549 | **变更**: +48,257 / -18,811
- **涉及模块**: 几乎所有模块

**变更内容**:
- 549 个文件变更，占整个代码库很大比例
- `backtesting/` 目录几乎所有文件有更新
- `tests/` 大量测试文件更新
- 核心模块（core, data, factors）均有大范围改动

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 单提交规模 | **P0** | **549 个文件、+48k/-18k 行**，这是整个分析周期中最大的 commit。极难 review，极可能引入回归 |
| 提交粒度 | **P1** | 如此大规模的变更应拆分为多个小提交，现在导致任何问题都无法精确 bisect |
| 代码回滚 | **P1** | 如果此 commit 引入问题，回滚会影响后续所有 commit |
| 提交信息 | P3 | 无实际描述，无法知道此 commit 的意图 |
| 测试一致性 | P2 | 测试文件大量更新（+218/-150），需确认所有测试与新逻辑一致 |

---

### Commit 7: `bf1ae21` — 18:03 ⚠️
- **文件**: 54 | **变更**: +5,724 / -2,867
- **涉及模块**: cli_commands, data, factor_compute, mining, scripts

**变更内容**:
- `cli_commands/audit.py`: **删除** 720行
- `cli_commands/factor.py`: **删除** 1633行
- `cli_commands/research.py`: **大量重构** +968/-153
- `factor_compute/cli/` 目录: 各个子命令文件大幅扩展
- `data/akshare_adapter.py`: +76 行（龙虎榜明细数据）
- `factors/expression/safe_eval.py`: **新增** 85行（安全表达式求值）
- `mining/dedup.py`: **新增** 32行
- `scripts/` 目录调整: 从根目录移至 `scripts/debug/`

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 删除文件 | **P0** | 删除 `cli_commands/audit.py` (720行) 和 `cli_commands/factor.py` (1633行)，没有说明功能是否迁移到新的 CLI 结构或已废弃 |
| 重构风险 | **P1** | `factor_compute/cli/` 下各子命令大幅扩展，可能引入 CLI 接口不兼容 |
| 表达式安全 | P2 | `safe_eval.py` 新增安全求值功能，需要仔细审查注入防护 |
| 脚本移动 | P2 | 脚本从根目录移到 `scripts/debug/`，可能破坏自动化流程 |
| 提交信息 | P3 | 无实际描述 |

---

### Commit 8: `d67e2f3` — 16:19 ⚠️
- **文件**: 31 | **变更**: +4,828 / -978
- **涉及模块**: backtesting, core, data, factor_compute, ml/v2, docs

**变更内容**:
- `factor_compute/cli/` 多个子命令文件 **新增**（~1,900 行）
- `data/field_merge.py`: **新增** 385行（数据字段合并逻辑）
- `data/merge_configs.py`: **新增** 318行（合并配置）
- `data/router.py`: +195行
- `ml/v2/data/pit_panel.py`: +183行
- `docs/supplement_data_integration.md`: **删除** 212行
- `docs/duplicate_fields_report.md`: **新增** 203行

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 代码规模 | P1 | +4,828 行，包含大量新功能代码但缺少测试 |
| 删除文档 | P2 | 删除 `supplement_data_integration.md`，集成文档丢失 |
| 提交信息 | P3 | 无实际描述 |
| 新功能 | P2 | `factor_compute/cli/` 大幅扩展但无对应测试 |

---

### Commit 9: `948aedc` — 14:56
- **文件**: 46 | **变更**: +1,390 / -4,464
- **涉及模块**: backtesting, cli_commands, core, data, evaluation, mining, scripts

**变更内容**:
- `core/field_mapping.py`: **删除** 1011行
- `core/__init__.py`: 移除空检查
- `data/akshare_adapter.py`: 重构（+140/-86）
- `core/cache/store.py`: 小幅精简
- 新增根目录脚本: `fix_direct.py` (274行)
- 删除 `issue.txt` (205行)

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 删除核心文件 | **P1** | 删除 `core/field_mapping.py` (1011行)，这是字段映射的核心逻辑，需确认所有引用已迁移 |
| 提交信息 | P3 | 无实际描述 |
| 根目录脚本 | P2 | `fix_direct.py` (274行) 放在项目根目录，不符合 CLAUDE.md 规范 |
| 冗余文件清除 | P3 | 删除 `issue.txt` 是好的清理动作 |

---

### Commit 10: `7fa9d5e` — 13:36
- **文件**: 41 | **变更**: +492 / -3,401
- **涉及模块**: core, mining

**变更内容**:
- `core/interfaces/` 目录: **整体删除**（~34 个文件，~2,000+ 行）
- `mining/explore/`: 多个小修改

**风险评估**:
| 类别 | 等级 | 说明 |
|------|------|------|
| 删除接口层 | **P1** | 整个 `core/interfaces/` 目录被删除，包含 market_data, financial, macro, auxiliary, valuation 等所有接口。需确认功能已完全迁移或不再需要 |
| 架构重构 | **P1** | 这是重大的架构变更——从基于接口的数据访问模式转向 adapter 模式 |
| 提交信息 | P3 | 无实际描述 |

---

## 风险汇总

### 按等级分布

| 等级 | 数量 | 说明 |
|------|------|------|
| P0 (紧急) | 2 | 提交 6 的超大变更 (549 files)；删除未说明的大文件 |
| P1 (高风险) | 11 | 核心文件删除、接口清除、架构重构、无测试覆盖的新功能 |
| P2 (中等风险) | 12 | 代码逻辑变更、性能问题、依赖变更、缺少测试 |
| P3 (低风险) | 10 | 提交信息缺失、文档变更、规范问题 |

### 最关键的高风险提交（按严重程度）

1. **Commit 6 (`85522ac`)** — **P0**: 549 文件，48k+ 新增行，18k+ 删除行。巨型单体提交，无法有效 review 和 bisect
2. **Commit 7 (`bf1ae21`)** — **P0**: 删除 2353 行 CLI 代码（audit.py + factor.py），无任何迁移说明
3. **Commit 10 (`7fa9d5e`)** — **P1**: 删除整个 `core/interfaces/` 接口层（34 文件，2000+ 行），重大架构变更
4. **Commit 4 (`877d4a4`)** — **P1**: 删除 `full_data_source.py` 和 `data_fetch/`，重构数据层导出

### 所有提交共性问题

| 问题 | 影响 |
|------|------|
| **所有 10 个提交信息都是 "dr"** | 无法从提交信息了解变更意图，严重违反 Git 最佳实践 |
| **无测试协作** | 大规模新增代码（pipeline、evaluation 模块）缺少对应测试 |
| **单体提交偏大** | 多个提交包含 1000-48000 行变更，应拆分为更小粒度 |
| **统一作者** | 所有提交由 Agent 完成，缺少人工 review |

---

## 模块变更统计

| 模块 | 新增行数 | 删除行数 | 净变化 |
|------|---------|---------|-------|
| factors | 10,318 | 3,774 | +6,544 |
| data | 12,579 | 4,323 | +8,256 |
| ml | 8,398 | 3,831 | +4,567 |
| factor_compute | 5,540 | 1,361 | +4,179 |
| evaluation | 3,157 | 964 | +2,193 |
| cli_commands | 2,738 | 3,095 | -357 |
| core | 2,041 | 4,700 | -2,659 |
| backtesting | 2,013 | 391 | +1,622 |
| scripts | 2,779 | 429 | +2,350 |
| tests | 2,642 | 1,305 | +1,337 |
| pipeline | 1,376 | 231 | +1,145 |
| mining | 1,468 | 583 | +885 |

---

## 建议关注事项

1. **提交信息规范**：所有提交信息统一为"dr"，严重不达标。建议建立 commit message 规范模板
2. **提交粒度**：Commit 6 的 549 个文件变更应拆分为至少 5-10 个小提交
3. **代码删除追溯**：`core/interfaces/` (Commit 10)、`cli_commands/audit.py` + `factor.py` (Commit 7)、`data/full_data_source.py` (Commit 4) 的删除需要确认是否完全等价迁移
4. **新功能测试覆盖**：pipeline 模块、evaluation/ 下 4 个新模块、factor_compute/cli/ 新增命令均无对应测试文件
5. **回滚风险**：如果 Commit 6 引入问题，回滚会导致其后所有提交丢失
