# Scripts 全景分类报告

生成时间: 2026-07-13 | 698 文件 / 264,638 行 / 121 MB

## 目录分布

| 目录 | 文件数 | 行数 |
|------|--------|------|
| root (scripts/*.py) | 345 | 128,139 |
| research/ | 197 | 86,591 |
| strategy_a/ | 30 | 9,487 |
| data/ | 33 | 8,288 |
| migrate/ | 26 | 4,011 |
| debug/ | 21 | 5,135 |
| archive/ | 13 | 10,234 |
| strategy_b/ | 5 | 1,199 |
| generated/ | 4 | 92 |
| fix_data/ | 4 | 506 |
| 其他 (adhoc/sentiment/strategy/factors_custom/audit/verify/validation/training/analysis) | 20 | 10,956 |
| **总计** | **698** | **264,638** |

---

## 功能分类

### 1. research_experiments (147 文件, 67k 行)
**内容**: 因子回测、情绪周期、最优策略探索、C7 设计、alpha 多因子等。大量拷贝粘贴链 (best_strategy_v1~v7, bt_final_v1~v7 等)。

**设施使用**: FC=52 (35%) / FE=29 (20%) — 在非 fusion 类中最高

**典型文件**: `design_c7_2state.py`, `backtest_sentiment_final_v4.py`, `beta_alpha_multifactor_v2.py`, `bt_final_v7.py`, `validate_preemptive_strategies.py`

**建议**: 
- 保留为研究参考，不移入 analysis_v2
- 清理同主题多版本：每个主题保留最后一个版本，其余归档
- 情绪周期类 (18 个) 移到 `scripts/research/` 下统一管理

---

### 2. research_fusion (52 文件, 21k 行) ⭐ 最佳实践
**内容**: 因子融合研究 — agent01~10 (22 个) + fusion_01~10 (20 个) + strategy_fusion fuse_01~10 (10 个)。覆盖 IC加权、风险平价、Black-Litterman、LightGBM、Kalman滤波、收缩估计等 10 种融合方案，每方案对比等权 baseline。

**设施使用**: FC=49 (94%) / FE=37 (71%) — 全项目最高

**典型文件**: `agent01_str_multiperiod.py`, `fuse_03_black_litterman.py`, `f07_ml_lightgbm.py`, `agent10_summary.py`

**建议**: ⭐ **最有迁移价值**。这些脚本有清晰的结构（加载→计算→对比→输出），适合：
- 将 10 种融合方法抽象为 `analysis_v2/fusion/` 模块
- `FactorCache.with_returns()` + `FactorEval.ic()` + 自定义 fusion 逻辑 → 生成 result.json + report.md
- 是 CLI `research fusion` 子命令的天然候选

---

### 3. evaluation_factor_work (135 文件, 47k 行)
**内容**: 因子评估、验证、审计。包含 archive 目录中已废弃的 `comprehensive_factor_eval_v1~v7` (全部用 FC+FE，同一模板拷贝 7 次) 和 `framework_evaluate_v2~v6`。

**设施使用**: FC=39 (29%) / FE=26 (19%)

**典型文件**: `_reference_script_eval.py` (API 参考脚本), `eval_all_factors_v2.py`, `run_four_cat_eval.py`

**建议**:
- Archive 目录的 13 个文件全部已标记 DEPRECATED，可安全删除（内容已被 CLI `eval comprehensive` 覆盖）
- `_reference_script_eval.py` 保留为核心参考脚本
- 其余评估脚本数量过多（135 个），建议只保留使用 FactorCache 的 ~39 个，其余归档

---

### 4. misc_uncategorized (108 文件, 38k 行)
**内容**: 最杂的类别。包含各种 agent 脚本、单次分析脚本、工具脚本。

**设施使用**: FC=16 (15%) / CLI=6 (6%)

**典型文件**: `agent10_integrate_v2.py`, `analyze_index_invest.py`, `build_state_panel.py`, `computing_bonus_trend.py`
**反模式**: `append_active_funds.py` (硬编码 tushare token)

**建议**: 逐个审查，大部分是一次性脚本可删除。识别可复用的工具脚本移到对应子目录。

---

### 5. backtest_pipeline (52 文件, 18k 行)
**内容**: 回测流水线脚本。

**设施使用**: FC=14 (27%)

**典型文件**: `backtest_all_strats_v3.py`, `long_short_backtest.py`, `full_oos.py`

**建议**: 大部分已被 CLI `backtest` 命令覆盖。`backtest_all_strats_v1~v3` 是拷贝演变链，保留最新版本即可。

---

### 6. strategy_misc (29 文件, 17k 行)
**内容**: 策略代码 — best_strategy 系列 (7 版本), alpha_strategy_engine, composite_5factor 等。

**设施使用**: FC=5 (17%)

**典型文件**: `best_strategy.py`, `best_strategy_v4.py`, `composite_5factor.py`, `build_best_5factor.py`

**建议**: 
- `best_strategy` 系列保留最后一个版本，其余归档
- `composite_5factor.py` 如果对应 `composite_fscore_quality` 因子，应确保策略逻辑和因子计算一致

---

### 7. sentiment_cycle (18 文件, 11k 行)
**内容**: 情绪周期实验 — S1 溢价率 / S2 封板质量 / S3 择时。

**设施使用**: FC=0 / FE=0 — 完全不使用框架设施

**典型文件**: `s1_premium_rate_momentum.py`, `s2_seal_quality_premium.py`, `s3_regime_timing_backtest.py`, `sentiment_cycle_complete_v2.py`

**建议**: 大量自己算因子和评估，是迁移到 FactorCache + FactorEval 的理想候选。逻辑有价值但代码质量低。

---

### 8. strategy_a_b (35 文件, 11k 行)
**内容**: D1D3 短线 POC + Strategy B。有 `lib/`, `src/`, `tests/`, `verify/` 等子结构，半条理化。

**设施使用**: FC=0 / FE=0 — 完全不使用框架设施

**典型文件**: `strategy_a/d1d3_short_horizon_poc.py` (3237 行), `strategy_a/lib/d1d3_data.py`, `strategy_b/backtest_b.py`

**建议**: D1D3 POC 单文件 3237 行是典型的巨石脚本。有 `src/` 重构但未完成。需评估策略有效性后决定是否继续推进。

---

### 9. data_management (41 文件, 11k 行)
**内容**: 数据回填、下载、清理、审计。

**设施使用**: FC=3 (7%) — 几乎不使用框架

**典型文件**: `audit_all_data.py`, `deep_data_audit.py`, `compute_factors_june.py`, `resample_fast.py`
**反模式**: `download_missing_data.py` (硬编码 token), `save_akshare_data.py`

**建议**: 数据操作类脚本应迁移到 CLI `data` 子命令或被 `factor_batch.run()` 替代。`resample_fast.py` 有价值可提取为工具函数。

---

### 10. data_migration (30 文件, 5k 行)
**内容**: 一次性数据迁移脚本 — migrate_00~99 系列。

**设施使用**: FC=0 — 合理（迁移不需要因子框架）

**典型文件**: `migrate_base.py`, `run_all_migrations.py`, `verify_all_migrations.py`

**建议**: 一次性迁移已完成，保留为审计记录。`migrate_base.py` 是好的基类设计模式。

---

### 11. debug_trash (22 文件, 6k 行)
**内容**: 调试/审计临时脚本。`fix_track1_v1~v5` (同一问题迭代 5 次), `corr_check.py/2.py`, `audit_*`.

**设施使用**: FC=12 (55%) — 虽然用设施，但仍是临时性

**建议**: **建议删除**。审计结果已用过，fix_track1 问题应已解决。必要时从此报告恢复。

---

### 12. 其余小类
| 类 | 文件 | 行数 | 说明 |
|----|------|------|------|
| archive_deprecated | 13 | 10,234 | comprehensive_factor_eval v1-v7 + framework_evaluate v2-v6, 全部用 FC+FE, **可删除** |
| report_generation | 9 | 2,135 | 批量报告生成, 3/9 用 FC |
| adhoc_tools | 3 | 391 | HTML 报告 adhoc 运行器 |
| generated | 4 | 92 | CLI 自动生成的回测 stub, **用完即删** |

---

## 反模式统计

| 反模式 | 数量 | 说明 |
|--------|------|------|
| 自己下载数据 (import akshare/tushare/baostock) | 13 | 其中 4 个硬编码 token |
| 自己算因子 (.rolling/.shift 不用 FactorCache) | 53 | |
| 自己算 IC/评估 (spearmanr/corr 不用 FactorEval) | 38 | |
| 直接读 parquet (不用 FactorCache/StoreManager) | ~282 | 来自之前统计 |
| 硬编码 tushare token | 4 | `append_active_funds.py`, `download_missing_data.py`, `backfill_fund_portfolio.py`, `save_akshare_data.py` |

---

## 设施采用率排名

| 类别 | FactorCache 使用率 | FactorEval 使用率 | 评级 |
|------|-------------------|-------------------|------|
| research_fusion | 94% | 71% | ⭐⭐⭐ 优秀 |
| archive_deprecated | 100% | 100% | (都是同一模板) |
| debug_trash | 55% | 9% | ⭐⭐ (虽然是临时的) |
| evaluation_factor_work | 29% | 19% | ⭐ |
| backtest_pipeline | 27% | 4% | ⭐ |
| research_experiments | 35% | 20% | ⭐ |
| misc_uncategorized | 15% | 7% | ❌ |
| data_management | 7% | 0% | ❌ |
| sentiment_cycle | 0% | 0% | ❌ |
| strategy_a_b | 0% | 0% | ❌ |
| data_migration | 0% | 0% | 合理 (一次性的) |

---

## 建议行动计划

### P0: 立即清理 (安全删除, ~40 文件, ~16k 行)
1. **debug/** — 删除全部 21 个文件 (audit 已完成, fix_track1 问题已解决)
2. **archive/** — 删除全部 13 个文件 (已被 CLI `eval comprehensive` 替代)
3. **generated/** — 删除全部 4 个回测 stub
4. **scripts/ 根目录** — 删除 `backtest_all_strats.py` / `backtest_all_strats_v2.py` (保留 v3)

### P1: 版本链去重 (保留最新版, ~30 文件可归档)
- best_strategy 系列: 保留 v4, 删除 v1-v3
- comprehensive_factor_eval: 已在 archive, 确认不需要后删除
- run_all_backtests: 保留 v5, 删除 v2/v4
- validate_final: 保留 v3, 删除 v1-v2
- compare_c7: 保留 v3, 删除 v1-v2

### P2: 迁移到 analysis_v2 (最有价值的候选)
1. **research/fusion_agents/** + **research/fusion/** (52 文件) → `analysis_v2/fusion/` 模块
   - 10 种融合方法抽象为可复用类
   - CLI: `analysis-v2 research fusion <method>` 
2. **scripts/_reference_script_eval.py** → `analysis_v2/api.py` 参考 (已关联)
3. **scripts/data/resample_fast.py** → `analysis_v2/data/` 工具函数
4. **scripts/adhoc/run_factor_report.py** → CLI `research html-report` (已存在)

### P3: 重构候选 (有价值但需重写)
1. **sentiment_cycle/** (18 文件) — 用 FactorCache + FactorEval 重写 S1/S2/S3 回测
2. **strategy_a/** — D1D3 POC 3237 行巨石拆分为模块
3. **composite_5factor.py / build_best_5factor.py** — 与 `composite_fscore_quality` 对齐

