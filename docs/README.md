# docs/ — 文档索引

> 最后更新: 2026-07-02
> 总数: 65 份（不包含 docs/archive/ 归档）

---

## 目录结构

```
docs/
├── README.md          ← 本文件
├── adr/               # 架构决策记录（1 份）
├── design/            # 设计文档（27 份）
│   ├── 架构类         # 系统架构、基础设施、并发、pipeline
│   └── 领域设计类     # 因子、信号、评价、策略
├── plans/             # 路线图与计划（5 份）
├── refactor/          # 重构方案（2 份）
├── reference/         # 参考手册与分析报告（24 份）
└── tasks/             # Agent 任务手册（7 份）
```

---

## 一、架构设计 — docs/design/（架构类）

系统"怎么搭"的：基础设施、并发、pipeline、存储、表达式引擎、补丁。

| 文档 | 行数 | 说明 |
|------|------|------|
| `architecture_cleanup_plan_20260702.md` | 249 | 架构清理修复方案（factors/signals/evaluation 等） |
| `concurrency-simplification-design.md` | 287 | 并发模型简化——消除三层嵌套线程池 |
| `data-layer-refactor-plan.md` | 429 | data + data_download 重构方案 |
| `interface_standardization_design.md` | 127 | 接口标准化——只做两件事 |
| `live-trading-design.md` | 1539 | 实时交易模块设计（从因子到下单） |
| `theme-verification-system-design.md` | 1178 | 主题验证系统设计 |
| `pipeline-perf-optimization-plan.md` | 720 | Pipeline 性能优化方案 |
| `expression-engine-operator-integration-design.md` | 528 | 60+ 表达式算子集成设计方案 |
| `factor-vectorize-infra-design.md` | 339 | 因子向量化基础设施（OHLCV 已完成） |
| `eval-backtest-refactor-design.md` | 618 | eval-backtest 重构设计（对标 AlphaPurify） |
| `eval-enhancement-design.md` | 959 | evaluation 能力增强（6 项核心能力） |

---

## 二、领域设计 — docs/design/（领域设计类）

系统"做什么"的：因子计算、信号检测、评价体系、策略层。

| 文档 | 行数 | 说明 |
|------|------|------|
| `factor-batch-design.md` | 513 | 因子离线批量计算（替代 factor_compute） |
| `factor_synthesis_plan.md` | 458 | 因子合成方案（表达式 DSL + composite） |
| `design_frozen_eval_and_premium_harvesting.md` | 441 | 冻结评估流水线 + 诚实基线 + 溢价收取 |
| `design_invariant_mining.md` | 635 | Data-Invariant 关系与因子挖掘方法论 |
| `dim_alpha_strategy_plan.md` | 393 | 维度 Alpha 策略落地方案 |
| `design_strategy_layer.md` | 384 | 补全策略级分析盲区 |
| `etf_fund_evaluation_framework.md` | 803 | ETF & 基金综合评价体系 |
| `portfolio-dimensions-design.md` | 550 | 15 维度因子体系设计 v4 |
| `validation_preemptive_strategies.md` | 226 | 预判型因子验证报告 |
| `news_signal_plan.md` | 99 | 新闻数据源与信号构造方案 |
| `expression_grammar.md` | 302 | 表达式语法参考（QuantGPT 接口规格） |
| `signal_design.md` | 911 | 信号系统设计 |
| `m4_m5_design.md` | 212 | M4/M5 信号设计 |
| `evaluation_framework.md` | 323 | ETF+主动基金综合评价框架 |
| `factor-storage-layers.md` | 376 | 因子存储层级与优先级合并 |

---

## 三、路线图 — docs/plans/

| 文档 | 行数 | 说明 |
|------|------|------|
| `alpha_engineering_roadmap_20260630.md` | 275 | 因子工程路线图 |
| `code_as_training_data_roadmap_20260701.md` | 368 | "代码即数据"路线图 |
| `data_acquisition_plan_v4.md` | 282 | 数据获取计划（v4） |
| `plan_20260702_freeze_baseline.md` | 268 | 基线冻结计划 |
| `task_automation_plan_20260701.md` | 317 | 任务自动化计划 |

---

## 四、重构方案 — docs/refactor/

| 文档 | 行数 | 说明 |
|------|------|------|
| `evaluation_split.md` | — | evaluation 模块拆分方案 |
| `factor_engine_merge.md` | — | 因子引擎合并方案 |

---

## 五、参考手册与分析报告 — docs/reference/

### 参考手册类（大/生命周期长）

| 文档 | 行数 | 说明 |
|------|------|------|
| `data_dictionary.md` | 1677 | 数据字典 |
| `factor-system-overview-2026-05-05-1612.md` | 6961 | 因子系统全览 |
| `factor_mapping.md` | 971 | 因子映射表 |
| `factor_data_matrix.md` | 434 | 因子数据矩阵 |
| `factor_synthesis_guide.md` | 440 | 因子合成指南 |
| `factor_synthesis_results.md` | 188 | 因子合成结果 |
| `数据源字段血缘完整文档.md` | 1334 | 字段血缘关系 |
| `系统问题清单.md` | 88 | 系统已知问题追踪 |

### 分析报告类（一次性研究输出）

| 文档 | 行数 | 说明 |
|------|------|------|
| `alpha_autopsy_complete.md` | 651 | 1293 因子解剖报告 |
| `alpha_source_analysis.md` | 469 | Alpha 来源分析 |
| `analysis_review_20260630.md` | 645 | 分析复核 |
| `champion_factors_catalog.md` | 388 | 冠军因子目录 |
| `composite_factor_mining_report.md` | 354 | 复合因子挖掘报告 |
| `composite_factor_productionization.md` | 612 | 复合因子生产化 |
| `duplicate_fields_report.md` | 251 | 重复字段报告 |
| `factor_nan_report.md` | 283 | 因子 NaN 统计报告 |
| `FOUR_DIMENSION_EVAL.md` | 240 | 4D→6D 市场评估扩展 |
| `four_dimensions_v4_eval_summary.md` | 205 | 四维度 v4 评估总结 |
| `fusion_produces_new_factors_review.md` | 302 | 融合因子审查 |
| `market_dimension_analysis.md` | 2493 | 市场维度分析 |
| `QuantGPT因子接入评估报告_v3.md` | 503 | QuantGPT 因子接入评估 |
| `research_gap_analysis_20260702.md` | 194 | 研究缺口分析 |
| `trend_momentum_analysis.md` | 658 | 趋势动量分析 |

---

## 六、任务手册 — docs/tasks/

| 文档 | 说明 |
|------|------|
| `backtest.md` | 回测 SOP |
| `data_sync.md` | 数据同步流程 |
| `error_recovery.md` | 错误恢复急救手册 |
| `factor_eval.md` | 因子评估任务 |
| `factor_mining.md` | 因子挖掘任务 |
| `ml_train.md` | ML 训练任务 |
| `report.md` | 报告生成任务 |

---

## 七、归档 — docs/archive/

已完结/不再维护的设计文档，保留供历史参考：

| 原文档 | 归档原因 |
|--------|----------|
| `thread_path_io_optimization_plan.md` | 状态标记"已完成"，实际方案已实现 |
| `batch-ctx-race-condition-fix.md` | 具体 bug 的 post-mortem，修复已落地 |
| `store_lifecycle_plan.md` | 对应 lifecycle.py，方案已落地 |
| `store_schema_registry_plan.md` | 对应 schema_registry.py，方案已落地 |
| `factor-vectorize-migration-plan.md` | 系列合并：内容并入 `infra-design.md` |
| `factor-vectorize-parallel-migration-plan.md` | 系列合并：内容散布在 git commit 中自证 |
| `pipeline-memory-streaming-write-design.md` | 系列合并：内容已作为 `perf-plan.md` 附录 |

---

## 版本对应

- 设计文档 → 实现代码: 通过文件命名与包结构对应
- 参考手册 → 运行时状态: 部分含有"截至日期"标注
- 任务手册 → CLI 行为: 每条命令在生成时已通过 `--help` 实测验证
