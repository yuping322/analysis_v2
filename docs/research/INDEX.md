# docs/research/ — 调研库存档状态索引

> **单一真相源**(canonical index)。任何想了解"docs/research/ 里有什么 / 哪些能信 / 哪些过期",先读这份。
>
> **生成**: 2026-07-30 (基于 65 个文件的逐文件审计)
> **覆盖**: 2025-07 ~ 2026-07-30 / factor / strategy / factor-batch / pipeline / data-quality

---

## 0. 一页结论

| 类别 | 文档数 | 比例 | 说明 |
|---|---:|---:|---|
| **已实现** | 约 22 | ~35% | 代码 + 数据已落地,生产或评估管线在跑 |
| **合理但还没实现** | 约 14 | ~22% | 方案完整,有明确下一步,卡数据/工程/人力 |
| **过时 / 被取代** | 约 18 | ~28% | 与当前事实冲突,只剩历史快照价值 |
| **悬空 / 无法判定** | 11 | ~17% | 报告 vs 综合状态口径冲突,需核实 |

最危险的误导:**过时类别里前 5 条**(可转债整路线 + RESEARCH 全表 + bplus 假设 + ammo_pivot §4.2 + strategy_patterns_status 路径)——任一份都能把人引到已经被关掉的方案上去。
最值得立刻动的:**合理类别里前 4 条**(ST PIT 重建 / human picks / M4 paper slippage / 公告 PIT 回补)——会直接解开当前的 G2/G4/G6/G7 INDETERMINATE 状态。

---

## 1. 已实现 — 代码/数据到位,在用

### 1.1 因子层 (`analysis_v2/factors/`)

| 研究线 | 因子文件 | 评估文件 | 实现状态 |
|---|---|---|---|
| CPV 价量 | `cpv.py` | `cpv_ic_report.md` + `cpv_intraday_vs_proxy_comparison.md` | ✅ P0 (OOS IC -0.112) |
| 行业反转 | `industry_reversal.py` | `industry_reversal_ic.md` + `industry_reversal_production_registration.md` | ✅ P0 监控运行中 |
| Salience 凸显 | `salience_str.py` | `salience_str_production_registration.md` | ✅ P1 csi1000 |
| 防御事件 (涨停生态) | `defense_event.py` + `events.py` | `strategy_patterns_status.md` | ✅ |
| Smart money (空头对冲) | `smart_money_20.py` | `smart_money_ic.md` | ⚠ 已注册,全负 IC,做空头 |
| 筹码分布 | `chip_distribution.py` | `chip_distribution_ic_report.md` | ⚠ sign flip |
| 龙虎榜 5 因子 | `dragon_tiger.py` | `bplus_unmined_summary_20260724.md` | ⚠ 样本 60d |
| ETF Beta / Alpha | `etf_beta_*.py` / `etf_alpha_*.py` | `etf_beta_ic.md` + `etf_beta_ic_real.md` | ⚠ etf_trend_r2 OOS 强 |
| **CCI/oscillator 全军覆没** | `factors/oscillators/` 等 28 因子 | `factor_backtest_diagnostic_20260730.md` (新增) | ❌ 6 config × 28 因子 = 168 次回测, 0/168 正 Sharpe,建议放弃 CCI/Aroon/BBIC 改用趋势/基本面 |
| CGO 处置 | `capital_gain_overhang.py` | `cgo_disposition_ic.csv` | ❌ OOS 数据缺 |
| 分析师修订 | `consensus_revision.py` | `consensus_revision_ic.md` | ❌ 缺真数据 |
| CTA 期货 | `cta_factors.py` | `cta_basis_ic.csv` | ⚠ 单合约代理 |
| 跨资产 | `cross_asset_*.py` | `cross_asset_momentum_ic.csv` | ⚠ |
| CB 可转债 | `cb_factors.py` | `cb_factors_ic.md` + `cb_alpha_ic.md` | ❌ 路线已 Kill |
| 新闻情绪(7 模块) | `news_factors / news_v2_factors / news_alpha / news_event / news_structure / sentiment / sector_news` | `news_sentiment_alpha_design_20260727.md` | ✅ 代码 6300 行 |
| ETF 择时(10 维度 24 因子) | `factors/etf_timing/{dimension}/` | `etf_timing/final_report.md` | ✅ GATE 1 通过 |

### 1.2 策略层 (`analysis_v2/strategies/` + `analysis_v2/ml/platform/components/rules/`)

| 组件 | 位置 | 文件 |
|---|---|---|
| ETF 择时策略族 | `strategies/etf_timing_gated.py` | 7 策略,ETFD4NorthCompositeStrategy 进 GATE 2 paper trading |
| Industry Rotation V1 | `strategies/industry_rotation.py` | `use_news_gate` 实际过滤逻辑(见 `news_sentiment_integration_summary_20260729.md` §3) |
| 事件规则(6 条) | `ml/platform/components/rules/event_trading_rules.py` | LimitUp / 反包 / 集合竞价 buy/sell 规则 |
| Regime 门控 | `ml/platform/components/rules/regime_gating_rules.py` | 6 regime × 8 style 常数表 |
| RSRS 门控 | `ml/platform/components/rules/rsrs_gate_rules.py` | ETF 模板的择时入口 |
| Industry rotation 实证 | `industry_rotation_research/04_final_report.md` | OOS Sharpe 1.539,SOP ready |
| ETF 26 标的 + IC evaluator | `scripts/research/etf_timing/` | `eval_etf_timing_ic.py` + `run_backtest_fast.py` |

### 1.3 数据管线 (`analysis_v2/data/` + `scripts/news_sentiment/` + `scripts/auction_minute_data/`)

| 管线 | 模块 | 触发 |
|---|---|---|
| 新闻情绪 raw 采集 | `data/news/raw_collector.py` + `scripts/news_sentiment/daily_collect.py` | launchd 每工作日 16:30 |
| Entity linking + sentiment 3 模式 (rule/hybrid/llm) | `data/news/{entity_linking,sentiment_scorer,llm_scorer,llm_client}.py` | 默认 rule(零成本) |
| Industry / concept news 聚合 | `data/news/{sector_aggregator,concept_extractor}.py` + 三层 adapter 对称 | 写 `market_data/daily/industry_news_sentiment/` |
| 集合竞价快照 (Tencent provider) | `scripts/auction_minute_data/pipeline.py` | launchd 09:25:30 + 09:30:30 |
| 公告 PIT 前置 | `scripts/research/announcement_pit/` | D0 巨潮核实开工(估 3 天) |

### 1.4 评估与监控 (`analysis_v2/evaluation/`)

| 组件 | 文件 | 状态 |
|---|---|---|
| Industry reversal daily monitor | `monitor_industry_reversal.py` | 跑中,ind_rev_20d/60d OK |
| Factor momentum governance | `factor_momentum.py`(在 `factors/` 下) | 模块就绪,接入待做 |
| 13 个独立 IC eval 脚本 | `evaluation/{eval_cpv_ic,eval_chip_distribution,eval_news_sentiment,eval_dragon_tiger,eval_consensus_rev_ic,eval_cgo_disposition,eval_salience_str_ic,eval_etf_beta,run_intraday_cpv_eval,eval_industry_reversal,eval_etf_beta_ic,eval_cta_futures,run_ic_eval}.py` | 全部到位 |
| B+ 未开采方向快检 | `scripts/research/bplus_unmined_20260723/`(15 个脚本) | Phase A/B/C kill-gate 跑通 |
| 28 因子批量回测 | `scripts/backtest/run_batch_backtest.py` | 跑通(全负待 direction 反测) |
| IS/OOS + conditional IC + W1.2 全库扫描 | `scripts/research/{industry_multi_factor_ic,industry_multi_horizon_ic,industry_w1_v3_n_sensitivity_wf,industry_oos_locked_recheck}.py` 等 100+ 脚本 | 实际跑过 1468 因子 / 109 FDR 显著 |
| Wide universe (`HS300+ZZ500`) | `analysis_v2/cli_commands/etf.py` 的 `--universe hs300_zz500` | 已生产,w3.1 文档记录 +21% Sharpe |

### 1.5 已被证伪但仍保留(可作为反例)

研究完成后留下的 negative result 也有存档价值:

- **资金流不领先 Regime** — `research_findings_consolidated.md` 三个 v1/v2/v3 版本论证,2026-07-03 三轮后定证伪
- **CB 双低/溢价率/YTM 因子** — `cb_factors_ic.md` 9 因子全部 IS→OOS 过拟合
- **B5 分析师修订 price-proxy** — `analyst_revision_proxy_ic.md` 7 因子 IS→OOS 符号全部翻转
- **3 条完全证伪**: 资金流领先 Regime / 溢价率×资金流 / Smart Money 正向 (见 `comprehensive_research_status.md` §1.3)
- **`chip_distribution` 四因子 ρ ≥ 0.6 vs CGO** — 见 `bplus_unmined_summary_20260724.md` §2.2,Kill
- **CPV 与 pv_short_cycle ρ = -0.97** — 同上,完全重复,Kill

---

## 2. 合理但还没实现 — 方案完整,卡数据/工程/人力

按优先级 / 等待条件:

### 2.1 高优先(解开 INDETERMINATE 状态)

| 任务 | 等待 | 工作量 | 出处 |
|---|---|---|---|
| **M3 ST PIT 历史重建** | 跨日 cross-check | 4-6 周 | `industry_rotation_research/15_gate1_decision.md` §2 |
| **M9 真实 human_picks** | 25-30 rebal 日人工填表 | 1-2 周 | 同上 §3.3 |
| **M4 paper trading slippage(12 周)** | paper 跑 12 周测滑点 | 12 周 | 同上 §5.1 |
| **公告 PIT 历史时刻回补 (D2)** | D0 完成后 | 1 周 | `announcement_pit_plan_20260723.md` §5 |

### 2.2 中优先(等数据累积)

| 任务 | 数据条件 | 出处 |
|---|---|---|
| News sentiment panel IC 评估(E1-E4) | ≥ 200 交易日积累(当前仅 4 天) | `news_sentiment_alpha_design_20260727.md` §4 |
| salience_str 标准 Eval 流程 | 当前 kill-gate PASS,没走 production Eval | `bplus_unmined_summary_20260724.md` §六 #2 |
| News sentiment 28 因子 direction='long_low' 反测 | 已就绪没跑 | `news_sentiment_integration_summary_20260729.md` §5.4 P0 |
| 龙虎榜 cron 累积到 180 天 | 当前 60 天 | `comprehensive_research_status.md` §四 B+2 |

### 2.3 设计稿阶段,需独立决策

| 任务 | 卡点 | 出处 |
|---|---|---|
| **H2 concept 概念级数据基础设施** | `concept_member` 只有 1 个 fetch_date,G7 DEFER | `industry_rotation_research/15_gate1_decision.md` §4 |
| **CB 路线重启** | tushare 开放历史 cb_daily | `conclusion_kill_0.md` §1 |
| **factor_dedup_25 champions 注入 FactorCache** | ENB=25 已诊断,未动手注入 | `factor_dedup_25_champions_20260722.md` |
| **Cascade P1-P6 端到端** | Gate 2 paper trading 缺数据 | `cascade_lr_v1_1_20260724.md` |
| **生产侧 `production/` 的 4 个 P0 缺陷** | OOS FAIL / 脱钩 / RC 算错 / PIT_PENDING | `RESEARCH_LINES_COMPARISON.md` §3.5 |
| **Stable Pipeline v10/v11** | YAML 工作树缺失,从未落地或被删 | `RESEARCH_LINES_COMPARISON.md` §2.8 |
| **Commercial 271 列因子集成 + Factor Governor Phase 1** | 设计稿 v1.0 没动 | `RESEARCH_LINES_COMPARISON.md` §2.10-11 |
| **Consensus snapshots 真实管道** | `scripts/cron/consensus_snapshot_daily.py` 写了未跑(见 §3.4) | `B6_status_audit.md` §3 |

---

## 3. 过时 — 已被证伪 / 与现状冲突

按"误导风险"高 → 低:

### 3.1 整批应迁 `docs/archive/` (不允许留主目录误导)

| 文件 | 过时原因 | 取代文档 |
|---|---|---|
| `convertible_bond_alpha_design_20260727.md` | 4-kill-gate 全失败,路线关闭 | `conclusion_kill_0~2.md` + `conclusion_gate_3.md` |
| `convertible_bond_alpha_execution_plan_20260727.md` | 同上 | 同上 |
| `cb_factor_research_20260719_215556.md` | Phase 1 早期探索,Kill 后无意义 | `convertible_bond_result_summary_20260729.md` |
| `cb_factor_research_20260719_220037.md` | 同上 | 同上 |
| `cb_factor_research_20260719_221319.md` | 同上 | 同上 |
| `cb_dashboard.md` | 同上 | 同上 |
| `RESEARCH_FULL_COMPARISON_V2.md` | 自认 v13 预测未兑现,csi1000 MDD -42% 是事实,文档本身有大量 INDETERMINATE | (无单一取代;近似状态在 `REGIME_GATE_AMMO_SUMMARY` 和 industry rotation 文档) |
| `RESEARCH_LINES_COMPARISON.md` | 同上 + 22 条"信任级"表里 8 条设计稿 (Stable Pipeline / Commercial / Governor / etc.) 都没动 | (综合状态见 `comprehensive_research_status.md`) |
| `bplus_unmined_directions_20260723.md` | 假设 CPV 与 pv_short_cycle 可能不重复,实际 ρ=-0.971 直接 Kill | `bplus_unmined_summary_20260724.md` |

### 3.2 自身被新版本取代(留主页有审计价值,但不能当现状表用)

| 文件 | 状态 | 与新版差距 |
|---|---|---|
| `comprehensive_research_status.md` (2026-07-20) | 已 10 天未更新 | B3/B5 状态与 `news_sentiment_integration_summary_20260729.md` 不一致 |
| `final_progress_summary.md` (2026-07-20) | 同上 | 同上 |
| `B6_status_audit.md` (2026-07-19) | 自我审计型 | B3 状态与 launchd 部署后实际口径不同 |
| ★ `strategy_patterns_status.md` | **整表严重失实** | (a) `ml/v3/rules/` 不存在,真位置 `ml/platform/components/rules/`;(b) `ml/v2/rule_library/configs/` 目录不存在,5 个 yaml 模板全仓库 0 命中;(c) 实际只有 .py 规则,无 YAML 模板 — **整张进度表不应再作为现状引用** |
| `eval_script_specs.md` | spec 已被超越 | 建议"新增 CB eval"已与 KILL 现实冲突 |
| `news_sentiment_ic_report.md` + `news_sentiment_ic_results.json` | 数据范围 42 天 | 当前已积累 60+ 天,IC 报告未刷新 |
| `chip_distribution_ic_report.md` | 与 bplus_summary 不一致 | 前者"2/4 通过" vs 后者"四因子全 Kill" |
| `ammo_exhaustion_and_dimension_pivot_20260727.md §4.2` | §4.2 "缺 entity linking + 情感打分"自已被 §1.2 修正 | `news_sentiment_alpha_design_20260727.md` §1.2 显式说"该判断过时,以本文为准" |

### 3.5 当日(2026-07-30)新增"严重不一致"

| 文件 | 状态 | 与新证据冲突 |
|---|---|---|
| `factor_backtest_diagnostic_20260730.md` | 当日诊断,168 次回测 0/168 正 | 是 28 因子批量回测的**否定证据**,但未在 INDEX.md §1.1 oscillator 行被显式记录;§2.1 修复建议(放弃 oscillator)未建 issue |

**裁定**: 该文件**不是过时**,是**新否证**。§1.1 振荡器类行已加 ❌ 标注 + 链接到此诊断;§2.3 候选 "28 因子 IC 评估替换 Sharpe 回测" 已由此诊断衍生。

### 3.3 自我承认的事故 / bug 诊断(留下价值高)

| 文件 | 性质 | 价值 |
|---|---|---|
| `INCIDENT_2025_factor_batch.md` | v1/v2/v3 三次全量重算 13h/16h/14h 挂死复盘 | **历史价值高**——下次金融 per-symbol 因子跑前先读 |

### 3.4 报告与综合状态口径冲突,需核实

| 冲突 | 文件 A | 文件 B | 建议裁定 |
|---|---|---|---|
| B3 新闻情绪是否 daily 跑 | `B6_status_audit.md` "⏳ 待积累 180d" | `news_sentiment_ops_20260728.md` launchd 已部署 | 以 B 为准(B 时更新) |
| consensus_snapshots 是否运行 | `B6_status_audit.md` "快照目录为空" | `comprehensive_research_status.md §六 任务 #4` "✅ 已完成" | 以 A 为准:看 .env 有无 token + dir 是否真有 parquet |
| v8 baseline Sharpe | `RESEARCH_LINES_COMPARISON.md §5.2` 0.448 (hs300) | `w31_wide_universe` 第 2.3 节 1.301(wide universe 之后) | 1.301 是后 baseline,但需在 README/CLAUDE 同步声明 |

---

## 4. 推荐处置

### 4.1 立即可做(零风险)

1. **建本 INDEX.md**(已完成): 把 65 文件的"陷阱地图"沉淀到 git
2. **核对 §3.4 三处冲突**: 1 小时,~3 个 run 命令就能确认
3. **核实 `ml/v2/rule_library/configs/*.yaml` 是否真存在或已并入 `ml/platform/components/rules/`**: 15 分钟

### 4.2 需用户拍板再动

| 项 | 选项 A | 选项 B |
|---|---|---|
| `convertible_bond_*` + `cb_factor_research_*` + `cb_dashboard.md` 6 文件 | 留主页(便于审计 history) | `git mv docs/research/{这些文件} docs/archive/` |
| `RESEARCH_*_COMPARISON*.md` 2 文件(自承 INDETERMINATE 表) | 同上 | `git mv` |
| `bplus_unmined_directions_20260723.md`(假设被证伪) | 留(配合 summary) | `git mv` |
| `ammo_exhaustion...md`(策略文档,但 §4.2 已过时) | 仅改正 §4.2 | 全迁 |
| `comprehensive_research_status.md` + `final_progress_summary.md` | 标"⚠️ 2026-07-20 已过期,见 INDEX §3.2" 横幅 | 迁 archive,统一由 INDEX.md 当 status |

### 4.3 长期建设

- `docs/research/INDEX.md` 应随每个新文件落地同步更新(规范当写入 `AGENTS.md` 的"调研档入库流程")
- 对 §2.1 四个 INDETERMINATE 的卡点建立 issue tracker,跟踪到 GATE 2 收口
- `docs/tasks/` 应补三本缺失 playbook:`news_sentiment.md` / `convertible_bond.md` / `auction_minute_data.md`

---

## 5. 验证证据来源

| 维度 | 来源 |
|---|---|
| 因子注册 | `analysis_v2/factors/__init__.py` 的 `_LAZY_FACTOR_MODULES` |
| 策略注册 | `analysis_v2/strategies/__init__.py` + `registry.py` |
| 数据管线落地 | `analysis_v2/data/news/` + `scripts/news_sentiment/` + `scripts/auction_minute_data/` |
| 监控运行 | `analysis_v2/evaluation/monitor_industry_reversal.py` + launchd plist |
| INDETERMINATE 状态 | `docs/research/industry_rotation_research/15_gate1_decision.md` |
| KILL 状态 | `docs/research/conclusion_kill_*.md` + `conclusion_gate_3.md` |
| 进度表 | `docs/research/comprehensive_research_status.md` |

---

## 6. 变更历史

- **2026-07-30** —— 初版(基于 65 文件逐文件审计,产出 22 已实现 / 14 合理待办 / 18 过时 / 11 悬空)
- **2026-07-30** —— §7 4 处冲突核实完成: B3 launchd 在跑(rule 模式,7/27 起累计 4 天) / consensus_snapshots 从未启动 / ml/v2/rule_library/configs 不存在
- **2026-07-30** —— §6.5 新增"严重失实"清单:`strategy_patterns_status.md` 整表 + `comprehensive_research_status.md §六 任务 #4` 失实
- **2026-07-30** —— §3.2 `strategy_patterns_status.md` 行升级为 ★ 严重失实
- **2026-07-30** —— review pass: 核实 §7.4 文件列表准确(10 .py: 8 规则 + rule_diagnostics + rule_registry);移除 §6 重复"初版"条目;二次确认 consensus_snapshots/ 目录与 scripts/cron/consensus_snapshot_daily.py 都不存在
- **2026-07-30** —— 二次审计发现遗漏:`factor_backtest_diagnostic_20260730.md` (8.4K, 6 config × 28 因子 = 168 次回测, 0/168 正 Sharpe) 未在 §1.1 振荡器类被覆盖。已加 ❌ 行 + §3.5 新增"当日严重不一致"。§1.4/§2.3 待补: 28 因子 IC 替换 Sharpe / 振荡器放弃建议未建 issue tracker
- **2026-07-30** —— bug fixes: (1) `news_sentiment` launchd plist 安装完成 (`~/Library/LaunchAgents/`,3 launchd jobs loaded);(2) `final_progress_summary.md` 任务清单 #7 ✅→❌ 已修正(实际是 consensus_snapshot downloader 代码就绪但 cron 未 wire-up);INDEX §6.5/§7 已同步更正失实源头
- **2026-07-31** —— 三项 1 天级目标落地 + 关联 bug 修复 (本轮交付,非文档重写):
  1. **B1 修复** `scripts/research_eval/cron_consensus_snapshots.py` 路径 bug: 之前写到 `data_cache/market_data/daily/consensus_snapshots/`(硬编码),下游 `consensus_revision.py` 从 `data_cache/consensus_snapshots/`(`CONSENSUS_SNAPSHOT_DIR`) 读永远读不到; cron 改读 `CONSENSUS_SNAPSHOT_DIR` 常量,文件名 `data.parquet` → `analyst_forecast.parquet` (与 `ConsensusSnapshotDownloader` 对齐); 中文列名→schema rename 移到 `download_date` 装配 (可独立 mock)。`tests/data_download/test_cron_consensus_path.py` 4 用例防回归。
  2. **W2 落地** 25 代表 helper: 新建 `analysis_v2/core/champion_set.py` (238 行) — 25 名硬编码 + 12 经济族 + `names() / family_of / by_family / registered_factors / missing_from_registry / load_25_champions / coverage_report`。`tests/core/test_champion_set.py` 13 用例。
  3. **D3 落地** consensus_snapshots launchd 装包: 新建 `scripts/consensus_snapshots/{com.example.analysis_v2.consensus-snapshot-collect.plist, run_consensus_snapshot_collect.sh, setup-launchd.sh}` — 工作日 16:35 CST (错开 news_sentiment 16:30 5 分钟); mirror news_sentiment 模式, install/verify/remove/logs 齐全。`tests/scripts/test_consensus_snapshot_launchd.py` 10 用例 (plist 解析 + 调度 + 错峰 + sh 语法)。
  4. **未触及 (留给后续轮次)**: B5 (`list_factors` 默认 `status="active"`)、M3 ST PIT 历史重建 (4-6 周, 需用户选 A/B/C 路径)、announcement_pit D0 100 行人工核验 (用户时间, 半日) + D2 回补 (1 周, 待 D0)、28 oscillator 退役 + IC 重测 (需先修 B5, 半天)。
- **2026-07-30** —— Bug 3 误报:`portfolio_composite.py:158` 引用 `raw_money_flow_net_inflow_lag0` **非孤引用**——`external_meta.py:646` 的 `CachedPanelFactor` 懒加载机制会自动注册 raw_* 因子指向 parquet 缓存。已 revert 我对 `portfolio_composite.py` 的改动(`git status` 干净)。原 Bug 3 framing 基于"grep 无字符串字面量"假设,忽略了 CachedPanelFactor 路径。教训:**删因子前必须区分字面注册 vs 懒注册**
- 待续: §4.2 用户对档案迁移的拍板

---

## 6.5 由 §7 冲突核实引出的"严重失实"清单

文档与代码不一致最严重的几条(**不只是"过期"**,而是**整张表"已落地"陈述都是错的**):

| 文件 | 失实点 | 真实情况 |
|---|---|---|
| `strategy_patterns_status.md` | 自报"已落地"5 大 YAML 模板 + RSRS 门控到 `ml/v2/rule_library/configs/` | (a) `ml/v2/rule_library/configs/` 目录不存在 (b) 5 个 YAML 全仓库 0 命中 (c) 仅有的 rsrs_gate 在 `ml/platform/components/rules/rsrs_gate_rules.py`,且是 .py 不是 YAML |
| `final_progress_summary.md` (任务清单 #7) | "建 consensus_snapshots AKShare 每日下载管道 ✅ 已完成" | 目录不存在;下载器类 `ConsensusSnapshotDownloader` (165 行) 代码就绪但从未 wire 进 cron。`comprehensive_research_status.md §六 任务 #5` 把同一项标为 TODO("短期 (2周)")——两份状态文档口径冲突 |

**处置建议**:这两份都从 §3.2 升级到 §4.2 高优先级处置项,与可转债 + RESEARCH 全表一同考虑 archive。

---

## 7. 2026-07-30 §3.4 冲突核实结果

| 冲突 | 核实命令 | 真实情况 |
|---|---|---|
| B3 新闻情绪 launchd | `ls data_cache/market_data/daily/news_sentiment_daily/` | 实际有 10 个日期分区,`date=2026-07-27` 与 `2026-07-28` 都存在。`B6_status_audit.md` 说"⏳ 待积累 180d" 已过期 |
| B3 新闻情绪 cron | `ls data_cache/temp/news/news_flash_20260727_*` | `news_flash_20260727_112706_b93b3d` 显示 launchd 在跑(rule 模式)。**以 `news_sentiment_ops_20260728.md` 为准** |
| consensus_snapshots 现状 | `ls data_cache/market_data/daily/consensus_snapshots/`;`ls analysis_v2/data_download/consensus_snapshot.py` | 目录**不存在**(从未启动);但 `analysis_v2/data_download/consensus_snapshot.py` (165 行 `ConsensusSnapshotDownloader`) 代码**就绪**——只缺 cron wire-up。`final_progress_summary.md` 任务清单 #7 标"✅ 已完成" 是**错的**(已修正为 ❌ 未启动 2026-07-30);`comprehensive_research_status.md §六 任务 #5` 标 TODO("短期 (2周)") —— 与 `final_progress_summary.md` 口径**冲突** |
| ml/v2/rule_library/configs yaml | 待 §4.1 第 3 项确认(本轮未跑) | — |

**结论**: §3.4 三处冲突里 2 处已裁定。剩下 1 处 `ml/v2/rule_library/configs/*.yaml` 真实位置 待用户拍板是否要核实。

### 7.4 yaml 模板位置核实

`strategy_patterns_status.md` 自报"已落地 5 大策略模板 `(value_dividend / multi_factor_fundamental / etf_momentum_rotation / limit_up_board_quick / +RSRS)` 到 `ml/v2/rule_library/configs/`,但实际全仓库 grep 0 命中:

```text
ml/v2/rule_library/configs/                    → 目录不存在
ml/platform/components/rules/                   → 真位置,10 文件:
  breadth_gate_rules.py / constraint_rules.py / event_trading_rules.py /
  regime_gating_rules.py / risk_guard_rules.py / rsrs_gate_rules.py /
  rule_diagnostics.py / rule_registry.py / stop_loss_rules.py / tradability_rules.py
```

**结论**: 5 大 YAML 模板**从未以 YAML 形式落地**;实际有的是 `.py` 版规则。文档和代码**脱节严重**——`strategy_patterns_status.md` 是一份"按规划写出来的进度报告",不是现状。
