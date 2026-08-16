# 文档全量复核 — 未完成项与重构优先级清单

> 日期：2026-08-16
> 范围：`docs/` 全部 284 份非归档文档（另 67 份 archive 未纳入）
> 方法：先读文档登记的待办，再**逐条回代码核实**，只保留"代码实测仍未做"的条目
> 性质：只读分析，未改动任何代码

---

## 0. 一句话结论

**文档里的待办清单严重过期**：`dev_roadmap.md` / `dev_gap_checklist.md` /
`unfixed_bugs_consolidated_20260806.md` 中大量标 TODO 的项目，实测代码里已经做完了
（data 层整个重写、风险接线已接、pipeline CLI 已注册）。剔除这些之后，
**真正未做的重构只剩 8 项**，其中 ROI 最高的两项（backtesting stub 遮蔽 + 死代码清理）
合计 1~2 人日，能直接修好一条崩掉的 CLI 命令。

---

## 1. 先纠正：文档标 TODO、实测已完成的项

复核这些项花掉了大半时间，先列出来避免后来者重复踩。

| 文档 | 文档声称 | 代码实测（2026-08-16） |
|---|---|---|
| `unfixed_bugs_consolidated_20260806.md` §一 P0-3 | `data_download` 泄漏 ~1,700 行业务逻辑，"§2 全 9 个 block 全部未迁移" | **已消失**。`compute_derived_columns.py` / `compute_index_valuation.py` / `fetcher.py` / `downloader.py` 全部不存在；`data_download/` 现共 13 文件 **1,768 行**（原 `fetcher.py` 一个文件就 3,881 行） |
| 同上 §三 数据源 Bug（BUG-32 efinance / BUG-35 eastmoney 熔断） | 仍存在 | **文件已不存在**。`data/` 下只剩 `mock_adapter.py` / `newsnow_adapter.py`；efinance / eastmoney / baostock / lixinger / akshare_adapter / tushare_adapter 均已删，取数改走 `data/sources/`（akshare / tushare / mootdx + live_operations） |
| `data_v2_migration_plan_20260803.md` + `tasks/p6_migration_prompt.md` | P6 收尾待执行 | **旧栈已删干净**：`abstract_data_source.py` / `_registry.py` / `router.py` / `storage.py` / `merge_configs.py` / `field_merge.py` 全部不存在 |
| `design/mixin_schema_unification_plan_20260730.md` | 992 行方案 | 文档自己已于 2026-08-13 标注**已作废**（前提消失），无需再读 |
| `dev_roadmap.md` A5 / `dev_gap_checklist.md` §1.6 | `pipeline_cli.py` 未注册到 `_DOMAIN_SPECS` | **已注册**（`cli_commands/__init__.py:74-75`） |
| `dev_roadmap.md` E9 | 三层链路健康度"不存在，需新建" | **已存在** `evaluation/link_health.py`（`dev_gap_checklist.md` 已指出 roadmap 误标，roadmap 未同步） |
| `dev_gap_checklist.md` §1.1 S2 | `compiler._apply_risk_wrappers` 只 wrap min_holdings，差最后一行 | **已接入** `RiskAwareStrategy` + `build_risk_pipeline`（`strategies/compiler.py:133-146`） |
| `docs/README.md` | 索引：65 份文档，更新于 2026-07-02 | 实际 **284 份**，索引里列的文件名大半已改名/移位 |

> **建议**：`dev_roadmap.md`、`dev_gap_checklist.md`、`unfixed_bugs_consolidated_20260806.md`
> 三份"看板"文档已经不能当真，要么按本文重刷状态列，要么直接标记作废。
> `docs/README.md` 索引已完全失效，重新生成或删掉，别留着误导。

---

## 2. 有价值的重构（按 ROI 排序）

排序依据：**收益 ÷ 工作量**，且优先选"能修掉真实故障"的。

### R1 — 删掉 `backtesting` 两个文件里的 stub 遮蔽段 🔴 最高 ROI

- **现状核实**：`risk_position.py:274` 与 `risk_volatility.py:222` 的
  `# ── Stubs for __init__.py compatibility ──` 区段仍在。
  `kelly_criterion` 在同一文件里定义了**两次**（`:13` 真实现 3 参 / `:276` stub 2 参），
  Python last-definition-wins → 导出的是 stub。合计 **9 个函数**被静默覆盖。
- **后果**：`cli_commands/backtest.py` 调 `kelly_criterion(win_rate=..., fraction=...)`
  → 运行时 `TypeError`，`_cmd_risk_size` 直接崩；
  `compute_volatility` / `volatility_target_position` 内部解析到 stub 同样炸；
  `rolling_risk_parity_weights` stub 返回 `None` → 下游 `AttributeError`。
- **动作**：按 `backtesting_audit_consolidated_20260807.md` §8.4 方案 B —
  先补 9 个契约测试（§8.3），再删两段 stub（约 60 行），`kelly_criterion` 签名回到 3 参。
- **工作量**：0.5 天测试 + 1 天决议。**这是本清单里唯一"修完立刻有人不再踩坑"的项**。

### R2 — `backtesting` 死代码清理（两个纯删除 PR）

- **现状核实**：`export.py`(132) / `framework.py`(461) / `walk_forward_v2.py`(156) 三个文件仍在；
  审计列的 18 个零引用名字未删。
- **动作**：审计 §8.1 + §8.2 两个 PR，合计约 **-1,300 行**，零行为改变。
  注意 `framework.py` 要同步改 3 处（`backtesting/__init__.py`、
  `analysis_v2/__init__.py:138` 懒导入表）。
- **工作量**：3 小时。风险 0~低，独立 revert。

### R3 — `evaluation` 分层落地（39,032 行，第二大包）

`evaluation_layering_design_20260807.md` 设计已就绪，但**其 §6 的实施顺序有一处错判，照做会踩坑**：

> 文档写"P0 删 13 个 statistics/ SHIM（grep 全仓无外部引用旧路径），风险低"。
> **实测不成立**：23 个 SHIM 里 **21 个仍有真实消费者**，含生产代码
> `evaluation/gates/dsr_gate.py:20 → from ...statistics.dsr import compute_dsr`，
> 以及 `scripts/data/run_satellites*.py`。真正零引用的只有
> `thresholds.py` 和 `decay_detection.py` **2 个**。

修正后的建议顺序：

| 序 | 动作 | 实测依据 | 风险 |
|---|---|---|---|
| 1 | 4 个 main 脚本迁 `scripts/` | `consensus_revision_real_eval.py` / `etf_beta_real_eval.py` / `monitor_industry_reversal.py` / `monitor_prp_sign.py` 仍在 `evaluation/` 顶层 | 零 |
| 2 | 删 `thresholds.py` + `decay_detection.py` 2 个 SHIM | 实测 0 消费者 | 零 |
| 3 | 其余 21 个 SHIM：**先批量改 import 点，再删** | 见上 | 低但工作量真实 |
| 4 | `robustness/` 双胞胎消歧 | `evaluation/robustness/`（L1 纯函数）与 `evaluation/statistics/robustness/`（L2 组件）同名不同层 | 中 |
| 5 | 拆 `reporting/unified.py`(813 行) 为 L2 证书 + L3 编排 | 一层兼两职 | 中 |
| 6 | `statistics/quality_gate.py`(632) + `facade.py`(820) 下放到 L2 | `statistics/` 语义被撑坏 | 中 |

- **附带修掉一个高危项**：`backtesting/strategy_compose.py:44` 的
  `from analysis_v2.evaluation.unified import FactorEval` 是**断的 import 路径**
  （`FactorEval` 实际在 `statistics/facade.py`），已有 3 个测试文件在注释里抱怨
  "broken import in source code, can't modify"。

### R4 — `data_quality` 重构（23 文件 / 6,316 行）

- **现状核实**：`data_quality_refactor_plan_20260805.md` 整个计划未执行。
  `verify.py` 仍在（241 行，计划称 314 行，说明期间有过小改动但未按计划删）；
  `comparison_runner.py` / `freshness.py` / `availability.py` 三个新层均未建。
- **重复实测仍在**：fetch→compare 管道 4 处、freshness 评分 3 处、availability 检测 3 处，
  每处自带一份评分表和 cutoff，互不对齐。
- **价值**：这是"数据可信度"的闸门包，三份 freshness 各说各话直接影响判断。
- **工作量**：计划已拆好 7 个独立 PR，可增量推进。

### R5 — `core/` 误归模块下放（9 个文件）

- **现状核实**：`core_module_ownership_audit_20260805.md` 点名的 9 个单包私有模块
  **全部仍在 `core/`**：`fin_cache.py` / `oscillator_set.py` / `champion_set.py` /
  `dimension_mapping.py` / `dim_score_cache.py` / `theme_config.py` / `theme_cache.py` /
  `cli_utils.py` / `console.py`。
- **动作**：审计已给出逐个的目标位置（P1~P7），机械性 `git mv` + 改 import。
- **工作量**：每个 0.5~2 小时，可拆成 7 个小 PR，风险低。收益是 `core/` 从 38 个模块瘦到 27 个。

### R6 — `scoring` 收敛出唯一核心函数

- **现状核实**：确实是 4 个平行入口，无 `score()`：
  `etf/scorer.py:343 ETFEvaluator.evaluate_all` /
  `fund/scorer.py:314 FundScorer.run_all` /
  `portfolio/evaluate.py:214 evaluate_all` / `compute_crowding_score`。
- **动作**：`package_main_path_analysis_20260807.md` §4.1 —
  收敛为 `score(asset_type="etf"|"fund"|"portfolio"|"crowding", ...)`。
- **为什么值得**：`scoring` 只有 4,715 行，是**全仓最小的主路径包**，
  拿它当"主路径收敛"这套方法论的试点最划算，验证通过再推 `evaluation` / `backtesting`。

### R7 — `ml/platform` 与 ml mainline 双栈并存

- **现状核实**：`ml/` 顶层 22 个文件 vs `ml/platform/` **102 个文件**，两套并存。
  `ml_deadcode_audit_20260729.md` 的清理清单未执行
  （`ic_weighted_synthesis.py` / `quant_lab_pipeline.py` / `baseline_factors.py` /
  `rolling_walk_forward.py` 均仍在）。
- **建议**：先做死代码清理（低风险），双栈收敛需要单独设计，不要和清理混在一个 PR。

### R8 — `factors/` → `indicators/` 算子拆分 🟡 建议**缓做**

- 调研文档（`factors_to_indicators_split_20260807.md`）自评 **3~4 周人日**。
- 调研自己的结论已经削弱了收益：Tier 3 大模块的算子**早已下沉完毕**，
  真正能搬的只有 Tier 1 的 8 个小文件。
- `factors/` 107,140 行是全仓最大的包，但拆走这 8 个文件改变不了这一点。
- **建议**：R1~R6 做完前不动。真要动，只做调研 §6 的第 1~2 步
  （`processors.py` 疑似死代码 + 4 个小引用面模块），验证流程即可。

---

## 3. 未做的功能缺口（不是重构，是"整个东西不存在"）

| 缺口 | 实测 | 优先级 | 阻塞 |
|---|---|---|---|
| `live_trading/` 整包 | 目录不存在 | P0（距赚钱最近） | **需用户先选券商**（华泰/中泰/QMT/PTrade），不同 API 工作量差一个量级 |
| `fusion/` 模块 | 目录不存在，fusion 逻辑硬编码在 `cli_commands/fusion.py` 里，策略无法 import | P1 | 无 |
| `core/lifecycle/`（staging/gate/promote/quarantine/ledger） | 目录不存在 | P2 | 无 |
| OOS 部署门接进策略编译 | `strategies/risk/oos_deploy_gate.py` 存在，但 `compiler.py` 里**零引用** | P1 | 无（约 30 行） |
| `evaluation/regime_fitness.py`、`sim_real_gap.py`、`factors/regime_tag.py` | 均不存在 | P2 | 无 |

---

## 4. 已核实仍未修的 bug（重构时顺带处理）

按严重度，全部经代码实测确认位置准确：

| 级别 | 问题 | 位置（实测行号） |
|---|---|---|
| P0 | `UnifiedEvaluator._load_close` 未处理三复权：不读 `adjust` 列、`keep="last"` 去重、只读 `parquet_files[0]` → 可能选中 hfq 变体污染全部评估 | `evaluation/reporting/unified.py:484,518,538` |
| P0 | 写侧仍逐 symbol/date 写 3 行复权变体，"单变体"决策从未落地；任何绕过 `load_market_panel` 的裸读仍会中招 | `data_download/config.py:18` |
| P1 | 行业面板单一快照 + dummy 日期 `2020-01-01` → neutralized_ic 含未来信息 | `unified.py:590,596` |
| P1 | 常数因子污染注册表：`factor_debt` / `factor_old_ema_placeholder` 恒返回 **0.5**，却注册在活跃 registry，下游 rank/corr 当真因子用 | `factors/jq.py:1037,1048,1210-1211` |
| P1 | `universe` overlay 是 stub：`universe_provider` 缺失时静默 `return weights` → 配置了 `universe_filter` 的策略被**静默忽略** | `strategies/_runtime/overlays/universe.py` |
| P1 | `BacktestRunner` 两条分支被 `except (ImportError, TypeError)` 吞成空结果 → 坏签名表现为"无信号回测"，不抛错 | `backtesting/runner.py:226,254` |
| P2 | `_cmd_submit` 把因子名当表达式传，未注册名被当公式求值 | `cli_commands/evaluation.py:533` |
| P2 | `submit`（15 门禁）与 `evaluate-batch`（6 门禁）证据强度不一致 → 同因子不同结论 | `cli_commands/evaluation.py:149` vs `:537` |

> §4 全部随对应重构一起改：P0 两条 + 行业面板归 R3；runner stub 归 R1/R2。

---

## 5. 建议执行顺序

```
第 1 周   R1 (stub 遮蔽，含契约测试) → R2 (死代码 -1300 行)
          顺带：runner.py 两个吞异常分支
第 2 周   R5 (core 下放，7 个小 PR) + R6 (scoring 收敛，主路径方法论试点)
第 3-4 周 R3 (evaluation 分层，按本文修正后的顺序，先改 import 再删 SHIM)
          顺带：unified._load_close 三复权 P0 + 行业面板 lookahead
并行      R4 (data_quality，7 个独立 PR，可随时插入)
待决策    live_trading（等用户选券商）
缓做      R7 双栈收敛 / R8 factors→indicators
```

每个 PR 的验收沿用项目约定：`pytest -m "not slow"` 全绿 +
`ruff check . && ruff format .` + `mypy analysis_v2/`。

---

## 附录：本次复核用到的核实命令

```bash
# 文档待办面
grep -rliE "待办|未完成|未实施|TODO|尚未|未落地" docs --include="*.md" | grep -v archive

# 文档实际新旧（mtime 是 clone 时间，不可用，必须走 git）
for f in $(find docs -name "*.md" -not -path "docs/archive/*"); do
  echo "$(git log -1 --format=%cs -- $f) $f"; done | sort -r

# stub 遮蔽实证（Python last-definition-wins）
grep -n "^def kelly_criterion" analysis_v2/backtesting/risk_position.py   # → 13 与 276 两处

# SHIM 是否真的零引用（文档此处判断错误，务必自己重跑）
grep -rn "statistics\.dsr\b" --include="*.py" analysis_v2/ tests/ scripts/
```
