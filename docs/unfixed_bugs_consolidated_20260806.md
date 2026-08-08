# 未修复 Bug 汇总（2026-08-06 全量盘点）

> 来源：10 个子 agent 并行核对 `docs/` 中全部 bug 文档 + 代码现状。
> 范围：**文档已登记、且当前代码中仍存在、尚未修复**的 bug。
> 已修复的（Bug 23/26/29/30、BUG-31/33/34(qlib)/36、Bug 2/4/5/11~16/18/21~28 等）不在本文档列出，除非复发的同一根因。
> 注：BUG-34~38 编号在 2026-07-28 与 2026-08-06 两份文档中**重号**，含义不同，下方按文档日期标注。

---

## 一、数据正确性 / 腐败级（P0）

### P0-1. BUG-34（2026-08-06）：`UnifiedEvaluator._load_close` 未处理三复权行 → 评估数据污染
- **文件**：`analysis_v2/evaluation/reporting/unified.py:484-557`
- **问题**：绕过 `FactorCache.load_market_panel` 手扫 stock_daily，`pd.read_parquet(..., columns=["symbol","close"])` 不读 `adjust` 列，`s[~s.index.duplicated(keep="last")]` 去重 → 2026-05-28~07-20 三复权 partition 下会选中 hfq 变体（价格 ×1e4）污染评估；且只读 `parquet_files[0]`（unified.py:518）。
- **现状**：`factor_cache.py:634-646` 已修（none>qfq>hfq 优先级），但 `unified._load_close` 未同步该修复，同源 P0 复现。
- **修复建议（未做）**：改用 `FactorCache.load_market_panel` 或复刻其 adjust 去重逻辑。

### P0-2. 写侧仍写三复权行（stock_daily）
- **文件**：`analysis_v2/data_download/fetcher.py:621-672`（`for adj in needed:` 逐变体 `_upsert_write`）、`data_download/config.py:19`（`ADJUST_TYPES = ("qfq","hfq","none")`）、`schemas/daily.py:26`（PK 含 adjust）
- **问题**：写侧每 symbol/date 写 3 行（none/hfq/qfq），靠读侧 `factor_cache.py` 修复兜底；"适配器是否只写单变体"的决策**从未落地**。任何绕过 `load_market_panel` 的裸 `pd.read_parquet` + `pivot(aggfunc="first")` 消费者仍会被 hfq 污染（`panel_loader.py:256` 反而主动要 hfq，混合消费者尺度不一致）。
- **附带风险**：存储 ×3；若未来切换单变体，row-count 基线（`core/store/manager.py:306-311`）需重校。

### P0-3. BUG-31（2026-07-28）：`data_download` 业务逻辑泄漏（≈1,700 行，冻结未迁移）
- **文件**：`analysis_v2/data_download/`（`compute_derived_columns.py` 342 行 / `compute_index_valuation.py` 395 行 / `fetcher.py` L133-172 ST 规则 + L1548-1810 涨跌停自算 / `data_writer.py` L231-461 schema 修复 / `normalizers.py` L147-304 / `consensus_snapshot.py` / `downloader.py` L259-282 / `fetcher.py` clean/migrate L3354-3587）
- **问题**：Layer 0 下载层混入 ~1,700 行业务计算/聚合/运维代码（审计时 1,260 行，现仍在增长）。看守测试 `tests/data_download/test_no_business_leak_in_write_paths.py` 只锁写路径新增，存量代码全保留。
- **现状**：§2 全 9 个 block 全部未迁移。

---

## 二、评估链 UnifiedEvaluator（BUG-34~40，2026-08-06 审计，全部未修）

| ID | 严重度 | 问题 | 位置 |
|---|---|---|---|
| BUG-35 | P1 | 多线程并发写报告文件竞态（秒级时间戳文件名 + 8 workers，`_prune_old_unified_reports` 并发误删；`_get_scorer`/`_get_backtest_runner` 懒加载无锁） | unified.py:353, 752-757, 46, 149-161 |
| BUG-36 | P1 | `submit`（15 门禁）与 `evaluate-batch`（仅 6 门禁）证据强度不一致 → 同因子不同结论 | `cli_commands/evaluation.py:149` vs `:537` |
| BUG-37 | P1 | 行业面板单一快照（`drop_duplicates("symbol")` + 单一 dummy 日期 2020-01-01）→ neutralized_ic 含未来信息（lookahead） | unified.py:559-611 |
| BUG-38 | P2 | `horizon`/`periods`/`quick_scan` 窗口口径三处不一致（quick_scan 硬编码 period=1 + ~3 月窗口，vs evaluate() 协议窗口） | unified.py:438,204；`gates/quality_gate.py:46` |
| BUG-39 | P2 | ledger 写失败只 `logger.warning` 静默吞掉，`ledger_hash` 为 None 仍 exit 0 → DSR 的 N 被系统性低估 | unified.py:316-333；evaluation.py:543 |
| BUG-40 | P2 | `_cmd_submit` 把因子名当表达式传（`expression=args.factor`），未注册名被当公式求值 | `cli_commands/evaluation.py:533` |

---

## 三、数据源 Bug（multi_source_governance，2026-07-28 登记）

| ID | 严重度 | 问题 | 现状核实 | 位置 |
|---|---|---|---|---|
| BUG-32 | 中 | efinance API 结构性变更：`.stock` 子模块消失 | **仍存在**（实测 `hasattr(efinance,'stock')==False`） | `data/efinance_adapter.py:81,139,220,301` |
| BUG-35 | 低 | EastMoney 熔断器阈值过低（5 次失败 / 300s 冷却） | **仍存在**（建议 5→20, 300s→60s 未做） | `data/eastmoney_adapter.py:38-39, 420-421` |
| Bug 37 | 中 | 上游产生 111K 重复 `(date,symbol)` 行 | **仍存在**（只 drop 警告，根因未查） | `evaluation/statistics/composite/builder.py:102-105, 338-340` |
| Bug 38 | 中 | factor_batch 高比例 all-NaN 因子列（140-277 列） | **仍存在**（仅检测+警告，无根因修复/NaN 阈值门禁） | `factor_batch/pipeline.py:236-253`；`_phase_write.py:228-234` |
| 隐含 | — | `_cleanup_stale_files` 未实现（并发写踩踏残留文件清理） | **仍存在**（全库 grep 零命中） | — |

> BUG-31(sina/tx list 冲突)、BUG-33(gs_* _ctx)、BUG-34(qlib init)、BUG-36(fillna method) 已核实**已修复**，不再列入。

---

## 四、数据回填遗留

### 4-1. stock_valuation `pe_ttm` 历史分区仍 NaN（Bug 23 的后遗症）
- **现状**：2026-07-27 之前**所有** partition 的 `pe_ttm` 仍 0% 非空（pe_ratio/pb_ratio/market_cap 已被后续 sync 补上）。最新 6 个 partition（07-27~08-03）才填充。
- **位置**：`data_cache/market_data/daily/stock_valuation/date=*/data.parquet`
- **根因**：2026-07-24 backfill 只写了 dv_ratio/dv_ttm/symbol/date 四列；pe_ttm 未回填。

### 4-2. `unified_reports/` 5,530 个文件残留
- **现状**：`evaluation/reporting/unified.py:55-70` 已有 retention 逻辑（每因子保留 max_runs），但**历史 5,530 个文件从未批量清理**，且无 `clean-unified-reports` 运维 CLI。

### 4-3. 713 个空目录（Bug 20）
- **现状**：`data_cache/temp` 下空目录从审计时 106 → **713**，仍在累积；`cleanup --empty-dirs` CLI **从未实现**（`cli_commands/` 无 cleanup.py）。

---

## 五、代码内新发现（未登记在文档中的未修 bug）

| 位置 | 问题 |
|---|---|
| `backtesting/runner.py:226-231, 254-259` | stub 包装 `except (ImportError, TypeError)` 返回**空 UnifiedBacktestResult** → 引擎坏签名被静默吞成"无信号回测"，不抛错 |
| `analysis_v2/factors/jq.py:1037-1056` + `ml/platform/components/factors/jq_factors.py:1009-1027` | `factor_debt` / `factor_old_ema_placeholder` 返回**常数 0.5** 却注册在活跃 registry（jq.py:1211；jq_factors.py:1182-1183，depends_on:["close"]）→ 下游 rank/corr 把它当真因子（neutral 0.5） |
| `analysis_v2/strategies/_runtime/overlays/universe.py:8-9,42-48` | universe overlay 是 stub，`universe_provider` 缺失时静默 `return weights` → 配置了 universe_filter 的策略被**静默忽略**，只打日志 |
| `analysis_v2/evaluation/consensus_revision_real_eval.py:408` | `--consensus-snapshot` 模式 TODO 未实现，静默落到 price-proxy 模式 |
| `analysis_v2/backtesting/structure_evolution.py:112` | `for t in trade_log: pass # placeholder` 死循环（无害但未完成） |
| `analysis_v2/data/tushare_adapter.py:4059,4072` | `get_stock_hot_rank`/`get_stock_news` 裸 `raise NotImplementedError` 无提示（NO_DATA 表） |
| `analysis_v2/factors/etf_timing/event/__init__.py:1` | D9 事件/日历因子整包 placeholder（只有 docstring） |
| `analysis_v2/scoring/etf/dimensions.py:312` | 指数历史存在时 tracking score 用任意占位公式 `p_score*0.5+50` |
| `analysis_v2/evaluation/statistics/event_study.py:103-105` | benchmark_method 仅支持 "market"，industry/constant mean 为保留 stub |
| `analysis_v2/evaluation/reporting/market_assessment/dim_significance.py:36` | `# Remove bad days (5+ dims identical due to NaN placeholder bug)` —— 对上游 NaN-placeholder bug 的**数据清洗 workaround**，生成端未修 |
| `analysis_v2/cli_commands/eval_cmds.py:356` | `diagnose` strategy 层为 stub（需 --returns-csv） |
| `analysis_v2/backtesting/risk_position.py:276` / `risk_volatility.py` | **P3 hidden-bug**：`# ── Stubs for __init__.py compatibility ──` 的 stub **仍覆盖真实实现**（实测 `kelly_criterion.__code__.co_firstlineno==276` 走 stub） |
| `analysis_v2/data/lixinger_adapter.py:1599-1604` | `get_ah_premium` NotImplementedError（延迟未做） |

---

## 六、计划文档中登记但未执行项（均为"规划过、未动代码"）

### 6-1. `data_quality_refactor_plan_20260805.md` — 整个计划未执行
- 22 个 `data_quality/*.py` 文件原样未动；`verify.py`（314 行）未删、仍导出；`comparison_runner.py`/`freshness.py`/`availability.py` 新层未建；4 处重复 fetch→compare 管道、3 份 freshness/availability 实现仍在。

### 6-2. `industry_flatten_fields_reconciliation_plan_20260731.md` — B1/B2/B3 全部未做
- B1 `schemas/meta.py:46` 仍是 `flatten_fields=["industry","industry_code"]`（应为 `industry_l1/l2/l3`）；B2 `data/storage.py:1248-1251` 仍返回 `{"industry": ...}`；B3 各 adapter 未改；C1/E1/F1 均未做。

### 6-3. `evaluation_dead_code_cleanup_20260729.md` — 仅分析、未删任何文件
- `_constants.py` / `factor_pool_routing.py` / `dim_report.py` / `evaluation_backtest_bridge.py` / `strategy_comparator.py` / `regime_conditional.py` 全部仍在。

### 6-4. `backtesting` 审计（已并入 `docs/backtesting_audit_consolidated_20260807.md`）— 未执行
- `backtesting/export.py` 仍在；`walk_forward_v2.py` + `framework.py`（deprecated）未删；**risk_position/risk_volatility stub 遮蔽未修（见 §五）**。

### 6-5. `ml_deadcode_audit_20260729.md` — 分析完成、清理待执行
- `ConformalXGBModel`/`Logistic4FModel` 未删；3 个 `test_pit_panel_*.py` 未迁移（broken `from v2.data.pit_panel import`）；`ic_weighted_synthesis.py` 未删；`quant_lab_pipeline.py`/`baseline_factors.py`/`rolling_walk_forward.py` 未删（注：batch 1.1 `ml_config.py` 已删）。

### 6-6. `factor_cache_poisoning_incident_20260725.md` — 写侧单变体 + DuckDB 空读防护未落地
- Phase 0.2/0.3/4.1/OOM 已修；但 P2 两项仍挂：写侧单变体（同 §一 P0-2）、并发读 DuckDB 空读防护（仍处"设计阶段"）。

### 6-7. `missing_factors_root_cause_20260723.md` — Step A/C 未做
- `_full_eval_v5_run_full.py:138,145` 仍扫描 consolidated_v3（看不到 ~1906 因子）；681 个 B 类因子（P2 adapter-bound 110-130 列）数据缺口未补。（Step B merge.py 已修。）

### 6-8. `data_factor_lifecycle_plan_20260728.md` — P0 已修，P1 未做
- `core/lifecycle/`（staging/gate/promote/quarantine/ledger）模块**不存在**；写者/拉取收敛、snapshot 读、fetch 收敛未落地；trading-calendar `bdate_range` 问题（`fetcher.py:302`）未修。

---

## 七、`docs/bug_summary_20260428.md`（BUG-01~14）仍有 19+ 项未修

04-28 文档内嵌 07-28 状态更新，以下仍标记 UNFIXED：
- BUG-01 `_fetch_policy_news_fallback` 解析出的 URL 日期被 today 覆盖（`akshare_adapter.py:5165-5180`，else 分支也赋 today）
- BUG-02 `apply_costs` 忽略 `stamp_tax_direction`；BUG-03 `rolling_corr` 相同 panel 全 NaN；BUG-04 `SignalBase.data_source` 自动填 None → 规则误触发；BUG-05 fetcher `end_date` 传 datetime（已降级 code smell）；BUG-06 hot_rank 无 tushare fallback；BUG-07 BigQuant LSP 违例；BUG-08 硬编码绝对路径测试；BUG-10 `"k" in Reg` TypeError；BUG-11 eval 脚本膨胀；BUG-12 CLI domain 数 25 vs 24；BUG-13 测试 collection error
- BUG-14 meta-bucket：#8~23 = **19 个**未修（卖空 round-trip、volume_signals abs、Calmar div-0、联通 mapping、datetime.now()、news_zscore、volume_surge/shrink 方向、佣金公式、10x 杠杆、position lot、吞异常、ScanResult error flag、remove_position pop、strptime(None)、intraday elif 歧义等）

---

## 八、Bug 1~28（bug_fix_plan_20260708.md）状态速查

- **仍部分未修**：Bug 1（factor_batch 公式漂移，batch 路径已修，但 `cube_of_size`/`non_linear_size` 单 symbol `compute()` 仍裸公式，`cumulative_range_annualized` 缺失，docstring 与代码不符）；Bug 3（all-NaN eval 已有 exit-1 守卫但**无回归测试**）；Bug 6-10（RunContext infra 已建，但 `run_scope()` 无处调用、backtest 未接入、`doctor --check-convention` CI 检查**从未实现**）；Bug 17（retention 机制已加但 5,530 历史文件未清）；Bug 19（残余 ~30 处硬编码：`strategies/decay_monitor.py:85`、`strategy_commands.py:737`、`api/__init__.py:781`、`api/industry_signal.py:225`、`ml/bridge_quality.py:91`、`ml/platform/components/report.py:52`、`ml/platform/components/optimization/utils.py:23`）；Bug 20（见 §4-3）。
- **已修**：Bug 2/4/5/11~16/18/21/22/23/24/25/26/27/28。
