# Analysis V2 命令大全（全流程）

> 基于当前仓库 CLI 结构整理，并补充 **2026-05-09** 在本机一次 **10 线程并发** 抽样跑通记录。  
> 历史示例见 [`CLI_COMMANDS_EXAMPLES.md`](CLI_COMMANDS_EXAMPLES.md)（部分子命令层级已迁移，以本文与 `analysis-v2 <域> --help` 为准）。

## 快速开始

- **入口**：安装后使用 `analysis-v2`；开发时等价于 `python -m analysis_v2.cli`。
- **根帮助**：`analysis-v2 --help`  
- **七域**：`data` · `factor` · `signal` · `backtest` · `timing` · `research` · `viz`

## 推荐全流程（数据 → 因子 → 评测 → 信号 → 回测 → 研究/可视化）

下列顺序适合大多数研究闭环（可按需删减）。

1. **发现可用数据源**  
   `analysis-v2 data meta list-sources`  
   `analysis-v2 data meta list-providers`

2. **拉取行情/财务等（按场景选 `--type`）**  
   - 日线：`analysis-v2 data fetch --type daily --symbols 600000.SH --start 2025-01-02 --end 2025-01-20`  
   - 估值 / 财务 / 指数 / 资金流：`--type valuation|financial|index|moneyflow`（其余参数同上）  
   - 适配器抽样连通：`analysis-v2 data fetch --test`（**可能因网络/代理极慢**，未纳入默认审计）

3. **数据质量（可选）**  
   `analysis-v2 data qa quality`  
   `analysis-v2 data qa validate --mode daily`  
   `analysis-v2 data qa compare --symbol 600000.SH --count 5`  
   `analysis-v2 data qa spot-check --mode quick`  
   `analysis-v2 data qa scan --latest-only`

4. **因子：注册发现、离线计算、表达式、API/时序**  
   `analysis-v2 factor list --categories`  
   `analysis-v2 factor list --status` / `--cache` / `--audit`  
   `analysis-v2 factor compute run --date YYYY-MM-DD --symbols 600000.SH --fast`  
   `analysis-v2 factor compute pool` · `composite` · `recompute` · `backfill`（见 `factor compute --help`）  
   `analysis-v2 factor compute expr functions`  
   `analysis-v2 factor compute expr compile "MA(CLOSE,5) / MA(CLOSE,10) - 1"`  
   `analysis-v2 factor compute api --symbols 600000.SH --factors rsi_14 --start ... --end ...`  
   `analysis-v2 factor compute series --name rsi_14 --symbol 600000.SH --end ... --count 5`

5. **因子评测**  
   `analysis-v2 factor eval ic --factors rsi_14 --start ... --end ... --quick`  
   `analysis-v2 factor eval stability`  
   `analysis-v2 factor eval validate --check-type default|comprehensive|mapping|...`（见 `--help`）  
   `analysis-v2 factor eval compare <日期...>`  
   `analysis-v2 factor eval diff --dates ...` 或 `--all`  
   `analysis-v2 factor eval full`（重，见环境变量 `CLI_AUDIT_FULL_COMPARE`）

6. **信号**  
   `analysis-v2 signal list`  
   `analysis-v2 signal detect --name rsi_signal --symbol 600000.SH --end ...`  
   `analysis-v2 signal scan --symbol 600000.SH --name rsi_signal --end ...`

7. **回测与风控**  
   - 单因子：`analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start ... --end ...`  
     - 注意：CLI 中 `--output-dir` **默认** 为 `data_cache/temp`（见 `backtest run --help`），与部分错误提示里的 `data_cache/temp/backtest` 不一定一致；若要与风险/可视化子命令约定路径统一，请 **显式** `--output-dir data_cache/temp/backtest`。  
   - 批量 / 对比 / 步进：`backtest batch` · `compare` · `walk-forward`  
   - 组合优化：`backtest optimize --method mean_variance|risk_parity|black_litterman --returns <csv>`  
   - 风控：`backtest risk volatility|drawdown|size|benchmark --returns <csv 或 result json>`  
   - 持仓分析：`backtest analyze --holdings <csv>`  
   - 策略列表：`backtest strategy --list`

8. **择时引擎**  
   `timing scan` · `timing live` · `timing calibrate` · `timing golden` · `timing replay`

9. **研究与报告**  
   `research weekly` · `research explore` · `research validate` · `research ensemble` · `research ml`  
   `research champion-mine` · `research champions-sync` · `research mine` · `research champions` · `research dedup`  
   `research full-run` · `research tear-sheet` · `research report`

10. **可视化**  
    `analysis-v2 viz chart equity-curve --input <result.json> --output out.png [--factor ...]`  
    子命令：`equity-curve` · `ic` · `ic-distribution` · `radar` · `correlation` · `group-returns` · `rolling`

## 子命令树（速查）

```
analysis-v2 data [meta list-sources|list-providers] [fetch] [qa quality|validate|compare|spot-check|scan]
analysis-v2 factor [list] [compute run|recompute|pool|composite|backfill|api|series|expr ...] [eval ic|stability|validate|compare|diff|full]
analysis-v2 signal [list] [detect] [scan]
analysis-v2 backtest [run|batch|compare|walk-forward|optimize|analyze|risk|strategy]
analysis-v2 timing [scan|live|calibrate|golden|replay]
analysis-v2 research [weekly|champion-mine|champions-sync|mine|champions|dedup|tear-sheet|report|explore|validate|ensemble|ml|full-run]
analysis-v2 viz chart [equity-curve|ic|...]
```

## 自动化并发审计（真实耗时 / 退出码）

本仓库提供脚本：`scripts/run_cli_full_audit.py`。  
- **Phase 0**：顺序执行预检回测（生成下游所需的收益与 JSON）。  
- **Phase 1**：**10 个工作线程** 并发跑数据/因子/信号/回测/研究等用例（调度上等价于把命令拆给 10 路子进程/子任务并行；与在 Cursor 里开多个 Agent 分片执行相比，脚本方案共享同一解释器环境与缓存，更利于结果可复现）。  
- **Phase 2**：顺序执行依赖 Phase 0 产物的命令（风控、可视化、`timing golden`、`research report` 等）。

环境变量（扩展用例）：

| 变量 | 作用 |
|------|------|
| `CLI_AUDIT_CMD_TIMEOUT` | 单命令超时秒数（默认 600，本次记录为 420） |
| `CLI_AUDIT_DATA_FETCH_TEST` | `1` 时加入 `data fetch --test` |
| `CLI_AUDIT_INCLUDE_HEAVY` | `1` 时加入 GA / `full-run` / 因子池等重任务 |
| `CLI_AUDIT_INCLUDE_SLOW` | `1` 时加入 `spot-check` / `eval stability` / `timing scan` / `research ensemble` 等长耗时 |
| `CLI_AUDIT_FULL_COMPARE` | `1` 时加入 `factor eval full` |

详细 stdout/stderr：**`docs/cli_audit_results.json`**。

### 本次跑通原始记录

- **记录时间**: 2026-05-09 15:23 UTC
- **仓库路径**: `/Users/fengzhi/Downloads/git2/analysis_v2`
- **并发**: Phase 1 使用 `10` 个线程并行
- **单命令超时**: 420s
- **可选扩展**: include_heavy=False, include_slow=False, data_fetch_test=False, full_compare=False

以下表格为本次实际执行的真实耗时与退出码（详细 stdout/stderr 见 `docs/cli_audit_results.json`）。命令列已折合为 `analysis-v2 …` 形式（与 `python -m analysis_v2.cli …` 等价）。

| 用例 ID | 命令 | 耗时(s) | exit |
|---------|------|---------|------|
| `00_preflight_backtest` | `analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start 2025-01-01 --end 2025-03...` | 12.826 | 0 |
| `backtest_analyze_holdings` | `bash -lc 'cd /Users/fengzhi/Downloads/git2/analysis_v2 && HOLD=/Users/fengzhi/Downloads/git2/...` | 27.865 | 0 |
| `backtest_batch` | `analysis-v2 backtest batch --factors rsi_14,ma_5 --symbols 600000.SH --start 2025-01-01 --end...` | 33.142 | 0 |
| `backtest_compare` | `analysis-v2 backtest compare --factor1 rsi_14 --factor2 ma_5 --symbols 600000.SH --start 2025...` | 32.896 | 0 |
| `backtest_optimize` | `analysis-v2 backtest optimize --method risk_parity --returns data_cache/temp/backtest/rsi_14_...` | 11.917 | 0 |
| `backtest_risk_drawdown` | `analysis-v2 backtest risk drawdown --returns data_cache/temp/backtest/rsi_14_returns.csv` | 19.812 | 0 |
| `backtest_risk_volatility` | `analysis-v2 backtest risk volatility --returns data_cache/temp/backtest/rsi_14_returns.csv` | 12.318 | 0 |
| `backtest_strategy_list` | `analysis-v2 backtest strategy --list` | 6.53 | 0 |
| `backtest_walk_forward` | `analysis-v2 backtest walk-forward --factor rsi_14 --symbols 600000.SH --train 30 --test 10 --...` | 26.398 | 0 |
| `data_fetch_daily` | `analysis-v2 data fetch --type daily --symbols 600000.SH --start 2025-01-02 --end 2025-01-20` | 9.111 | 0 |
| `data_meta_list_providers` | `analysis-v2 data meta list-providers` | 3.74 | 0 |
| `data_meta_list_sources` | `analysis-v2 data meta list-sources` | 3.48 | 0 |
| `data_qa_compare` | `analysis-v2 data qa compare --symbol 600000.SH --count 5` | 21.445 | 0 |
| `data_qa_quality` | `analysis-v2 data qa quality --samples 2` | 274.913 | 0 |
| `data_qa_scan` | `analysis-v2 data qa scan --latest-only` | 8.772 | 0 |
| `data_qa_validate` | `analysis-v2 data qa validate --mode daily` | 272.244 | 0 |
| `factor_compute_api` | `analysis-v2 factor compute api --symbols 600000.SH --factors rsi_14 --start 2025-01-01 --end ...` | 19.178 | 0 |
| `factor_compute_backfill_dryrun` | `analysis-v2 factor compute backfill --mode raw --dry-run --start 2025-01-01 --end 2025-01-10` | 6.273 | 0 |
| `factor_compute_expr_compile` | `analysis-v2 factor compute expr compile 'MA(CLOSE,5) / MA(CLOSE,10) - 1'` | 6.722 | 0 |
| `factor_compute_expr_functions` | `analysis-v2 factor compute expr functions` | 7.42 | 0 |
| `factor_compute_series` | `analysis-v2 factor compute series --name rsi_14 --symbol 600000.SH --end 2025-05-05 --count 5` | 10.831 | 0 |
| `factor_eval_diff` | `analysis-v2 factor eval diff --all` | 10.23 | 0 |
| `factor_eval_ic` | `analysis-v2 factor eval ic --factors rsi_14 --start 2025-05-01 --end 2025-05-10 --quick` | 60.455 | 0 |
| `factor_eval_validate` | `analysis-v2 factor eval validate --check-type mapping --mode mock --date 2024-01-15` | 2.333 | 0 |
| `factor_list_categories` | `analysis-v2 factor list --categories` | 6.902 | 0 |
| `factor_list_status` | `analysis-v2 factor list --status` | 7.278 | 0 |
| `research_champions` | `analysis-v2 research champions --top 5` | 6.958 | 0 |
| `research_champions_sync` | `analysis-v2 research champions-sync` | 7.212 | 0 |
| `research_dedup` | `analysis-v2 research dedup --threshold 0.8 --date 2025-01-15` | 7.526 | 0 |
| `research_explore_dryrun` | `analysis-v2 research explore --dry-run` | 7.408 | 0 |
| `research_report` | `analysis-v2 research report --input data_cache/temp/backtest/rsi_14_result.json --output data...` | 5.516 | 0 |
| `research_tear_sheet` | `analysis-v2 research tear-sheet --factor rsi_14 --start 2025-01-01 --end 2025-03-01 --output ...` | 6.717 | 0 |
| `signal_detect` | `analysis-v2 signal detect --name rsi_signal --symbol 600000.SH --end 2025-05-05` | 7.945 | 0 |
| `signal_list` | `analysis-v2 signal list --json` | 5.59 | 0 |
| `signal_scan` | `analysis-v2 signal scan --symbol 600000.SH --name rsi_signal --end 2025-05-05` | 8.71 | 0 |
| `timing_calibrate_quick` | `analysis-v2 timing calibrate --symbol 600000.SH --quick --output data_cache/temp/calibration` | 11.32 | 0 |
| `timing_golden` | `analysis-v2 timing golden --input data_cache/temp/calibration/pipeline_result.json --output d...` | 5.155 | 0 |
| `timing_replay` | `analysis-v2 timing replay --symbol 600000.SH --date 2025-01-02 --max-ticks 50` | 154.817 | 0 |
| `viz_equity_curve` | `analysis-v2 viz chart equity-curve --input data_cache/temp/backtest/rsi_14_result.json --outp...` | 5.495 | 0 |

---

## 维护备注（本次文档相关代码修正）

- **`data qa compare`**：CLI 与 `compare_sources_cli` 名称不一致已对齐，避免 `unexpected keyword argument 'method'`。  
- **`research report`**：从 JSON 恢复 `BacktestResult` 再生成 Markdown。  
- **`research tear-sheet`**：`all_factors_ic.csv` 存在但损坏时不再导致崩溃。

---

*文档版本随 CLI 演进更新；若与行为不一致，请以 `analysis-v2 --help` 及源码 `analysis_v2/cli_commands/*.py` 为准。*
