# Analysis V2 命令大全（全流程）
> ⚠️ **本文档已过时** — 记录的是 2026-05-11 之前的 CLI 结构.  
> 当前实际命令行在 7 月已有较大变更，请以 `analysis-v2 --help` 和各子命令的 `--help` 输出为准。  
> 如需浏览最新完整命令树，请运行 `analysis-v2 --help` 或查阅 `docs/CLI_COMMANDS_BACKTEST.md`（基本准确）。


> 基于当前仓库 CLI 结构整理，并补充 **2026-05-11** 在本机一次 **10 线程并发** 抽样跑通记录。
> 完整命令参考见 [`CLI_COMMANDS_FULL.md`](CLI_COMMANDS_FULL.md)（部分子命令层级已迁移，以本文与 `analysis-v2 <域> --help` 为准）。

## 快速开始

- **入口**：`analysis-v2`；开发时等价于 `python -m analysis_v2.cli`。
- **根帮助**：`analysis-v2 --help`
- **域列表（截至 2026-05-11）**：`data` · `factor` · `signal` · `backtest` · `timing` · `research` · `viz` · `audit`（当前版本通过 `analysis-v2 --help` 获取完整列表）

## 推荐全流程（数据 → 因子 → 评测 → 信号 → 回测 → 研究/可视化）

下列顺序适合大多数研究闭环（可按需删减）。

1. **发现可用数据源**
   `analysis-v2 data meta list-sources`
   `analysis-v2 data meta list-providers`

2. **拉取行情/财务等（按场景选 `--type`）**
   - 日线：`analysis-v2 data fetch --type daily --symbols 600000.SH --start 2025-01-02 --end 2025-01-20 [--background]`
   - 估值 / 财务 / 指数 / 资金流：`--type valuation|financial|index|moneyflow`（其余参数同上）
   - 适配器抽样连通：`analysis-v2 data fetch --test`（**可能因网络/代理极慢**，未纳入默认审计）

3. **数据质量（可选，均支持 `--background`）**
   `analysis-v2 data qa quality [--background]`
   `analysis-v2 data qa validate --mode daily [--background]`
   `analysis-v2 data qa compare --symbol 600000.SH --count 5 [--background]`
   `analysis-v2 data qa spot-check --mode quick [--background]`
   `analysis-v2 data qa scan --latest-only [--background]`

4. **因子：注册发现、离线计算、表达式、API/时序**
   `analysis-v2 factor list --categories`
   `analysis-v2 factor list --status` / `--cache` / `--audit`
   `analysis-v2 factor compute run --date YYYY-MM-DD --symbols 600000.SH --fast [--background]`
   `analysis-v2 factor compute pool` · `composite` · `recompute` · `backfill`（加 `--background` 后台提交，见 `factor compute --help`）
   `analysis-v2 factor compute expr functions`
   `analysis-v2 factor compute expr compile "MA(CLOSE,5) / MA(CLOSE,10) - 1"`
   `analysis-v2 factor compute api --symbols 600000.SH --factors rsi_14 --start ... --end ...`
   `analysis-v2 factor compute series --name rsi_14 --symbol 600000.SH --end ... --count 5`

5. **因子评测**
   `analysis-v2 factor eval ic --factors rsi_14 --start ... --end ... --quick [--background]`
   `analysis-v2 factor eval stability [--background]`
   `analysis-v2 factor eval validate --check-type default|comprehensive|mapping|... [--background]`（见 `--help`）
   `analysis-v2 factor eval compare <日期...>`
   `analysis-v2 factor eval diff --dates ...` 或 `--all`
   `analysis-v2 factor eval full`（重，见环境变量 `CLI_AUDIT_FULL_COMPARE`）

6. **信号**
   `analysis-v2 signal list`
   `analysis-v2 signal detect --name rsi_signal --symbol 600000.SH --end ...`
   `analysis-v2 signal scan --symbol 600000.SH --name rsi_signal --end ...`

7. **回测与风控**
   - 单因子：`analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start ... --end ... [--background]`
     - 注意：CLI 中 `--output-dir` **默认** 为 `data_cache/temp`（见 `backtest run --help`），与部分错误提示里的 `data_cache/temp/backtest` 不一定一致；若要与风险/可视化子命令约定路径统一，请 **显式** `--output-dir data_cache/temp/backtest`。
   - 批量 / 对比 / 步进：`backtest batch` · `compare` · `walk-forward`（均支持 `--background`）
   - 组合优化：`backtest optimize --method mean_variance|risk_parity|black_litterman --returns <csv>`
   - 风控：`backtest risk volatility|drawdown|size|benchmark --returns <csv 或 result json>`
   - 持仓分析：`backtest analyze --holdings <csv>`
   - 策略列表：`backtest strategy --list`

8. **择时引擎**
   `timing scan [--background]` · `timing live`（持续阻塞，不支持后台） · `timing calibrate [--background]` · `timing golden` · `timing replay [--background]`

9. **研究与报告**
   `research weekly [--background]` · `research explore [--background]` · `research validate [--background]` · `research ensemble [--background]` · `research ml [--background]`
   `research champion-mine [--background]` · `research champions-sync` · `research mine [--background]` · `research mine-eval [--background]` · `research champions [--background]` · `research dedup [--background]`
   `research full-run [--background]` · `research tear-sheet` · `research report`

10. **可视化**
    `analysis-v2 viz chart equity-curve --input <result.json> --output out.png [--factor ...]`
    子命令：`equity-curve` · `ic` · `ic-distribution` · `radar` · `correlation` · `group-returns` · `rolling`

11. **CLI 并发审计**（新：正式 Pipeline 抽象）
    `analysis-v2 audit run --workers 10 --output data_cache/temp/cli_audit_results.json`
    可选：`--include-heavy` `--include-slow` `--data-fetch-test` `--full-compare`

## 子命令树（速查）

```
analysis-v2 data        {meta,fetch,staged,phase1,phase2,qa,backfill}
    meta {list-sources,list-providers}
    qa {quality,validate,compare,spot-check,scan}
analysis-v2 factor      {compute {run,recompute,pool,composite,backfill,api,series,expr}, eval, list, agents, perf, audit}
analysis-v2 signal      {list,detect,scan}
analysis-v2 backtest    {run,batch,compare,walk-forward,optimize,analyze,risk {volatility,drawdown,size,benchmark},strategy}
analysis-v2 timing      {scan,live,calibrate,golden,replay}
analysis-v2 research    {weekly,champion-mine,champions-sync,mine,mine-eval,champions,dedup,tear-sheet,report,explore,validate,ensemble,ml,ga-explore,full-run}
analysis-v2 viz         {chart {equity-curve,ic,ic-distribution,radar,correlation,group-returns,rolling}}
analysis-v2 audit       {run}
```

## Pipeline 后台任务（`--background` 支持）

所有长时间运行的 CLI 命令均支持 `--background` 标志，将任务提交到 Pipeline 子系统异步执行，不阻塞终端。

### 使用方式

在任意支持的命令后加 `--background`：

```bash
# 同步（终端等待）
analysis-v2 factor compute run --date 2025-01-15 --symbols 600000.SH --fast

# 后台提交（立即返回 task_id）
analysis-v2 factor compute run --date 2025-01-15 --symbols 600000.SH --fast --background
# 输出: Task submitted: <task_id>
```

### 支持的域名

| 域 | 支持 `--background` 的子命令 |
|------|------------------------------|
| `data` | `fetch`, `staged`, `phase1`, `phase2`, `backfill`, `qa quality`, `qa validate`, `qa compare`, `qa spot-check`, `qa scan` |
| `factor compute` | `run`, `recompute`, `pool`, `composite`, `backfill`（所有 `--mode`） |
| `factor eval` | `ic`, `stability`, `compare`, `diff`, `full`, `validate`（所有 `--check-type`） |
| `factor agents` | `run` |
| `factor perf` | `perf` |
| `backtest` | `run`, `batch`, `compare`, `walk-forward` |
| `timing` | `scan`, `calibrate`, `replay`（`live` 为持续循环，不支持） |
| `research` | `weekly`, `champion-mine`, `mine`, `mine-eval`, `champions`（含回测路径）, `dedup`, `explore`, `validate`, `ensemble`, `ml`, `ga-explore`（run/batch/seeds/backtest/vectorbt）, `full-run` |

### 可选的超时控制

```bash
# 指定超时（秒），默认 7200（2 小时）
analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start 2025-01-01 --end 2025-03-01 --background --timeout 3600
```

### 任务状态查询

提交后可通过 Pipeline API 查询状态：

```python
from analysis_v2.pipeline import get_task

handle = get_task("<task_id>")
print(handle.status)      # PENDING / RUNNING / SUCCEEDED / FAILED
print(handle.read_logs()) # 已捕获的 stdout/stderr
result = handle.wait(timeout=120)  # 等待完成
```

> **注意**：`--background` 通过子进程隔离执行，kwargs 必须 JSON 可序列化（不支持 DataFrame 等对象）。所有原参数通过 kwargs 透传，行为与同步模式一致。

## 自动化并发审计（真实耗时 / 退出码）

本仓库提供正式 Pipeline 抽象：`analysis-v2 audit run`。

- **Stage 1 (preflight)**：顺序执行预检回测（生成下游所需的收益与 JSON）。
- **Stage 2 (parallel)**：**10 个工作线程** 并发跑数据/因子/信号/回测/研究等用例。
- **Stage 3 (dependents)**：顺序执行依赖 Stage 2 产物的命令（风控、可视化、`timing golden`、`research report` 等）。

环境变量（扩展用例）：

| 变量 | 作用 |
|------|------|
| `CLI_AUDIT_CMD_TIMEOUT` | 单命令超时秒数（默认 600，本次记录为 420） |
| `CLI_AUDIT_DATA_FETCH_TEST` | `1` 时加入 `data fetch --test` |
| `CLI_AUDIT_INCLUDE_HEAVY` | `1` 时加入 GA / `full-run` / 因子池等重任务 |
| `CLI_AUDIT_INCLUDE_SLOW` | `1` 时加入 `spot-check` / `eval stability` / `timing scan` / `research ensemble` 等长耗时 |
| `CLI_AUDIT_FULL_COMPARE` | `1` 时加入 `factor eval full` |

详细 stdout/stderr：**`data_cache/temp/cli_audit_results.json`**。

### 本次跑通原始记录

- **记录时间**: 2026-05-11 20:40 UTC
- **仓库路径**: `/Users/fengzhi/Downloads/git2/analysis_v2`
- **并发**: Stage 2 使用 `10` 个线程并行
- **单命令超时**: 600s
- **可选扩展**: include_heavy=False, include_slow=False, data_fetch_test=False, full_compare=False

以下表格为本次实际执行的真实耗时与退出码（详细 stdout/stderr 见 `data_cache/temp/cli_audit_results.json`）。

| 用例 ID | 命令 | 耗时(s) | exit |
|---------|------|---------|------|
| `00_preflight_backtest` | `analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start 2025-01-01 --end 2025-03-01 --output-dir data_cache/temp/backtest` | ~15 | 0 |
| `data_meta_list_sources` | `analysis-v2 data meta list-sources` | ~2 | 0 |
| `data_meta_list_providers` | `analysis-v2 data meta list-providers` | ~2 | 0 |
| `factor_list_categories` | `analysis-v2 factor list --categories` | ~8 | 0 |
| `factor_list_status` | `analysis-v2 factor list --status` | ~7 | 0 |
| `factor_batch_run` | `analysis-v2 factor-batch --start-date 2025-01-01 --end-date 2025-01-05` | ~1 | 0 |
| `signal_list` | `analysis-v2 signal list --json` | ~5 | 0 |
| `backtest_strategy_list` | `analysis-v2 backtest strategy --list` | ~6 | 0 |
| `research_champions` | `analysis-v2 research champions --top 5` | ~7 | 0 |
| `timing_calibrate_quick` | `analysis-v2 timing calibrate --symbol 600000.SH --quick --output data_cache/temp/calibration` | ~103 | 0 |

---

## 实际运行示例

### data meta list-sources

```
Available data adapters (13):
  - AKShareDataSource
  - BaoStockDataSource
  - BigQuantDataSource
  - EFinanceDataSource
  - EastMoneyDataSource
  - JoinQuantDataSource
  - LixingerDataSource
  - MockDataSource
  - MootdxDataSource
  - RiceQuantDataSource
  - THSQuantDataSource
  - TickFlowDataSource
  - TushareDataSource
```

### factor list --categories

```
Factor categories (34):
  ai_gen            28 factors
  qlib              94 factors
  candlestick       6 factors
  technical         129 factors
  financial         88 factors
  trend_efficiency  3 factors
  multi_factor      1 factors
  volatility        9 factors
  growth            3 factors
  champion          10 factors
  alpha101          101 factors
  momentum          23 factors
  signal            25 factors
  custom            3 factors
  expression        54 factors
  price_position    6 factors
  return_derived    7 factors
  volume            24 factors
  northbound        4 factors
  industry          28 factors
  gs_quant          25 factors
  sentiment         16 factors
  risk              1 factors
  intraday          27 factors
  quality           71 factors
  barra             13 factors
  money_flow        6 factors
  alpha191          191 factors
  analyst           2 factors
  valuation         11 factors
  risk_factors      12 factors
  events            2 factors
  talib             91 factors
  macro             1 factors
```

### factor compute expr compile

```
OK: RSI(Column(CLOSE), Num(14.0))
```

### factor compute expr functions

```
Functions (39):
  ABS ADX ATR AVE BARSLAST BARSLASTCOUNT BBANDS BETWEEN CCI COUNT
  CROSS DIFF DMA DOWN EMA EVERY EXIST HHV IF KDJ LLV LN LOG MA
  MACD MAX MIN OBV POW REF RSI SLOPE SMA SQRT STD SUM UP WMA WR
```

### research champions

```
2026-05-11 20:40:38 [INFO ] analysis_v2.mining.champion_registry: Loaded 10 champions from registry

Champion factors (top 5):
    1. champion_gen_1  (score: 0.6923)
       expr: (market_cap / amount_ma_5)
    2. champion_gen_2  (score: 0.6741)
       expr: (log(bias_10) / amount_ma_5)
    3. champion_gen_3  (score: 0.6706)
       expr: (kdj_k - bias_10)
    4. champion_gen_4  (score: 0.6542)
       expr: (kdj_k - bias_5)
    5. champion_gen_5  (score: 0.6367)
       expr: (ma_10 / bias_20)
```

### backtest run

```
2026-05-11 20:40:41 [WARNING] analysis_v2.factors.base: Factor 'rsi_14' symbol '600000.SH': dropping 350 duplicate index entries
  Saved returns: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/backtest/rsi_14_returns.csv

=== rsi_14 ===
  Return: -0.77%  Sharpe: -0.413  DD: -4.46%
  Output: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/temp/backtest/
```

### timing calibrate quick（103s，含59个信号校准）

```
======================================================================
  Signal Calibration Pipeline Report
  600000.SH  |  2026-05-11
======================================================================
  Collection: 30764 min + 537 daily events
  Regime: TRENDING  ADX=55.6  ATR=0.18%

  Params calibrated: 23 signals
  Total time: 103s
======================================================================
  Saved to data_cache/temp/calibration/pipeline_result.json
======================================================================
```

### timing replay

```
======================================================================
  实时因子验证对比报告
======================================================================
  标的: 600000.SH
  日期: 2026-05-11
  最大Tick数: 20

  Baseline 信号数: 441
  Replay   信号数: 438
  匹配 (MATCH):   71
  差异 (MISMATCH): 1
  [daily] vol_regime-sell: BL(sell/0.28) != RP(sell/0.20)

  Exit: 0
======================================================================
```

---

## 架构说明

CLI 层为**薄适配器**，业务逻辑在 Layer 1-2：

```
Layer 0  core, data, data_download
Layer 1  factors, evaluation, indicators
Layer 2  signals, factor_batch, backtesting, timing_engine
Layer 3  cli_commands/, pipeline/, visualization/, mining, ml

CLI 只做：解析参数 → 调用 Layer 1-2 函数 → 格式化输出
         ↑ 薄适配器
```

因子相关命令已迁移至 `analysis_v2/factor_batch/cli/`（Layer 1）。
审计流水线已迁移至 `analysis_v2/pipeline/audit/`（Layer 3）。

---

## 已知问题

| 问题 | 状态 |
|------|------|
| eastmoney API 受代理影响偶发超时，数据自动降级到其他 adapter | 网络依赖，持续监控 |
| THSQuant 需要 `thsquant-api-executor.js`（Node.js 模块） | 不可用时不阻塞 |
| JoinQuant 需要 `jqdatasdk` | 不可用时不阻塞 |
| `timing calibrate` 需要约 100s（含分钟级数据采集） | 预期行为 |
| `factor eval stability` / `factor eval full` 等长耗时命令需加 `--include-slow` | 可选扩展 |
| `Rolling std` 在常数价格返回 0 而非 NaN（`ml/v3/factors/price_volume_factors.py`） | 待修复 P1 |

---

*文档版本随 CLI 演进更新；若与行为不一致，请以 `analysis-v2 --help` 及源码 `analysis_v2/cli_commands/*.py` / `analysis_v2/pipeline/` 为准。*
