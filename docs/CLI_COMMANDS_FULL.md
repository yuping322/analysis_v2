# Analysis V2 CLI 命令完整参考

> 生成时间: 2026-05-11
> 框架版本: analysis-v2 (4层架构量化研究框架)
> `factor` 命令已迁移至 `factor_batch/cli/`，`audit` 命令迁移至 `pipeline/audit/`

---

## 目录

- [1. 根命令](#1-根命令)
- [2. data（Layer 0）](#2-datalayer-0)
- [3. factor（Layer 1）](#3-factorlayer-1)
- [4. signal（Layer 2）](#4-signallayer-2)
- [5. backtest（Layer 2）](#5-backtestlayer-2)
- [6. timing（Layer 2）](#6-timinglayer-2)
- [7. research（Layer 3）](#7-researchlayer-3)
- [8. viz（Layer 3）](#8-vizlayer-3)
- [9. audit（Layer 3 — 新 Pipeline 抽象）](#9-auditlayer-3--新-pipeline-抽象)

---

## 1. 根命令

```
usage: analysis-v2 [-h] [--log-dir LOG_DIR] [--verbose]
                   {factor,audit,data,signal,backtest,timing,research,viz} ...

量化分析与因子研究命令行工具 | 4层架构: data→factor→signal→backtest/timing→research→viz

positional arguments:
  {factor,audit,data,signal,backtest,timing,research,viz}
    factor              因子管理：列出/计算/评估/验证/回填
    audit               并发 CLI 审计/自检工具（Layer 3 新 Pipeline 抽象）
    data                数据相关命令：[meta] 发现 | [fetch] 拉数 | [qa] 质量 | [staged] 分阶段 | [phase1/2] 批量 | [backfill] 回填
    signal              信号检测：列出/检测/扫描信号
    backtest            回测/组合/风控/策略
    timing              择时引擎：扫描/实盘/校准/回放
    research            研究挖掘：周度管道 / 遗传挖掘 / 报告
    viz                 可视化：图表生成

options:
  -h, --help            show this help message and exit
  --log-dir LOG_DIR     per-run 日志目录路径（默认不写文件）
  --verbose             DEBUG 级别日志
```

---

## 2. data（Layer 0）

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

### data fetch

```
usage: analysis-v2 data fetch [-h] [--json]
                              [--type {daily,valuation,financial,index,moneyflow}]
                              [--symbols SYMBOLS] [--source SOURCE]
                              [--start START] [--end END] [--timeout TIMEOUT]
                              [--test] [--background]
                              [--background-timeout BACKGROUND_TIMEOUT]

  --type {daily,valuation,financial,index,moneyflow}
                        数据类型
  --symbols SYMBOLS     股票代码，逗号分隔
  --source SOURCE       数据源名称
  --start START         起始日期
  --end END             截止日期
  --timeout TIMEOUT     数据源调用超时(秒)，默认10
  --test                测试所有适配器连通性（无需其他参数）
  --background          作为后台任务提交（返回 task_id，不阻塞终端）
  --background-timeout BACKGROUND_TIMEOUT
                        后台任务超时秒数（默认 7200）
```

### data qa

```
usage: analysis-v2 data qa [-h] [--json]
                           {quality,validate,compare,spot-check,scan} ...

  quality             五维数据质量评分卡
  validate            数据质量定时校验
  compare             多源交叉对比
  spot-check          随机数据抽查
  scan                扫描所有表的 null 率
```

所有 `data qa` 子命令均支持 `--background`（后台提交）和 `--timeout`（后台超时秒数，默认 7200）。

---

## 3. factor（Layer 1）

> **重构说明**：因子相关命令已从 `cli_commands/factor.py`（1633行）迁移至 `factor_batch/cli/`（Layer 1）。

### factor

```
usage: analysis-v2 factor [-h] [--json]
                          {compute,eval,list,agents,perf,audit} ...

  compute             计算因子
  eval                评估因子
  list                列出因子（--cache 查看缓存, --audit 审计注册）
  agents              并发启动多个子Agent并行计算因子
  perf                因子计算性能基准测试
  audit               因子审计报告
```

### factor list

```
usage: analysis-v2 factor list [-h] [--categories] [--category CATEGORY]
                               [--cache] [--audit] [--date DATE]
                               [--start START] [--end END] [--symbols SYMBOLS]
                               [--factors FACTORS] [--status] [--json]

  --categories         按分类列出
  --category CATEGORY  指定分类
  --cache              查看缓存因子
  --audit              审计注册/别名/parquet 状态
  --date DATE          缓存/审计日期
  --start START        缓存日期范围起始
  --end END            缓存日期范围结束
  --symbols SYMBOLS    缓存股票过滤, 逗号分隔
  --factors FACTORS    缓存因子过滤, 逗号分隔
  --status             缓存状态概览
```

### factor compute

```
usage: analysis-v2 factor compute [-h]
                                  {run,recompute,pool,composite,backfill,api,series,expr}
                                  ...

  run                 离线批量计算（支持 --background）
  recompute           增量补算缺失因子列（支持 --background）
  pool                因子池：向量化算90+因子+IC评估（支持 --background）
  composite           因子组合：聚类去重+枚举寻优（支持 --background）
  backfill            回填因子（--mode 选择策略，支持 --background）
  api                 FactorAPI实时查询
  series              单因子时序
  expr                表达式引擎 (compile/compute/functions)
```

### factor compute expr

```
usage: analysis-v2 factor compute expr [-h] [--symbol SYMBOL] [--end END]
                                       [--count COUNT]
                                       {compile,compute,functions} [formula]

  compile             编译公式（验证 AST 白名单）
  compute             计算表达式（需 --symbol）
  functions           列出所有可用函数
```

### factor compute backfill

```
usage: analysis-v2 factor compute backfill [-h] [--background] [--timeout TIMEOUT]
                                           [--mode {raw,sequential,batch,financial,complete,vectorized}]
                                           [--start START] [--end END]
                                           [--date DATE]
                                           [--dates DATES [DATES ...]]
                                           [--all-month ALL_MONTH]
                                           [--all-dates]
                                           [--batch-size BATCH_SIZE]
                                           [--workers WORKERS] [--no-preload]
                                           [--dry-run] [--retries RETRIES]

  --mode {raw,sequential,batch,financial,complete,vectorized}
                        回填策略: raw=默认回填, sequential=逐日期, batch=按股票分批,
                        financial=只补财务, complete=补齐parquet, vectorized=向量化财务
  --start START         起始日期 YYYY-MM-DD
  --end END             结束日期 YYYY-MM-DD
  --dry-run             只预览，不执行
  --background          作为后台任务提交（返回 task_id，不阻塞终端）
  --timeout TIMEOUT     后台任务超时秒数（默认 7200）
```

### factor eval

```
usage: analysis-v2 factor eval [-h]
                               {validate,ic,stability,compare,diff,full} ...

  validate            因子校验（--check-type 选择类型，支持 --background）
  ic                  IC评估打分（支持 --background）
  stability           多年滚动IC_IR稳定性分析（支持 --background）
  compare             分批并发算因子 + 与商业数据对比（支持 --background）
  diff                对比A/B两套因子数据质量（支持 --background）
  full                全面因子对比（我方 vs 商业 CSV），含 Markdown 报告（支持 --background）
```

### factor eval-by-index

按指数分组评估因子 IC/IR 表现。支持 HS300、ZZ500、ZZ1000、CYBZ 等指数。

```
usage: analysis-v2 factor eval-by-index [-h] --indices INDICES
                                        [--start START] [--end END]
                                        [--factors FACTORS] [--output OUTPUT]

  --indices INDICES    逗号分隔的指数名称（如 HS300,ZZ500,ZZ1000,CYBZ）
  --start START        起始日期 YYYY-MM-DD（默认 2026-02-01）
  --end END            截止日期 YYYY-MM-DD（默认 2026-05-15）
  --factors FACTORS    逗号分隔的因子名（默认全部）
  --output OUTPUT      输出目录
```

**可用指数**: HS300, ZZ500, ZZ800, SZ50, ZZ1000, KC50, CYBZ, CYBZ_ALL, ZXBZ, A, AA, SMALL, GZ2000

**示例**:
```bash
# 评估沪深300、中证500、中证1000、创业板指的因子表现
analysis-v2 factor eval-by-index --indices HS300,ZZ500,ZZ1000,CYBZ

# 评估指定日期范围
analysis-v2 factor eval-by-index --indices HS300 --start 2026-02-01 --end 2026-05-15

# 评估特定因子
analysis-v2 factor eval-by-index --indices HS300,ZZ500 --factors volume_1,pe_ratio,rsi_14
```

**输出文件**:
- `{pool}_{start}_{end}.csv` - 每个指数的因子评估结果
- `ic_ir_matrix_{start}_{end}.csv` - IC_IR 透视表（因子 x 指数）

---

## 4. signal（Layer 2）

```
usage: analysis-v2 signal [-h] [--json] {list,detect,scan} ...

  list              列出所有信号
  detect            检测单个信号
  scan              扫描标的上的所有信号
```

---

## 5. backtest（Layer 2）

```
usage: analysis-v2 backtest [-h] [--json] [--verbose]
                            {run,batch,compare,walk-forward,optimize,analyze,risk,strategy}
                            ...

  run                 单因子回测（支持 --background）
  batch               批量回测（支持 --background）
  compare             因子对比（支持 --background）
  walk-forward        步进优化回测（支持 --background）
  optimize            组合优化
  analyze             组合分析
  risk                风控分析
  strategy            策略管理
```

### backtest run

```
usage: analysis-v2 backtest run [-h] --factor FACTOR [--symbols SYMBOLS]
                                [--pool POOL] [--start START] [--end END]
                                [--benchmark BENCHMARK]
                                [--n-quantiles N_QUANTILES]
                                [--direction {long,short,both}]
                                [--commission COMMISSION] [--capital CAPITAL]
                                [--output-dir OUTPUT_DIR]
                                [--background] [--timeout TIMEOUT]
```

### backtest risk

```
usage: analysis-v2 backtest risk [-h] [--returns RETURNS]
                                 [--benchmark-csv BENCHMARK]
                                 [--win-rate WIN_RATE] [--avg-win AVG_WIN]
                                 [--avg-loss AVG_LOSS]
                                 {volatility,drawdown,size,benchmark}

  volatility          波动率分析
  drawdown            回撤分析
  size                规模分析
  benchmark           基准对比
```

### backtest optimize

```
usage: analysis-v2 backtest optimize [-h]
                                     [--method {mean_variance,risk_parity,black_litterman}]
                                     [--returns RETURNS]
                                     [--constraints CONSTRAINTS]
```

---

## 6. timing（Layer 2）

```
usage: analysis-v2 timing [-h] {scan,live,calibrate,golden,replay} ...

  scan                单次扫描（支持 --background）
  live                持续扫描（实盘，不支持 --background）
  calibrate           信号校准流水线（支持 --background）
  golden              从校准结果生成引擎配置
  replay              回放验证（支持 --background）
```

### timing calibrate

```
usage: analysis-v2 timing calibrate [-h] [--symbol SYMBOL] [--days DAYS]
                                    [--quick] [--output OUTPUT]
                                    [--background] [--timeout TIMEOUT]

  --quick              快速测试 (5天)
  --output OUTPUT      输出目录
  --background          作为后台任务提交（返回 task_id，不阻塞终端）
  --timeout TIMEOUT     后台任务超时秒数（默认 7200）
```

### timing golden

```
usage: analysis-v2 timing golden [-h] [--input INPUT] [--output OUTPUT]
                                 [--use-default]
  --input INPUT    校准结果路径 (默认 data_cache/temp/calibration/pipeline_result.json)
  --output OUTPUT  输出路径 (默认 data_cache/golden_config.json)
```

---

## 7. research（Layer 3）

```
usage: analysis-v2 research [-h] [--json]
                            {weekly,champion-mine,champions-sync,mine,mine-eval,champions,dedup,tear-sheet,report,explore,validate,ensemble,ml,ga-explore,full-run}
                            ...

  weekly              周度因子研究管道（支持 --background）
  champion-mine       GA挖掘→去重→注册到FactorRegistry（支持 --background）
  champions-sync      手动同步 ChampionRegistry → FactorRegistry
  mine                运行因子挖掘（支持 --background）
  mine-eval           评估因子表达式文件（支持 --background）
  champions           列出/回测冠军因子（支持 --background）
  dedup               因子去重 (IC相关性，支持 --background)
  tear-sheet          生成因子 Tear Sheet
  report              生成回测 Markdown 报告
  explore             GA网格搜索 x 多期OOS验证（支持 --background）
  validate            Walk-forward 验证（支持 --background）
  ensemble            低相关因子组合回测（支持 --background）
  ml                  ML因子组合训练（支持 --background）
  ga-explore          临时探索实验（子命令均支持 --background）
  full-run            完整研究管道（支持 --background）
```

---

## 8. viz（Layer 3）

```
usage: analysis-v2 viz [-h] {chart} ...

  chart     生成图表
```

---

## 9. audit（Layer 3 — 新 Pipeline 抽象）

> **重构说明**：`audit.py`（720行）已迁移至 `pipeline/audit/`。CLI 层仅保留薄适配器，业务逻辑在 `pipeline/` 模块。

```
usage: analysis-v2 audit run [-h] [--workers WORKERS] [--timeout TIMEOUT]
                             [--include-heavy] [--include-slow]
                             [--data-fetch-test] [--full-compare]
                             [--output OUTPUT]

  --workers WORKERS, -w WORKERS
                        并发线程数（默认 10）
  --timeout TIMEOUT, -t TIMEOUT
                        单命令超时秒数（默认 600）
  --include-heavy       增加 GA/全管道/因子池等重任务
  --include-slow        增加 spot-check / stability / timing scan / ensemble 等长耗时
  --data-fetch-test     执行 data fetch --test（可能极慢）
  --full-compare        增加 factor eval full 全量因子对比
  --output OUTPUT, -o OUTPUT
                        输出 JSON 路径
```

Pipeline 结构（3 Stage）：

- **Stage 1 — preflight**（sequential）：运行预检回测，生成下游所需收益数据
- **Stage 2 — parallel**（max_workers=10）：并发执行 31 个代表性 CLI 命令
- **Stage 3 — dependents**（sequential）：顺序执行依赖 Stage 2 产物的命令

---

## 附录: 完整命令速查表

### Data（Layer 0）
- `analysis-v2 data meta list-sources` — 列出所有可用数据适配器
- `analysis-v2 data meta list-providers` — 列出各数据适配器提供的方法
- `analysis-v2 data fetch --type daily --symbols ... --start ... --end ...` — 获取数据
- `analysis-v2 data fetch --test` — 测试所有适配器连通性
- `analysis-v2 data qa quality --samples N` — 五维数据质量评分卡
- `analysis-v2 data qa validate --mode daily` — 数据质量定时校验
- `analysis-v2 data qa compare --symbol 600000.SH --count 5` — 多源交叉对比
- `analysis-v2 data qa spot-check --mode quick --samples N` — 随机数据抽查
- `analysis-v2 data qa scan --latest-only` — 扫描所有表的 null 率
- `analysis-v2 data staged` — 分阶段下载数据（覆盖所有主要表）
- `analysis-v2 data phase1` — Tushare 分批下载（指数/月K线/事件/ETF/集合竞价）
- `analysis-v2 data phase2` — Lixinger 分批下载（宏观/股东/备份表）
- `analysis-v2 data backfill --dry-run` — 回填因子 parquet 的缺失列（--dry-run 预览）

### Factor（Layer 1）
- `analysis-v2 factor list --categories` — 按分类列出所有因子（34类，800+ 因子）
- `analysis-v2 factor list --status` — 缓存状态概览
- `analysis-v2 factor list --cache` — 查看缓存因子
- `analysis-v2 factor list --audit` — 审计注册/别名/parquet 状态
- `analysis-v2 factor compute run --date YYYY-MM-DD --symbols ... --fast` — 离线批量计算
- `analysis-v2 factor compute recompute ...` — 增量补算缺失因子列
- `analysis-v2 factor compute pool --start ... --end ... --min-dates N --min-stocks N` — 因子池
- `analysis-v2 factor compute composite ...` — 因子组合
- `analysis-v2 factor compute backfill --mode raw --start ... --end ...` — 因子回填
- `analysis-v2 factor compute backfill --mode sequential --start ... --end ...` — 逐日期回填
- `analysis-v2 factor compute backfill --mode batch --batch-size N` — 分批回填
- `analysis-v2 factor compute backfill --mode complete --all-dates` — 补齐 parquet
- `analysis-v2 factor compute backfill --mode vectorized --date YYYY-MM-DD` — 向量化财务
- `analysis-v2 factor compute api --symbols 600000.SH --factors rsi_14 --start ... --end ...` — FactorAPI
- `analysis-v2 factor compute series --name rsi_14 --symbol 600000.SH --end ... --count 5` — 单因子时序
- `analysis-v2 factor compute expr functions` — 列出所有可用函数（39个）
- `analysis-v2 factor compute expr compile "RSI(CLOSE,14)"` — 编译公式
- `analysis-v2 factor compute expr compute --symbol 600000.SH --formula "..." --end ...` — 计算表达式
- `analysis-v2 factor eval ic --factors rsi_14 --start ... --end ... --quick` — IC评估
- `analysis-v2 factor eval stability` — 多年滚动IC_IR稳定性
- `analysis-v2 factor eval validate --check-type mapping --mode mock --date YYYY-MM-DD` — 因子校验
- `analysis-v2 factor eval compare YYYY-MM-DD --batch-size 50 --workers 2` — 与商业数据对比
- `analysis-v2 factor eval diff --all` — 对比A/B两套因子数据
- `analysis-v2 factor eval full --date YYYY-MM-DD --tolerance 0.02` — 全量对比+报告
- `analysis-v2 factor agents run ...` — 并发多Agent因子计算
- `analysis-v2 factor perf --stocks 50 --date YYYY-MM-DD` — 性能基准
- `analysis-v2 factor audit --date YYYY-MM-DD` — 因子审计报告

### Signal（Layer 2）
- `analysis-v2 signal list [--json]` — 列出所有信号（135个）
- `analysis-v2 signal detect --name rsi_signal --symbol 600000.SH --end ...` — 检测单个信号
- `analysis-v2 signal scan --symbol 600000.SH --name rsi_signal --end ...` — 扫描所有信号

### Backtest（Layer 2）
- `analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start ... --end ...` — 单因子回测
- `analysis-v2 backtest batch --factors rsi_14,ma_5 --symbols ... --start ... --end ...` — 批量回测
- `analysis-v2 backtest compare --factor1 rsi_14 --factor2 ma_5 ...` — 因子对比
- `analysis-v2 backtest walk-forward --factor rsi_14 --train 30 --test 10 ...` — 步进优化
- `analysis-v2 backtest optimize --method risk_parity --returns ...csv` — 组合优化
- `analysis-v2 backtest risk volatility --returns ...csv` — 波动率分析
- `analysis-v2 backtest risk drawdown --returns ...csv` — 回撤分析
- `analysis-v2 backtest analyze --holdings ...csv` — 持仓分析
- `analysis-v2 backtest strategy --list` — 策略列表

### Timing（Layer 2）
- `analysis-v2 timing scan --symbol 600000.SH --scan-type pre_market --date YYYY-MM-DD` — 单次扫描
- `analysis-v2 timing live --symbol 600000.SH` — 持续扫描（实盘）
- `analysis-v2 timing calibrate --symbol 600000.SH --quick --output ...` — 信号校准流水线
- `analysis-v2 timing golden --input data_cache/temp/calibration/pipeline_result.json --output data_cache/golden_config.json` — 生成配置
- `analysis-v2 timing replay --symbol 600000.SH --date YYYY-MM-DD --max-ticks 20` — 回放验证（已验证：MATCH 71 / MISMATCH 1，mootdx 已安装）

### Research（Layer 3）
- `analysis-v2 research weekly --start ... --end ...` — 周度因子研究管道
- `analysis-v2 research champion-mine --symbols 300 --population 30 --generations 5` — GA挖掘→注册
- `analysis-v2 research champions-sync --file ...` — 同步 ChampionRegistry
- `analysis-v2 research mine --population 30 --generations 5 --top 5` — 因子挖掘（旧版）
- `analysis-v2 research mine-eval --factor-file FILE --start YYYY-MM-DD --end YYYY-MM-DD` — 评估因子表达式文件
- `analysis-v2 research champions --top 5` — 列出冠军因子
- `analysis-v2 research dedup --threshold 0.8 --date YYYY-MM-DD` — 因子去重
- `analysis-v2 research tear-sheet --factor rsi_14 --start ... --end ... --output ...` — Tear Sheet
- `analysis-v2 research report --input ...result.json --output ...md --overview` — Markdown 报告
- `analysis-v2 research explore --dry-run` — GA网格搜索×OOS验证
- `analysis-v2 research validate` — Walk-forward 验证
- `analysis-v2 research ensemble` — 低相关因子组合回测
- `analysis-v2 research ml --train-end YYYY-MM-DD --test-end YYYY-MM-DD --n-estimators 20` — ML训练
- `analysis-v2 research full-run --start ... --end ... --train-end ... --test-end ... --ignore-errors` — 全流程

### Viz（Layer 3）
- `analysis-v2 viz chart equity-curve --input ...result.json --output ...png --factor rsi_14` — 权益曲线
- `analysis-v2 viz chart ic ...` — IC 图表
- `analysis-v2 viz chart ic-distribution ...` — IC 分布
- `analysis-v2 viz chart radar ...` — 雷达图
- `analysis-v2 viz chart correlation ...` — 相关性热力图
- `analysis-v2 viz chart group-returns ...` — 分组收益
- `analysis-v2 viz chart rolling ...` — 滚动统计

### Audit（Layer 3）
- `analysis-v2 audit run --workers 10 --timeout 600` — 并发审计（默认）
- `analysis-v2 audit run --include-heavy --workers 10` — 含重任务
- `analysis-v2 audit run --include-slow --workers 10` — 含慢任务
- `analysis-v2 audit run --data-fetch-test --workers 10` — 含连通检测
- `analysis-v2 audit run --full-compare --workers 10` — 含全量因子对比

---

## 附录 B: Pipeline 后台任务

所有长时间运行的 CLI 命令均支持 `--background` 标志，通过 Pipeline 子系统异步执行。

### 使用方法

```bash
# 同步执行（终端等待）
analysis-v2 factor compute run --date 2025-01-15 --symbols 600000.SH --fast

# 后台提交（立即返回 task_id）
analysis-v2 factor compute run --date 2025-01-15 --symbols 600000.SH --fast --background
# 输出: Task submitted: <task_id>
```

### 可选的超时控制

```bash
# 指定后台任务超时（秒），默认 7200（2 小时）
analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH \
    --start 2025-01-01 --end 2025-03-01 \
    --background --timeout 3600
```

### 完整的支持列表

| 域 | 子命令 | 后台参数 |
|------|--------|----------|
| **data** | `fetch` | `--background` + `--background-timeout`（`--timeout` 已用于数据源超时） |
| **data** | `staged`, `phase1`, `phase2`, `backfill` | `--background` + `--timeout` |
| **data** | `qa quality`, `qa validate`, `qa compare`, `qa spot-check`, `qa scan` | `--background` + `--timeout` |
| **factor compute** | `run`, `recompute`, `pool`, `composite`, `backfill` | `--background` + `--timeout` |
| **factor eval** | `ic`, `stability`, `compare`, `diff`, `full`, `validate` | `--background` + `--timeout` |
| **factor** | `agents run`, `perf` | `--background` + `--timeout` |
| **backtest** | `run`, `batch`, `compare`, `walk-forward` | `--background` + `--timeout` |
| **timing** | `scan`, `calibrate`, `replay`（`live` 不支持） | `--background` + `--timeout` |
| **research** | `weekly`, `champion-mine`, `mine`, `mine-eval`, `champions`, `dedup`, `explore`, `validate`, `ensemble`, `ml`, `ga-explore`（run/batch/seeds/backtest/vectorbt）, `full-run` | `--background` + `--timeout` |

### 任务状态查询

```python
from analysis_v2.pipeline import get_task

handle = get_task("<task_id>")
print(handle.status)      # PENDING / RUNNING / SUCCEEDED / FAILED
print(handle.read_logs()) # 捕获的 stdout/stderr
result = handle.wait(timeout=120)  # 等待完成（阻塞）
```

### 实现说明

- 后台任务通过子进程隔离执行，kwargs 必须 JSON 可序列化
- 任务 ID 可用于后续查询和恢复
- 所有原始参数通过 kwargs 透传，行为与同步模式一致
- `timing live` 为持续阻塞循环，不支持 `--background`

---

*文档结束 — 如有行为与 `--help` 不一致，以 `--help` 和源码为准。*
