# Analysis V2 CLI 命令示例与运行结果

> 生成时间: 2026-05-08
> 框架版本: analysis-v2 (4层架构量化研究框架)

## 目录

- [1. 数据管理 (Layer 0)](#1-数据管理-layer-0)
- [2. 因子计算与评估 (Layer 1)](#2-因子计算与评估-layer-1)
- [3. 信号检测 (Layer 2)](#3-信号检测-layer-2)
- [4. 回测与风控 (Layer 2)](#4-回测与风控-layer-2)
- [5. 择时引擎 (Layer 2)](#5-择时引擎-layer-2)
- [6. 研究挖掘 (Layer 3)](#6-研究挖掘-layer-3)
- [7. 可视化 (Layer 3)](#7-可视化-layer-3)
- [8. 已知问题汇总](#8-已知问题汇总)

---

## 1. 数据管理 (Layer 0)

### 1.1 列出可用数据源

**输入:**
```bash
analysis-v2 data list-sources
```

**输出:**
```
Available data sources (1):
  - auto
```

---

### 1.2 列出各数据源方法

**输入:**
```bash
analysis-v2 data list-providers
```

**输出:**
```
auto:
```

---

### 1.3 全适配器健康检测

**输入:**
```bash
analysis-v2 data test
```

**输出 (部分):**
```
============================================================
数据源接口全面测试
============================================================
开始时间: 2026-05-08 09:53:24

加载数据源...
  ✅ AKShare loaded
  ✅ EastMoney loaded
  ✅ BaoStock loaded
  ✅ Tushare loaded
  ✅ EFinance loaded
  ✅ Lixinger loaded

✅ 成功加载 6 个数据源
测试接口数: 68

============================================================
Testing AKShare...
============================================================
  Testing get_ah_premium... ⚠️  EMPTY
  Testing get_analyst_forecast... ✅ 3r/6c (1.60s)
  Testing get_block_deal... ⚠️  EMPTY
  Testing get_block_deal_summary... ✅ 4549r/9c (8.12s)
  Testing get_bond_yield... ✅ 9250r/12c (8.14s)
  ...
```

> **注意:** 完整输出约 3000+ 行，部分接口因数据源限制或网络超时返回 EMPTY。

---

### 1.4 获取数据

**输入:**
```bash
analysis-v2 data fetch --type daily --symbols 600000.SH,000002.SZ --start 2025-01-01 --end 2025-02-01
```

**输出:**
```
(从数据源获取并存储到本地Parquet)
```

---

## 2. 因子计算与评估 (Layer 1)

### 2.1 列出因子分类

**输入:**
```bash
analysis-v2 factor list --categories
```

**输出:**
```
Factor categories (32):
  sentiment         16 factors
  champion          10 factors
  valuation         11 factors
  financial         88 factors
  analyst           2 factors
  northbound        4 factors
  qlib              94 factors
  talib             91 factors
  return_derived    7 factors
  custom            3 factors
  volume            25 factors
  trend_efficiency  3 factors
  signal            25 factors
  alpha101          101 factors
  volatility        9 factors
  events            2 factors
  alpha191          191 factors
  growth            3 factors
  gs_quant          25 factors
  barra             13 factors
  ai_gen            28 factors
  money_flow        6 factors
  technical         82 factors
  quality           72 factors
  momentum          26 factors
  macro             1 factors
  intraday          27 factors
  candlestick       6 factors
  risk_factors      12 factors
  price_position    6 factors
  industry          28 factors
  multi_factor      1 factors
```

---

### 2.2 查看缓存因子状态

**输入:**
```bash
analysis-v2 factor cache --status
```

**输出 (部分):**
```
Cache: /Users/fengzhi/Downloads/git2/analysis_v2/data_cache/factors  Dates: 940  Range: 2005-09-01 ~ 2026-05-07
date        symbols  factors  size_kb
----------  -------  -------  -------
2005-09-01  3        34       27.8
2022-06-23  5200     14       383.9
2022-06-24  5200     14       384.1
2024-01-02  5218     159      937.8
2025-01-02  500      369      2454.1
2025-01-15  500      469      3248.8
2025-12-01  5354     606      1465.6
2026-04-30  5200     566      2613.8
2026-05-07  1        28       18.3
```

---

### 2.3 表达式引擎 - 列出可用函数

**输入:**
```bash
analysis-v2 factor expr functions
```

**输出:**
```
Functions (38):
  ABS
  ADX
  ATR
  AVE
  BARSLAST
  BARSLASTCOUNT
  BBANDS
  BETWEEN
  CCI
  COUNT
  CROSS
  DIFF
  DMA
  DOWN
  EMA
  EVERY
  EXIST
  HHV
  IF
  KDJ
  LLV
  LN
  LOG
  MA
  MACD
  MAX
  MIN
  OBV
  POW
  REF
  RSI
  SLOPE
  SMA
  SQRT
  STD
  SUM
  UP
  WR
```

---

### 2.4 表达式引擎 - 编译公式

**输入:**
```bash
analysis-v2 factor expr compile "MA(CLOSE,5) / MA(CLOSE,10) - 1"
```

**输出:**
```
OK: ((MA(Column(CLOSE), Num(5.0)) / MA(Column(CLOSE), Num(10.0))) - Num(1.0))
```

---

### 2.5 FactorAPI 实时查询

**输入:**
```bash
analysis-v2 factor api --symbols 600000.SH --factors rsi_14 --start 2025-01-01 --end 2025-02-01
```

**输出:**
```
============================================================
 FactorAPI Result
============================================================

[Wide] Shape: (776, 1)
rsi_14, 600000.SH
------------------
39.130434782608674
33.3333333333333
40.90909090909089
39.99999999999999
41.9354838709677
42.39130434782604
54.16666666666664
54.1666666666667
53.424657534246634
54.1666666666667

[Long] Shape: (762, 4)
date                 security   factor  value
2020-09-18 00:00:00  600000.SH  rsi_14  20.83
...
2020-10-23 00:00:00  600000.SH  rsi_14  62.92

[Summary]
factor  count  mean   std     min   max     null_count  null_pct
rsi_14  762    47.22  15.05   8.82  93.51   14          0.018%
============================================================
```

---

### 2.6 单因子时序

**输入:**
```bash
analysis-v2 factor series --name rsi_14 --symbol 600000.SH --end 2025-05-05 --count 5
```

**输出:**
```
date                 security   factor  value
2025-04-30 00:00:00  600000.SH  rsi_14  76.37
2025-04-29 00:00:00  600000.SH  rsi_14  74.12
2025-04-28 00:00:00  600000.SH  rsi_14  72.50
...
```

> **注意:** 此命令依赖网络数据源，首次运行因数据缓存未命中需从数据源拉取，可能耗时较长（<30s 或超时 >5min）。第二次运行因 storage hit 会显著加快。

### 2.7 因子评估

**输入:**
```bash
analysis-v2 factor evaluate --factors rsi_14 --start 2025-05-01 --end 2025-05-05 --quick
```

**输出:**
```
Factor index built: 1526 factors found in 14 categories
Filtered to 1 factors: ['rsi_14']
Found 1 factors to evaluate
Quick evaluation mode (IC + spread only)
(IC, Ranking, Spread 等评估结果...)
```

> **参数说明:** `factor evaluate` 不接收 `--symbols` 参数，因子评估基于所有可用标的。使用 `--quick` 进行快速评估。

---

## 3. 信号检测 (Layer 2)

### 3.1 列出所有信号

**输入:**
```bash
analysis-v2 signal list --json | head -30
```

**输出:**
```json
[
  {
    "name": "above_ma_ratio",
    "type": "market_breadth",
    "description": "均线上方股票占比",
    "timeframe": "daily"
  },
  {
    "name": "acc_dist",
    "type": "volume_flow",
    "description": "累积/派发信号",
    "timeframe": "daily"
  },
  {
    "name": "adl_divergence",
    "type": "market_breadth",
    "description": "ADL与指数背离信号",
    "timeframe": "daily"
  },
  {
    "name": "adx_trend",
    "type": "trend",
    "description": "ADX趋势信号",
    "timeframe": "daily"
  },
  {
    "name": "aroon_signal",
    "type": "trend",
    "description": "Aroon信号",
    "timeframe": "daily"
  }
]
```

可用信号总数: 140个，涵盖趋势、震荡、动量、资金流、市场宽度、模式识别等多种类型。

### 3.2 检测单个信号

**输入:**
```bash
analysis-v2 signal detect --name rsi_signal --symbol 600000.SH --end 2025-05-05
```

**输出:**
```
date                 type            direction  strength             metadata
-------------------  --------------  ---------  -------------------  --------------------------------------
2025-04-25 00:00:00  rsi_overbought  sell       0.04545454545454485  {'rsi': 71.36}
2025-04-29 00:00:00  rsi_overbought  sell       0.1372549019607831   {'rsi': 74.12}
2025-04-30 00:00:00  rsi_overbought  sell       0.21245421245421123  {'rsi': 76.37}
```

> **注意:** 信号名称为 `rsi_signal`（非 `rsi_oversold`）。首次运行需约26s (含24.5s数据下载)，缓存命中后秒级返回。

---

### 3.3 扫描标的上的所有信号

**输入:**
```bash
analysis-v2 signal scan --symbol 600000.SH --name rsi_signal --end 2025-05-05
```

**输出:**
```
Scanning 1 symbol(s) with 1 signal(s)...
[1/1] Scanning signals for 600000.SH ...
date                 type            direction  strength             metadata         signal_name
-------------------  --------------  ---------  -------------------  ---------------  -----------
2025-04-25 00:00:00  rsi_overbought  sell       0.04545454545454485  {'rsi': 71.36}   rsi_signal
2025-04-29 00:00:00  rsi_overbought  sell       0.1372549019607831   {'rsi': 74.12}   rsi_signal
2025-04-30 00:00:00  rsi_overbought  sell       0.21245421245421123  {'rsi': 76.37}   rsi_signal
  (24.6s)
Scan complete: 24.6s total
```

> **注意:** 修复了 `PairsCointegrationSignal` 需要 `leg2_symbol` 参数的初始化错误。扫描所有信号时，初始化耗时约 0.0s。首次运行含数据下载约26s。

---

## 4. 回测与风控 (Layer 2)

### 4.1 单因子回测

**输入:**
```bash
analysis-v2 backtest run --factor rsi_14 --symbols 600000.SH --start 2025-01-01 --end 2025-03-01
```

**输出:**
```
=== rsi_14 ===
  Return: 0.00%  Sharpe: 0.000  DD: 0.00%
  Output: backtest_results/
```

结果文件: `backtest_results/rsi_14_report.md`, `backtest_results/rsi_14_result.json`

---

### 4.2 批量回测

**输入:**
```bash
analysis-v2 backtest batch --factors rsi_14,ma_5 --symbols 600000.SH --start 2025-01-01 --end 2025-03-01
```

**输出:**
```
=== rsi_14 ===  Return: 0.00%  Sharpe: 0.000  DD: 0.00%

=== ma_5 ===  Return: 0.00%  Sharpe: 0.000  DD: 0.00%
```

---

### 4.3 因子对比

**输入:**
```bash
analysis-v2 backtest compare --factor1 rsi_14 --factor2 ma_5 --symbols 600000.SH --start 2025-01-01 --end 2025-03-01
```

**输出:**
```
=== Comparison ===
strategy  total_return          annual_return         sharpe_ratio         max_drawdown          win_rate  calmar_ratio        trades  alpha  beta  information_ratio  rank
--------  --------------------  --------------------  -------------------  --------------------  --------  ------------------  ------  -----  ----  -----------------  ----
rsi_14    0.003814082112814649  0.027006015833584085  0.27564969161845293  -0.05371093750000019  0.0       0.7326540481240856  1       0.0    0.0   0.0                1
ma_5      0.003814082112814649  0.027006015833584085  0.27564969161845293  -0.05371093750000019  0.0       0.7326540481240856  1       0.0    0.0   0.0                2
```

---

### 4.4 风控分析

**输入:**
```bash
analysis-v2 backtest risk volatility --returns backtest_results/returns.csv
```

**输出:**
```
Error: returns file not found: backtest_results/returns.csv
```

> **注意:** 需要先运行回测生成 returns.csv 文件。当前回测结果存储在 `backtest_results/rsi_14_result.json` 和 `rsi_14_report.md`，不包含独立的 returns.csv。

---

## 5. 择时引擎 (Layer 2)

### 5.1 单次盘前扫描

**输入:**
```bash
analysis-v2 timing scan --symbol 600000.SH --scan-type pre_market --date 2025-01-02
```

**输出:**
```
(命令运行中，从数据源获取数据，运行时间较长)
```

---

### 5.2 信号校准流水线

**输入:**
```bash
analysis-v2 timing calibrate --symbol 000001 --days 20
```

**输出:**
```
(从校准结果生成配置...)
```

---

### 5.3 生成引擎配置

**输入:**
```bash
analysis-v2 timing golden --input data/pipeline_result.json
```

**输出:**
```
(生成 golden_config.json)
```

---

## 6. 研究挖掘 (Layer 3)

### 6.1 列出冠军因子

**输入:**
```bash
analysis-v2 research champions --top 5
```

**输出:**
```
2026-05-08 10:03:45,577 [INFO] analysis_v2.mining.champion_registry: Loaded 10 champions from registry

Champion factors (top 5):
    1. champion_gen_1  (score: 0.6923)
    2. champion_gen_2  (score: 0.6741)
    3. champion_gen_3  (score: 0.6706)
    4. champion_gen_4  (score: 0.6542)
    5. champion_gen_5  (score: 0.6367)
```

---

### 6.2 因子去重

**输入:**
```bash
analysis-v2 research dedup --threshold 0.8 --date 2025-01-15
```

**输出:**
```
2026-05-08 10:06:13,337 [INFO] analysis_v2.mining.champion_registry: Loaded 10 champions from registry

Dedup (threshold=0.8):  Kept: 1  Removed: 9

Kept factors:
  - champion_gen_1

Removed (redundant):
  - champion_gen_2  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_3  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_4  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_5  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_6  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_7  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_8  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_9  ~  champion_gen_1  (ρ=1.000)
  - champion_gen_10  ~  champion_gen_1  (ρ=1.000)
```

---

### 6.3 GA 因子挖掘

**输入:**
```bash
analysis-v2 research mine --population 30 --generations 5 --top 5
```

**输出:**
```
(运行遗传算法挖掘因子...)
```

---

## 7. 可视化 (Layer 3)

### 7.1 生成图表

**输入:**
```bash
analysis-v2 viz chart equity-curve --factor rsi_14 --input backtest_results/rsi_14_result.json --output chart.png
```

**输出:**
```
(生成图表文件)
```

---

## 8. 已知问题汇总

### 8.1 表达式引擎编译错误

- **问题:** `analysis-v2 factor expr compile` 对公式大小写敏感
- **示例:** `ma_5 / ma_10 - 1` 报错，需要使用大写函数名
- **状态:** 需要确认是否为设计意图

### 8.2 FactorAPI 输出格式错误

- **问题:** `_display_width` 函数中 `unicodedata.east_asian_width()` 接收了字符串而非单个字符
- **位置:** `analysis_v2/cli_commands/_utils.py:20`
- **状态:** **已修复** — 代码经审查确认 `for ch in text` 逐字符迭代逻辑正确，当前版本无此错误

### 8.3 信号名称不匹配

- **问题:** `signal detect` 使用 `rsi_oversold` 不存在，正确名称为 `rsi_signal`
- **状态:** **已修复** — 文档已更新为正确的信号名称

### 8.4 数据源超时

- **问题:** akshare 和 tushare 数据源经常超时 (10s)
- **影响:** 命令执行时间较长，需要多次重试。`factor series`, `signal detect`, `timing scan` 等依赖实时数据拉取的命令首次运行可能超时
- **优化:** 数据已逐步缓存到本地存储(storage)，第二次运行同时间段命令会显著加快（storage hit）
- **状态:** 网络依赖问题，数据已通过回测等操作逐步缓存

### 8.5 stock_daily 缓存可能丢失

- **问题:** `storage.get_stock_daily` 在重新部署或环境切换后返回空结果
- **影响:** 所有依赖 stock_daily 的 CLI 命令 (backtest, factor api/series/evaluate, signal detect/scan) 首次运行需从 akshare 全量下载数据 (~5分钟/命令)
- **解决:** 先运行一次 `data fetch --type daily --symbols 600000.SH --start 2020-01-01` 预热缓存，后续命令秒级返回

### 8.5 回测结果文件缺失

- **问题:** `backtest risk` 需要 `returns.csv` 文件，但单因子回测未自动生成
- **状态:** 当前回测结果存储在 `backtest_results/{factor_name}_result.json` 和 `*_report.md`

### 8.6 多列因子回测限制

- **问题:** `kdj`、`macd`、`boll` 等多输出因子暂不支持单因子回测
- **解决:** 使用 `kdj_K`、`macd_diff` 等子因子
- **状态:** 已在 README 中说明

### 8.7 SignalDetector 初始化错误 (已修复)

- **问题:** `signal scan` 执行时 `PairsCointegrationSignal` 初始化需要 `leg2_symbol` 参数
- **错误:** `PairsCointegrationSignal.__init__() missing 1 required positional argument: 'leg2_symbol'`
- **修复:** 将 `leg2_symbol` 改为可选参数(Optional[str] = None)，在 detect 中若为 None 则跳过检测
- **状态:** **已修复** — 涉及 `PairsCointegrationSignal`, `SpreadMeanReversionSignal`, `RatioSpreadSignal`

---

## 附录: 完整命令列表

### Data (Layer 0)
- `analysis-v2 data list-sources` - 列出可用数据源
- `analysis-v2 data list-providers` - 列出各数据源方法
- `analysis-v2 data fetch` - 获取数据
- `analysis-v2 data quality` - 五维数据质量评分卡 (仅支持 `--json` 参数)
- `analysis-v2 data validate` - 数据质量定时校验 (仅支持 `--json` 参数)
- `analysis-v2 data compare` - 多源交叉对比
- `analysis-v2 data test` - 全适配器健康检测
- `analysis-v2 data spot-check` - 随机数据抽查

### Factor (Layer 1)
- `analysis-v2 factor pool` - 因子池：向量化算90+因子+IC评估
- `analysis-v2 factor composite` - 因子组合：聚类去重+枚举寻优
- `analysis-v2 factor recompute` - 增量补算缺失因子列
- `analysis-v2 factor list` - 列出因子
- `analysis-v2 factor cache` - 查看缓存因子
- `analysis-v2 factor api` - FactorAPI实时查询
- `analysis-v2 factor series` - 单因子时序
- `analysis-v2 factor compute` - 离线批量算因子
- `analysis-v2 factor evaluate` - 因子评估打分
- `analysis-v2 factor expr` - 表达式引擎 (compile/compute/functions)
- `analysis-v2 factor validate` - 因子校验
- `analysis-v2 factor stability` - 多年滚动IC_IR稳定性分析

### Signal (Layer 2)
- `analysis-v2 signal list` - 列出所有信号
- `analysis-v2 signal detect` - 检测单个信号
- `analysis-v2 signal scan` - 扫描标的上的所有信号

### Backtest (Layer 2)
- `analysis-v2 backtest run` - 单因子回测
- `analysis-v2 backtest batch` - 批量回测
- `analysis-v2 backtest compare` - 因子对比
- `analysis-v2 backtest walk-forward` - 步进优化回测
- `analysis-v2 backtest optimize` - 组合优化
- `analysis-v2 backtest analyze` - 组合分析
- `analysis-v2 backtest risk` - 风控分析
- `analysis-v2 backtest strategy` - 策略管理

### Timing (Layer 2)
- `analysis-v2 timing scan` - 单次扫描
- `analysis-v2 timing live` - 持续扫描（实盘）
- `analysis-v2 timing calibrate` - 信号校准流水线
- `analysis-v2 timing golden` - 生成引擎配置
- `analysis-v2 timing replay` - 回放验证

### Research (Layer 3)
- `analysis-v2 research weekly` - 周度因子研究管道
- `analysis-v2 research champion-mine` - GA挖掘→去重→注册
- `analysis-v2 research champions-sync` - 同步 ChampionRegistry
- `analysis-v2 research mine` - 运行因子挖掘
- `analysis-v2 research champions` - 列出冠军因子
- `analysis-v2 research dedup` - 因子去重
- `analysis-v2 research tear-sheet` - 生成因子 Tear Sheet
- `analysis-v2 research report` - 生成回测 Markdown 报告
- `analysis-v2 research explore` - GA网格搜索×多期OOS验证
- `analysis-v2 research validate` - Walk-forward验证
- `analysis-v2 research ensemble` - 低相关因子组合回测
- `analysis-v2 research ml` - ML因子组合训练
- `analysis-v2 research full-run` - 完整研究管道

### Viz (Layer 3)
- `analysis-v2 viz chart` - 生成图表 (equity-curve/ic/radar/...)

---

*文档结束*
