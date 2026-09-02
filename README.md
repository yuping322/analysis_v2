# Analysis V2

技术分析、因子计算、信号检测、回测、组合优化、风控的量化研究框架。

## 4层架构

```
Layer 3  应用层
  mining, ml, visualization, cli_commands
  研究 → 挖掘/训练 → 展示报告，CLI 串联全流程

Layer 2  执行层
  backtesting(←portfolio+risk), timing_engine(←realtime),
  signals, factor_batch
  信号检测 → 因子批量计算 → 回测/择时 → 组合分析 → 风控

Layer 1  计算层
  factors(←expression), evaluation, indicators
  纯函数：技术指标、公式编译求值、因子计算、因子评估

Layer 0  基础层
  core(←store+types_integration), data, data_download
  类型定义、配置、数据存取、数据下载
```

依赖方向：**Layer N → Layer N-1（严格单向，禁止反向）**

## 数据流

```
data_download → core/store → data → indicators → factors/expression
                                                      ↓
                                               ┌──── factors ────┐
                                               │    ↓            │
                                               │ signals     evaluation
                                               │    ↓            │
                                               │ timing_engine   │
                                               │    ↓            ↓
                                               │ backtesting ───→ mining
                                               │    ↓            ↓
                                               │ viz ←───── ml ←─┘
                                               └─────────────────┘
```

### 详细流程

| 阶段 | 路径 | 说明 |
|------|------|------|
| **数据获取** | `data_download` → `core/store`(Parquet) → `data`(DataSource) | 离线下载 → 存储 → 统一读取接口 |
| **因子计算** | `data` → `indicators` → `factors/expression` → `factors` | 原始数据 → 技术指标 → 公式编译求值 → 30+因子模块 |
| **信号检测** | `factors` → `signals` → `timing_engine` | 因子值 → 交易信号 → 择时引擎 |
| **回测分析** | `signals/factors` → `backtesting` → `evaluation` | 信号 → 回测(含组合优化+风控) → 评估 |
| **研究挖掘** | `factors/evaluation` → `mining` → `ml` → `visualization` | 因子发现 → ML模型 → 可视化报告 |
| **批量离线** | `data/factor_batch` → `core/store` | 定时批量算因子，结果写入 Parquet |

## 包目录结构

```
analysis_v2/
├── core/                 # Layer 0: 基础层
│   ├── config.py         #   全局配置
│   ├── types.py          #   数据类/Protocol (含BacktestResult等)
│   ├── utils.py          #   工具函数
│   ├── cache/            #   内存缓存
│   ├── store/            #   Parquet/DuckDB持久存储 (原store/)
│   └── ...
├── data/                 # Layer 0: 数据源抽象
│   ├── abstract_data_source.py  #   AbstractDataSource ABC
│   ├── router.py         #   自动路由
│   ├── storage.py        #   StorageDataSource (本地Parquet读取)
│   ├── *_adapter.py      #   18+数据源适配器 (akshare, tushare, ...)
│   └── ...
├── data_download/         # Layer 0: 离线数据下载
│   ├── fetcher.py        #   数据下载器
│   ├── normalizers.py    #   标准化
│   └── schemas/          #   表定义 (daily, quarterly, ...)
│
├── indicators/           # Layer 1: 技术指标 (纯函数)
│   ├── indicators.py     #   MA, EMA, MACD, RSI, KDJ, BOLL, ...
│   ├── talib_wrapper.py  #   TA-Lib 封装
│   ├── gs_quant.py       #   GS-Quant
│   └── qlib.py           #   Qlib alpha
│
├── factors/              # Layer 1: 因子计算
│   ├── expression/       #   公式编译器+表达式求值 (原expression/)
│   │   ├── lexer.py      #     词法分析
│   │   ├── parser.py     #     语法分析 → AST
│   │   ├── compiler.py   #     编译+验证
│   │   ├── evaluator.py  #     Python表达式求值器
│   │   ├── functions.py  #     共享函数库 (RSI, MACD, CROSS, ...)
│   │   └── compute.py    #     MyLanguage公式计算
│   ├── base.py           #   FactorRegistry, FactorBase, ExpressionFactor
│   ├── pipeline.py       #   批量计算管道
│   ├── preprocess.py     #   截面预处理 (winsorize, neutralize, standardize)
│   ├── technical.py      #   技术因子 (MA, RSI, MACD, ...)
│   ├── momentum.py       #   动量因子
│   ├── volume.py         #   量价因子
│   ├── style_value.py    #   价值因子
│   ├── style_growth.py   #   成长因子
│   ├── style_quality.py  #   质量因子
│   ├── barra.py          #   Barra风险模型
│   ├── ...               #   30+因子模块
│   └── api/              #   FactorAPI 链式查询接口
│
├── evaluation/           # Layer 1: 因子评估
│   ├── core.py           #   Evaluator 统一入口
│   ├── quality_gate.py   #   QualityGate (IC/分组/稳定性/容量)
│   ├── ic_core.py        #   IC 计算
│   ├── fdr.py            #   FDR 校正
│   └── reporting.py      #   Tear Sheet (matplotlib图表)
│
├── backtesting/          # Layer 2: 回测+组合+风控
│   ├── engine.py         #   单因子回测
│   ├── multi_factor.py   #   多因子回测
│   ├── metrics.py        #   回测指标
│   ├── trade_analyzer.py #   交易分析
│   ├── statistical_tests.py # 统计检验
│   ├── walk_forward.py   #   滚动回测
│   ├── export.py         #   导出 (CSV, Markdown)
│   ├── weights.py        #   权重方案 (原portfolio/weights)
│   ├── analyzer.py       #   暴露度分析 (原portfolio/analyzer)
│   ├── optimization.py   #   组合优化 (原portfolio/optimization)
│   ├── rebalancing.py    #   再平衡 (原portfolio/rebalancing)
│   ├── risk_decomp.py    #   风险分解 (原portfolio/risk_decomp)
│   ├── risk_drawdown.py  #   回撤分析 (原risk/drawdown)
│   ├── risk_volatility.py#   波动率 (原risk/volatility)
│   ├── risk_position.py  #   仓位管理 (原risk/position)
│   └── risk_benchmark.py #   基准对比 (原risk/benchmark)
│
├── timing_engine/        # Layer 2: 择时引擎+实时管道
│   ├── engine.py         #   TimingEngine 扫描引擎
│   ├── orchestrator.py   #   信号编排
│   ├── voting.py         #   投票聚合
│   ├── runner.py         #   运行器 (定时/K线/回放触发)
│   ├── bar_builder.py    #   K线合成 (原realtime/bar_builder)
│   ├── tick_buffer.py    #   逐笔缓存 (原realtime/tick_buffer)
│   ├── signal_runner.py  #   实时信号运行器
│   ├── replay_verifier.py#   回放验证
│   ├── signal_evaluator.py # 信号评估
│   └── pipeline.py       #   ScanPipeline (原core/pipeline)
│
├── signals/              # Layer 2: 信号检测
│   ├── base.py           #   SignalBase
│   ├── cross.py          #   金叉死叉
│   ├── divergence.py     #   背离
│   ├── extreme.py        #   极值
│   ├── rsrs.py           #   RSRS
│   ├── sentiment.py      #   情绪
│   ├── regime.py         #   状态识别
│   └── ...               #   25+信号模块
│
├── factor_batch/         # Layer 2: 批量离线因子计算（新引擎）
│   ├── pipeline.py       #   统一入口 run()
│   ├── batch_engine.py   #   向量化因子批处理引擎
│   ├── raw_formatter.py  #   原始数据展开
│   ├── data.py           #   StorageDataSource初始化
│   └── config.py         #   因子计算配置
│
├── mining/               # Layer 3: GA因子挖掘
│   ├── genetic.py        #   遗传算法挖掘器
│   ├── robust_miner.py   #   鲁棒挖掘器
│   ├── generator.py      #   因子表达式生成
│   ├── pipeline.py       #   挖掘管道
│   ├── orchestrator.py   #   编排
│   ├── champion_registry.py # 冠军因子注册表
│   ├── discovery.py      #   批量因子发现
│   ├── walk_forward_eval.py # 滚动评估
│   └── strategies/       #   已升格为顶层 analysis_v2/strategies/，此处仅 historical DAG 节点
│
├── strategies/           # Layer 2.5: 策略唯一家（顶层独立包，非 mining 子模块）
│   ├── base.py           #   BaseStrategy ABC
│   ├── templates.py      #   预置策略模板
│   ├── registry.py       #   策略注册表（ALL_STRATEGIES 在此注册）
│   ├── comparison.py     #   策略对比
│   ├── composite/        #   组合策略
│   ├── etf_*.py          #   ETF 系列策略
│   ├── fscore_quality.py #   F-score 质量策略
│   ├── hybrid_rotation.py
│   ├── industry_rotation.py
│   └── ...
│
├── scoring/              # Layer 3: 投资评分（ETF / 主动基金 / 组合 / 拥挤度）
├── attribution/          # Layer 3: 收益归因
├── api/                  # 统一 API 层（do / list_presets / quick_eval / evaluate_factors 等）
│
├── ml/                   # Layer 3: 机器学习
│   ├── bridge.py         #   FactorAPI → ML 桥接
│   ├── v2/               #   周频因子组合
│   └── v3/               #   日频ML策略
│
├── visualization/        # Layer 3: 图表+报告
│   ├── charts/            #   matplotlib 图表（子包）
│   ├── core.py            #   可视化核心
│   ├── easy_plot.py       #   简易绘图
│   ├── plotly_charts.py   #   Plotly 交互图
│   ├── html_report.py     #   HTML 报告
│   ├── reports.py         #   Tear Sheet 报告
│   └── markdown_report.py#   Markdown回测报告 (原reporting/)
│
└── cli_commands/         # CLI命令 (薄胶水层，按4层架构7领域)
    ├── __init__.py        #   7领域注册，容错加载
    ├── data.py            #   Layer 0 · 数据管理 (fetch/quality/validate/compare/test/spot-check)
    ├── factor_batch.py    #   Layer 1 · 因子批量计算 (factor-batch 子命令)
    ├── signal.py          #   Layer 2 · 信号检测 (list/detect/scan)
    ├── backtest.py        #   Layer 2 · 回测+组合+风控 (run/batch/compare/walk-forward/optimize/...)
    ├── timing.py          #   Layer 2 · 择时引擎 (scan/live/calibrate/golden/replay)
    ├── research.py        #   Layer 3 · 研究挖掘 (weekly/mine/champions/dedup/explore/ensemble/ml/full-run)
    ├── viz.py             #   Layer 3 · 可视化 (chart)
    ├── select.py          #   [已废弃] 保留兼容
    └── _utils.py          #   共享工具
```

## 依赖关系图

```
Layer 3 ┌──────────────────────────────────────────────┐
         │ mining        → core, evaluation, factors   │
         │ ml            → core, data, factors         │
         │ visualization → core, backtesting, evaluation│
         │ cli_commands  → 几乎所有域包 (薄胶水)        │
         └──────────────────────────────────────────────┘

Layer 2 ┌──────────────────────────────────────────────┐
         │ backtesting    → core, data, indicators,    │
         │                  evaluation, viz            │
         │ timing_engine  → core, data, signals        │
         │ signals        → core, data, indicators,    │
         │                  factors                    │
          │ factor_batch   → core, data, factors        │
         └──────────────────────────────────────────────┘

Layer 1 ┌──────────────────────────────────────────────┐
         │ factors        → core, data, indicators,    │
         │ (含expression)    factors/expression, signals│
         │ evaluation     → core, data                 │
         │ indicators     → core (纯函数, 被factors/signals依赖)
         └──────────────────────────────────────────────┘

Layer 0 ┌──────────────────────────────────────────────┐
         │ core           → data (仅DataSource re-export)
         │ core/store     → core                       │
         │ data           → core, core/store           │
          │ data_download  → core, data, core/store     │
         └──────────────────────────────────────────────┘
```

## 命令行工具

### 命令域（按4层架构组织，实测自 `analysis-v2 --help`）

CLI 已从最初 7 大域扩展为 23 个域。下表主域为核心 7 个，扩展域见其后：

```
analysis-v2                        4层架构CLI
├── data                        Layer 0 · 数据管理（meta/fetch/sync/qa/backfill/pool/...）
├── factor                      Layer 1 · 因子（compute/list/pool/external/composite/series/...）
├── signal                      Layer 2 · 信号检测（list/detect/scan）
├── backtest                    Layer 2 · 回测+组合+风控（run/batch/compare/walk-forward/optimize/report）
├── timing                      Layer 2 · 择时引擎（scan/live/calibrate/golden/replay）
├── research                    Layer 3 · 因子研究（html-report/tear-sheet/dedup/pipeline）
└── viz                         Layer 3 · 可视化（chart）

扩展域（不在原 7 大域中）：
├── eval                        因子评估：IC/IR / 报告 / Tear Sheet / 认证 / 去重
├── mine                        因子挖掘：遗传算法 / 冠军 / ML 训练 / Alpha Lab
├── market                      市场分析：状态/评估/维度/新闻/评分/情绪周期
├── theme                       主题验证系统
├── attribution                 成败归因
├── assess-run                  市场评估（4d/8d/15d 预设）
├── beta                        ETF Beta 轮动策略
├── cheatsheet                  Agent 快速参考
├── api                         浏览 analysis_v2.api 函数
├── doctor                      反模式扫描
├── task                        从任务模板生成脚本
├── dim                         13 维 Alpha 维度 z-score 管理
├── etf                         ETF 轮动策略（Beta+Alpha）
├── strategy                    策略筛选器：对比回测
├── fusion                      多因子融合（IC/IR 加权 / 风险平价）
└── score                       评分：ETF / 主动基金 / 组合 / 拥挤度
```

> 注：原 README 列出 `research weekly/mine/champions/explore/validate/ensemble/ml/full-run` 等子命令已**迁移到** `mine`、`alpha_lab` 等域。当前 `research` 仅剩 `html-report / tear-sheet / dedup / pipeline` 四个子命令（见 `cli_commands/research_cmds.py`）。

### 各域子命令（核心 7 域）

```
analysis-v2 data
├── meta list-sources           列出所有可用数据适配器
├── meta list-providers        列出各适配器提供的方法
├── fetch                      获取数据
├── sync                       同步数据：daily/bulk/event/funds/news/static/concepts/all
├── qa quality|validate|compare|spot|scan|inventory
├── backfill                   回填因子 parquet 的缺失列
└── pool / freshness           股票池 / 数据新鲜度

analysis-v2 factor
├── compute / list / pool / cache / series
├── external                   外部因子导入
├── composite / validate / stability / expr
└── ...

analysis-v2 signal
└── list / detect / scan

analysis-v2 backtest
├── run / batch / compare / walk-forward / optimize / analyze / report
└── strategy                   策略管理

analysis-v2 timing
└── scan / live / calibrate / golden / replay

analysis-v2 research
├── html-report                交互式 HTML 因子报告（Plotly）
├── tear-sheet                 Tear Sheet
├── dedup                      因子去重（IC 相关性）
└── pipeline                   因子流水线：IC初筛→逐年稳定→WFO→单因子回测→冗余度→组合对比

analysis-v2 viz
└── chart                      生成图表（equity-curve/ic/radar/...）
```

### 架构对应关系

| CLI 领域 | 架构层 | 对应模块 |
|----------|--------|----------|
| `data` | Layer 0 基础层 | data, data_download |
| `factor` | Layer 1 计算层 | factors, evaluation, indicators, expression |
| `signal` | Layer 2 执行层 | signals |
| `backtest` | Layer 2 执行层 | backtesting (含portfolio+risk) |
| `timing` | Layer 2 执行层 | timing_engine |
| `research` | Layer 3 应用层 | mining, ml |
| `viz` | Layer 3 应用层 | visualization |

## 合并历史

本架构经过以下合并与升格（原17包 → 现18包）：

| 合并 / 升格 | 说明 |
|------|------|
| `formula/` → `factors/expression/` | MyLanguage公式编译器并入表达式引擎 |
| `types_integration.py` → `core/types.py` | 整合类型定义，去掉reporting依赖 |
| `realtime/` → `timing_engine/` | 实时管道并入择时引擎 |
| `portfolio/` + `risk/` → `backtesting/` | 组合+风控并入回测 |
| `store/` → `core/store/` | 持久存储放入基础层 |
| `strategies/` 升格为顶层包 | 历次合并中曾入 `mining/strategies/`；现升格为顶层 `analysis_v2/strategies/`（策略唯一家，ADR-0003/0004） |
| `reporting/` → `visualization/` | Markdown报告并入可视化 |
| `core/pipeline.py` → `timing_engine/pipeline.py` | 修复Layer 0→2违规 |
| CLI: `select.py` → `factor.py` + `backtest.py` | 按架构层拆分 (Layer 1 / Layer 2) |
| CLI: `timing.py` → `signal.py` + `timing.py` | 信号检测 / 择时引擎分离 |
| Standalone CLI → `cli_commands/*` bridge | factor_batch/cli, timing_engine/cli 桥接 |
| `run_*.py` scripts → CLI wrappers + LEGACY | 16个脚本标记废弃/包装 |
| 新增 `api/` | 统一 API 层（do / list_presets / quick_eval / evaluate_factors 等） |
| 新增 `scoring/` | 投资评分域（ETF / 主动基金 / 组合 / 拥挤度） |
| 新增 `attribution/` | 收益归因域 |

已删除的兼容包：`formula/`, `realtime/`, `portfolio/`, `risk/`, `store/`, `reporting/`, `types_integration.py`（注：`strategies/` 已升格为顶层包，非删除）

## Quick Start

### 安装

```bash
uv sync                            # 主链（因子 → 合成 → 建仓 → execute_weights 回测）
uv sync --extra backtesting        # 额外装 vectorbt：事件驱动分位数回测引擎
                                   # （backtest run 的事件驱动模式、runner.py 的
                                   #   engine="vectorbt" 依赖它；主链不依赖）
uv sync --all-extras               # 全部可选依赖
```

### CLI 回测

```bash
# 单因子回测（事件驱动模式需 --extra backtesting）
analysis-v2 backtest run \
    --factor rsi_14 \
    --symbols 600000.SH,000002.SZ \
    --start 2024-01-01 --end 2025-12-31

# 批量多因子回测
analysis-v2 backtest batch \
    --factors rsi_14,ma_5,ma_10 \
    --symbols 600000.SH,000002.SZ \
    --start 2024-01-01 --end 2025-12-31

# Walk-Forward 步进回测
analysis-v2 backtest walk-forward \
    --factor rsi_14 \
    --symbols 600000.SH \
    --train 24 --test 6
```

### CLI 因子评估

```bash
# 因子池：向量化计算90+因子并做IC评估
analysis-v2 factor pool --start 2025-05-01 --end 2026-04-30

# 表达式引擎
analysis-v2 factor expr compile "ma_5 / ma_10 - 1"
analysis-v2 factor expr compute "ma_5 / ma_10 - 1" --symbol 000001.SZ

# 因子校验
analysis-v2 factor validate --random 20 --dates 3
```

### CLI 择时

```bash
# 单次盘前扫描
analysis-v2 timing scan --symbols 600000.SH --scan-type pre_market

# 校准流水线
analysis-v2 timing calibrate --symbol 000001 --days 20

# 生成配置文件
analysis-v2 timing golden --input data/pipeline_result.json
```

### Python API 直接调用

```python
from analysis_v2.factors import FactorAPI
from analysis_v2.data import get_stock_daily
from analysis_v2.backtesting import single_factor_backtest
from vectorbt.portfolio.enums import SizeType
import pandas as pd

api = FactorAPI()

# 1. 获取因子数据（自动处理去重、列名对齐）
result = api.get_factors(
    securities=["600000.SH", "000002.SZ"],
    factors=["rsi_14"],
    start_date="2024-01-01",
    end_date="2025-12-31",
)
factor_data = result.data["rsi_14"]

# 2. 获取价格数据
dfs = []
for sym in ["600000.SH", "000002.SZ"]:
    df = get_stock_daily(sym, start_date="2024-01-01", end_date="2025-12-31")
    if df is not None and not df.empty:
        dfs.append(df[["close"]].rename(columns={"close": sym}))
ohlcv = pd.concat(dfs, axis=1).dropna(how="all")

# 3. 运行回测（size 参数含义：0.1 = 10% 仓位）
r = single_factor_backtest(
    ohlcv=ohlcv,
    factor=factor_data,
    factor_name="rsi_14",
    n_quantiles=5,
    direction="long",
    initial_capital=1_000_000,
    commission=0.0003,
)

print(f"收益率: {r.total_return:.2%}")
print(f"Sharpe: {r.sharpe_ratio:.3f}")
print(f"最大回撤: {r.max_drawdown:.2%}")
print(f"交易次数: {r.trades}")
```

### 注意事项

| 问题 | 说明 |
|------|------|
| **因子数据范围** | API 返回的因子数据向后回溯约 5 年，与 `start_date` 请求一致 |
| **多列因子** | `kdj`、`macd`、`boll` 等多输出因子暂不支持单因子回测，请使用 `kdj_K`、`macd_diff` 等子因子 |
| **仓位计算** | `size=0.1` 表示 10% 仓位（引擎自动换算为 vectorbt 的百分比模式）|
| **信号退出** | 当因子不再位于目标分位数时自动生成退出信号 |
| **平行数据** | 多只股票的因子值可能因停牌等原因日期不齐，引擎自动对齐公共交易日并去重 |

