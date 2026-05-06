# Analysis V2

技术分析、因子计算、信号检测、回测、组合优化、风控的量化研究框架。

## 4层架构

```
Layer 3  应用层
  mining, ml, visualization, cli_commands
  研究 → 挖掘/训练 → 展示报告，CLI 串联全流程

Layer 2  执行层
  backtesting(←portfolio+risk), timing_engine(←realtime),
  signals, factor_compute
  信号检测 → 因子批量计算 → 回测/择时 → 组合分析 → 风控

Layer 1  计算层
  factors(←expression), evaluation, indicators
  纯函数：技术指标、公式编译求值、因子计算、因子评估

Layer 0  基础层
  core(←store+types_integration), data, data_fetch
  类型定义、配置、数据存取、数据下载
```

依赖方向：**Layer N → Layer N-1（严格单向，禁止反向）**

## 数据流

```
data_fetch → core/store → data → indicators → factors/expression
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
| **数据获取** | `data_fetch` → `core/store`(Parquet) → `data`(DataSource) | 离线下载 → 存储 → 统一读取接口 |
| **因子计算** | `data` → `indicators` → `factors/expression` → `factors` | 原始数据 → 技术指标 → 公式编译求值 → 30+因子模块 |
| **信号检测** | `factors` → `signals` → `timing_engine` | 因子值 → 交易信号 → 择时引擎 |
| **回测分析** | `signals/factors` → `backtesting` → `evaluation` | 信号 → 回测(含组合优化+风控) → 评估 |
| **研究挖掘** | `factors/evaluation` → `mining` → `ml` → `visualization` | 因子发现 → ML模型 → 可视化报告 |
| **批量离线** | `data/data_fetch` → `factor_compute` → `core/store` | 定时批量算因子，结果写入 Parquet |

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
├── data_fetch/           # Layer 0: 离线数据下载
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
├── factor_compute/       # Layer 2: 批量离线因子计算
│   ├── runner.py         #   统一入口
│   ├── computer.py       #   FactorComputer
│   ├── config.py         #   因子计算配置
│   ├── raw_formatter.py  #   原始数据展开
│   └── data.py           #   StorageDataSource初始化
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
│   └── strategies/       #   策略系统 (原strategies/)
│       ├── base.py       #     BaseStrategy ABC
│       ├── templates.py  #     预置策略模板
│       ├── registry.py   #     策略注册表
│       └── profiles.py   #     因子画像
│
├── ml/                   # Layer 3: 机器学习
│   ├── bridge.py         #   FactorAPI → ML 桥接
│   ├── v2/               #   周频因子组合
│   └── v3/               #   日频ML策略
│
├── visualization/        # Layer 3: 图表+报告
│   ├── charts.py         #   matplotlib 图表
│   ├── reports.py        #   Tear Sheet 报告
│   └── markdown_report.py#   Markdown回测报告 (原reporting/)
│
└── cli_commands/         # CLI命令 (薄胶水层)
    ├── factor.py         #   因子命令
    ├── backtest.py       #   回测命令
    ├── signal.py         #   信号命令
    ├── mining.py         #   挖掘命令
    ├── data.py           #   数据命令
    ├── portfolio.py      #   组合命令
    └── viz.py            #   可视化命令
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
         │ factor_compute → core, data, data_fetch,    │
         │                  factors                    │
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
         │ data_fetch     → core, data, core/store     │
         └──────────────────────────────────────────────┘
```

## 合并历史

本架构经过以下合并（原17包 → 现14包）：

| 合并 | 说明 |
|------|------|
| `formula/` → `factors/expression/` | MyLanguage公式编译器并入表达式引擎 |
| `types_integration.py` → `core/types.py` | 整合类型定义，去掉reporting依赖 |
| `realtime/` → `timing_engine/` | 实时管道并入择时引擎 |
| `portfolio/` + `risk/` → `backtesting/` | 组合+风控并入回测 |
| `store/` → `core/store/` | 持久存储放入基础层 |
| `strategies/` → `mining/strategies/` | 策略系统并入挖掘模块 |
| `reporting/` → `visualization/` | Markdown报告并入可视化 |
| `core/pipeline.py` → `timing_engine/pipeline.py` | 修复Layer 0→2违规 |

已删除的兼容包：`formula/`, `realtime/`, `portfolio/`, `risk/`, `store/`, `strategies/`, `reporting/`, `types_integration.py`
