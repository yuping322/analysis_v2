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
└── cli_commands/         # CLI命令 (薄胶水层，按4层架构7领域)
    ├── __init__.py        #   7领域注册，容错加载
    ├── data.py            #   Layer 0 · 数据管理 (fetch/quality/validate/compare/test/spot-check)
    ├── factor.py          #   Layer 1 · 因子计算与评估 (pool/composite/recompute/compute/evaluate/...)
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

## 命令行工具

### 7大领域（按4层架构组织）

```
analysis-v2                        4层架构CLI
├── data                        Layer 0 · 数据管理
│   ├── meta list-sources       列出所有可用数据适配器
│   ├── meta list-providers     列出各适配器提供的方法
│   ├── fetch                   获取数据
│   ├── fetch --test            获取数据 + 连通检测
│   ├── qa quality              五维数据质量评分卡
│   ├── qa validate             数据质量定时校验
│   ├── qa compare              多源交叉对比
│   ├── qa spot-check           随机数据抽查
│   └── qa scan                 扫描表的 null 率
│
├── factor                      Layer 1 · 因子计算与评估
│   ├── compute                 离线批量算因子
│   ├── evaluate                因子评估打分
│   ├── pool                    因子池：向量化90+因子+IC评估
│   ├── composite               因子组合：聚类去重+枚举寻优
│   ├── recompute               增量补算缺失因子列
│   ├── expr                    表达式引擎 (compile/compute/functions)
│   ├── validate                因子校验
│   ├── list                    列出因子
│   ├── cache                   查看缓存因子
│   ├── series                  单因子时序
│   ├── api                     FactorAPI实时查询
│   └── stability               多年滚动IC_IR稳定性分析
│
├── signal                      Layer 2 · 信号检测
│   ├── list                    列出所有信号
│   ├── detect                  检测单个信号
│   └── scan                    扫描标的上的所有信号
│
├── backtest                    Layer 2 · 回测+组合+风控
│   ├── run                     单因子回测
│   ├── batch                   批量回测
│   ├── compare                 因子对比
│   ├── walk-forward            步进优化回测
│   ├── optimize                组合优化 (mean_variance/risk_parity/black_litterman)
│   ├── analyze                 组合分析 (行业/因子暴露/集中度)
│   ├── risk                    风控分析 (波动率/回撤/凯利/基准对比)
│   └── strategy                策略管理
│
├── timing                      Layer 2 · 择时引擎
│   ├── scan                    单次扫描 (pre_market/minute/daily/cross)
│   ├── live                    持续扫描/实盘 (timer/realtime触发)
│   ├── calibrate               信号校准流水线
│   ├── golden                  生成引擎配置
│   └── replay                  回放验证
│
├── research                    Layer 3 · 研究挖掘
│   ├── weekly                  周度因子研究管道
│   ├── mine                    GA因子挖掘
│   ├── champions               列出冠军因子
│   ├── dedup                   因子去重
│   ├── tear-sheet              生成因子Tear Sheet
│   ├── report                  生成回测Markdown报告
│   ├── explore                 GA网格搜索×多期OOS验证
│   ├── validate                训练→OOS验证
│   ├── ensemble                低相关因子组合回测
│   ├── ml                      ML因子组合训练 (LightGBM)
│   └── full-run                完整研究管道 (weekly→explore→validate→ensemble→ml)
│
└── viz                         Layer 3 · 可视化
    └── chart                   生成图表 (equity-curve/ic/radar/...)
```

### 架构对应关系

| CLI 领域 | 架构层 | 对应模块 |
|----------|--------|----------|
| `data` | Layer 0 基础层 | data, data_fetch |
| `factor` | Layer 1 计算层 | factors, evaluation, indicators, expression |
| `signal` | Layer 2 执行层 | signals |
| `backtest` | Layer 2 执行层 | backtesting (含portfolio+risk) |
| `timing` | Layer 2 执行层 | timing_engine |
| `research` | Layer 3 应用层 | mining, ml |
| `viz` | Layer 3 应用层 | visualization |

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
| CLI: `select.py` → `factor.py` + `backtest.py` | 按架构层拆分 (Layer 1 / Layer 2) |
| CLI: `timing.py` → `signal.py` + `timing.py` | 信号检测 / 择时引擎分离 |
| Standalone CLI → `cli_commands/*` bridge | factor_compute/runner, timing_engine/cli 桥接 |
| `run_*.py` scripts → CLI wrappers + LEGACY | 16个脚本标记废弃/包装 |

已删除的兼容包：`formula/`, `realtime/`, `portfolio/`, `risk/`, `store/`, `strategies/`, `reporting/`, `types_integration.py`

## Quick Start

### CLI 回测

```bash
# 单因子回测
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

### Python 端到端回测

项目根目录提供 `run_backtest.py`，直接运行：

```bash
python run_backtest.py
```

修改文件顶部 `CONFIG` 即可更换参数：

```python
CONFIG = {
    "symbols":    ["600000.SH", "000002.SZ", "000001.SZ"],
    "factors":    ["rsi_14", "ma_5", "ma_10", "ma_20"],
    "factor":     "rsi_14",
    "start":      "2024-01-01",
    "end":        "2025-12-31",
    "n_quantiles": 5,
    "direction":  "long",
    "capital":    1_000_000,
    "commission": 0.0003,
}
```

支持四个入口：单因子回测、批量回测、因子对比、Walk-Forward 验证。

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


curl https://taigw-internal.ctyun.cn:7443/ai/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJlbnRlcnByaXNlVXVpZCI6ImVzLWQyNDNvbDU1dTByNWtnMWY5dnZnIiwiZXhwIjoxODcyMzQ1NTk5LCJpYXQiOjE3Nzg3MzEyMDAsIm5hbWVzcGFjZSI6ImFpZ3ciLCJ1c2VyR3JvdXBVdWlkIjoidWctZGVmYXVsdC1kN3RndDlkNjdvaDQzbTgzMmpqZyIsInVzZXJJZCI6ImRjNDQ4NDhhYjFkYzQwOTQyMDg0ZjQ5MzM3OWIwZjQ4Iiwid29ya3NwYWNlVXVpZCI6IndzLWQ3dGd0OWQ2N29oNDNtODMyamhnIn0.I3_3vS43Qw2XzYFL4C5vtNbcZx7exbS7i45ve6jcNPM" \
  -d '{
    "model": "glm-5.1",
    "messages": [
      {
        "role": "user",
        "content": "Hello!"
      }
    ]
  }'

