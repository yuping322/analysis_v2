# Timing Engine — 实时择时引擎

A股市场实时择时引擎，支持多种运行模式（定时轮询 / K线驱动 / 历史回放）和完整的信号检测、投票决策、持仓跟踪流水线。

## 快速开始

```python
from analysis_v2.timing_engine import TimingEngine
from analysis_v2.timing_engine.config import DEFAULT_WATCHLIST

# 基础用法
engine = TimingEngine(watchlist=list(DEFAULT_WATCHLIST))
result = engine.scan("000001.SZ", run_daily=True)
print(result.daily_decision)

# 使用校准筛选信号（只保留历史命中率 >= 55% 的信号）
engine = TimingEngine(
    watchlist=list(DEFAULT_WATCHLIST),
    calibration_data={},  # 实际使用校准结果 JSON 的 dict
)

# 按市场状态过滤信号
result = engine.scan("000001.SZ", run_daily=True, regime="trending")
```

CLI 模式：

```bash
# 单次扫描
python -m analysis_v2.timing_engine once --symbol 600519.SH

# 一键校准 + 信号筛选
python -m analysis_v2.timing_engine calibrate --symbol 000001.SZ --days 20

# 使用校准结果运行
python -m analysis_v2.timing_engine once --symbol 000001.SZ \
    --calibration calibration/000001_SZ_calibration.json

# 动态选股 + SQLite 持久化
python -m analysis_v2.timing_engine once --symbols 000001.SZ,600519.SH \
    --stock-filter --min-volume 100000000 --sqlite timing.db

# 持续扫描
python -m analysis_v2.timing_engine scan --trigger realtime

# 回放验证
python -m analysis_v2.timing_engine replay --symbol 000001.SZ --date 20260428
```

## 完整工作流

```
StockFilter ─── 动态选股（按成交额、波动率过滤候选股票）
    ↓
Calibration ─── 历史校准筛选（只保留 hit_rate >= 55% 的信号）
    ↓
RegimeDetector ─ 市场状态检测 → 激活对应信号子集
    ↓
并发 scan() ──── 多线程扫描全部 watchlist
    ↓
VotingAggregator ─ 加权投票（支持 per-signal strength threshold）
    ↓
CrossValidator ── 共振对验证
    ↓
PositionMonitor ─ 持仓状态追踪 + position sizing 建议
    ↓
OutputBus → Print / JSON / SQLite / Webhook
```

## 架构

### 5 层分层架构

```
入口层         cli.py / __main__.py / demo.py
生命周期层     EngineRunner + TimerTrigger / BarTrigger / ReplayTrigger + OutputBus
核心逻辑层     TimingEngine + SignalOrchestrator + VotingAggregator + PositionMonitor
辅助服务层     StockFilter + MarketRegime + SignalSelector
数据管道层     TickBuffer + BarBuilder + HybridDataSource + AccumulatingDataSource
分析验证层     SignalValidator + ReplayVerifier + TradingSimulator ...
```

### 核心模块

#### 运行模式

| 模块 | 说明 |
|------|------|
| `EngineRunner` | 统一生命周期管理：组装 Engine + Trigger + OutputBus |
| `TimerTrigger` | 定时轮询（盘前/盘中/盘后），适合批量扫描 |
| `BarTrigger` | K线驱动（逐笔合成 5min bar），适合实时盘 |
| `ReplayTrigger` | 历史逐笔回放，用于验证一致性 |

#### 核心引擎

| 模块 | 说明 |
|------|------|
| `TimingEngine` | 纯逻辑引擎，统一 `scan()` 入口，支持 minute + daily 信号 |
| `SignalOrchestrator` | 信号检测编排，委托给 `signals/` 包的 SignalDetector |
| `VotingAggregator` | 加权投票决策，输出 `bullish / bearish / neutral` |
| `CrossValidator` | 共振对验证（如 golden_cross + volume_breakout） |
| `PositionMonitor` | 持仓状态跟踪，信号规则注册表驱动 |

#### 实时管道

| 模块 | 说明 |
|------|------|
| `TickBuffer` | 线程安全 per-symbol 环形缓冲区 |
| `BarBuilder` | tick → 1min / 5min OHLCV bar 合成 |
| `RealtimeSignalRunner` | 实时 bar 历史维护 |
| `HybridDataSource` | 历史 + 实时 bar 合并代理 |
| `AccumulatingDataSource` | 回放 bar 累积代理 |

#### 分析验证

| 模块 | 说明 |
|------|------|
| `SignalValidator` | 前向收益验证 + 参数校准（grid search percentiles） |
| `SignalSelector` | GoldenSignal 筛选（predictive / anti / noise / rare） |
| `ReplayVerifier` | 基线 vs 逐笔回放一致性对比 |
| `TradingSimulator` | bar 级简易回测 |
| `MarketRegime` | ADX/BB/ATR 市场状态分类 |
| `OutOfSample` | 训练/测试集分离验证 |
| `MultiDayVerifier` | 多日信号一致性分析 |

### 依赖关系

```
timing_engine ──→ signals/ 包        (SignalDetector, SignalRegistry)
               ──→ core/types.py     (TickEvent, BarEvent, ..., ScanResult, TradingDecision)
               ──→ core/utils.py     (invert_direction, trading_days)
               ──→ core/strategy_config.py
               ──→ data/             (AbstractDataSource, DataSourceContext, MootdxDataSource, ...)
               ──→ 标准库             (pandas, numpy, bisect, logging, threading, abc)
```

## 配置

`config.py` 集中管理：

- `ScheduleConfig` — 盘前/盘中/盘后调度时间
- `LiveConfig` — 实时模式连接参数
- `DEFAULT_WATCHLIST` — 默认自选股列表
- `PRE_MARKET_SIGNALS` / `INTRADAY_SIGNALS` — 日线/盘中信号子集
- `MINUTE_SIGNALS` — 分钟信号列表
- `SIGNAL_WEIGHTS` / `MINUTE_SIGNAL_WEIGHTS` — 信号权重
- `RESONANCE_PAIRS` / `MINUTE_RESONANCE_PAIRS` — 共振信号对
- `MARKET_OPEN` / `MARKET_CLOSE` — A股交易时段（bar 对齐用）

## 新增功能

### 一键校准 (`--mode calibrate`)

对指定股票的历史数据跑信号，计算每个信号的命中率，筛选出 predictive 信号：

```bash
python -m analysis_v2.timing_engine calibrate --symbol 000001.SZ --days 20 --output ./calibration
```

输出 JSON 文件，可通过 `--calibration` 参数加载。

### 信号校准接入

`TimingEngine(calibration_data=...)` 自动：
1. 调用 `SignalSelector.select()` 筛选出 predictive 信号
2. 覆盖 `intraday_signals` 和 `minute_signals` 为筛选后的子集
3. 使用校准权重覆盖 `signal_weights`
4. 为每个 predictive 信号设置独立的 strength threshold（高命中率 = 低阈值）

### 动态选股 (`StockFilter`)

在 `scan_pre_market` 前按成交额/波动率/价格过滤候选股票：

```python
from analysis_v2.timing_engine import StockFilter

sf = StockFilter()
active = sf.filter(candidates, min_daily_volume=1e8, max_volatility=0.08)
```

CLI: `--stock-filter --min-volume 100000000 --max-volatility 0.08`

### 市场状态过滤 (`--regime`)

在 `scan()` 中传入市场状态，只激活该状态下的信号：

| 状态 | 激活的信号 |
|------|-----------|
| `trending` | ma_cross, golden_cross, super_trend, adx_trend, donchian ... |
| `ranging` | rsi_signal, bollinger_breakout, doji, hammer, vwap ... |
| `volatile` | volume_breakout, volume_climax, tail_risk, intraday_momentum ... |
| `quiet` | 无（减少交易）|

### 并发盘前扫描

`scan_pre_market()` 使用 `ThreadPoolExecutor(max_workers=10)` 并发扫描所有 watchlist 股票，大幅缩短批量扫描时间。

### Per-Signal Strength Threshold

`VotingAggregator` 支持为每个信号设置独立的 strength 过滤阈值：

```python
voter = VotingAggregator(
    per_signal_min_strength={"golden_cross": 0.25, "rsi_signal": 0.35},
)
```

从校准结果自动推导：命中率越高，所需最低 strength 越低。

### SQLite 持久化 (`SQLiteHandler`)

将扫描结果和持仓操作自动写入本地 SQLite 数据库：

```python
from analysis_v2.timing_engine.output import SQLiteHandler

bus = OutputBus()
bus.subscribe(SQLiteHandler("timing.db"))
```

CLI: `--sqlite timing.db` → 自动创建 `scan_events` 和 `position_events` 表。

### 仓位建议 (`suggest_size`)

`PositionMonitor.suggest_size()` 根据信号置信度建议仓位大小：

```python
pm.suggest_size("000001", confidence=0.8, total_capital=100000, max_percent=0.1)
# → {"symbol": "000001", "suggested_qty": 300, "suggested_amount": 3000.0, ...}
```

## 设计模式

- **Strategy**: `Trigger` 抽象 + 3 种实现（定时/K线/回放）
- **Observer**: `OutputBus` + `PrintHandler` / `JSONHandler` / `SQLiteHandler`
- **Proxy**: `AccumulatingDataSource`, `HybridDataSource` 透明数据注入
- **Registry**: `PositionMonitor` 信号规则注册表（替代硬编码 if/elif）
- **Template Method**: `TimingEngine.scan()` 标准化扫描流程

## CLI 模式一览

| 模式 | 命令 | 说明 |
|------|------|------|
| `once` | `--mode once --symbol 600519.SH` | 单次扫描 |
| `scan` | `--mode scan --trigger timer\|realtime` | 持续扫描 |
| `replay` | `--mode replay --symbol 000001.SZ` | 回放验证 |
| `calibrate` | `--mode calibrate --symbol 000001.SZ` | 一键校准 |

### CLI 选项

| 选项 | 说明 |
|------|------|
| `--calibration <path>` | 加载校准 JSON 文件 |
| `--stock-filter` | 启用动态选股过滤 |
| `--min-volume <float>` | 最小日均成交额（元） |
| `--max-volatility <float>` | 最大日波动率 |
| `--regime <trending\|ranging\|volatile\|quiet>` | 市场状态过滤 |
| `--sqlite <path>` | SQLite 持久化路径 |
| `--days <int>` | calibrate 模式的训练天数 |
| `--output <dir>` | calibrate 模式输出目录 |

## 测试

```bash
# 运行所有 timing_engine 测试
pytest analysis_v2/timing_engine/tests/ -v

# 单个测试文件
pytest analysis_v2/timing_engine/tests/test_bar_builder.py -v
```
