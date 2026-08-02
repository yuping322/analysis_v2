# 固定股票池实时信号看板技术方案

> 状态：Proposal  
> 版本：v0.1  
> 日期：2026-07-31  
> 目标阶段：MVP  
> 适用范围：单只股票、单只 ETF、固定股票/ETF 列表

## 1. 摘要

本方案在假定现有信号计算逻辑有效的前提下，建设一个能够在 A 股交易时段稳定运行的
实时信号看板。

第一阶段只解决一件事：

> 对给定标的或固定标的列表，持续接收实时行情，在完成的 5 分钟 Bar 上运行已启用信号，
> 将可行动信号、聚合方向、行情新鲜度和系统健康状态稳定地展示在只读看板中。

MVP 复用现有主链路：

```text
MootdxDataSource
  → BarBuilder
  → BarTrigger
  → EngineRunner
  → TimingEngine.scan
  → OutputBus
```

新增的看板位于 Layer 3 应用层，通过 `OutputBus` 订阅扫描结果，不在
`signals/` 或 `timing_engine/` 中加入 Web 逻辑。

MVP 采用以下技术选择：

- 固定 universe，启动后只读，不在页面上动态修改；
- 实时快照用于价格展示，完成的 5 分钟 Bar 用于信号触发；
- 分钟信号每根 5 分钟 Bar 计算一次；
- 日线信号作为盘前背景计算，不在第一版伪装成盘中实时日线信号；
- SQLite WAL 保存运行期状态和扫描事件；
- 现有 `SignalLedger` 保存可行动信号，供后续收益归因；
- FastAPI 提供只读 REST API 和 SSE 推送；
- 前端使用轻量 HTML/CSS/JavaScript，不引入独立前端工程；
- 单机部署，不引入 Redis、Kafka、Celery 或微服务。

## 2. 目标与非目标

### 2.1 MVP 目标

1. 支持启动参数指定一个或一组股票、ETF。
2. 交易时段持续获取实时价格和逐笔成交。
3. 基于完成的 5 分钟 Bar 运行已配置的分钟信号。
4. 盘前运行一次日线信号，作为当日背景状态。
5. 页面展示每个标的的行情、聚合方向、置信度、最新有效信号和数据新鲜度。
6. 明确区分“无信号”“数据陈旧”“部分信号失败”“扫描失败”。
7. 对断线、重复 tick、重复 Bar 和进程重启有确定行为。
8. 每个可见结果都能追溯到标的、Bar 时间、信号名和运行实例。
9. 支持历史 tick/Bar 回放，验证实时链路而不依赖开市时间。

### 2.2 非目标

MVP 不包含：

- 自动下单、券商接入和订单管理；
- 在线训练、信号参数搜索和自动调权；
- 动态全市场扫描；
- 用户、权限、租户和协作功能；
- 手机 App；
- 多机高可用；
- Redis/Kafka 消息总线；
- 对信号经济有效性的重新认证；
- 将 BUY/SELL 信号直接解释成目标仓位。

页面中的方向和动作均为研究及决策支持信息，不是订单。

## 3. 运行假设与容量边界

MVP 按以下边界设计和验收：

| 项目 | MVP 边界 |
|---|---|
| universe | 1–30 个标的 |
| 资产类型 | A 股、沪深 ETF；代码使用 `000001.SZ` 格式 |
| 实时价格刷新 | 3–10 秒，受上游数据源限制 |
| 信号触发频率 | 完成的 5 分钟 Bar |
| 分钟信号数量 | 每个 profile 建议不超过 20 个 |
| 日线信号 | 盘前计算并在当日复用 |
| 部署 | 单机、单实例、Asia/Shanghai 时区 |
| 页面用户 | 本地或小范围只读访问 |
| 历史展示 | 当前运行 + 最近若干交易日可行动信号 |

超过 30 个标的、秒级信号或多用户部署不属于本阶段容量承诺，需要单独压测。

## 4. 现有能力与实施前缺口

### 4.1 可直接复用的能力

| 现有组件 | 复用方式 |
|---|---|
| `MootdxDataSource` | 实时快照、逐笔成交、分钟线 warm-up |
| `BarBuilder` | tick 聚合为 1/5 分钟 OHLCV Bar |
| `BarTrigger` | 完成 Bar 后生成触发事件 |
| `EngineRunner` | 将 trigger、engine、output 组装为运行环境 |
| `TimingEngine.scan()` | 单标的统一扫描入口 |
| `SignalOrchestrator` | 运行已注册的信号集合 |
| `VotingAggregator` | 生成汇总方向和置信度 |
| `OutputBus` | 解耦扫描与终端、账本、看板输出 |
| `LedgerHandler` / `SignalLedger` | 保存可行动信号并支持事后归因 |
| `ReplayTrigger` | 复用同一触发链路做历史回放 |

### 4.2 P0 阻塞缺口

以下问题必须在看板实施前修复，但不改变信号算法：

1. **实时 Bar 未注入 HybridDataSource**

   当前 `BarTrigger` 创建了 `RealtimeSignalRunner`，但完成 Bar 的回调只生成
   `TriggerEvent`，没有先调用 `RealtimeSignalRunner.on_bar(bar)`。因此扫描可能仍读取
   旧历史数据。

   正确顺序必须是：

   ```text
   completed bar
     → realtime_runner.on_bar(bar)
     → emit TriggerEvent(bar)
     → TimingEngine.scan()
   ```

2. **扫描失败被折叠为空信号**

   `SignalOrchestrator` 和 `TimingEngine.scan()` 的部分异常路径会记录日志后返回空列表。
   看板无法据此判断“没有信号”还是“计算失败”。需要增加结构化扫描状态和失败明细。

3. **TimerTrigger 只按工作日判断交易日**

   调度必须改用仓库已有交易日历，节假日不能显示为“行情陈旧故障”。

4. **分钟历史 warm-up 语义不足**

   启动时必须先拉取足够的分钟历史，再接受实时 Bar。没有满足最长 lookback 时，状态应为
   `WARMING_UP`，不能输出低可信度结果。

5. **当前 SQLiteHandler schema 不足以支持看板**

   它只保存汇总方向，缺少数据时点、逐信号明细、扫描状态、延迟和幂等键。MVP 新增独立的
   `DashboardEventSink`，不直接扩张旧 handler 的兼容 schema。

## 5. 总体架构

```mermaid
flowchart LR
    A["实时行情源<br/>MootdxDataSource"] --> B["Tick/Quote 采集"]
    B --> C["BarBuilder<br/>完成 5min Bar"]
    C --> D["RealtimeSignalRunner<br/>更新实时历史"]
    D --> E["EngineRunner"]
    E --> F["TimingEngine.scan"]
    F --> G["OutputBus"]
    G --> H["DashboardEventSink"]
    G --> I["LedgerHandler"]
    H --> J["SQLite WAL<br/>运行态与事件"]
    I --> K["SignalLedger<br/>长期归因"]
    J --> L["Dashboard Query Service"]
    L --> M["REST API"]
    L --> N["SSE Stream"]
    M --> O["实时看板"]
    N --> O
```

### 5.1 分层约束

```text
Layer 3: dashboard, cli_commands
              ↓
Layer 2: timing_engine, signals
              ↓
Layer 1/0: indicators, core, data
```

- `dashboard` 可以依赖 `timing_engine` 和 `core.types`；
- `timing_engine` 不依赖 `dashboard`；
- `signals` 不知道页面、HTTP、SSE 或数据库；
- 前端只读 API，不直接 import 或调用信号实现；
- 数据源连接只由实时 worker 持有，Web 请求不临时创建行情连接。

## 6. 运行时组件

### 6.1 DashboardRuntime

MVP 的应用编排器，负责：

- 读取并校验配置；
- 初始化 RunContext；
- 建立 SQLite WAL；
- 连接实时数据源；
- warm-up universe；
- 创建 `TimingEngine + BarTrigger + OutputBus`；
- 启动行情 worker 和 Web server；
- 维护服务健康状态；
- 响应 SIGINT/SIGTERM，flush 当前 Bar 并关闭连接。

它属于 `analysis_v2/dashboard/runtime.py`，不放入 `timing_engine`。

### 6.2 QuoteCollector

价格展示与信号计算使用不同数据节奏：

- QuoteCollector 每 3–10 秒批量拉取当前 universe 的实时快照；
- 快照只用于页面价格、涨跌幅、成交量和行情新鲜度；
- 快照不直接触发分钟信号；
- 完成的 5 分钟 Bar 才触发信号计算。

这样可以避免未完成 Bar 在页面刷新过程中反复产生和撤销信号。

### 6.3 SignalProfile

不允许看板默认运行注册表中的所有信号。不同资产使用显式 profile：

```yaml
profiles:
  equity_intraday_v1:
    minute_signals:
      - minute_macd
      - minute_volume_breakout
      - vwap
      - intraday_momentum
    daily_context_signals:
      - ma_cross
      - macd_cross
      - breakout
      - volume_breakout
      - vol_regime

  etf_intraday_v1:
    minute_signals:
      - minute_macd
      - minute_volume_breakout
      - vwap
      - intraday_momentum
    daily_context_signals:
      - ma_cross
      - macd_cross
      - breakout
      - rsrs
      - relative_vol
```

具体名称必须在启动时通过 `SignalRegistry` 校验。ETF profile 不启用财务、龙虎榜、股东或
个股公告类信号。

### 6.4 DashboardEventSink

它是 `OutputBus` 的一个 handler，处理顺序为：

1. 将 `ScanResult` 转换为版本化的 `ScanEnvelope`；
2. 在一个事务中 upsert 最新快照并 append 事件；
3. 生成并保存幂等键；
4. 提交事务；
5. 通知 SSE broker 有新版本可读；
6. 更新 sink 健康指标。

必须先持久化、后通知页面。SSE 推送失败不影响扫描结果落库。

## 7. 扫描节奏

### 7.1 启动流程

```mermaid
sequenceDiagram
    participant R as DashboardRuntime
    participant D as DataSource
    participant E as TimingEngine
    participant S as Store
    participant W as Web

    R->>S: 创建/迁移 schema，启用 WAL
    R->>D: 连接和健康检查
    R->>D: 拉取交易日历、日线和分钟 warm-up
    R->>E: 构建显式 signal profile
    R->>E: 盘前/启动日线背景扫描
    R->>S: 写入初始 snapshot 和健康状态
    R->>W: readiness = READY
    R->>D: 订阅 tick/quote
```

### 7.2 盘中流程

```mermaid
sequenceDiagram
    participant D as DataSource
    participant B as BarBuilder
    participant H as HybridDataSource
    participant E as TimingEngine
    participant S as DashboardEventSink
    participant U as Dashboard

    D->>B: 新 tick
    B->>H: 完成 5min Bar，先写实时历史
    H->>E: 触发单标的分钟扫描
    E->>S: ScanEnvelope
    S->>S: 事务写 snapshot + events
    S-->>U: SSE 通知新 revision
    U->>S: GET 最新快照/明细
```

### 7.3 日线背景

MVP 将日线信号定义为“最近完成交易日的背景状态”：

- 盘前计算一次；
- 程序盘中重启时重新计算一次；
- 页面明确标注 `as_of = previous_close`；
- 不在每根 5 分钟 Bar 上重新运行全部日线信号；
- 盘中临时日 K 信号留到后续版本。

这样可以避免把不完整日 K 与正式日线信号混为一谈。

## 8. 有效信号展示策略

“有用”在 MVP 中不重新定义信号算法，而定义为可配置的展示策略。

信号进入实时事件流需要同时满足：

1. 属于当前资产 profile；
2. `direction` 为 `buy` 或 `sell`；
3. `strength >= min_strength`；
4. 信号时间未超过 `max_age`；
5. 当前数据状态不是 `STALE` 或 `ERROR`；
6. 未被 cooldown 和幂等规则判定为重复；
7. 每标的只展示 top-N 明细，完整明细仍保存在扫描记录中。

默认策略建议：

```yaml
display_policy:
  min_strength: 0.60
  max_age_minutes: 15
  cooldown_minutes: 15
  top_n_per_symbol: 5
  show_hold_in_feed: false
  show_neutral_summary: true
```

`hold` 和 `neutral` 不进入提醒流，但仍用于聚合决策和系统完整性检查。

## 9. 数据契约

### 9.1 ScanEnvelope

现有 `ScanResult` 保持内部兼容；看板边界新增版本化 envelope：

```python
class ScanEnvelope(BaseModel):
    schema_version: Literal["1.0"]
    run_id: str
    scan_id: str
    symbol: str
    asset_type: Literal["stock", "etf"]
    bar_time: datetime
    emitted_at: datetime
    status: Literal["ok", "partial", "warming_up", "stale", "error"]
    direction: Literal["bullish", "bearish", "neutral"]
    confidence: float
    quote_age_seconds: float | None
    bar_age_seconds: float | None
    daily_context_asof: date | None
    signals: list[DashboardSignal]
    failures: list[SignalFailure]
    scan_latency_ms: int
```

约束：

- `confidence` 必须在 `[0, 1]`；
- 有失败但至少完成一个信号时为 `partial`；
- 全部信号失败时为 `error`；
- warm-up 未完成时为 `warming_up`；
- 行情超过阈值时为 `stale`，此时不得生成新的可行动事件；
- 空 `signals` 且 `status=ok` 才表示“本轮无信号”。

### 9.2 DashboardSignal

```python
class DashboardSignal(BaseModel):
    event_id: str
    symbol: str
    signal_name: str
    signal_type: str
    timeframe: str
    direction: Literal["buy", "sell", "hold"]
    strength: float
    signal_time: datetime
    bar_time: datetime
    metadata: dict[str, Any]
```

幂等键：

```text
sha256(symbol | signal_name | direction | timeframe | bar_time | schema_version)
```

同一完成 Bar 的同一信号重复计算不得产生第二条事件。

### 9.3 SignalFailure

```python
class SignalFailure(BaseModel):
    signal_name: str
    error_type: str
    message: str
    retryable: bool
```

API 不返回完整 traceback；完整异常写入 `logs/<domain>/<run_id>/`。

### 9.4 健康状态

```text
STARTING
  → WARMING_UP
  → READY
  → DEGRADED
  → STALE
  → ERROR
  → STOPPED
```

| 状态 | 含义 | 页面行为 |
|---|---|---|
| READY | 行情和扫描均正常 | 正常展示 |
| DEGRADED | 部分信号失败或发生重连 | 黄色告警，结果仍可查看 |
| STALE | 行情/Bar 超过新鲜度阈值 | 红色告警，冻结新提醒 |
| ERROR | 数据源、存储或扫描主链路失败 | 红色告警，不展示为“无信号” |
| WARMING_UP | 历史不足 | 显示进度，不输出可行动信号 |

## 10. 持久化设计

### 10.1 两类存储职责

1. **Dashboard 运行库：SQLite WAL**

   保存当前运行的行情快照、扫描快照、事件和健康状态，服务实时查询。

2. **现有 SignalLedger：DuckDB**

   只保存可行动信号，作为长期归因的事实来源。继续复用
   `analysis_v2.attribution.signal_ledger.SignalLedger`。

看板运行库不替代市场数据缓存，也不替代 SignalLedger。

### 10.2 运行输出路径

每次启动创建标准 RunContext：

```text
data_cache/temp/signal_dashboard/<run_id>/
├── dashboard.sqlite3
├── result.json
├── report.md
└── manifest.json
```

实现时在 `core/config.py` 注册 `TEMP_SIGNAL_DASHBOARD_DIR`，所有代码使用该常量，禁止
硬编码上述路径。

`manifest.json` 至少记录：

- universe；
- profile 名和配置摘要 hash；
- 数据源；
- 服务地址；
- 启停时间；
- 收到 tick 数；
- 完成 Bar 数；
- 扫描数和失败数；
- 生成的可行动事件数；
- git SHA。

### 10.3 SQLite 表

MVP 使用四张表：

```text
quote_snapshots
  PK(symbol)
  symbol, quote_time, price, open, high, low, last_close,
  volume, amount, received_at

scan_snapshots
  PK(symbol)
  symbol, scan_id, bar_time, status, direction, confidence,
  daily_context_asof, quote_age_seconds, bar_age_seconds,
  scan_latency_ms, payload_json, updated_at

signal_events
  PK(event_id)
  event_id, scan_id, symbol, signal_name, signal_type, timeframe,
  direction, strength, signal_time, bar_time, payload_json, created_at

service_health
  PK(component)
  component, status, last_success_at, last_error_at,
  error_count, detail_json, updated_at
```

启动时执行显式 schema migration；禁止运行时按请求临时建表。

## 11. API 设计

API 统一前缀 `/api/v1`，MVP 全部只读。

| 方法 | 路径 | 用途 |
|---|---|---|
| GET | `/health/live` | 进程是否存活 |
| GET | `/health/ready` | 数据、warm-up、存储是否可服务 |
| GET | `/universe` | universe 及资产类型 |
| GET | `/snapshots` | 全部标的最新聚合状态 |
| GET | `/symbols/{symbol}` | 单标的行情、日线背景、信号明细 |
| GET | `/signals` | 按 symbol/direction/since 查询事件 |
| GET | `/system` | 数据源、Bar、扫描、存储健康状态 |
| GET | `/stream` | SSE revision/health 推送 |

SSE 只推送轻量通知：

```json
{
  "type": "snapshot_updated",
  "symbol": "510300.SH",
  "revision": 1842,
  "emitted_at": "2026-07-31T10:35:02+08:00"
}
```

客户端收到通知后通过 REST 获取最新快照。这样可以避免 SSE 中携带大型扫描 payload，
同时支持断线重连和 `Last-Event-ID`。

## 12. 看板页面

### 12.1 顶部运行状态

固定显示：

- 当前交易状态：盘前 / 交易中 / 午休 / 已收盘 / 非交易日；
- 数据源状态和最近行情时间；
- 最近完成 Bar；
- 最近成功扫描；
- 当前 run_id；
- READY / DEGRADED / STALE / ERROR 状态。

健康信息不能藏在二级页面。

### 12.2 Universe 总览

每行一个标的：

| 字段 | 说明 |
|---|---|
| 标的 | 代码、名称、stock/ETF |
| 价格 | 最新价、涨跌幅 |
| 总方向 | bullish / bearish / neutral |
| 置信度 | 聚合结果，不等同收益概率 |
| 最新信号 | top-1 或 top-3 有效信号 |
| 日线背景 | 最近完成交易日的方向 |
| 数据年龄 | quote/bar age |
| 状态 | ok/partial/warming/stale/error |

默认排序：`ERROR/STALE → 新 BUY/SELL → confidence → symbol`。

### 12.3 单标的详情

展示：

- 最新行情和当日 OHLCV；
- 最近 5 分钟 Bar；
- 当前聚合方向；
- 分钟信号与日线背景分栏；
- 每条信号的方向、强度、时间和 metadata；
- 本次扫描失败明细；
- 最近事件时间线；
- 明确的 `data_asof` 和延迟。

第一版不需要复杂 K 线工作台。先保证状态、信号和故障可读。

### 12.4 提醒策略

MVP 只做页面内提醒：

- 新的 BUY/SELL 事件高亮；
- `strength >= alert_strength` 时播放可关闭的提示音；
- 相同 event_id 不重复提醒；
- 页面重连后不重放已确认 revision 之前的声音；
- STALE/ERROR 时优先显示系统告警，而不是信号告警。

邮件、Slack、微信等外部通知不进入 MVP。

## 13. 配置设计

建议新增 Pydantic 配置模型，通过 YAML 加载：

```yaml
schema_version: "1.0"

server:
  host: "127.0.0.1"
  port: 8765

runtime:
  timezone: "Asia/Shanghai"
  bar_frequency: "5min"
  quote_poll_seconds: 5
  scan_timeout_seconds: 15
  shutdown_timeout_seconds: 20

universe:
  - symbol: "510300.SH"
    name: "沪深300ETF"
    asset_type: "etf"
    profile: "etf_intraday_v1"
  - symbol: "600519.SH"
    name: "贵州茅台"
    asset_type: "stock"
    profile: "equity_intraday_v1"

freshness:
  quote_stale_seconds: 30
  bar_stale_seconds: 420

display_policy:
  min_strength: 0.60
  alert_strength: 0.80
  max_age_minutes: 15
  cooldown_minutes: 15
  top_n_per_symbol: 5
```

启动时必须验证：

- universe 非空且无重复 symbol；
- symbol 格式合法；
- profile 存在；
- signal 已注册；
- timeframe 与 profile 槽位匹配；
- freshness 阈值大于数据轮询间隔；
- server 默认只监听 localhost。

配置非法时进程直接退出，不启动半可用服务。

## 14. CLI 设计

新增 Layer 3 命令域：

```bash
# 启动实时看板
analysis-v2 dashboard serve \
  --config analysis_v2/dashboard/configs/signal_dashboard.yaml

# 临时覆盖单标的，不修改配置文件
analysis-v2 dashboard serve \
  --config analysis_v2/dashboard/configs/signal_dashboard.yaml \
  --symbols 510300.SH

# 用历史 tick 验证完整链路
analysis-v2 dashboard replay \
  --config analysis_v2/dashboard/configs/signal_dashboard.yaml \
  --symbol 510300.SH \
  --date 2026-07-30

# 只检查配置、数据源和 warm-up，不启动 Web
analysis-v2 dashboard doctor \
  --config analysis_v2/dashboard/configs/signal_dashboard.yaml
```

`serve` 前台运行；进程托管交给 launchd/systemd/supervisor，不在 Python 内实现 daemon。

## 15. 可靠性设计

### 15.1 数据新鲜度优先于信号输出

交易时段内：

- quote age 超过阈值 → `STALE`；
- 5 分钟 Bar 超过 7 分钟未完成 → `STALE`；
- STALE 状态不生成新可行动信号；
- 恢复后等待下一根完整 Bar，再恢复事件输出；
- 禁止用上一根 Bar 冒充当前实时结果。

### 15.2 重连与退避

复用现有数据源重连能力，但增加结构化状态：

```text
1s → 2s → 4s → 8s → 16s → 30s，上限 30s
```

- 重连过程为 `DEGRADED`；
- 超过 freshness 阈值转为 `STALE`；
- 重连后重新订阅全部 universe；
- 只处理 last_seen_tick 之后的数据；
- 不重复发射已经提交的 event_id。

MVP 不做静默数据源 fallback。备用源的时间戳、复权和逐笔语义未校验前，停止信号输出比
自动切换后产生错误信号更安全。

### 15.3 超时和隔离

- 每个 signal 有独立超时与失败记录；
- 单个 signal 失败不阻塞同标的其他信号；
- 单标的扫描有总超时；
- 单标的失败不阻塞 universe 其他标的；
- SQLite 写失败时 sink 转为 ERROR；
- Web 页面失败不影响实时 worker 和 SignalLedger。

Python 线程无法安全中止正在执行的函数，因此第一版的“信号超时”主要用于观测和停止等待。
若确认存在阻塞型第三方调用，后续将该类信号放入独立进程池，而不是无限增加线程。

### 15.4 幂等与顺序

- tick 按 `(symbol, timestamp, sequence-if-available)` 去重；
- Bar 只在完成后发射一次；
- 每个 symbol 内按 bar_time 单调提交；
- 迟到的旧 Bar 可记录但不得覆盖新 snapshot；
- signal event 以 event_id 主键 `INSERT OR IGNORE`；
- snapshot 和 events 在同一事务提交。

### 15.5 优雅关闭

收到 SIGINT/SIGTERM 后：

1. readiness 立即变为 false；
2. 停止接受新 tick；
3. 等待当前扫描在超时内结束；
4. flush 已完成 Bar，不用未完成 Bar生成正式信号；
5. 提交数据库；
6. 写 `result.json/report.md/manifest.json`；
7. 关闭行情、账本和 SQLite 连接。

## 16. 可观测性

至少记录以下指标：

```text
dashboard_quotes_received_total
dashboard_ticks_received_total
dashboard_bars_completed_total{freq}
dashboard_scans_total{status}
dashboard_scan_latency_ms{symbol}
dashboard_signal_failures_total{signal_name,error_type}
dashboard_signal_events_total{signal_name,direction}
dashboard_quote_age_seconds{symbol}
dashboard_bar_age_seconds{symbol}
dashboard_reconnects_total
dashboard_store_failures_total
dashboard_sse_clients
```

MVP 可以先通过 `/api/v1/system` 和结构化日志暴露，不要求立即接 Prometheus。

日志要求：

- 使用 run_id、scan_id、symbol、bar_time 作为上下文字段；
- 不把日志写到项目根目录；
- 轮询成功不逐次打 INFO，避免日志风暴；
- 状态变化、重连、扫描失败和存储失败必须记录；
- traceback 只进入服务端日志，不进入页面。

## 17. 安全边界

- 默认监听 `127.0.0.1`；
- API 全部只读；
- 页面不提供执行任意 signal 名、公式或 Python 代码的入口；
- 配置只在启动时读取；
- metadata 输出前做 JSON 类型和大小限制；
- 如需局域网或公网访问，必须在反向代理层增加 TLS 和认证；
- 不在 URL、日志、页面或 manifest 中暴露 token。

## 18. 推荐代码结构

```text
analysis_v2/
├── dashboard/                     # Layer 3 新应用
│   ├── __init__.py
│   ├── config.py                  # Pydantic 配置
│   ├── models.py                  # API/envelope 契约
│   ├── runtime.py                 # 生命周期编排
│   ├── quote_collector.py         # 批量行情快照
│   ├── sink.py                    # OutputBus handler
│   ├── store.py                   # SQLite WAL + migration
│   ├── service.py                 # 查询服务
│   ├── api.py                     # FastAPI routes + SSE
│   ├── configs/
│   │   └── signal_dashboard.yaml  # 随包默认配置
│   └── static/
│       ├── index.html
│       ├── app.js
│       └── style.css
├── cli_commands/
│   └── dashboard.py               # serve/replay/doctor
└── timing_engine/
    ├── runner.py                  # 仅修 Bar 注入顺序/健康回调
    └── orchestrator.py            # 返回结构化失败，不再静默混为空信号

tests/
├── dashboard/
│   ├── test_config.py
│   ├── test_models.py
│   ├── test_store.py
│   ├── test_sink.py
│   ├── test_api.py
│   └── test_runtime_e2e.py
└── timing_engine/
    ├── test_realtime_bar_injection.py
    └── test_scan_failure_status.py
```

FastAPI 和 Uvicorn 作为可选 extra 安装，避免基础研究环境强制携带 Web 依赖：

```toml
dashboard = ["fastapi>=0.115", "uvicorn>=0.34"]
```

该 extra 需要修改仓库根目录 `pyproject.toml`；进入实现阶段时按仓库规范单独确认。

## 19. 实施阶段

### Phase 0：实时链路加固

工作：

- 修复完成 Bar 注入顺序；
- 引入扫描状态和失败明细；
- 接入真实交易日历；
- 实现分钟历史 warm-up；
- 建立合成 tick → Bar → signal 的行为测试。

验收：

- 回放和实时模式使用相同完成 Bar 时产生相同信号；
- 扫描异常不再展示为“无信号”；
- 节假日不触发错误告警；
- warm-up 不足时不输出可行动事件。

### Phase 1：运行库与只读 API

工作：

- 新增 dashboard config/models/runtime/store/sink；
- SQLite WAL 和 schema migration；
- REST health/universe/snapshots/symbols/signals/system；
- SSE revision 推送；
- 新增 `dashboard doctor/replay/serve`。

验收：

- 单标的和 30 标的配置均可启动；
- event_id 去重有效；
- 重启后能够重新 warm-up 并重建当前快照；
- Web 断开不影响事件落库和 SignalLedger。

### Phase 2：看板页面

工作：

- 运行状态区；
- universe 表格；
- 单标的详情；
- 事件时间线；
- 页面内提醒；
- STALE/ERROR 显式展示。

验收：

- 页面不刷新即可看到新 revision；
- SSE 重连后状态正确；
- 数据陈旧时不继续显示为正常实时结果；
- 单标的与列表模式均可用。

### Phase 3：持续运行验证

工作：

- 连续交易日 shadow run；
- 故障注入：断网、空行情、重复 tick、存储短暂失败；
- 扫描延迟和数据新鲜度统计；
- 完善退出报告与运行手册。

验收后才能讨论外部告警、动态 universe 或模拟交易。

## 20. 验收指标

### 20.1 正确性

- 相同输入 Bar 的 replay/live 信号结果一致；
- 同一信号事件重复写入数为 0；
- 旧 Bar 不覆盖新 snapshot；
- 无信号与扫描失败在 API 和页面上可区分；
- 日线背景明确标出实际 as-of 日期；
- ETF profile 不运行个股专属信号。

### 20.2 实时性

在 30 标的、每 profile 不超过 20 个分钟信号的目标环境中：

- quote age 正常时不超过 30 秒；
- 完成 Bar 到扫描开始不超过 2 秒；
- 单标的扫描 p95 不超过 5 秒，硬等待上限 15 秒；
- 扫描提交后页面更新 p95 不超过 2 秒。

这些指标必须在目标机器和真实数据源上测量，不能只用单元测试推断。

### 20.3 稳定性

- 连续运行一个完整交易日无人工干预；
- 数据源断开后状态在 freshness 阈值内转为 STALE；
- 恢复连接后不重复历史事件；
- Web 客户端断开不影响信号采集；
- SQLite 或 SignalLedger 失败有明确 ERROR/DEGRADED 状态；
- 正常退出必有 result/report/manifest 三件套。

## 21. 测试策略

### 21.1 单元测试

- 配置校验和 profile 解析；
- Pydantic 契约边界；
- event_id 稳定性；
- SQLite migration、事务、幂等和旧 snapshot 防覆盖；
- freshness 状态转换；
- display policy 过滤；
- SSE revision 和断线续传。

### 21.2 集成测试

用确定性的合成 tick 序列构造：

- 正常完成 5 分钟 Bar；
- 午休边界；
- 重复 tick；
- 迟到 tick；
- 金叉/突破/放量等可确定触发场景；
- 部分 signal 抛异常；
- 数据源断线和恢复。

断言完整链路：

```text
ticks
  → completed bar
  → realtime history updated
  → scan envelope
  → SQLite transaction
  → REST response
  → SSE revision
```

### 21.3 回放测试

至少选择：

- 一只普通 A 股；
- 一只宽基 ETF；
- 一个午休前后都有成交的完整交易日；
- 一个包含明显突破或交叉的交易日。

比较 replay 与离线基准的 `symbol/signal_name/direction/bar_time`，strength 使用浮点容差。

### 21.4 持续运行测试

上线前完成至少 5 个交易日 shadow run，保存每个 run 的 manifest。期间不评价信号收益，
只评价：数据是否新鲜、是否漏 Bar、是否重复、是否正确暴露故障以及是否能够自动恢复。

## 22. 技术决策说明

### 22.1 为什么不用 Streamlit

Streamlit 适合快速研究展示，但其脚本重跑模型不适合持有长期实时行情连接和
`EngineRunner` 生命周期。FastAPI + 静态页面能把计算、存储和展示边界分开。

### 22.2 为什么先用 SSE，不用 WebSocket

看板通信主要是服务端向客户端推送更新通知，几乎没有双向命令。SSE 自带 HTTP 重连语义，
实现和运维成本低于 WebSocket。

### 22.3 为什么使用 SQLite WAL，不立即使用 Redis

MVP 是单机、单写者、小规模 universe。SQLite WAL 足以支持一个实时写者和多个页面读者，
同时保留审计记录。引入 Redis 不会修复信号失败语义、数据陈旧或 Bar 注入问题。

### 22.4 为什么日线信号不盘中实时更新

现有日线信号大多按完成日 K 定义。用不完整日 K 盘中反复计算会改变原信号语义。MVP 将
日线结果作为背景，实时部分只运行明确的分钟信号。

## 23. 后续演进

只有 MVP 通过持续运行验收后，才按需求选择：

1. 动态 universe provider；
2. 1 分钟或 tick 级信号；
3. 盘中 provisional daily signals；
4. 外部通知；
5. 信号归因统计看板；
6. 模拟持仓和目标权重展示；
7. 多数据源校验与显式切换；
8. Redis/消息队列和多进程部署；
9. 认证和远程访问；
10. 券商适配与订单系统。

其中任何交易执行能力都必须继续经过 `strategies.Strategy → target weights →
execute_weights` 主路径，不能从看板信号直接生成订单。

## 24. 最终建议

第一轮实现只做 Phase 0–2，并把成功标准限定为：

> 给定一只或一组股票/ETF，系统能在真实交易日持续获得新鲜行情，在完整 5 分钟 Bar 上
> 可靠运行指定信号，把有效结果、数据时点和故障状态无歧义地展示出来。

稳定产出首先意味着“不误报系统正常、不把旧数据当实时、不把计算失败当无信号”。
在这个基础完成前，不扩展信号数量，也不接交易执行。

## 25. 当前可执行的 Phase 0 例行扫描

在实时服务和持久化看板实施前，仓库已经提供一次性批量扫描入口：

```bash
analysis-v2 signal routine \
  --pools 300,1000,2000,STAR \
  --pool-date 2026-06-30 \
  --source storage \
  --recent-days 5 \
  --workers 32
```

该命令解析沪深 300、中证 1000、国证 2000 和科创板（688/689）成分，按标的并发、按信号
顺序执行，并在 `data_cache/temp/reports/<run_id>/` 生成 `result.json`、`report.md` 和
`manifest.json`。默认运行 75 个可由 OHLCV 稳定计算的技术信号；两个当前实现会稳定失败的
信号不加入默认例行，但可用 `--name` 显式运行。也可用 `--category`、`--timeframe` 缩小
范围，或用 `--all-signals` 显式扩展到新闻、事件、基本面等信号。

数据源选择：

- `storage`（默认）：只读本地缓存，适合可复现例行任务；
- `auto`：使用现有数据源路由；
- `tushare`：按交易日调用一次 `daily`，将全市场行情预取到内存后复用，避免逐股票调用和
  上游 500 次/分钟限制；`--history-bars` 控制历史窗口。

这个入口是“输出验证器”，不是实时看板：它不维护长期状态、不产生交易指令，也不会把空
结果解释为系统健康。当前四池全量实跑（`tushare`、320 个交易日、75 个技术信号）覆盖
2,803 个去重标的，批量加载 887,221 行行情，耗时 496.4 秒，产生 117,836 条信号（其中
108,607 条为 buy/sell 可行动信号），2,797 个标的有信号，0 个失败。报告目录为：

`data_cache/temp/reports/signal_routine_20260731_223301_fc9972/`

这次实跑证明例行命令链路已经打通；后续实时 MVP 仍需把行情新鲜度、数据缺失和信号失败
状态显式展示为 `STALE`/`ERROR`，而不能只展示信号数量。
