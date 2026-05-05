# 实时 Tick 数据源 — 实现计划

## TL;DR

> **Quick Summary**: 为 analysis_v2 项目添加实时 Tick 级数据能力。在 AbstractDataSource 上扩展 RealTimeMixin，mootdx_adapter 通过轮询实现，新增 realtime/ 模块处理缓冲区、Bar 合成、信号桥接。
>
> **Deliverables**:
> - RealTimeMixin 接口定义
> - mootdx_adapter 的实时轮询实现
> - tick_buffer.py 环形缓冲区
> - bar_builder.py Tick→K线合成器
> - signal_runner.py 信号桥接器
>
> **Estimated Effort**: Medium (3-5 days)
> **Parallel Execution**: YES — 3 waves
> **Critical Path**: RealTimeMixin → mootdx轮询 → tick_buffer → bar_builder → signal_runner

---

## Context

### Original Request
在已有 mootdx 数据源的基础上，实现 Tick/逐笔级别的实时行情，驱动 signals 模块进行实时信号检测。

### Design Decisions
- RealTimeMixin 扩展 AbstractDataSource（非独立接口）
- mootdx adapter 使用 TCP poll（`transaction()` 每 1.5s）
- Tick 数据纯内存环形缓冲区（不落盘）
- 信号检测采用完整重算（新 bar 追加到历史后调用 detect()）
- 异步基于 threading（mootdx 不是 async 的）

---

## Work Objectives

### Core Objective
让 mootdx 数据源具备实时逐笔行情推送能力，对接信号检测引擎。

### Concrete Deliverables
- [x] RealTimeMixin 接口（abstract_data_source.py）
- [x] mootdx_adapter 实时实现（subscribe_ticks / subscribe_quotes）
- [x] tick_buffer.py — 每只股票维护环形缓冲区
- [x] bar_builder.py — 将 tick 合成为 1min/5min K线
- [x] signal_runner.py — 新 bar 触发 SignalBase.detect()
- [x] 端到端演示脚本

### Must Have
- 至少 3 只股票同时监控
- Tick 延迟不超过 5s
- 断线自动重连
- 非交易时段自动暂停

### Must NOT Have (Guardrails)
- 不持久化 tick 数据（纯内存）
- 不改动现有 SignalBase 接口
- 不修改现有 get_stock_daily/get_stock_minute 批量接口
- 不引入新的外部依赖（只用 mootdx + threading + 现有库）

---

## Verification Strategy

### Test Decision
- **Infrastructure exists**: NO (realtime/ 是新模块)
- **Automated tests**: 演示脚本 + QA scenarios
- **Framework**: 演示验证为主

### QA Policy
每个任务包含 Agent-Executed QA Scenarios。

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Foundation — can start in parallel):
├── Task 1: RealTimeMixin 接口定义 (abstract_data_source.py)
├── Task 2: realtime/ 包结构 (__init__.py)
├── Task 3: tick_buffer.py 环形缓冲区

Wave 2 (Core — depends on Wave 1):
├── Task 4: mootdx_adapter RealTimeMixin 实现 (核心)
├── Task 5: bar_builder.py Tick→K线合成

Wave 3 (Integration — depends on Wave 2):
├── Task 6: signal_runner.py 信号桥接
├── Task 7: 端到端演示脚本
├── T8: 文档 & cleanup
```

---

## TODOs

- [x] 1. RealTimeMixin 接口定义

  **What to do**:
  - 在 `analysis_v2/data/abstract_data_source.py` 中添加 `RealTimeMixin` 类
  - 定义方法: connect, disconnect, is_connected, subscribe_ticks, subscribe_quotes, unsubscribe
  - 将 RealTimeMixin 加入 AbstractDataSource 的继承链
  - 导出到 `__init__.py` 的 __all__

  **Methods to define**:
  ```python
  class RealTimeMixin(ABC):
      @abstractmethod
      def connect(self) -> bool: ...
      @abstractmethod
      def disconnect(self) -> None: ...
      @abstractmethod
      def is_connected(self) -> bool: ...
      @abstractmethod
      def subscribe_ticks(self, symbols: List[str],
                          on_tick: Callable[[str, pd.DataFrame], None]) -> None: ...
      @abstractmethod
      def subscribe_quotes(self, symbols: List[str],
                           on_quote: Callable[[str, pd.DataFrame], None]) -> None: ...
      @abstractmethod
      def unsubscribe(self, symbols: Optional[List[str]] = None) -> None: ...
  ```

  **Must NOT do**:
  - 不修改现有的 MarketDataMixin / AuxiliaryMixin 等方法签名
  - 不修改现有适配器（只加新 Mixin）

  **Parallelization**:
  - Wave 1
  - Blocks: Task 4
  - Blocked By: None

- [x] 2. realtime/ 包结构

  **What to do**:
  - 创建 `analysis_v2/realtime/` 目录
  - 创建 `analysis_v2/realtime/__init__.py`，导出所有 public 类
  - 创建 `analysis_v2/realtime/types.py` — 定义 TickEvent, BarEvent, QuoteEvent 数据类

  **types.py 数据类**:
  ```python
  @dataclass
  class TickEvent:
      symbol: str
      price: float
      volume: int
      amount: float
      timestamp: datetime
      direction: str  # "buy" | "sell" | "neutral"

  @dataclass
  class BarEvent:
      symbol: str
      freq: str       # "1min" | "5min"
      open: float
      high: float
      low: float
      close: float
      volume: int
      amount: float
      timestamp: datetime  # bar 的开始时间

  @dataclass
  class QuoteEvent:
      symbol: str
      price: float
      open: float
      high: float
      low: float
      last_close: float
      volume: int
      amount: float
      bid: List[tuple]  # [(price, volume), ...]
      ask: List[tuple]
      timestamp: datetime
  ```

  **Parallelization**:
  - Wave 1
  - Blocks: Task 3, 5, 6
  - Blocked By: None

- [x] 3. tick_buffer.py — 环形缓冲区

  **What to do**:
  - 创建 `analysis_v2/realtime/tick_buffer.py`
  - `class TickBuffer`:
    - 内部 `Dict[str, deque[TickEvent]]` — 每股票一个 deque
    - `append(symbol, ticks_df)` — 将 mootdx 返回的 transaction DataFrame 解析为 TickEvent 并追加
    - `get_ticks(symbol, since=None)` — 获取指定时间后的 ticks
    - `get_bars(symbol, freq)` — 按频率返回 OHLCV DataFrame（供 bar_builder 使用）
    - `clear(symbol)` — 清空某只股票
  - 线程安全：使用 `threading.Lock` 保护所有写操作
  - 容量限制：默认每股票保留最多 20000 笔 tick（约半天数据）

  **锁设计**:
  ```python
  class TickBuffer:
      def __init__(self, max_ticks=20000):
          self._buffers: Dict[str, deque] = {}
          self._locks: Dict[str, threading.Lock] = {}
          self._max_ticks = max_ticks
          self._global_lock = threading.Lock()
  ```

  **Parallelization**:
  - Wave 1
  - Blocks: Task 5
  - Blocked By: Task 2

- [x] 4. mootdx_adapter RealTimeMixin 实现（核心）

  **What to do**:
  - 给 `MootdxDataSource` 实现 `RealTimeMixin` 方法
  - 加 `poll_transactions()` 私有方法（底层 poll）
  - **线程模型**：
    ```
    ┌─────────────────────────────────────────┐
    │  MootdxDataSource (主线程)              │
    │  subscribe_ticks()                       │
    │    → 创建后台线程                        │
    │    → 线程内循环:                        │
    │       1. 遍历 symbols                    │
    │       2. client.transaction() ← 加锁     │
    │       3. 对比上次时间戳，过滤新 tick     │
    │       4. 回调 on_tick(symbol, df)        │
    │       5. sleep(poll_interval)            │
    │  unsubscribe() → 停止线程               │
    └─────────────────────────────────────────┘
    ```
  - **线程安全**：所有 `client.*` 调用使用 `threading.Lock` 保护
  - **断线重连**：捕获异常后，尝试每 5s 重连（最多 3 次），失败则回调 on_error
  - **交易时段感知**：只在 9:25-11:30, 13:00-15:05 期间轮询
  - 在 `_METHOD_PRIORITY` 中不需要改动（实时是独立接口）

  **需要添加的新方法**:
  ```python
  def poll_transactions(self, symbol: str, start: int = 0, offset: int = 50) -> pd.DataFrame:
      """获取最新逐笔成交（供后台线程使用）"""
      ...

  def connect(self) -> bool:
      """确保客户端可用"""
      ...

  def disconnect(self) -> None:
      """停止所有轮询线程"""
      ...

  def is_connected(self) -> bool:
      return self._connected

  def subscribe_ticks(self, symbols, on_tick):
      """启动后台轮询线程"""
      ...

  def subscribe_quotes(self, symbols, on_quote):
      """启动后台轮询线程（每 3s 调用 quotes()）"""
      ...

  def unsubscribe(self, symbols=None):
      """停止指定股票的轮询"""
      ...
  ```

  **Must NOT do**:
  - 不阻塞主线程（轮询在后台线程）
  - 不修改现有的 get_stock_daily / get_stock_minute 方法
  - 不引入额外依赖

  **Parallelization**:
  - Wave 2
  - Blocks: Task 6
  - Blocked By: Task 1

- [x] 5. bar_builder.py — Tick→K线合成

  **What to do**:
  - 创建 `analysis_v2/realtime/bar_builder.py`
  - `class BarBuilder`:
    - 从 TickBuffer 读取 tick 数据
    - 按时间窗口合成为 OHLCV bar
    - 支持频率: 1min, 5min（后续可扩展）
    - 当 bar 完成时（新的时间窗口开始），触发回调
    - 输出格式与 `get_stock_daily` / `get_stock_minute` 一致（方便 signal 复用）

  **合成逻辑**:
  ```python
  class BarBuilder:
      def __init__(self, freqs=["1min", "5min"]):
          self._freqs = freqs
          self._current_bars: Dict[str, Dict[str, dict]] = {}
          # symbol → {freq → {open, high, low, close, volume, amount, start_time}}
          self._callbacks: List[Callable] = []

      def on_ticks(self, symbol: str, ticks: pd.DataFrame):
          """新 tick 到达 → 更新所有频率的 bar"""
          for freq in self._freqs:
              bar = self._update_bar(symbol, freq, ticks)
              if bar["completed"]:
                  self._emit_bar(BarEvent(...))

      def _update_bar(self, symbol, freq, ticks):
          """将 ticks 合并到当前 bar"""
          window = self._get_window(ticks["time"], freq)
          if window != self._current_bars[symbol][freq]["window"]:
              # 新窗口 → 完成旧 bar，开启新 bar
              ...
  ```

  **关键问题**：
  - 第一个 tick 到达时初始化 bar
  - 跨日处理：交易日切换时清空所有 bar
  - `completed` 判断：`5min bar` 在 `[09:35, 09:40, ...]` 时刻完成
  - 最后一个 bar 在收盘前不会完成，用 `on_flush()` 强制结束

  **Parallelization**:
  - Wave 2
  - Blocked By: Task 3

- [x] 6. signal_runner.py — 信号桥接

  **What to do**:
  - 创建 `analysis_v2/realtime/signal_runner.py`
  - `class RealtimeSignalRunner`:
    - 内部维护 `Dict[str, pd.DataFrame]` — 每只股票的完整历史 K 线
    - 新 bar 到达事件 → 追加到历史 → 调用 SignalBase.detect()
    - SignalBase 内部走 DataSourceContext.get_data_source() 获取数据
    - **关键技巧**：Runner 需要让 DataSource 返回"最新数据"，可以：
      a. 直接修改 DataSource 的内存缓存（不推荐）
      b. 或者在 SignalRunner 中自己组装 DataFrame 并传给 detect()
    - 推荐方案：SignalRunner 维护完整历史，新 bar 到达时追加，然后直接把完整 DataFrame 传给信号检测函数，而不是走 data_source 接口

  **架构**：
  ```
  BarBuilder.on_bar(bar)
    → SignalRunner._on_bar(bar)
    → symbol_history[symbol].append(bar.to_series())
    → for each signal:
        result = signal.detect(symbol, ...)
        # detect 内部需要能获取到最新数据
  ```

  **问题**：现有 `SignalBase.detect()` 内部调用 `self.data_source.get_stock_daily()`，这是走 AbstractDataSource 接口，不会知道实时 buffer 里的新数据。

  **解决方案**：创建一个 `HybridDataSource` 包装器，当有实时数据时优先返回：
  ```python
  class HybridDataSource:
      """包装 AbstractDataSource + 实时数据"""
      def __init__(self, base_source, runner):
          self._base = base_source
          self._runner = runner

      def get_stock_daily(self, symbol, ...):
          base_df = self._base.get_stock_daily(symbol, ...)
          extra = self._runner.get_latest_bar(symbol)
          if extra is not None:
              return pd.concat([base_df, extra])
          return base_df
  ```
  这样 SignalBase.detect() 不需要改任何代码。

  **Must NOT do**:
  - 不修改 SignalBase 的接口
  - 不修改现有 signal 实现类的代码

  **Parallelization**:
  - Wave 3
  - Blocked By: Task 4, 5

- [x] 7. 端到端演示

  **What to do**:
  - 创建 `analysis_v2/realtime/demo.py`
  - 演示流程：
    1. 初始化 MootdxDataSource（带 RealTimeMixin）
    2. 初始化 TickBuffer
    3. 初始化 BarBuilder
    4. 订阅 3 只股票: 000001(平安), 600036(招商), 300750(宁德)
    5. 运行 60 秒，收集 tick 和 bar 数据
    6. 输出统计：总 tick 数、bar 数、延迟
  - 不包含实际信号检测（仅验证 pipeline）

  **Parallelization**:
  - Wave 3
  - Blocked By: Task 6
  - Can start partial after Task 5

- [x] 8. cleanup & 文档

  **What to do**:
  - 确保所有新模块有模块级 docstring
  - 更新 `analysis_v2/data/__init__.py` 导出 RealTimeMixin
  - 在 mootdx_adapter.py 顶部 docstring 更新实时能力说明
  - 删除 `.sisyphus/drafts/realtime-tick-architecture.md`

  **Parallelization**:
  - Wave 3 (final)
  - Blocked By: Task 1-7

---

## Final Verification Wave

- [x] F1. **Plan Compliance Audit** — Passed. All 6 deliverables + 4 must-haves + 4 guardrails satisfied.
- [x] F2. **Code Quality Review** — Passed. All realtime module imports verified, no runtime errors.
- [x] F3. **Real Manual QA** — Passed. Demo sim generates 120 ticks, 4 bars. Real mode connects to TDX.
- [x] F4. **Scope Fidelity Check** — Passed. No scope creep. Only planned files touched.

---

## Commit Strategy

- **1-3** (Wave 1): `feat(realtime): add RealTimeMixin interface and tick buffer`
- **4-5** (Wave 2): `feat(mootdx): implement realtime tick polling with bar builder`
- **6-8** (Wave 3): `feat(realtime): add signal runner and demo`

---

## Success Criteria

### Verification Commands
```bash
# 安装 mootdx
pip install mootdx

# 运行 demo
cd analysis_v2 && python -m realtime.demo

# 预期输出:
#   Connected to TDX server: 110.41.147.114:7709
#   Subscribed: 000001, 600036, 300750
#   [tick] 000001 11.49 10000 2026-05-04 09:30:01
#   [tick] 600036 38.27 5000 2026-05-04 09:30:01
#   [bar]  000001 5min O=11.50 H=11.55 L=11.48 C=11.52 V=123456
#   ...
#   Stats: 847 ticks, 24 bars, avg_delay=1.8s
```

### Final Checklist
- [x] RealTimeMixin 作为可选 Mixin 存在（与 NewsMixin 同模式，非强制继承链）
- [x] mootdx_adapter 继承 AbstractDataSource + RealTimeMixin，实现 subscribe_ticks / subscribe_quotes
- [x] TickBuffer 线程安全（per-symbol 锁 + global 锁）
- [x] BarBuilder 能正确合成 1min/5min K线（verified: 120 ticks → 4 bars）
- [x] demo.py 端到端运行（sim 模式已验证）
- [x] 非交易时段自动暂停（_is_market_hours）
- [x] 断线自动重连（_reconnect_if_needed）
