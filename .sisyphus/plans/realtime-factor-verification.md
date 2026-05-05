# 实时因子验证框架

## TL;DR

> **Quick Summary**: 建立从逐笔成交 replay → 增量因子信号检测 → 数据库基准对比的端到端验证框架，确保实时因子信号在 tick 模拟回放场景下与数据库全量计算的结果一致。
>
> **Deliverables**:
> - `AccumulatingDataSource` — 包装 AbstractDataSource，累加 replay bar，拦截 `get_stock_minute/day` 注入增量数据
> - `ReplayVerifier` — 管理 replay 会话、增量信号运行、baseline 捕获、结果对比
> - 扩展 CLI: `python -m realtime.demo verify 000001 20260428`
> - 单元测试覆盖
>
> **Estimated Effort**: Medium
> **Parallel Execution**: YES — 2 waves + 1 final
> **Critical Path**: Task 1 → Task 2 → Task 3 → Task 4 → Task 5

---

## Context

### Original Request
"我要拿这个构造实时的因子来验证一下" — 用户已在 demo.py 中跑通 tick → BarBuilder 管道，需要将 bar 流接入 timing_engine 的信号检测系统，构建实时因子验证框架。

### 现有架构

```
realtime/ 模块（数据管道）               timing_engine/ 模块（信号检测）
────────────────────                   ──────────────────────────
TickBuffer (环形缓冲)                    MinuteSignalOrchestrator (10个分钟信号)
    ↓                                        ↓
BarBuilder (tick→OHLCV)                 SignalOrchestrator (50+个日线信号)
    ↓ BarEvent                               ↓
RealtimeSignalRunner (已有桥接架构)         VotingAggregator → TradingDecision
    ↓                                        ↓
HybridDataSource (get_stock_minute 注入)  DataSourceContext.get_data_source()
```

**已确认的设计决策**:
- 验证模式: 增量 bar-by-bar 回放
- 信号范围: 全量信号（分钟信号 + 日线信号）
- 验证标准: 与数据库基线结果对比
- 对比粒度: 最终结果对比（终端打印 + 汇总统计）
- 执行策略: 分钟信号在每根 5min bar 完成时触发；日线信号在收盘 flush 时触发一次
- 测试: 包含 pytest 单元测试

### 核心架构设计

```
Step 1: 跑 Baseline ──── 数据库 DS 上跑全量信号 → baseline 结果集
Step 2: 增量回放 ────────
   Tick replay ─→ BarBuilder ─→ on_bar(bar)
       ↓
   AccumulatingDataSource.append_bar(bar)
       ↓
   get_stock_minute() = 累加的 replay bars (不含当日 DB 数据)
       ↓
   MinuteSignalOrchestrator.detect_all() → 分钟信号结果
       ↑
   每 5min bar 完成时触发
       ↓
   收盘 flush: get_stock_daily() → SignalOrchestrator.detect_all() → 日线信号结果
Step 3: 对比 ──────────── replay 最终信号 vs baseline → 终端汇总报告
```

---

## Work Objectives

### Core Objective
构建可重复执行的实时因子验证框架，验证从 tick → bar → 因子信号的全链路正确性。

### Concrete Deliverables
1. `analysis_v2/realtime/accumulating_data_source.py` — AccumulatingDataSource
2. `analysis_v2/realtime/replay_verifier.py` — ReplayVerifier
3. 扩展 `analysis_v2/realtime/demo.py` — verify 子命令
4. `analysis_v2/realtime/tests/test_accumulating_data_source.py` — 单元测试
5. `analysis_v2/realtime/tests/test_replay_verifier.py` — 单元测试

### Definition of Done
- [ ] `python -m realtime.demo verify 000001 20260428` 成功运行，输出 baseline vs replay 对比报告
- [ ] pytest 全部通过
- [ ] 对比报告显示信号正确性或明确标出差异

### Must Have
- AccumulatingDataSource 正确拦截 `get_stock_minute()` 和 `get_stock_daily()`
- ReplayVerifier 完整走通 baseline → replay → 对比三个阶段
- 分钟信号在每根 5min bar 完成时触发，日线信号在 flush 时触发
- 信号计算结果确定性：相同输入 → 相同输出

### Must NOT Have (Guardrails)
- 不涉及 UI 界面或可视化
- 不修改 timing_engine 已有代码（只增加新 data source wrapper）
- 不修改现有信号的 detect() 方法
- 不引入新的第三方依赖
- 不修改数据库中的数据

---

## Verification Strategy

### Test Decision
- **Infrastructure exists**: YES (pytest test files found in ml/ directories)
- **Automated tests**: YES (TDD-like — tests written alongside implementation)
- **Framework**: pytest
- **Approach**: 对新模块写单元测试，不依赖 mootdx 连接（使用 mock data source）

### QA Policy
Every task MUST include agent-executed QA scenarios. Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **AccumulatingDataSource**: Bash (python REPL) — instantiate, append bars, query get_stock_minute, assert output
- **ReplayVerifier**: Bash (python -m) — run verify command, check output contains expected comparison report
- **CLI**: Bash (python -m) — smoke test all modes, verify help text

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — foundation, MAX PARALLEL):
├── Task 1: AccumulatingDataSource implementation
├── Task 2: ReplayVerifier implementation
├── Task 3: CLI integration in demo.py
└── Task 4: Unit tests for AccumulatingDataSource

Wave 2 (After Wave 1 — integration):
├── Task 5: Unit tests for ReplayVerifier
├── Task 6: End-to-end smoke test and verification
└── Task 7: Documentation and final cleanup

Critical Path: Task 1 → Task 2 → Task 3 → Task 5 → Task 6
Parallel Speedup: ~50% faster than sequential
Max Concurrent: 4 (Wave 1)
```

---

## TODOs

- [ ] 1. 实现 AccumulatingDataSource

  **What to do**:
  - 在 `analysis_v2/realtime/` 下创建 `accumulating_data_source.py`
  - 实现 `AccumulatingDataSource` 类，**不继承 AbstractDataSource**（使用 `__getattr__` 委托模式，避免 ABC 抽象方法约束）
  - 构造函数: `__init__(self, base_ds: AbstractDataSource, symbol: str, replay_date: str)`
  - 内部维护:
    - `_minute_bars: Dict[str, pd.DataFrame]` — `{freq: accumulated_bars_df}` 按频率累加
    - `_daily_bar: Optional[pd.DataFrame]` — 收盘时设置
  - 核心方法:
    - `append_minute_bar(bar: BarEvent)` — 将 BarEvent 转为 DataFrame 并追加到 `_minute_bars[freq]`
    - `set_daily_bar(bar: BarEvent)` — 存储当日日线 bar
    - `get_stock_minute(symbol, date, freq)` — 仅对 `symbol + date` 匹配时返回 _minute_bars；否则委托给 base_ds
    - `get_stock_daily(symbol, ...)` — 调用 base_ds 后，若匹配 symbol 且有 `_daily_bar` 则 concat
    - `is_available()` — 委托给 base_ds
  - `__getattr__(name)` — 所有其他方法委托给 `self._base`
  - 辅助函数: `_bar_to_dataframe(bar: BarEvent) -> pd.DataFrame` 转换为单行 OHLCV DataFrame
  - 考虑 datetime index 对齐：bar timestamp 转换为 pd.DatetimeIndex
  
  **Must NOT do**:
  - 不要继承 AbstractDataSource（避免 ABC instantiation 检查）
  - 不要修改 AbstractDataSource 或任何 signals 代码
  - 不要在 replay 日期返回 DB 的 get_stock_minute 数据（避免重复）
  - 不要处理除 replay symbol+date 以外的拦截

  **References**:
  - `analysis_v2/realtime/signal_runner.py:34-82` — HybridDataSource 委托模式参考（`__getattr__` + `is_available`）
  - `analysis_v2/realtime/types.py:34-61` — BarEvent 定义（open/high/low/close/volume/amount/timestamp）
  - `analysis_v2/data/abstract_data_source.py:32-37` — `get_stock_minute` 签名
  - `analysis_v2/data/abstract_data_source.py:310-340` — `get_stock_daily` 签名
  - `analysis_v2/realtime/signal_runner.py:150-160` — `_bar_to_dataframe` 转换逻辑参考

  **Acceptance Criteria**:
  - [ ] 文件 `analysis_v2/realtime/accumulating_data_source.py` 创建
  - [ ] `python -c "from analysis_v2.realtime.accumulating_data_source import AccumulatingDataSource; print('OK')"` → OK
  - [ ] `python -c "from analysis_v2.realtime.types import BarEvent; from datetime import datetime; ds = AccumulatingDataSource(None, '000001', '2026-04-28'); print('ctor OK')"` → OK（注意 base=None 时合适处理委托）

  **QA Scenarios**:
  ```
  Scenario: Get stock minute returns accumulated bars
    Tool: Bash (python REPL)
    Preconditions: Create mock base DS + accumulate 2 bars
    Steps:
      1. from analysis_v2.realtime.types import BarEvent
      2. from datetime import datetime
      3. Create AccumulatingDataSource with a mock base
      4. Create 2 BarEvent for 14:30 and 14:35
      5. ds.append_minute_bar(bar1); ds.append_minute_bar(bar2)
      6. result = ds.get_stock_minute('000001', '2026-04-28', '5min')
    Expected Result: DataFrame with 2 rows, index timestamps match bar timestamps
    Evidence: .sisyphus/evidence/task-1-accumulated-bars.txt

  Scenario: Get stock minute passes through for non-replay symbol
    Tool: Bash (python REPL)
    Preconditions: Mock base.get_stock_minute returns predefined data
    Steps:
      1. Create AccumulatingDataSource with mock base
      2. result = ds.get_stock_minute('600036', '2026-04-28', '5min')
    Expected Result: Returns mock base's result (not accumulated)
    Evidence: .sisyphus/evidence/task-1-pass-through.txt

  Scenario: Get stock daily appends daily bar at end
    Tool: Bash (python REPL)
    Preconditions: Mock base.get_stock_daily returns historical data
    Steps:
      1. Create AccumulatingDataSource with mock base
      2. ds.set_daily_bar(close_bar)
      3. result = ds.get_stock_daily('000001')
    Expected Result: DataFrame with historical rows + 1 extra row for daily bar
    Evidence: .sisyphus/evidence/task-1-daily-append.txt
  ```

  **Commit**: YES (groups with 2)
  - Message: `feat(realtime): add AccumulatingDataSource for replay bar accumulation`
  - Files: `analysis_v2/realtime/accumulating_data_source.py`
  - Pre-commit: `python -c "from analysis_v2.realtime.accumulating_data_source import AccumulatingDataSource; print('OK')"`

- [ ] 2. 实现 ReplayVerifier

  **What to do**:
  - 在 `analysis_v2/realtime/` 下创建 `replay_verifier.py`
  - 实现 `ReplayVerifier` 类，负责任务编排:
  - **阶段一: 初始化**
    - 构造函数: `__init__(self, symbol: str, date: str, max_ticks: int = 800)`
    - 创建 MootdxDataSource（参考 demo.py 的 `replay_history()`）
    - 创建 AccumulatingDataSource（包装真实 DS）
    - 创建 BarBuilder(freqs=["1min", "5min"]), 注册 `on_bar_completed = self._on_bar`
  
  - **阶段二: 跑 Baseline**
    - `run_baseline()`: 
      1. 暂时切换到纯 DB DataSourceContext
      2. 创建 `MinuteSignalOrchestrator.detect_all([symbol], signal_names=MINUTE_SIGNALS)`
      3. 创建 `SignalOrchestrator.detect_all([symbol], signal_names=PRE_MARKET_SIGNALS)`
      4. 展平结果存入 `self._baseline_results: Dict[str, List[SignalResult]]`
      5. 记录 signals count
  
  - **阶段三: 增量回放**
    - `run_replay()`:
      1. `DataSourceContext.set_data_source(self._accumulating_ds)`
      2. 从 mootdx 获取历史逐笔: `client.transactions(symbol, start=0, offset=max_ticks, date=date)`
      3. 逐行迭代 DataFrame，构造 TickEvent
      4. 调用 `self._bar_builder.on_tick(tick)` — BarBuilder 内部按时间推进
      5. 在 `_on_bar(self, bar: BarEvent)` 回调中:
         - 只在 `bar.freq == "5min"` 时触发分钟信号检测
         - 每次触发: bar 先 append 到 accumulator，然后 MinuteSignalOrchestrator.detect_all()
         - 存储增量结果到 `self._incremental_results: List[dict]` 含 (bar_time, signal_results)
      6. 最后调用 `self._bar_builder.flush()`:
         - flush 时 set_daily_bar
         - 触发 SignalOrchestrator.detect_all() 跑日线信号
  
  - **阶段四: 对比**
    - `compare()`:
      1. 遍历 self._baseline_results vs self._incremental_results 最后一份
      2. 对每个信号的 direction 和 strength 逐项对比
      3. Match → OK, Mismatch → 标出差异
      4. Missing in baseline/replay → 标出
      5. 返回 ComparisonReport dataclass
  
  - **阶段五: 输出**
    - `print_report()`: 终端打印格式化报告
  
  - 辅助:
    - `_fetch_ticks()` — 封装 mootdx 获取逻辑
    - `_row_to_tick(row)` — DataFrame 行 → TickEvent
  
  **Must NOT do**:
  - 不要修改 BarBuilder、MinuteSignalOrchestrator、SignalOrchestrator 已有代码
  - 不要修改 timing_engine/config.py 的信号列表
  - 不要在回放期间修改数据库
  
  **References**:
  - `analysis_v2/realtime/demo.py:161-281` — `replay_history()` 的完整 replay 逻辑参考
  - `analysis_v2/timing_engine/minute_orchestrator.py:62-78` — MinuteSignalOrchestrator.detect_all() API
  - `analysis_v2/timing_engine/orchestrator.py:91-98` — SignalOrchestrator.detect_all() API
  - `analysis_v2/timing_engine/config.py:81-87` — MINUTE_SIGNALS 列表
  - `analysis_v2/timing_engine/config.py:49-66` — PRE_MARKET_SIGNALS 列表
  - `analysis_v2/realtime/signal_runner.py:130-148` — RealtimeSignalRunner.on_bar() 作为 bar 回调架构参考
  
  **Acceptance Criteria**:
  - [ ] 文件 `analysis_v2/realtime/replay_verifier.py` 创建
  - [ ] `python -c "from analysis_v2.realtime.replay_verifier import ReplayVerifier, ComparisonReport; print('OK')"` → OK

  **QA Scenarios**:
  ```
  Scenario: ReplayVerifier constructor creates components
    Tool: Bash (python REPL)
    Preconditions: None (no mootdx call yet)
    Steps:
      1. from analysis_v2.realtime.replay_verifier import ReplayVerifier
      2. v = ReplayVerifier('000001', '20260428', max_ticks=100)
    Expected Result: No exception, verifier has ._bar_builder, ._accumulating_ds
    Evidence: .sisyphus/evidence/task-2-constructor.txt

  Scenario: Baseline run produces signal results
    Tool: Bash (python REPL or script)
    Preconditions: Data source initialized
    Steps:
      1. v = ReplayVerifier('000001', '20260428')
      2. v.run_baseline()
      3. len(v._baseline_results)
    Expected Result: Returns > 0 baseline signal results
    Evidence: .sisyphus/evidence/task-2-baseline.txt
  ```

  **Commit**: YES (groups with 1)
  - Message: `feat(realtime): add ReplayVerifier for replay-signal verification`
  - Files: `analysis_v2/realtime/replay_verifier.py`

- [ ] 3. 扩展 CLI: demo.py verify 子命令

  **What to do**:
  - 在 `demo.py` 中添加 `verify_replay()` 函数:
    ```python
    def verify_replay(symbol: str = "000001", date: str = "20260428", max_ticks: int = 800) -> dict:
    ```
  - 内部编排:
    1. 打印 `🔍 实时因子验证: {symbol} {date}`
    2. 创建 ReplayVeriver
    3. 阶段一: `verifier.run_baseline()` + 打印 baseline 摘要
    4. 阶段二: `verifier.run_replay()` + 计时 + 打印进度
    5. 阶段三: `report = verifier.compare()`
    6. `verifier.print_report(report)` → 终端格式化输出
  - 更新 `__main__` 解析逻辑，新增 `"verify"` mode:
    ```python
    if mode == "verify":
        symbol = sys.argv[2] if len(sys.argv) > 2 else "000001"
        date = sys.argv[3] if len(sys.argv) > 3 else "20260428"
        max_ticks = int(sys.argv[4]) if len(sys.argv) > 4 else 800
        verify_replay(symbol=symbol, date=date, max_ticks=max_ticks)
    ```
  - 更新 `realtime/__init__.py` 导出 AccumulatingDataSource 和 ReplayVerifier

  **Must NOT do**:
  - 不要破坏现有的 replay/auto/sim 模式
  - 不要在 import 级别创建 DS 连接（在 verify_replay() 函数内延迟初始化）

  **References**:
  - `analysis_v2/realtime/demo.py:284-295` — 现有 CLI 解析逻辑
  - `analysis_v2/realtime/demo.py:161-281` — `replay_history()` 函数结构和 mootdx 调用模式
  - `analysis_v2/realtime/__init__.py` — 模块导出格式

  **Acceptance Criteria**:
  - [ ] `python -m realtime.demo verify 000001 20260428 --dry-run` 打印验证计划（不实际连接 mootdx）
  - [ ] `python -m realtime.demo verify --help` 显示 verify 子命令帮助

  **QA Scenarios**:
  ```
  Scenario: Verify --help shows verify mode
    Tool: Bash
    Preconditions: None
    Steps:
      1. python -m realtime.demo --help (or check if demo supports)
      2. Check output contains "verify"
    Expected Result: Help text mentions verify mode
    Evidence: .sisyphus/evidence/task-3-help.txt

  Scenario: Dry-run verify prints plan
    Tool: Bash
    Preconditions: None
    Steps:
      1. python -m realtime.demo verify 000001 20260428 100
      2. (If dry-run mode exists, else smoke test the CLI dispatch)
    Expected Result: No crash, dispatches to verify_replay
    Evidence: .sisyphus/evidence/task-3-smoke.txt
  ```

  **Commit**: YES (groups with 1, 2)
  - Message: `feat(realtime): add verify CLI command for factor verification`
  - Files: `analysis_v2/realtime/demo.py`, `analysis_v2/realtime/__init__.py`

- [ ] 4. 单元测试: AccumulatingDataSource

  **What to do**:
  - 在 `analysis_v2/realtime/tests/` 下创建 `test_accumulating_data_source.py`（若无该目录则创建）
  - 创建一个 MockDataSource 作为测试桩（实现 get_stock_minute 和 get_stock_daily 返回预定义 DataFrame）
  - 测试用例:
    1. `test_constructor` — 创建 AccumulatingDataSource，验证内部状态初始化
    2. `test_append_minute_bar` — append 2 bar 后 get_stock_minute 返回 2 行
    3. `test_get_stock_minute_non_replay_symbol` — 非 replay 符号时委托给 base
    4. `test_get_stock_minute_different_date` — 不同日期时委托给 base
    5. `test_set_daily_bar_and_get_daily` — 设置日线 bar 后 get_stock_daily 返回含日线数据
    6. `test_pass_through_methods` — 未显式实现的方法委托给 base（如 get_index_daily）
    7. `test_is_available` — 委托给 base
    8. `test_empty_minute_bars` — 未 append 时 get_stock_minute 返回空 DataFrame
    9. `test_append_same_freq_multiple_times` — 同一频率多次 append，行数累积
    10. `test_bar_to_dataframe_format` — BarEvent → DataFrame 的列和 index 正确

  **Must NOT do**:
  - 不要连接 mootdx 或任何外部数据源
  - 不要在测试中修改 DataSourceContext 全局状态（或确保后清理）

  **References**:
  - `analysis_v2/realtime/accumulating_data_source.py` — 被测模块
  - `analysis_v2/realtime/types.py` — BarEvent, TickEvent 定义
  - `analysis_v2/data/abstract_data_source.py` — 接口定义

  **Acceptance Criteria**:
  - [ ] `python -m pytest analysis_v2/realtime/tests/test_accumulating_data_source.py -v` → ALL PASS (10 tests)

  **QA Scenarios**:
  ```
  Scenario: All unit tests pass
    Tool: Bash
    Preconditions: Test file created
    Steps:
      1. python -m pytest analysis_v2/realtime/tests/test_accumulating_data_source.py -v 2>&1
    Expected Result: 10 passed, 0 failed
    Evidence: .sisyphus/evidence/task-4-pytest.txt
  ```

  **Commit**: YES (groups with 5)
  - Message: `test(realtime): add unit tests for AccumulatingDataSource`
  - Files: `analysis_v2/realtime/tests/test_accumulating_data_source.py`

- [ ] 5. 单元测试: ReplayVerifier

  **What to do**:
  - 在 `analysis_v2/realtime/tests/` 下创建 `test_replay_verifier.py`
  - 使用 Mock 替换 mootdx 连接和数据源：
    - `unittest.mock.patch` 替换 MootdxDataSource 的 `_get_client` 和 `client.transactions`
    - 模拟返回预定义的 ticks DataFrame（5-10 行，覆盖 14:55-15:00）
  - 测试用例:
    1. `test_constructor` — ReplayVerifier 创建，验证组件就绪
    2. `test_run_baseline` — run_baseline 后 _baseline_results 非空且格式正确
    3. `test_run_replay_with_mock_ticks` — mock ticks 通过 replay 管道
    4. `test_on_bar_fires_minute_signals` — 5min bar 完成时触发分钟信号
    5. `test_flush_triggers_daily_signals` — flush 时触发日线信号
    6. `test_compare_returns_report` — compare() 返回 ComparisonReport
    7. `test_compare_matching_results` — baseline 和 replay 结果一致时 Match 正确
    8. `test_compare_different_results` — baseline 和 replay 不同时正确标出
    9. `test_multiple_bars_accumulate` — 多个 bar append 后 accumulator 正确累加
    10. `test_empty_replay` — 空 ticks 列表，replay 正常完成不崩溃
  
  **Must NOT do**:
  - 不要连接 mootdx 或任何外部数据源
  - 使用 mock.patch 隔离网络调用
  - 不要在测试后留下 DataSourceContext 污染（使用 setUp/tearDown 或 context manager）

  **References**:
  - `analysis_v2/realtime/replay_verifier.py` — 被测模块
  - `analysis_v2/realtime/demo.py:227-253` — TickEvent 构造函数式样
  - `analysis_v2/timing_engine/minute_orchestrator.py` — MinuteSignalOrchestrator API
  - `analysis_v2/timing_engine/orchestrator.py` — SignalOrchestrator API

  **Acceptance Criteria**:
  - [ ] `python -m pytest analysis_v2/realtime/tests/test_replay_verifier.py -v` → ALL PASS (10 tests)

  **QA Scenarios**:
  ```
  Scenario: All unit tests pass
    Tool: Bash
    Preconditions: Test file created
    Steps:
      1. python -m pytest analysis_v2/realtime/tests/test_replay_verifier.py -v 2>&1
    Expected Result: 10 passed, 0 failed
    Evidence: .sisyphus/evidence/task-5-pytest.txt
  ```

  **Commit**: YES (groups with 4)
  - Message: `test(realtime): add unit tests for ReplayVerifier`
  - Files: `analysis_v2/realtime/tests/test_replay_verifier.py`

- [ ] 6. 端到端冒烟测试与最终验证

  **What to do**:
  1. 运行 `python -m pytest analysis_v2/realtime/tests/ -v` 确认全部 20 个测试通过
  2. 如 mootdx 可用:
     - `python -m realtime.demo verify 000001 20260428 200`（减小 800→200 加速验证）
     - 检查终端输出包含: Baseline summary, Replay progress, Comparison report
     - 抓取输出到 `task-6-e2e-output.txt`
  3. 如 mootdx 不可用:
     - 在 `verify_replay()` 中添加 fallback: 返回 explain 信息 "需要 mootdx 连接"
     - 验证 fallback 输出正常
  4. 检查 ComparisonReport 格式:
     - 总信号数, 匹配数, 差异数, 缺失数
     - 差异详情（每个差异信号的方向/强度对比）
  5. 手动验证 2-3 个差异信号（如果有）确定是预期差异还是 bug

  **Must NOT do**:
  - 不要在 review 阶段修改代码

  **Acceptance Criteria**:
  - [ ] `python -m pytest analysis_v2/realtime/tests/ -v` → ALL PASS
  - [ ] `python -m realtime.demo verify 000001 20260428 200` 完成且输出可读

  **QA Scenarios**:
  ```
  Scenario: All tests pass via pytest
    Tool: Bash
    Steps:
      1. python -m pytest analysis_v2/realtime/tests/ -v 2>&1
    Expected Result: 20 passed, 0 failed
    Evidence: .sisyphus/evidence/task-6-all-tests.txt

  Scenario: Verify command produces comparison report
    Tool: Bash
    Steps:
      1. python -m realtime.demo verify 000001 20260428 200 2>&1 | tee .sisyphus/evidence/task-6-e2e-output.txt
    Expected Result: Report contains baseline count, replay signal count, match/mismatch summary
    Evidence: .sisyphus/evidence/task-6-e2e-output.txt
  ```

  **Commit**: NO
  - (Verification only, no code changes)

- [ ] F1. **Plan Compliance Audit** — `oracle`
  Read the plan end-to-end. For each "Must Have": verify implementation exists (read file, run unit test). For each "Must NOT Have": search codebase for forbidden patterns. Check evidence files exist in .sisyphus/evidence/. Compare deliverables against plan.
  Output: `Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT`

- [ ] F2. **Code Quality Review** — `unspecified-high`
  Run `python -m pytest ...` + linter (if available). Review all changed files for: try/except silence, `print()` in prod code (use logger instead), missing docstrings, overly complex methods. Check AccumulatingDataSource properly uses `__getattr__` delegation.
  Output: `Build [PASS/FAIL] | Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT`

- [ ] F3. **Real Manual QA** — `unspecified-high`
  Start from clean state. Execute every QA scenario from every task. Run the verify command end-to-end. Check the output report format is correct and readable.
  Output: `Scenarios [N/N pass] | Integration [N/N] | VERDICT`

- [ ] F4. **Scope Fidelity Check** — `deep`
  For each task: read "What to do", read actual diff (git diff). Verify 1:1 — everything in spec was built (no missing), nothing beyond spec was built (no creep). Check "Must NOT do" compliance.
  Output: `Tasks [N/N compliant] | Contamination [CLEAN] | VERDICT`

---

## Commit Strategy

| Tasks | Message | Files |
|-------|---------|-------|
| 1, 2, 3 | `feat(realtime): add AccumulatingDataSource, ReplayVerifier, and verify CLI` | `accumulating_data_source.py`, `replay_verifier.py`, `demo.py`, `__init__.py` |
| 4, 5 | `test(realtime): add unit tests for AccumulatingDataSource and ReplayVerifier` | `test_accumulating_data_source.py`, `test_replay_verifier.py` |
| 6 | (no commit — verification only) | — |

---

## Success Criteria

### Verification Commands
```bash
# 单元测试
python -m pytest analysis_v2/realtime/tests/ -v
# Expected: 20 passed, 0 failed

# 端到端验证（需要 mootdx 连接）
python -m realtime.demo verify 000001 20260428 200
# Expected: 完整对比报告，无崩溃

# 模块导入检查
python -c "from analysis_v2.realtime.accumulating_data_source import AccumulatingDataSource; from analysis_v2.realtime.replay_verifier import ReplayVerifier, ComparisonReport; print('All imports OK')"
```

### Final Checklist
- [ ] AccumulatingDataSource 正确拦截 get_stock_minute/day
- [ ] ReplayVerifier 完整走通 baseline → replay → 对比
- [ ] verify CLI 命令可运行并输出对比报告
- [ ] 20 个 pytest 用例全部通过
- [ ] Must NOT do 全部遵守
