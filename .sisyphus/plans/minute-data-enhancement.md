# Minute-Level Data Enhancement for Timing Engine & Signals

## TL;DR

> **Quick Summary**: Add true minute-level signal detection to the timing engine and signals modules by creating new intraday-native signals, minute versions of existing daily signals, and a parallel `run_minute_scan()` pipeline — all powered by the already-working `MootdxDataSource.get_stock_minute()`.
>
> **Deliverables**:
> - 5 new minute-native signal classes (VWAP, momentum, volume profile, breakout, MTF)
> - 5 minute-enhanced versions of existing daily signals (MA Cross, RSI, MACD, BB, Volume Breakout)
> - `MinuteSignalOrchestrator` for parallel minute signal pipeline
> - `TimingEngine.run_minute_scan()` method + scheduler integration
> - TDD test suite with mock minute data
>
> **Estimated Effort**: Large (~19 tasks + 4 final verification)
> **Parallel Execution**: YES — 4 waves (max 5-6 parallel per wave)
> **Critical Path**: Task 1 → Task 3 → Task 12 → Task 13 → Task 15 → Task 19 → F1-F4

---

## Context

### Original Request
用户要求将分钟级数据源（mootdx）接入 timing_engine 和 signals 模块，实现真正的日内分钟级信号检测。

### Interview Summary
**Key Discussions**:
- **Signal Strategy**: 新建分钟原生信号 + 复制增强现有日线信号（Duplicate pattern，安全无侵入）
- **Timing Engine**: 并行管线 — 保留现有 `run_intraday_scan()`（日线），新增 `run_minute_scan()`（分钟）
- **Order Flow/Tick**: 排除在本次范围外，留待 Phase 2
- **Test Strategy**: TDD — 先写测试，验证失败，再实现

**Research Findings**:
- `MootdxDataSource.get_stock_minute()` 已完整实现并测试通过，返回 48 根 5 分钟 K 线
- `factors/intraday_pattern.py` 已成功使用 `get_stock_minute()`，可直接参考其模式
- 当前 signals 模块全部信号仅调用 `get_stock_daily()`，无任何分钟数据路径
- `TimingEngine.run_intraday_scan()` 名为"盘中"但实际使用日线数据（命名误导）
- pytest 测试基础设施已就绪，但 timing_engine 缺少测试覆盖

### Metis Review
Metis 因系统问题不可用。已基于代码库分析完成自检：
- **临界问题**: 分钟数据的日期边界处理（当天 5 分钟 K 线 vs 跨日）
- **边界条件**: 早盘无数据场景（09:30 前）、节假日、数据不足时回退

---

## Work Objectives

### Core Objective
在 timing_engine 和 signals 模块中新增完整的分钟级信号检测能力，与现有日线信号管线并行运行，不破坏现有功能。

### Concrete Deliverables
- `analysis_v2/signals/intraday_signals.py` — 5 个分钟原生信号类
- `analysis_v2/signals/minute_signals.py` — 5 个日线信号的分钟增强版本
- `analysis_v2/timing_engine/minute_orchestrator.py` — 分钟信号编排器
- `analysis_v2/timing_engine/config.py` — 新增 `MINUTE_SIGNALS` 配置
- `analysis_v2/timing_engine/engine.py` — `run_minute_scan()` 方法
- `analysis_v2/timing_engine/scheduler.py` — `minute_scan` 事件类型
- `tests/test_intraday_signals.py` — 分钟原生信号测试
- `tests/test_minute_signals.py` — 分钟增强信号测试
- `tests/test_minute_orchestrator.py` — 编排器集成测试

### Definition of Done
- [ ] 所有 10 个新信号类的 TDD 测试全部通过
- [ ] `MinuteSignalOrchestrator.detect_all()` 返回正确的 SignalResult 列表
- [ ] `TimingEngine.run_minute_scan()` 可独立运行并返回决策结果
- [ ] 调度器 `minute_scan` 事件正确触发
- [ ] 现有日线信号和 `run_intraday_scan()` 行为完全不受影响（回归测试通过）

### Must Have
- 分钟信号与日线信号完全独立，互不干扰
- TDD 全流程覆盖（mock 分钟数据）
- 调度器支持分钟级扫描事件
- 错误处理：数据不可用时优雅降级（返回空结果而非崩溃）

### Must NOT Have (Guardrails)
- 不修改 `SignalBase` 基类（避免影响所有现有日线信号）
- 不修改现有 `SignalOrchestrator`（它保持日线专用）
- 不引入 tick 级数据依赖（tick 数据留到 Phase 2）
- 不引入新的外部依赖（所有计算基于已有 `indicators` 模块）
- 不做过度抽象：不创建通用的"多频率信号框架"——保持简单直接

---

## Verification Strategy

> **ZERO HUMAN INTERVENTION** — ALL verification is agent-executed. No exceptions.

### Test Decision
- **Infrastructure exists**: YES (pytest + conftest.py)
- **Automated tests**: TDD — 每个任务遵循 RED（失败测试）→ GREEN（最小实现）→ REFACTOR
- **Framework**: pytest

### QA Policy
Every task MUST include agent-executed QA scenarios.
Evidence saved to `.sisyphus/evidence/task-{N}-{scenario-slug}.{ext}`.

- **Unit tests**: `pytest tests/test_*.py -v` — mock minute data assertions
- **Integration**: `pytest tests/ -k "intraday" -v` — end-to-end signal pipeline
- **Regression**: `pytest tests/ -k "signals" -v` — ensure existing daily signals unaffected

---

## Execution Strategy

### Parallel Execution Waves

```
Wave 1 (Start Immediately — test fixtures + foundation):
├── Task 1: Minute data test fixtures [quick]
├── Task 2: Write failing tests for all 10 new signals [unspecified-low]
└── Task 3: Implement signals/__init__.py exports skeleton [quick]

Wave 2 (After Wave 1 — 5 new intraday-native signals, MAX PARALLEL):
├── Task 4: IntradayVWAPSignal [unspecified-high]
├── Task 5: IntradayMomentumSignal [unspecified-high]
├── Task 6: VolumeProfileSignal [unspecified-high]
├── Task 7: IntradayBreakoutSignal [unspecified-high]
└── Task 8: IntradayMTFSignal [deep]

Wave 3 (After Wave 2 — 5 enhanced existing signals, MAX PARALLEL):
├── Task 9: MinuteMACrossSignal [quick]
├── Task 10: MinuteRSISignal [quick]
├── Task 11: MinuteMACDSignal [quick]
├── Task 12: MinuteBollingerBreakoutSignal [unspecified-low]
└── Task 13: MinuteVolumeBreakoutSignal [unspecified-low]

Wave 4 (After Wave 3 — timing engine integration):
├── Task 14: MinuteSignalOrchestrator [unspecified-high]
├── Task 15: config.py MINUTE_SIGNALS + scheduler [quick]
├── Task 16: TimingEngine.run_minute_scan() [unspecified-high]
├── Task 17: Timer-based scheduler integration [unspecified-low]
└── Task 18: Cross-validator minute integration [unspecified-low]

Wave 5 (After Wave 4 — integration tests):
├── Task 19: End-to-end integration test [unspecified-high]
└── Task 20: Regression test suite [unspecified-high]

Wave FINAL (After ALL tasks — 4 parallel reviews, then user okay):
├── Task F1: Plan compliance audit (oracle)
├── Task F2: Code quality review (unspecified-high)
├── Task F3: Real QA execution (unspecified-high)
└── Task F4: Scope fidelity check (deep)
-> Present results -> Get explicit user okay

Critical Path: Task 1 → Task 4-8 → Task 14 → Task 16 → Task 19 → F1-F4
Parallel Speedup: ~60% faster than sequential
Max Concurrent: 5 (Waves 2, 3)
```

### Agent Dispatch Summary

- **Wave 1**: 3 — T1 `quick`, T2 `unspecified-low`, T3 `quick`
- **Wave 2**: 5 — T4-T7 `unspecified-high`, T8 `deep`
- **Wave 3**: 5 — T9-T11 `quick`, T12-T13 `unspecified-low`
- **Wave 4**: 5 — T14 `unspecified-high`, T15 `quick`, T16 `unspecified-high`, T17-T18 `unspecified-low`
- **Wave 5**: 2 — T19-T20 `unspecified-high`
- **FINAL**: 4 — F1 `oracle`, F2-F3 `unspecified-high`, F4 `deep`

---

## TODOs

- [x] 1. **Minute Data Test Fixtures**
- [x] 2. **Write Failing Tests for All 10 New Signals**
- [x] 3. **Signals __init__.py Export Skeleton**

---

- [x] 4. **IntradayVWAPSignal — VWAP + Deviation Bands**

  **What to do**:
  - Implement `IntradayVWAPSignal` in `analysis_v2/signals/intraday_signals.py`
  - VWAP = cumulative(price * volume) / cumulative(volume), computed bar-by-bar
  - Generate signals:
    - **Buy**: close crosses above VWAP from below, or price near VWAP - 2*std (oversold deviation)
    - **Sell**: close crosses below VWAP from above, or price near VWAP + 2*std (overbought deviation)
    - **Strength**: based on deviation distance from VWAP (further = stronger)
  - Parameters: `std_multiplier` (default 2.0), `lookback` for std calculation (default 20 bars)
  - Use `self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")`
  - Follow `SignalBase` pattern: return DataFrame with columns `date, type, direction, strength, metadata`
  - GREEN phase: make Task 2's `test_vwap_signal_*` tests pass

  **Must NOT do**:
  - Do not use numpy's weighted average (must be cumulative calculation like real VWAP)
  - Do not compute on daily data — minute bars only

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Financial math (VWAP + standard deviation + cross detection), moderate complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 5,6,7,8 — all independent signal implementations)
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 14 (orchestrator), Task 19 (integration test)
  - **Blocked By**: Task 3 (stubs exist)

  **References**:
  - `analysis_v2/signals/base.py:14-41` — `SignalBase` docstring with example (MA Cross pattern)
  - `analysis_v2/signals/cross.py` — Cross detection pattern: `cross_up()`, `cross_down()` from indicators
  - `analysis_v2/factors/intraday_pattern.py:27-64` — `OpeningReturnFactor.compute()` — minute data fetch + calculation pattern
  - `analysis_v2/indicators/` — Check for existing `sma`, `std` functions to reuse

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_intraday_signals.py::test_vwap_signal_returns_bullish -v` → PASS
  - [ ] `pytest tests/test_intraday_signals.py::test_vwap_signal_returns_bearish -v` → PASS
  - [ ] Signal registers with `name = "vwap"`, `signal_type = "intraday"`

  **QA Scenarios**:
  ```
  Scenario: VWAP generates buy when close crosses above
    Tool: Bash (pytest)
    Preconditions: mock minute data with close crossing VWAP from below
    Steps:
      1. pytest tests/test_intraday_signals.py::test_vwap_signal_returns_bullish -v
    Expected Result: At least one signal with direction="buy", strength > 0
    Failure Indicators: Empty result, wrong direction, zero strength
    Evidence: .sisyphus/evidence/task-4-vwap-buy.txt

  Scenario: VWAP handles flat market (close = VWAP)
    Tool: Bash (pytest)
    Preconditions: mock minute data with all close = VWAP (flat price)
    Steps:
      1. pytest tests/test_intraday_signals.py::test_vwap_signal_flat -v
    Expected Result: Returns empty DataFrame or signals with strength ~0
    Evidence: .sisyphus/evidence/task-4-vwap-flat.txt
  ```

  **Commit**: YES
  - Message: `feat(signals): implement IntradayVWAPSignal with deviation bands`
  - Files: `analysis_v2/signals/intraday_signals.py`

- [x] 5. **IntradayMomentumSignal — Intraday Rate-of-Change**

  **What to do**:
  - Implement `IntradayMomentumSignal` in `analysis_v2/signals/intraday_signals.py`
  - Compute Rate-of-Change (RoC) on 5-min closes: `RoC = (close_t - close_{t-N}) / close_{t-N}`
  - Parameters: `window` (default 12 bars = 1 hour), `overbought` threshold (default 0.02 = 2%), `oversold` threshold (default -0.02)
  - Also detect momentum divergence: price making new high but RoC decreasing → sell signal
  - Signals:
    - **Buy**: RoC crosses above 0 from negative (momentum turning positive) OR RoC oversold
    - **Sell**: RoC crosses below 0 from positive OR RoC overbought OR bearish divergence
  - GREEN phase: pass `test_momentum_*` tests

  **Must NOT do**:
  - Do not use daily data for momentum — must be on minute bars
  - Do not look-ahead — RoC at bar i only uses bars 0..i

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Financial math + divergence detection logic, moderate complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4,6,7,8)
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 14, Task 19
  - **Blocked By**: Task 3

  **References**:
  - `analysis_v2/factors/intraday_pattern.py:100-131` — `IntradayReversalFactor.compute()` pattern
  - `analysis_v2/signals/trend_signals.py:17-80` — `ADXTrendSignal` — trend/momentum signal structure
  - `analysis_v2/signals/divergence.py` — Divergence detection pattern (RSIDivergenceSignal, MACDDivergenceSignal)

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_intraday_signals.py::test_momentum_overbought -v` → PASS
  - [ ] `pytest tests/test_intraday_signals.py::test_momentum_oversold -v` → PASS
  - [ ] Signal registers with `name = "intraday_momentum"`, `signal_type = "intraday"`

  **QA Scenarios**:
  ```
  Scenario: Momentum divergence generates sell signal
    Tool: Bash (pytest)
    Preconditions: Mock data with price rising but RoC declining
    Steps:
      1. pytest tests/test_intraday_signals.py::test_momentum_divergence -v
    Expected Result: At least one signal with direction="sell", type="intraday_momentum_divergence"
    Evidence: .sisyphus/evidence/task-5-momentum-div.txt
  ```

  **Commit**: YES
  - Message: `feat(signals): implement IntradayMomentumSignal with divergence`
  - Files: `analysis_v2/signals/intraday_signals.py`

- [x] 6. **VolumeProfileSignal — POC + Value Area**

  **What to do**:
  - Implement `VolumeProfileSignal` in `analysis_v2/signals/intraday_signals.py`
  - Build volume profile from 5-min bars:
    - Divide price range into N bins (default 20)
    - Accumulate volume per price bin
    - POC (Point of Control): price level with max volume
    - Value Area: price range containing 70% of total volume
  - Signals based on POC shifts:
    - **Buy**: POC rising (higher than previous period's POC) + close above value area high
    - **Sell**: POC falling + close below value area low
    - **Neutral/Hold**: POC inside value area, no clear shift
  - Parameters: `bins` (default 20), `value_area_pct` (default 0.70), `lookback` periods for POC comparison (default 12 bars)
  - GREEN phase: pass `test_volume_profile_*` tests

  **Must NOT do**:
  - Do not use daily volume data
  - Do not compute POC from tick data — minute bar volume is sufficient

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Complex volume profiling algorithm (binning, POC shifting, value area), moderate-high complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4,5,7,8)
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 14, Task 19
  - **Blocked By**: Task 3

  **References**:
  - `analysis_v2/signals/volume_signals.py` — Volume-based signal patterns to follow
  - `analysis_v2/signals/breakthrough.py:13-60` — `VolumeBreakoutSignal` — volume analysis pattern
  - `analysis_v2/signals/support_resistance.py` — Price level detection patterns (similar concept to POC)

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_intraday_signals.py::test_volume_profile_poc_shift -v` → PASS
  - [ ] Signal registers with `name = "volume_profile"`, `signal_type = "intraday"`

  **QA Scenarios**:
  ```
  Scenario: Rising POC with close above value area generates buy
    Tool: Bash (pytest)
    Preconditions: Mock data where POC shifts upward and close breaks above value area high
    Steps:
      1. pytest tests/test_intraday_signals.py::test_volume_profile_poc_shift -v
    Expected Result: Signal with direction="buy", strength > 0.5
    Evidence: .sisyphus/evidence/task-6-profile-buy.txt

  Scenario: Empty minute data returns empty result
    Tool: Bash (pytest)
    Preconditions: Mock data source returning empty DataFrame
    Steps:
      1. pytest tests/test_intraday_signals.py::test_volume_profile_empty -v
    Expected Result: Returns empty DataFrame with correct columns, no crash
    Evidence: .sisyphus/evidence/task-6-profile-empty.txt
  ```

  **Commit**: YES
  - Message: `feat(signals): implement VolumeProfileSignal with POC shift detection`
  - Files: `analysis_v2/signals/intraday_signals.py`

- [x] 7. **IntradayBreakoutSignal — Minute-Level Breakout**

  **What to do**:
  - Implement `IntradayBreakoutSignal` in `analysis_v2/signals/intraday_signals.py`
  - Compute two breakout indicators on 5-min bars:
    - Donchian Channel: `upper = HHV(high, N)`, `lower = LLV(low, N)`
    - ATR-based bands: `upper = close + K * ATR`, `lower = close - K * ATR`
  - Parameters: `donchian_window` (default 20 bars), `atr_window` (default 14), `atr_multiplier` (default 2.0)
  - Combine breakouts: if BOTH Donchian AND ATR-band confirm → high conviction
  - Signal generation:
    - **Buy**: close > Donchian upper AND close > ATR upper
    - **Sell**: close < Donchian lower AND close < ATR lower
    - Strength proportional to breakout distance / ATR
  - GREEN phase: pass `test_breakout_*` tests

  **Must NOT do**:
  - Do not use daily ATR — compute on minute bars
  - Do not reuse daily SuperTrend/Bollinger — this is minute-specific

  **Recommended Agent Profile**:
  - **Category**: `unspecified-high`
    - Reason: Multi-indicator breakout logic (Donchian + ATR), moderate complexity
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4,5,6,8)
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 14, Task 19
  - **Blocked By**: Task 3

  **References**:
  - `analysis_v2/indicators/` — Check existing `hhv`, `llv`, `atr` implementations
  - `analysis_v2/signals/breakthrough.py:13-60` — `VolumeBreakoutSignal` — breakout signal structure
  - `analysis_v2/signals/trend_signals.py` — SuperTrend / Donchian existing implementations (different timeframe though)

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_intraday_signals.py::test_breakout_high -v` → PASS
  - [ ] Signal registers with `name = "intraday_breakout"`, `signal_type = "intraday"`

  **QA Scenarios**:
  ```
  Scenario: Donchian + ATR dual breakout generates buy
    Tool: Bash (pytest)
    Preconditions: Mock data with price breaking above both Donchian upper and ATR upper
    Steps:
      1. pytest tests/test_intraday_signals.py::test_breakout_high -v
    Expected Result: Signal direction="buy", strength > 0.5
    Evidence: .sisyphus/evidence/task-7-breakout-buy.txt
  ```

  **Commit**: YES
  - Message: `feat(signals): implement IntradayBreakoutSignal (Donchian + ATR)`
  - Files: `analysis_v2/signals/intraday_signals.py`

- [x] 8. **IntradayMTFSignal — Multi-Frequency Confirmation**

  **What to do**:
  - Implement `IntradayMTFSignal` in `analysis_v2/signals/intraday_signals.py`
  - Fetches 3 timeframes: 5-min (primary), 15-min, 30-min bars via `get_stock_minute()` with different `freq` params
  - Resamples 5-min data to 15-min and 30-min internally (since todx may only support one freq per call)
  - Computes RSI(14) on each timeframe
  - Signal logic:
    - **Buy (high conviction)**: RSI oversold (<30) on ALL 3 timeframes aligned → strength 1.0
    - **Buy (medium)**: RSI oversold on 5-min + one higher timeframe → strength 0.7
    - **Buy (low)**: RSI oversold on 5-min only → strength 0.4
    - Same for overbought → sell
  - Parameters: `rsi_window` (default 14), `oversold` (30), `overbought` (70)
  - GREEN phase: pass `test_mtf_resonance` test

  **Must NOT do**:
  - Do not make 3 separate API calls — fetch once then resample
  - Do not use daily/weekly MTF — this is intraday minutes only

  **Recommended Agent Profile**:
  - **Category**: `deep`
    - Reason: Multi-timeframe resampling + cross-frequency signal alignment, higher complexity than single-signal tasks
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 4,5,6,7)
  - **Parallel Group**: Wave 2
  - **Blocks**: Task 14, Task 19
  - **Blocked By**: Task 3

  **References**:
  - `analysis_v2/signals/multi_timeframe.py:95-190` — `MTFRSISignal` — existing multi-timeframe RSI pattern (daily+weekly resample)
  - `analysis_v2/signals/multi_timeframe.py:9-15` — `_get_weekly()` resample helper — adapt to `resample('15T')` for 15-min bars
  - `analysis_v2/data/abstract_data_source.py:20` — `MinuteFreq` type: `Literal["1min", "5min", "15min", "30min", "60min"]`

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_intraday_signals.py::test_mtf_resonance -v` → PASS
  - [ ] 3-timeframe alignment produces strength=1.0 when all agree
  - [ ] Signal registers with `name = "intraday_mtf"`, `signal_type = "intraday"`

  **QA Scenarios**:
  ```
  Scenario: Triple timeframe alignment generates strong buy
    Tool: Bash (pytest)
    Preconditions: Mock 5-min data that resamples to RSI<30 on 5/15/30min
    Steps:
      1. pytest tests/test_intraday_signals.py::test_mtf_resonance -v
    Expected Result: Signal direction="buy", strength >= 0.9, metadata contains 3 timeframe RSI values
    Failure Indicators: strength < 0.9, missing metadata fields
    Evidence: .sisyphus/evidence/task-8-mtf-resonance.txt

  Scenario: Single timeframe only gives weak signal
    Tool: Bash (pytest)
    Preconditions: Mock data where RSI oversold only on 5-min
    Steps:
      1. pytest tests/test_intraday_signals.py::test_mtf_weak -v
    Expected Result: Signal direction="buy", strength 0.4 (weak)
    Evidence: .sisyphus/evidence/task-8-mtf-weak.txt
  ```

  **Commit**: YES
  - Message: `feat(signals): implement IntradayMTFSignal (5min/15min/30min RSI)`
  - Files: `analysis_v2/signals/intraday_signals.py`

---

- [x] 9. MinuteMACrossSignal

  **What to do**: Implement MinuteMACrossSignal in minute_signals.py. Copy MACrossSignal logic but call get_stock_minute() instead of get_stock_daily(). Params: fast=5, slow=20. Buy: fast MA crosses above slow. Sell: fast crosses below slow. Name: "minute_ma_cross".

  **Must NOT do**: Do not modify existing MACrossSignal.

  **Recommended Agent Profile**:
  - **Category**: `quick` — Reason: Copy-adapt of existing signal with data source change
  - **Skills**: []

  **Parallelization**:
  - **Can Run In Parallel**: YES (with Tasks 10-13)
  - **Parallel Group**: Wave 3
  - **Blocks**: Task 14
  - **Blocked By**: Task 3

  **References**:
  - `analysis_v2/signals/cross.py` — existing MACrossSignal logic
  - `analysis_v2/indicators/` — ma(), cross_up(), cross_down()

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_minute_signals.py::test_minute_ma_cross_buy -v` => PASS

  **QA Scenarios**: pytest tests/test_minute_signals.py::test_minute_ma_cross_buy -v => PASS (direction=buy). Evidence: .sisyphus/evidence/task-9-ma-cross.txt

  **Commit**: YES — `feat(signals): implement MinuteMACrossSignal` — minute_signals.py

- [x] 10. MinuteRSISignal

  **What to do**: Implement MinuteRSISignal in minute_signals.py. Copy RSISignal but use get_stock_minute(). Params: window=14, overbought=70, oversold=30. Buy: RSI crosses above 30. Sell: RSI crosses below 70. Name: "minute_rsi".

  **Must NOT do**: Do not modify existing RSISignal.

  **Recommended Agent Profile**: `quick` — Reason: Copy-adapt, straightforward
  **Parallelization**: YES (Tasks 9,11-13), Wave 3, blocks Task 14, blocked by Task 3
  **References**: Existing RSISignal class, indicators/rsi(), MTFRSISignal structure

  **Acceptance**: `pytest tests/test_minute_signals.py::test_minute_rsi_oversold_buy -v` => PASS

  **QA Scenarios**: pytest => direction=buy, rsi_value < 30 in metadata. Evidence: task-10-rsi.txt

  **Commit**: YES — `feat(signals): implement MinuteRSISignal` — minute_signals.py

- [x] 11. MinuteMACDSignal

  **What to do**: Implement MinuteMACDSignal in minute_signals.py. Copy MACDSignal but use get_stock_minute(). Params: fast=12, slow=26, signal=9. Buy: DIF crosses above DEA. Sell: DIF crosses below DEA. Name: "minute_macd".

  **Must NOT do**: Do not modify existing MACDSignal.

  **Recommended Agent Profile**: `quick` — Copy-adapt
  **Parallelization**: YES (Tasks 9-10,12-13), Wave 3, blocks Task 14, blocked by Task 3
  **References**: Existing MACDSignal, indicators/macd(), MTFMACDSignal structure

  **Acceptance**: `pytest tests/test_minute_signals.py::test_minute_macd_bullish -v` => PASS

  **QA Scenarios**: pytest => direction=buy, dif > dea. Evidence: task-11-macd.txt

  **Commit**: YES — `feat(signals): implement MinuteMACDSignal` — minute_signals.py

- [x] 12. MinuteBollingerBreakoutSignal

  **What to do**: Implement MinuteBollingerBreakoutSignal in minute_signals.py. Copy BollingerBreakoutSignal but use get_stock_minute(). Params: window=20, num_std=2.0. Buy: close near lower band + volume increasing. Sell: close near upper band. Name: "minute_bollinger_breakout".

  **Must NOT do**: Do not modify existing BollingerBreakoutSignal.

  **Recommended Agent Profile**: `unspecified-low` — Copy-adapt with volume confirmation
  **Parallelization**: YES (Tasks 9-11,13), Wave 3, blocks Task 14, blocked by Task 3
  **References**: Existing BollingerBreakoutSignal, indicators/boll(), MTFBollingerSignal

  **Acceptance**: `pytest tests/test_minute_signals.py::test_minute_bollinger_lower_bounce -v` => PASS

  **QA Scenarios**: pytest => direction=buy, strength > 0. Evidence: task-12-bollinger.txt

  **Commit**: YES — `feat(signals): implement MinuteBollingerBreakoutSignal` — minute_signals.py

- [x] 13. MinuteVolumeBreakoutSignal

  **What to do**: Implement MinuteVolumeBreakoutSignal in minute_signals.py. Copy VolumeBreakoutSignal but use get_stock_minute(). Params: window=20, multiplier=2.0. Buy: volume > avg*multiplier AND close > prev_close. Sell: volume > avg*multiplier AND close < prev_close. Name: "minute_volume_breakout".

  **Must NOT do**: Do not modify existing VolumeBreakoutSignal.

  **Recommended Agent Profile**: `unspecified-low` — Copy-adapt
  **Parallelization**: YES (Tasks 9-12), Wave 3, blocks Task 14, blocked by Task 3
  **References**: VolumeBreakoutSignal in breakthrough.py, volume_signals.py patterns

  **Acceptance**: `pytest tests/test_minute_signals.py::test_minute_volume_surge -v` => PASS

  **QA Scenarios**: pytest => direction=buy, volume_ratio > 2.0. Evidence: task-13-volume.txt

  **Commit**: YES — `feat(signals): implement MinuteVolumeBreakoutSignal` — minute_signals.py

---

- [x] 14. MinuteSignalOrchestrator

  **What to do**: Create `analysis_v2/timing_engine/minute_orchestrator.py`. A new orchestrator parallel to SignalOrchestrator but designed for minute signals. Registers all 10 new minute signals (5 intraday-native + 5 enhanced). Method: detect_all(symbols, signal_names=None, end_date=None) -> Dict[str, List[SignalResult]]. Accepts a date string for end_date (e.g. "2026-04-30"). Uses get_stock_minute() internally via signal.data_source. TDD: write test first in tests/test_minute_orchestrator.py.

  **Must NOT do**: Do not modify SignalOrchestrator. Do not register daily signals.

  **Recommended Agent Profile**: `unspecified-high` — New orchestrator with signal wiring, moderate complexity
  **Parallelization**: NO — Wave 4, depends on all signal tasks
  **Blocks**: Task 16, Task 19
  **Blocked By**: Tasks 4-13 (all signals implemented)

  **References**:
  - `analysis_v2/timing_engine/orchestrator.py:49-136` — SignalOrchestrator pattern to follow
  - `analysis_v2/timing_engine/orchestrator.py:38-46` — SignalResult dataclass
  - `analysis_v2/signals/base.py:83-163` — SignalDetector.register() pattern

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_minute_orchestrator.py::test_detect_all_returns_results -v` => PASS
  - [ ] `pytest tests/test_minute_orchestrator.py::test_detect_specific_signal -v` => PASS

  **QA Scenarios**: pytest => returns Dict[str, List[SignalResult]] with correct structure. Evidence: task-14-orchestrator.txt

  **Commit**: YES — `feat(timing): add MinuteSignalOrchestrator` — minute_orchestrator.py

- [x] 15. Config: MINUTE_SIGNALS + Scheduler Events

  **What to do**: In `analysis_v2/timing_engine/config.py`: (1) Add MINUTE_SIGNALS list containing all 10 signal names. (2) Add minute_scan schedule config (interval_seconds=60 default, during market hours 09:30-15:00). In `analysis_v2/timing_engine/scheduler.py`: Add "minute_scan" event type to SchedulerEvent, add schedule entry for minute scans.

  **Must NOT do**: Do not change existing PRE_MARKET_SIGNALS or INTRADAY_SIGNALS. Do not change existing schedule times.

  **Recommended Agent Profile**: `quick` — Config additions, straightforward
  **Parallelization**: YES (with Task 14, 18)
  **Parallel Group**: Wave 4
  **Blocks**: Task 16
  **Blocked By**: Tasks 4-13 (need signal names)

  **References**:
  - `analysis_v2/timing_engine/config.py:49-74` — PRE_MARKET_SIGNALS, INTRADAY_SIGNALS pattern
  - `analysis_v2/timing_engine/config.py:14-25` — ScheduleConfig dataclass
  - `analysis_v2/timing_engine/scheduler.py` — TimeBasedScheduler event handling

  **Acceptance Criteria**:
  - [ ] `python -c "from analysis_v2.timing_engine.config import MINUTE_SIGNALS; print(len(MINUTE_SIGNALS))"` => 10
  - [ ] Scheduler recognizes "minute_scan" event type

  **QA Scenarios**: python import => MINUTE_SIGNALS has 10 entries. Evidence: task-15-config.txt

  **Commit**: YES — `feat(timing): add MINUTE_SIGNALS config and minute_scan event` — config.py, scheduler.py

- [x] 16. TimingEngine.run_minute_scan()

  **What to do**: Add run_minute_scan(symbol=None, date=None) method to TimingEngine. Creates a MinuteSignalOrchestrator instance. Calls detect_all with MINUTE_SIGNALS. Aggregates results via VotingAggregator. Returns (VoteSummary, TradingDecision). Wire into _handle_event: when event_type="minute_scan", call _on_minute_scan(). Write TDD test first.

  **Must NOT do**: Do not change run_intraday_scan() or run_pre_market_scan(). Do not reuse daily SignalOrchestrator.

  **Recommended Agent Profile**: `unspecified-high` — Engine integration with orchestrator + voter wiring
  **Parallelization**: NO — Wave 4, last task in this wave
  **Parallel Group**: Wave 4
  **Blocks**: Task 19
  **Blocked By**: Task 14 (orchestrator), Task 15 (config)

  **References**:
  - `analysis_v2/timing_engine/engine.py:110-133` — run_intraday_scan() pattern to follow
  - `analysis_v2/timing_engine/engine.py:89-108` — run_pre_market_scan() pattern
  - `analysis_v2/timing_engine/engine.py:179-189` — _handle_event() dispatch

  **Acceptance Criteria**:
  - [ ] `engine.run_minute_scan("000001", "2026-04-30")` returns (VoteSummary, TradingDecision) tuple
  - [ ] `engine._handle_event(SchedulerEvent(type="minute_scan",...))` triggers _on_minute_scan

  **QA Scenarios**:
  ```
  Scenario: run_minute_scan returns valid decision
    Tool: Bash (python)
    Steps:
      1. python -c "from analysis_v2.timing_engine import TimingEngine; engine = TimingEngine(); result = engine.run_minute_scan('000001', '2026-04-30'); print(result)"
    Expected Result: Prints (VoteSummary(...), TradingDecision(...))
    Evidence: .sisyphus/evidence/task-16-scan.txt
  ```

  **Commit**: YES — `feat(timing): add run_minute_scan() to TimingEngine` — engine.py

- [x] 17. Signals __init__.py Final Export

  **What to do**: Update analysis_v2/signals/__init__.py to export all 10 new signal classes. Add to __all__ list. Update timing_engine/__init__.py to export MinuteSignalOrchestrator, MINUTE_SIGNALS.

  **Must NOT do**: Do not remove any existing exports.

  **Recommended Agent Profile**: `quick` — Export wiring only
  **Parallelization**: NO — Wave 4, straightforward
  **Parallel Group**: Wave 4
  **Blocks**: None
  **Blocked By**: Tasks 4-16

  **References**: Existing signals/__init__.py, timing_engine/__init__.py

  **Acceptance Criteria**:
  - [ ] `from analysis_v2.signals import IntradayVWAPSignal, MinuteMACrossSignal` succeeds
  - [ ] `from analysis_v2.timing_engine import MinuteSignalOrchestrator, MINUTE_SIGNALS` succeeds

  **QA Scenarios**: python imports => no ImportError. Evidence: task-17-exports.txt

  **Commit**: YES — `feat(export): add minute signals to public API` — signals/__init__.py, timing_engine/__init__.py

- [x] 18. Cross-Validator Minute Integration

  **What to do**: Add minute resonance pairs to RESONANCE_PAIRS in config. E.g. ("vwap", "intraday_momentum", "VWAP+动量共振"), ("minute_ma_cross", "minute_volume_breakout", "分钟均线+放量共振"). Add validate_minute() method to CrossValidator (or reuse existing validate() with MinuteSignalOrchestrator). Ensure cross_validator can work with both daily and minute orchestrators.

  **Must NOT do**: Do not break existing RESONANCE_PAIRS.

  **Recommended Agent Profile**: `unspecified-low` — Configuration extension
  **Parallelization**: YES (with Task 15)
  **Parallel Group**: Wave 4
  **Blocks**: None
  **Blocked By**: Tasks 4-14 (need signal names)

  **References**:
  - `analysis_v2/timing_engine/config.py:81-90` — RESONANCE_PAIRS pattern
  - `analysis_v2/timing_engine/cross_validator.py:22-101` — CrossValidator.validate()

  **Acceptance Criteria**:
  - [ ] RESONANCE_PAIRS includes at least 3 minute-specific pairs
  - [ ] CrossValidator works with MinuteSignalOrchestrator

  **QA Scenarios**: python => cross-validate with minute signals returns ResonanceResult list. Evidence: task-18-resonance.txt

  **Commit**: YES — `feat(timing): add minute resonance pairs to cross-validator` — config.py

---

- [x] 19. End-to-End Integration Test

  **What to do**: Create tests/test_minute_integration.py. Test full pipeline: TimingEngine with mock minute data source -> run_minute_scan() -> valid decision output -> cross-validate with minute resonance pairs. Test edge cases: empty data, missing columns, pre-market (no minute data yet), after-hours. Test with real output formatter.

  **Must NOT do**: Do not require real network calls — use mock data source throughout.

  **Recommended Agent Profile**: `unspecified-high` — Integration test orchestration
  **Parallelization**: NO — Wave 5, final test
  **Parallel Group**: Wave 5
  **Blocks**: Task F3 (QA execution)
  **Blocked By**: Tasks 14-18

  **References**:
  - `tests/test_integration_ci.py` — existing integration test pattern
  - `tests/test_full_pipeline.py` — full pipeline test
  - `analysis_v2/timing_engine/engine.py:31-233` — full TimingEngine API

  **Acceptance Criteria**:
  - [ ] `pytest tests/test_minute_integration.py -v` => ALL PASS
  - [ ] Integration test covers: happy path, empty data, error handling

  **QA Scenarios**: pytest test_minute_integration.py -v => 5+ tests pass. Evidence: task-19-integration.txt

  **Commit**: YES — `test(minute): add end-to-end integration tests` — test_minute_integration.py

- [x] 20. Regression Test: Daily Signals Unaffected

  **What to do**: Run ALL existing signal tests to verify no breakage. pytest tests/test_signals_*.py -v. Run timing_engine tests if any exist. Verify SignalBase, SignalDetector, SignalOrchestrator still work exactly as before. If any test fails: fix before marking complete. Also run test_minute_orchestrator tests to verify minute pipeline works.

  **Must NOT do**: Do not skip any existing tests. Do not "fix" existing tests by modifying them — if they break, the minute code change is at fault.

  **Recommended Agent Profile**: `unspecified-high` — Regression safety check
  **Parallelization**: NO — Wave 5
  **Parallel Group**: Wave 5
  **Blocks**: None
  **Blocked By**: All implementation tasks

  **References**: All test files in tests/ directory

  **Acceptance Criteria**:
  - [ ] All pre-existing tests that passed before still pass
  - [ ] `pytest tests/test_signals_quick.py tests/test_signals_attributes.py -v` => PASS
  - [ ] `pytest tests/test_minute_signals.py tests/test_intraday_signals.py tests/test_minute_orchestrator.py tests/test_minute_integration.py -v` => ALL PASS

  **QA Scenarios**: pytest tests/ -k "signals" -v => 0 unexpected failures. Evidence: task-20-regression.txt

  **Commit**: NO (verification only)

---

## Final Verification Wave

- [x] F1. Plan Compliance Audit — `oracle`

  Read the plan end-to-end. Verify: all 10 signal classes exist (read files), MINUTE_SIGNALS has 10 entries, run_minute_scan() exists on TimingEngine, MinuteSignalOrchestrator exists. Check all "Must NOT" constraints: SignalBase unchanged, SignalOrchestrator unchanged, no tick data, no external dependencies.
  Output: Must Have [N/N] | Must NOT Have [N/N] | Tasks [N/N] | VERDICT: APPROVE/REJECT

- [x] F2. Code Quality Review — `unspecified-high`

  Run all tests: `pytest tests/ -k "minute or intraday" -v`. Review changed files for: as any, empty catches, console.log (print in py), commented-out code, unused imports. Check AI slop: excessive comments, over-abstraction, generic names.
  Output: Tests [N pass/N fail] | Files [N clean/N issues] | VERDICT

- [x] F3. Real QA Execution — `unspecified-high`

  Execute ALL QA scenarios from ALL tasks. Run pytest for each test file. Check evidence files exist. Run integration pipeline with mock data source. Verify outputs match expected format (VoteSummary, TradingDecision, ResonanceResult).
  Output: Scenarios [N/N pass] | Integration [N/N] | Evidence [N files] | VERDICT

- [x] F4. Scope Fidelity Check — `deep`

  For each task: read "What to do", read actual diff. Verify 1:1 — everything planned was built, nothing beyond plan. Check "Must NOT do" compliance. Detect cross-task contamination. Flag unaccounted changes.
  Output: Tasks [N/N compliant] | Contamination [CLEAN/N issues] | VERDICT

---

## Commit Strategy

- **Wave 1**: 3 commits — `test(minute): add minute OHLCV test fixtures` / `test(minute): write RED tests for 10 minute signals` / `feat(signals): add intraday_signals and minute_signals module stubs`
- **Wave 2**: 5 commits — one per signal (VWAP, Momentum, VolumeProfile, Breakout, MTF)
- **Wave 3**: 5 commits — one per signal (MA Cross, RSI, MACD, Bollinger, Volume)
- **Wave 4**: 5 commits — orchestrator, config, engine, exports, resonance
- **Wave 5**: 1 commit — integration test

---

## Success Criteria

### Verification Commands
```bash
# Unit tests for minute signals
pytest tests/test_intraday_signals.py tests/test_minute_signals.py -v

# Orchestrator integration
pytest tests/test_minute_orchestrator.py -v

# End-to-end
pytest tests/test_minute_integration.py -v

# Regression (daily signals unaffected)
pytest tests/test_signals_quick.py tests/test_signals_attributes.py -v

# Full test suite
pytest tests/ -v
```

### Final Checklist
- [ ] 10 minute signal classes implemented and tested
- [ ] MinuteSignalOrchestrator operational
- [ ] TimingEngine.run_minute_scan() returns valid decisions
- [ ] Scheduler supports minute_scan events
- [ ] All existing daily signals and tests unaffected
- [ ] MINUTE_SIGNALS config has 10 entries
- [ ] Cross-validator supports minute resonance pairs
- [ ] Zero modifications to SignalBase
- [ ] Zero modifications to SignalOrchestrator