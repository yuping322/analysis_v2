# 刁钻角度测试用例报告

**执行时间**: 2026-05-23 19:45 UTC
**测试文件**: 
- `/tmp/test_edge_case_signal_accumulator_20260523.py`
- `/tmp/test_edge_case_bar_builder_20260523.py`
- `/tmp/test_edge_case_backtesting_position_20260523.py`
**测试框架**: Python 3.10 直接执行（绕过包导入链）
**执行环境**: Linux VM (Python 3.10.12)

---

## 选择的测试角度

本次测试选择了 3 个此前测试套件完全未覆盖的角度：

### 角度 1: SignalAccumulator 衰减和过期逻辑

**选择原因**: `timing_engine/signal_accumulator.py` 是择时引擎的核心组件，但此前 `timing_engine/tests/` 中没有任何测试覆盖此模块。信号衰减和过期逻辑容易出现 off-by-one 错误。

**关键发现**:
- 衰减逻辑本身正确：`strength = original_strength * decay^age`
- 过期逻辑正确：`age >= window` 时信号被删除
- **BUG**: `size` 属性返回的是 symbol 数量，而非信号总数

### 角度 2: BarBuilder 时间边界处理

**选择原因**: `timing_engine/bar_builder.py` 的 `_round_to_bar` 函数处理 A 股交易时间边界（开盘、午休、收盘），此前无边界测试。

**覆盖场景**:
- 开盘前/后的 tick
- 午休边界 (11:30 / 13:00)
- 不同频率 bar 的取整
- 批量数据异常处理

### 角度 3: Position 和 Trade Analysis 边界

**选择原因**: `backtesting/position.py` 此前无边界测试，直接影响交易决策。

**覆盖场景**:
- 空持仓/单笔交易
- 部分卖出
- 跨年/当天买卖
- Active share 计算

---

## 测试结果摘要

| 测试类 | 测试数 | 通过 | 失败 | 错误 | 发现 Bug |
|--------|--------|------|------|------|----------|
| SignalAccumulator 衰减逻辑 | 5 | 4 | 1 | 0 | Yes |
| SignalAccumulator 线程安全 | 2 | 2 | 0 | 0 | No |
| SignalAccumulator 边界数据 | 3 | 3 | 0 | 0 | No |
| BarBuilder 时间边界 | 7 | 7 | 0 | 0 | No |
| BarBuilder 频率边界 | 2 | 2 | 0 | 0 | No |
| Position 分析边界 | 5 | 5 | 0 | 0 | No |
| Holdings 快照边界 | 4 | 4 | 0 | 0 | No |
| Active Share 计算 | 2 | 2 | 0 | 0 | No |
| **总计** | **30** | **29** | **1** | **0** | **1** |

---

## 各测试用例详情

### 角度 1: SignalAccumulator 衰减和过期逻辑

#### 测试 1.1: 信号在 window 边界过期 ✓ PASS

```
window=3, decay=0.5, expire_strength=0.01

Feed 1: age=0, strength=0.8
Feed 2: age=1, strength=0.4 (0.8 * 0.5^1)
Feed 3: age=2, strength=0.2 (0.8 * 0.5^2)
Feed 4: age=3 >= window(3) → 信号过期，返回 0 个信号
```

**结论**: 衰减和过期逻辑正确实现。

#### 测试 1.2: 信号刷新重置 age ✓ PASS

```
初始信号 strength=0.8
3 次空 feed 后 age=3
重新注入 strength=0.6 的同名信号
结果: age=0, strength=0.6
```

**结论**: 同类信号刷新时正确重置 age 和 strength。

#### 测试 1.3: 不同方向信号共存 ✓ PASS

```
buy_sig: direction="buy", strength=0.8
sell_sig: direction="sell", strength=0.7
结果: 两个信号都保留（不同 key）
```

**结论**: 不同方向的信号按 `(signal_name, direction)` 区分，共存正确。

#### 测试 1.4: 并发访问安全 ✓ PASS

```
5 个线程同时 feed 到不同 symbol
结果: 0 错误，acc.size == 5
```

**结论**: `threading.Lock` 正确保护了并发访问。

#### 测试 1.5: size 属性 bug ✗ FAIL

```python
# 测试场景
acc.feed("SYM0", [sig0])  # SYM0 有 1 个信号
acc.feed("SYM1", [sig1])  # SYM1 有 1 个信号
acc.feed("SYM0", [])      # SYM0 信号过期（age>=window）
acc.feed("SYM1", [])      # SYM1 信号过期（age>=window）

# 预期: acc.size == 0
# 实际: acc.size == 2  ← BUG!
```

**根因**: `size` 属性返回 `len(self._signals)`，即有数据的 symbol 数量。
当 symbol 的信号过期后，`_signals[sym]` 变成空字典 `{}`，但 key 仍然存在。

---

### 角度 2: BarBuilder 时间边界

所有 9 个边界测试均通过，说明 `_round_to_bar` 函数对 A 股交易时间边界的处理正确：

| 场景 | 输入 | 预期 | 实际 |
|------|------|------|------|
| 开盘前 | 569 分钟 (9:29) | 570 (9:30) | ✓ |
| 开盘时间 | 570 分钟 (9:30) | 570 (9:30) | ✓ |
| 午休开始 | 690 分钟 (11:30) | 780 (13:00) | ✓ |
| 午休中 | 691 分钟 (11:31) | 780 (13:00) | ✓ |
| 下午开盘 | 780 分钟 (13:00) | 780 (13:00) | ✓ |
| 收盘时间 | 900 分钟 (15:00) | 900 (15:00) | ✓ |
| 收盘后 | 901 分钟 (15:01) | 900 (15:00) | ✓ |
| 1min 频率 | 任意分钟 | 向下取整 | ✓ |
| 15min 频率 | 570-584 分钟 | 570 (9:30) | ✓ |

---

### 角度 3: Position 和 Trade Analysis

所有边界测试均通过：

| 测试 | 场景 | 结果 |
|------|------|------|
| 空交易列表 | `[]` | 返回空 DataFrame |
| 单笔买入 | 无卖出日期 | 正确处理 |
| 部分卖出 | 卖出量 < 买入量 | 正确处理 |
| 跨年交易 | 2023-12-28 → 2024-01-05 | 天数=8 |
| 当天买卖 | 同一天 T+0 | 天数=0 |
| 极端价格 | 1元股涨到100元 | 无溢出 |
| Active Share | 完全相同组合 | = 0 |
| Active Share | 完全不同组合 | = 1 |

---

## 发现的 Bug

### Bug 1: SignalAccumulator.size 属性返回错误的计数 ⚠️ P2

**严重等级**: P2
**位置**: `analysis_v2/timing_engine/signal_accumulator.py` 第 89-90 行

```python
@property
def size(self) -> int:
    return len(self._signals)  # BUG: 返回 symbol 数量，不是信号数量
```

**问题描述**: 
- `self._signals` 是 `dict[str, dict[tuple[str, str], SignalResult]]` 类型
- `len(self._signals)` 返回的是第一层 key 的数量（symbol 数量）
- 当一个 symbol 的所有信号过期后，`_signals[sym]` 变成空字典 `{}`，但 key 仍然存在
- 这导致 `size` 属性返回已"过期"的 symbol 计数，而非活跃信号数量

**复现步骤**:
```python
acc = SignalAccumulator(window=1, decay=0.5, expire_strength=0.01)
acc.feed("SYM0", [sig])  # SYM0 有信号
acc.feed("SYM1", [sig])  # SYM1 有信号
acc.feed("SYM0", [])      # SYM0 信号过期
acc.feed("SYM1", [])      # SYM1 信号过期

# 预期: acc.size == 0
# 实际: acc.size == 2
```

**建议修复**:
```python
@property
def size(self) -> int:
    # 返回所有活跃信号的总数，而非 symbol 数量
    return sum(len(v) for v in self._signals.values())
```

**实际影响**:
- 监控脚本可能误判活跃信号数量
- 可能导致决策逻辑错误（依赖 size 做判断时）

---

## 代码薄弱环节分析

### 1. SignalAccumulator.size 属性设计缺陷

`size` 属性返回的是 `self._signals` 字典的长度（symbol 数量），而不是活跃信号的总数。这是一个语义不一致的设计缺陷。

**建议**: 添加 `total_signals` 属性，或修改 `size` 的实现。

### 2. 缺少 SignalAccumulator 的单元测试

`timing_engine/tests/` 目录只有 `test_accumulating_data_source.py`、`test_bar_builder.py`、`test_replay_verifier.py`，完全缺少 `test_signal_accumulator.py`。

### 3. 测试环境依赖过深

由于 `analysis_v2` 包导入链涉及 `duckdb`、`numpy`、`pandas` 等依赖，测试必须在隔离环境中直接执行源代码，绕过了标准 pytest 框架。

---

## 测试文件清单

| 文件 | 描述 |
|------|------|
| `/tmp/test_edge_case_signal_accumulator_20260523.py` | SignalAccumulator 边界测试 |
| `/tmp/test_edge_case_bar_builder_20260523.py` | BarBuilder 边界测试 |
| `/tmp/test_edge_case_backtesting_position_20260523.py` | Position 分析边界测试 |
| `/tmp/edge-case-tests-2026-05-23-1945.md` | 本报告 |

---

## 后续建议

1. **修复 size 属性**: 修改为返回信号总数而非 symbol 数量
2. **补充单元测试**: 在 `timing_engine/tests/` 添加 `test_signal_accumulator.py`
3. **文档说明**: 明确 `size` 的语义，或添加 `active_signals` 属性
4. **清理过期 symbol**: 在清空信号时同时删除空的 symbol key（可选优化）
