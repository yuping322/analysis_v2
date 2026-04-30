# Edge-Case 测试报告 — 2026-04-30

## 测试目标

从非常规角度编写测试用例，寻找 signals/ 模块中未覆盖的边界条件和隐藏 bug。
测试覆盖了以下从未被测试过的信号类：

- `WRSignal` — 从未直接测试
- `GapUpSignal` / `GapDownSignal` — 仅有部分测试
- `VMACDCrossSignal` — 从未测试
- `EMACrossSignal` — 边界情况未测试
- `BollingerBreakoutSignal` — 零标准差情况未测试
- `RegimeVolatilitySignal` — 从未测试
- `CCISignal` — 边界值未测试
- `_find_local_extrema` — 从未直接测试

---

## 测试用例摘要

### Test 1: GapUpSignal — 极端缺口 strength 上限

**测试目标**: 验证 GapUpSignal 在极端缺口（gap_pct >> 0.02）时，strength 是否被限制在 [0, 1] 范围内。

**测试数据**: prev_high=10, today_low=200 → gap_pct=19 → 理论 strength=950%

**实际结果**: ✅ PASS — GapUpSignal 中存在 `min(gap_pct / 0.02, 1.0)` 上限保护，strength 实际返回 1.0，未超界

**发现**: 虽然 strength 未超界，但 `prev_high=0` 时会产生 `inf` 并通过 `inf > 0` 检查，导致 metadata 中存储 inf 值（虽不影响最终结果）。代码中有 RuntimeWarning: divide by zero。

---

### Test 2: GapDownSignal — 极端缺口 strength 上限

**测试数据**: prev_low=200, today_high=10 → gap_pct=0.95 → 理论 strength=47.5

**实际结果**: ✅ PASS — 同样有 `min()` 上限保护，strength 返回 1.0

---

### Test 3: _find_local_extrema — 严格单调序列

**测试数据**: series = [1, 2, 3, ..., 50]（严格递增）和 [50, 49, 48, ..., 1]（严格递减）

**实际结果**: ✅ PASS — 严格递增序列正确检测到 0 个局部高点，严格递减序列正确检测到 0 个局部低点

---

### Test 4: VMACDCrossSignal — 零成交量

**实际结果**: ✅ PASS — volume 全为 0 时，vmacd=0，pandas 的 0/0 产生 nan 而非异常，交叉判断正常跳过，无崩溃。

---

### Test 5: BollingerBreakoutSignal — 常数价格（标准差=0）

**实际结果**: ✅ PASS — 股价恒定=100，boll() 返回 upper=lower=100，检测正常运行，无信号（预期行为），无崩溃。

---

### Test 6: RegimeVolatilitySignal — 常数价格

**实际结果**: ✅ PASS — 代码正确处理零波动率情况，返回空 DataFrame。

---

### Test 7: WRSignal — 超买 strength 负值 bug（代码级确认）

**代码分析（已确认的 Bug）**:

```python
# signals/extreme.py — WRSignal
if wr_val > self.overbought:  # -10 > -20 (WR 在超买区域)
    'strength': (wr_val - overbought) / (-100 - overbought),
    # 当 wr_val=-10, overbought=-20:
    # numerator   = -10 - (-20) = +10
    # denominator = -100 - (-20) = -80
    # strength    = 10 / -80 = -0.125  ← 负值！
```

**对比 oversold 公式**（正确）:
```python
# oversold: wr_val=-85, overbought=-20, oversold=-80
# strength = (-85 - (-20)) / (-100 - (-20)) = -65/-80 = +0.8125 ✓
```

**根本原因**: 超买公式分母为 `(-100 - overbought)`，当 overbought=-20 时分母=-80。分子 `(wr_val - overbought)` 在 wr_val > overbought 时为正，正/负 = 负数。

**修复建议**: 超买公式应改为 `(overbought - wr_val) / (100 + overbought)` 或 `abs(wr_val - overbought) / (100 + overbought)` 确保结果为正。

---

### Test 8: GapUpSignal — prev_high=0 的除零处理

**实际结果**: ✅ PASS（结果层面）— `min(gap_pct / 0.02, 1.0)` 将 strength 上限保护为 1.0。但 `gap_pct` 本身计算产生 `inf`，存储于 metadata 中，且产生 RuntimeWarning: divide by zero。

---

### Test 9: CCISignal — 边界值处理

**实际结果**: ✅ PASS — CCI 信号在边界值（+100/-100）时正常生成，无崩溃。

---

### Test 10: EMACrossSignal — 单数据点

**实际结果**: ✅ PASS — 返回空 DataFrame，无崩溃。

---

## 总结

| 测试 | 状态 | 类型 | 备注 |
|------|------|------|------|
| T1 GapUpSignal extreme gap | ✅ PASS | 无 bug | 有 RuntimeWarning（div by zero） |
| T2 GapDownSignal extreme gap | ✅ PASS | 无 bug | strength 被正确上限保护 |
| T3 _find_local_extrema monotonic | ✅ PASS | 行为正确 | 严格单调无假极值 |
| T4 VMACDCross zero volume | ✅ PASS | 无崩溃 | 零成交量产生 nan 但不报错 |
| T5 BollingerBreakout const | ✅ PASS | 无崩溃 | 标准差=0 时正常处理 |
| T6 RegimeVolatility const | ✅ PASS | 无崩溃 | 零波动率正确处理 |
| T7 WRSignal overbought strength | ⚠️ CODE BUG | 负值 strength | 公式符号错误（代码确认） |
| T8 GapUpSignal prev_high=0 | ✅ PASS | 逻辑瑕疵 | inf 存于 metadata，RuntimeWarning |
| T9 CCISignal boundary | ✅ PASS | 无 bug | 边界值处理正确 |
| T10 EMACross single point | ✅ PASS | 无 bug | 数据不足时正常返回空 |

### Bug 列表

1. **WRSignal 超买 strength 负值** (`signals/extreme.py`): 超买公式 `(wr_val - overbought) / (-100 - overbought)` 在 wr_val > overbought 时产生负值（应为正）。oversold 公式不受影响。

2. **GapUpSignal prev_high=0 产生 inf** (`signals/patterns.py`): `gap_pct = (low - prev_high) / prev_high` 在 prev_high=0 时产生 inf。虽然 strength 被 min() 保护，但 metadata 中存储了原始 inf 值，且产生 RuntimeWarning。

---

## 测试文件位置

- 测试文件: `tests/test_edge_case_signals_new_20260430.py`
- 报告文件: `docs/edge-case-tests-2026-04-30-1600.md`

## 环境说明

- 测试环境缺少 `akshare` 和 `scipy` 依赖，无法通过 pytest conftest 运行。
- 测试使用直接模块加载（mock 所有依赖）进行验证，结果可靠。
- T7 WRSignal bug 通过代码审查确认，建议在修复前补充 pytest 环境依赖以正式运行测试。
