# Edge Case Test Report: Signal Layer (signals/) — 2026-04-26 17:06

## 概述

本次测试针对 **`signals/` 模块的零测试覆盖**（来自 `test_quality_coverage_audit.md` 审计），
从病理数据角度刻意寻找信号检测代码中的 bug 和边界条件漏洞。

## 选择的测试角度及原因

**信号层边界数据 + 未来信息泄露 + 极端病理数据**

选择原因:
1. `test_quality_coverage_audit.md` 明确指出 `signals/` 下 **14 个信号类零测试覆盖**
2. `_find_local_extrema` 使用 `series.shift(-1)` 向后看，可能引入未来信息偏差
3. 信号 `detect()` 方法在空数据下返回无列的空 DataFrame（缺少 schema 一致性）
4. 信号强度计算涉及除法，可能存在除零/溢出风险

## 测试执行结果

```
总测试数: 20
通过: 18
失败: 2
```

---

## 发现的 Bug

### Bug #1: `_find_local_extrema` 在恒定价格下将所有点标记为局部高点

**文件:** `analysis_v2/signals/divergence.py`, `_find_local_extrema()` 函数

**测试:** `rsi_extrema_constant_prices`

**原因:** 当所有价格相同时，`series == rolling_max` 对所有元素都返回 True
（因为每个值都等于滚动最大值）。结合 `series >= series.shift(1)` 和
`series >= series.shift(-1)`（恒定值都相等），**每一个点**都被错误地标记为局部高点。

**代码路径:**
```python
rolling_max = series.rolling(window=5, center=True).max()
local_high = (series == rolling_max) & (series >= series.shift(1)) & (series >= series.shift(-1))
# 当 series = [100, 100, 100, ...], rolling_max = [100, 100, 100, ...]
# series == rolling_max → 全部 True
# series >= series.shift(1) → 全部 True（相等满足 >=）
# 结果: 所有点都是"局部高点"
```

**实际结果:** 60 个恒定价格点中，50 个（除去裁剪边界）被标记为局部高点，
而非预期的 0 个。

**修复建议:** 在 `series == rolling_max` 的判断中加入严格不等式条件，
或使用 `(series > series.shift(1)) | (series > series.shift(-1))` 等模式，
确保恒定值不会被误判为极值点。

---

### Bug #2: 信号 detect() 返回的空 DataFrame 缺少预期列

**文件:** `analysis_v2/signals/breakthrough.py`, `patterns.py`, `divergence.py` 等所有信号文件

**测试:** `test_signal_detect_empty_dataframe_schema`

**原因:** 所有信号类在空数据或数据不足时返回 `return pd.DataFrame()`，
但 `SignalBase` 的 docstring 明确规定 `detect()` 应返回包含列
`date, type, direction, strength, metadata` 的 DataFrame。

**实际结果:** 所有 12 个信号类返回的 `pd.DataFrame()` 没有任何列，
导致调用方无法依赖 schema 一致性（例如 `result.columns` 返回空列表，
`result['type']` 会抛出 KeyError）。

**受影响的信号类:**
- `VolumeBreakoutSignal`, `BreakoutSignal`, `HighLowSignal`, `BollingerBreakoutSignal`
- `GoldenCrossSignal`, `DeathCrossSignal`, `GapUpSignal`, `GapDownSignal`
- `ThreeRisingCandlesSignal`, `ThreeFallingCandlesSignal`
- `RSIDivergenceSignal`, `MACDDivergenceSignal`

**修复建议:** 在空数据返回路径使用带预期列的空 DataFrame:
```python
EMPTY_SCHEMA = pd.DataFrame(columns=['date', 'type', 'direction', 'strength', 'metadata'])
```

---

## 3 个测试用例摘要

| 测试 | 测试内容 | 预期行为 | 实际结果 |
|------|----------|----------|----------|
| `rsi_extrema_constant_prices` | RSI 背离检测在完全恒定价格下的极值判断 | 不应产生任何局部极值点 | **失败**: 50/60 个点被标记为局部高点 |
| `test_signal_detect_empty_dataframe_schema` | 12 个信号类在空数据下返回的 DataFrame schema 一致性 | 空 DataFrame 应包含 date/type/direction/strength/metadata 列 | **失败**: 所有信号返回无列的空 DataFrame |
| `detect_all_partial_crash` | SignalDetector.detect_all 在某信号崩溃时的容错行为 | 崩溃信号被跳过，其他信号结果保留 | **通过**: 正确实现了 try/except 容错 |

## 代码薄弱环节分析

1. **极值检测函数缺乏恒定值防御**: `_find_local_extrema` 没有处理"所有值相等"的退化情况，
   这在停牌、一字板、数据异常等场景下是完全可能出现的。

2. **API 契约未被强制执行**: `SignalBase.detect()` 的 docstring 规定了返回 schema，
   但没有任何机制（类型注解、运行时检查、测试）确保子类遵守这一契约。

3. **未来信息偏差风险**: `shift(-1)` 的存在意味着在实时回测中，
   `_find_local_extrema` 的判断依赖未来数据。虽然在 batch compute 中可能被接受，
   但文档中未说明这一限制。

4. **信号强度计算缺乏有限性检查**: 多个信号的 strength 计算涉及除法
   （如 `gap_pct / 0.02`），虽然在极端情况下 `min(..., 1.0)` 可以兜底，
   但 `inf / 0.02 = inf` 然后 `min(inf, 1.0) = 1.0` 的隐式行为缺乏显式测试验证。

## 备注

- 测试由于环境限制（Python 3.10 vs 3.14 venv、网络隔离无法安装包）无法通过 pytest 框架执行，
  改为提取关键逻辑后直接运行验证
- 测试文件 `tests/test_edge_case_signals_20260426.py` 仍然保持完整的 pytest 格式，
  在正确环境下可直接 `python -m pytest` 运行
- 本次提交不修复发现的 bug，仅记录
