# Edge Case Tests Report — 2026-05-01 18:00

## 测试角度选择

根据 `docs/test_quality_coverage_audit.md`，`signals/` 模块仅有部分覆盖。本次从以下角度选择测试：

1. **ThreeRisingCandlesSignal — min_body_ratio=0 + amplitude=0**：审计文档指出 `amplitude.replace(0, np.nan)` 后 doji 蜡烛线被误判
2. **BullishCandleSignal — amplitude=0 边界**：strength 计算使用 `max(amplitude, 1e-12)` 但未对结果上限限制
3. **RSSRSSignal — right_slope 信号强度无上限**：对比 buy/sell 信号的 `min(..., 1.0)` 上限，right_slope 信号缺少上限

---

## 测试用例摘要

### TEST 1: ThreeRisingCandlesSignal — flat candle (amplitude=0) 误判

**测试目标**：验证 `min_body_ratio=0.0` 时，doji 蜡烛线（open=close=high=low=10.0）是否被正确识别为 bullish。

**代码路径**：`analysis_v2/signals/patterns.py` — `ThreeRisingCandlesSignal.detect()`

**Bug 逻辑**：
```python
amplitude = df['high'] - df['low']
amplitude = amplitude.replace(0, np.nan)   # flat candle → nan
body_ratio = body / amplitude               # body=0 / nan = nan
bullish = bullish & (body_ratio >= 0.0)    # nan >= 0.0 是 False！
```

**预期行为**：`min_body_ratio=0.0` 时，doji (body=0) 应该通过检查 `0 >= 0.0` 为 True。

**实际结果**：doji 的 body_ratio = 0/nan = nan，nan >= 0.0 在 pandas 中返回 False，导致 doji 被排除。

**状态**：✅ Bug 已确认

---

### TEST 2: BullishCandleSignal — amplitude=0 产生极端 strength 值

**测试目标**：验证当 amplitude=0（high==low）时，`strength = body / max(amplitude, 1e-12)` 是否产生 >1 的值。

**代码路径**：`analysis_v2/signals/patterns.py` — `BullishCandleSignal.detect()`

**Bug 逻辑**：
```python
amplitude = df['high'] - df['low']
signals.append({'strength': body / max(amplitude, 1e-12), ...})
```

当 amplitude=0, body=0.001（1分钱）时：
- `max(0, 1e-12) = 1e-12`
- `strength = 0.001 / 1e-12 = 1e9`

**预期行为**：strength 应限制在 [0, 1] 范围内。

**实际结果**：产生 1e9 的极端值，远超 1.0 上限。

**状态**：✅ Bug 已确认（strength = 999999999.9994458）

---

### TEST 3: RSSRSSignal — right_slope 信号强度无上限

**测试目标**：验证 `rsrs_right_slope` 类型信号的 strength 计算是否有 1.0 上限。

**代码路径**：`analysis_v2/signals/rsrs.py` — `RSSRSSignal.detect()`

**Bug 逻辑**：
```python
# 普通信号（buy/sell）有上限：
strength = min(z / 2, 1.0)        # ✅ 有上限

# right_slope 信号无上限：
strength = right / self.right_slope_threshold  # ❌ 无上限
```

当 right_slope=2.0, threshold=0.4 时：
- `strength = 2.0 / 0.4 = 5.0`（超过 1.0）

**预期行为**：right_slope 信号应与 buy/sell 信号一致，使用 `min(..., 1.0)` 上限。

**实际结果**：信号强度可能达到 5.0+，远超正常范围。

**状态**：⚠️ Bug 存在于代码逻辑中（代码审查确认，未实际运行到该分支）

**额外发现**：`rsrs.py` 中存在另一个 bug — `z_score.iloc[i]` 索引越界，因为 z_score 系列比 df 短，但循环从 `window*2` 开始访问。

---

## 发现的 Bug 列表

| Bug ID | 模块 | 描述 | 严重程度 |
|--------|------|------|----------|
| BUG-001 | signals/patterns.py | `ThreeRisingCandlesSignal` flat candle 误判：amplitude=0 → replace → nan → body_ratio=nan → nan>=0.0=False | 中 |
| BUG-002 | signals/patterns.py | `BullishCandleSignal` flat candle 产生 1e9 极端 strength 值 | 高 |
| BUG-003 | signals/rsrs.py | `RSSRSSignal` right_slope 信号无 1.0 上限，强度可达 5.0+ | 中 |
| BUG-004 | signals/rsrs.py | `z_score.iloc[i]` 索引越界：z_score 系列比 df 短，但循环从 `window*2` 开始访问 | 高 |

---

## 代码薄弱环节分析

### 1. 数据清洗与 NaN 处理不一致

`ThreeRisingCandlesSignal` 使用 `amplitude.replace(0, np.nan)` 来"屏蔽"零振幅，但这导致后续 body_ratio 计算全盘失败。正确的做法应该是：
- 如果 amplitude=0，检查 body 是否也很小
- 或者在 replace 后使用 `np.nan_to_num` 处理

### 2. 强度上限缺失

`BullishCandleSignal` 和 `RSSRSSignal.right_slope` 都没有对 strength 做上限限制，而其他信号（如 `RSIDivergenceSignal`）有 `min(..., 1.0)` 上限。这是实现不一致的问题。

### 3. 索引范围假设不严谨

`RSSRSSignal` 中多个系列（beta_series, z_score, right_slope）的索引与 df 的关系没有明确文档，导致访问越界。

---

## 测试文件位置

- 测试文件：`tests/test_edge_case_signals_patterns_20260501.py`
- 报告：`docs/edge-case-tests-2026-05-01-1800.md`

---

## 运行命令

```bash
cd /sessions/trusting-practical-wright/mnt/analysis_v2
python -m pytest tests/test_edge_case_signals_patterns_20260501.py -v
```

**注意**：由于 conftest.py 依赖 `alt_data_pipeline`（需要 akshare），运行测试需要先安装依赖或使用 `--noconftest` 选项并手动 mock。
