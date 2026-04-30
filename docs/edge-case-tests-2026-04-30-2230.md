# 刁钻角度测试报告 — 2026-04-30

## 测试目标

针对 `test_quality_coverage_audit.md` 中标记为「无测试覆盖」的模块，编写刁钻角度测试用例：

- `signals/cross.py` — EMACrossSignal, VMACDCrossSignal, MACrossSignal, MACDSignal, RSISignal
- `signals/regime.py` — RegimeVolatilitySignal, RegimeTrendSignal
- `signals/extreme.py` — BIASExtremeSignal, KDJSignal, WRSignal, CCISignal

## 选择的测试角度

| 角度 | 描述 | 目标模块 |
|------|------|----------|
| **除零场景** | volume=0 导致 vema_slow=0，vmacd 除零产生 inf | cross.py / VMACDCrossSignal |
| **错误函数调用** | data_source 参数被忽略，调用模块级 get_stock_daily | regime.py / RegimeTrendSignal |
| **极端参数** | n=0, m1=0, m2=0 导致 rolling(0) 或非法 EMA alpha | extreme.py / KDJSignal |
| **数据异常** | 全相同价格 → RSV 分母为 0；负价格 → 计算结果异常 | extreme.py / KDJSignal |
| **边界数据量** | window > 数据长度 → 算法回退到空数据处理 | extreme.py / WRSignal, CCISignal, BIASExtremeSignal |

## 测试用例摘要

### 1. TestVMACDCrossZeroVolume — cross.py 的除零场景

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_vmacd_cross_all_zero_volume_produces_inf` | 全零 volume → vema_slow=0 → vmacd=inf → 无 crash | **待运行** |
| `test_vmacd_cross_with_negative_volume` | 负 volume → EMA 产生 NaN → cross 检测跳过 | **待运行** |
| `test_vmacd_cross_volume_exactly_zero_first_row` | 前30行 volume=0 → vmacd 在边界行产生 inf → 跳过 | **待运行** |

**预期 Bug**: `vmacd = (vema_fast - vema_slow) / vema_slow * 100` 当 vema_slow=0 时产生 inf，cross_up/close_down 在 inf 值上行为未定义。

### 2. TestRegimeTrendSignalWrongFunction — regime.py 的错误函数调用

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_regime_trend_signal_calls_data_source_method` | mock_ds.get_stock_daily 从不被调用（模块级函数被使用） | **待运行** |
| `test_regime_trend_signal_integer_index` | 整数索引 DataFrame 应正常处理 | **待运行** |
| `test_regime_volatility_signal_close_to_zero` | 全相同价格 → short_vol=0 → vol_ratio=NaN → 无 crash | **待运行** |

**预期 Bug**: `RegimeTrendSignal.detect()` 第 121 行：
```python
df = get_stock_daily(symbol, end_date=end_date, count=self.window + 30)
```
调用的是模块级 `get_stock_daily`，而非 `self.data_source.get_stock_daily`。即使构造了 MockDataSource 传入，Mock 也永远不会被调用。

### 3. TestKDJSignalExtremeParams — extreme.py 的极端参数

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_kdj_signal_n_equals_zero` | rolling(0) → ValueError 或静默返回空 | **待运行** |
| `test_kdj_signal_m1_equals_zero` | m1=0 → EMA alpha=2 → 极值 KDJ 计算 | **待运行** |
| `test_kdj_signal_m2_equals_zero` | m2=0 → D = K every step → 极端 J 值 | **待运行** |
| `test_kdj_signal_j_exactly_zero` | J=0 恰好落在边界 → cross_up/down 检测可能误判 | **待运行** |
| `test_kdj_signal_all_identical_prices` | high_n == low_n → RSV 分母=0 → inf/NaN | **待运行** |
| `test_kdj_signal_negative_close_prices` | 负价格 → RSV 计算超出 [0,100] → KDJ 越界 | **待运行** |

**预期 Bug**: `kdj()` 内部 rolling(window=n) 当 n=0 时产生空 Series，导致后续 iloc/计算失败。负价格数据在实际市场不可能出现，但数据错误会导致计算异常。

### 4. TestMACrossSignalEdgeCases — cross.py 的 MA 相关

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_ma_cross_signal_identical_prices` | 平价格 → 两条 MA 线完全重合 → 无 cross | **待运行** |
| `test_ma_cross_signal_ema_with_identical_prices` | EMA 类型 + 平价格 → 无 cross | **待运行** |
| `test_emacross_signal_nan_prices` | NaN 插入中间 → EMA 传播 NaN → 无 cross | **待运行** |

### 5. TestRSISignalEdgeCases — cross.py 的 RSI

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_rsi_signal_window_larger_than_data` | window=20 > n=10 → 返回空 DataFrame | **待运行** |
| `test_rsi_signal_all_increasing_prices` | 持续上涨 → RSI 持续高位 → 应触发超买信号 | **待运行** |

### 6. TestWRSignalCCISignalEdgeCases — extreme.py 的边界窗口

| 测试 | 预期行为 | 实际结果 |
|------|----------|----------|
| `test_wr_signal_window_larger_than_data` | window > len(df) → 返回空 | **待运行** |
| `test_cci_signal_window_larger_than_data` | window > len(df) → 返回空 | **待运行** |
| `test_bias_signal_window_larger_than_data` | window > len(df) → 返回空 | **待运行** |

---

## 代码薄弱环节分析

### 1. `signals/cross.py` — VMACDCrossSignal 除零防护缺失

```python
# vmacd.py 第 133 行
vmacd = (vema_fast - vema_slow) / vema_slow * 100
```

当 `vema_slow == 0` 时产生 `inf`。后续 `cross_up(vmacd, zero_line)` 中：
- `vmacd = inf` → 比较 `inf > 0` → 始终为 True
- 可能产生错误的买入信号

**修复建议**:
```python
vmacd = np.where(vema_slow != 0,
                 (vema_fast - vema_slow) / vema_slow * 100,
                 np.nan)
```

### 2. `signals/regime.py` — RegimeTrendSignal 绕过 data_source 抽象

```python
# regime.py 第 121 行
from ..data import get_stock_daily  # 模块级导入

def detect(self, symbol: str, end_date: Optional[str] = None) -> pd.DataFrame:
    ...
    df = get_stock_daily(symbol, end_date=end_date, count=self.window + 30)
```

`RegimeTrendSignal.__init__` 接受 `data_source` 参数（第 112 行），但 `detect()` 完全没有使用它。这使得：
- MockDataSource 无法被正确注入测试
- 单元测试无法隔离外部依赖
- 与其他 SignalBase 子类的 API 不一致

**修复建议**: 将 `get_stock_daily` 替换为 `self.data_source.get_stock_daily`

### 3. `signals/extreme.py` — KDJSignal 无参数校验

KDJSignal 接受 n, m1, m2 参数但没有任何校验。当传入 0 时：
- `rolling(window=0)` → ValueError 或空 Series
- `ema(alpha=2/(0+1)=2)` → alpha>1 超出正常范围（EMA 的 alpha 应在 (0,1)）

**修复建议**:
```python
if self.n < 1:
    raise ValueError(f"n must be >= 1, got {self.n}")
if self.m1 < 1 or self.m2 < 1:
    raise ValueError(f"m1 and m2 must be >= 1")
```

### 4. 所有 SignalBase 子类的共同问题

大多数 signal 的 `detect()` 方法使用 `df.index[i]` 和 `df['date'].iloc[i]` 混用索引。当 df 的索引不是整数时（如字符串日期），`iloc[i]` 依然按位置访问，而 `df.index[i]` 按标签访问，两者语义不同但代码中混用，可能在非标准索引下产生混淆。

---

## 下一步

1. **运行测试**验证 Bug 是否真实存在：
   ```bash
   cd /Users/fengzhi/Downloads/git2/analysis_v2
   python -m pytest tests/test_edge_case_cross_regime_extreme_20260430.py -v
   ```

2. **修复建议优先级**：
   - P0: `RegimeTrendSignal` 的函数调用错误（完全绕过 data_source 抽象）
   - P1: `VMACDCrossSignal` 的除零防护缺失
   - P2: `KDJSignal` 的参数校验缺失

3. **扩展测试覆盖**：
   - 增加 `signals/patterns.py` 的测试（GapUp/GapDown 的 prev_high=0 场景）
   - 增加 `signals/sentiment.py` 的 Mock 隔离测试

---

## 测试文件

测试文件位于：`tests/test_edge_case_cross_regime_extreme_20260430.py`