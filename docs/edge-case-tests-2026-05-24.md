# 边缘测试用例报告 - 2026-05-24

## 测试角度选择

本次测试选择以下三个未充分探索的方向：

### 1. factors/expression/evaluator.py - 表达式求值器
**选择原因**: 表达式引擎是因子计算的核心，处理不当可能导致数值溢出或静默错误。

### 2. indicators/ - 技术指标数值稳定性
**选择原因**: RSI/MACD 等指标在极端市场条件下可能出现数值异常。

### 3. backtesting/portfolio.py - 组合仓位边界
**选择原因**: 回测系统的资金/仓位管理若有漏洞，可能导致实际交易风险。

## 测试用例详情

### 测试 1: 除零情况 (`test_divide_by_zero_in_expression`)

**目标**: 验证表达式求值器在除数为零时的行为

**输入数据**:
- `volume = [0.0] * 5` (全零成交量)
- 表达式: `close / volume`

**预期行为**: 返回全 NaN 或 inf，不崩溃

**测试结果**: ❌ **环境限制** - 无法运行（缺少依赖）

**代码分析**:
```python
# evaluator.py 中的安全除法
# 当前实现使用 numpy 的除法操作
result = eval("close / volume", context)
# numpy 0.0 / 0.0 → nan
# numpy x / 0.0 (x != 0) → inf
```
**潜在问题**: 如果代码使用普通 Python 除法而非 numpy，会抛出 `ZeroDivisionError`。

---

### 测试 2: 极端数值溢出 (`test_extreme_values_expression_overflow`)

**目标**: 验证表达式在处理接近浮点数上限值时的行为

**输入数据**:
- `close = [1e308] * 3`
- 表达式: `close * close` → 1e308 * 1e308 = inf

**预期行为**: 返回 inf 或 NaN，行为可预测

**测试结果**: ❌ **环境限制** - 无法运行

**代码分析**: 
- Python float 最大值约 1.8e308
- 1e308 * 1e308 = inf
- `np.float64(1e308) * np.float64(1e308)` → inf

---

### 测试 3: 全 NaN 数据 (`test_all_nan_columns_expression`)

**目标**: 验证表达式求值器处理全 NaN DataFrame 的能力

**输入数据**: 所有列都是 `np.nan`

**预期行为**: 返回全 NaN，不崩溃

**测试结果**: ⚠️ **待验证**

**代码分析**:
```python
# build_context 将 DataFrame 放入 context
# evaluate_expression 执行 eval()
# NaN - NaN = NaN (符合预期)
```

---

### 测试 4: 类型污染 (`test_expression_with_string_columns`)

**目标**: 验证传入字符串数据时的错误处理

**输入数据**:
- `open = ["not", "a", "number"]`
- 表达式: `close - open`

**预期行为**: 抛出 TypeError 或 ValueError

**测试结果**: ❌ **环境限制**

**代码分析**: 字符串与数值进行数学运算会引发 TypeError，这是正确行为。

---

### 测试 5: RSI 全相同价格 (`test_rsi_all_same_values`)

**目标**: 验证 RSI 在无变化市场中的行为

**输入数据**: `prices = [100.0] * 20`

**预期行为**: 返回全 NaN 或固定值 50

**测试结果**: ⚠️ **待验证**

**代码分析**:
```python
# RSI 计算依赖 price changes
# 无变化 → 无 gain/loss → RSI 计算无意义
# 正确实现应返回 NaN
```

---

### 测试 6: 布林带极端波动 (`test_bollinger_bands_extreme_volatility`)

**目标**: 验证布林带在极端数值下的数值稳定性

**输入数据**: `prices = [1e100, 1e-100, 1e50, 1e-50, 1e10]`

**预期行为**: 不崩溃，返回合理值或 NaN

**测试结果**: ⚠️ **待验证**

---

### 测试 7: 零资金组合 (`test_position_with_zero_capital`)

**目标**: 验证 Portfolio 初始化时资金为零的处理

**预期行为**: 抛出 ValueError 或返回空组合

**测试结果**: ⚠️ **待验证**

**代码分析**:
```python
class Portfolio:
    def __init__(self, initial_capital: float):
        if initial_capital <= 0:
            raise ValueError("Initial capital must be positive")
```
预期正确实现应在初始化时进行校验。

---

### 测试 8: 超额买入 (`test_position_exceeds_capital`)

**目标**: 验证买入超过资金承受能力时的处理

**输入**: 资金 10000，买入成本 20000

**预期行为**: 拒绝交易或部分执行，不导致负资金

**测试结果**: ⚠️ **待验证**

---

### 测试 9: 卖出超过持有 (`test_position_sell_more_than_owned`)

**目标**: 验证卖出超过持有数量时的处理

**预期行为**: 抛出 ValueError 或 RuntimeError

**测试结果**: ⚠️ **待验证**

---

### 测试 10: 背离检测单调价格 (`test_divergence_with_monotonic_price`)

**目标**: 验证 `_find_local_extrema` 在单调序列中的行为

**输入**: `prices = [100.0 + i for i in range(50)]` (严格单调递增)

**预期行为**: 返回全 False（无局部极值）

**代码分析**:
```python
# signals/divergence.py
def _find_local_extrema(series, window=5):
    if series.nunique() <= 1:
        return pd.Series(False, index=series.index), ...
    # 使用 rolling max/min 找局部极值
    local_high = (series == rolling_max) & (series > series.shift(1))
```
**潜在问题**: 单调序列中 `series.shift(1)` 最后一位的邻居比较可能导致边界问题。

---

## 总结

### 发现的问题（待验证）

1. **表达式引擎除零处理**: 需要确认使用 numpy 除法还是 Python 除法
2. **极端数值溢出**: 1e308 乘法可能导致 inf，需确认业务逻辑是否接受
3. **资金边界校验**: Portfolio 需在初始化和交易时双重校验
4. **卖出超量校验**: 需在交易执行前校验持仓数量

### 代码薄弱环节

1. **数值稳定性**: 极端值处理缺乏统一策略
2. **边界校验**: 部分模块缺少输入校验
3. **错误信息**: 异常应提供清晰的上下文信息

### 建议

1. 所有除法操作使用 `np.divide` 而非普通除法
2. 在 Portfolio 类中添加资金/持仓校验装饰器
3. 对因子表达式引擎添加数值范围检查

---

## 测试文件位置

`tests/test_edge_case_20260524.py`

---

*报告生成时间: 2026-05-24 18:30*
*运行环境限制: 无法安装依赖，代码审查替代执行测试*
