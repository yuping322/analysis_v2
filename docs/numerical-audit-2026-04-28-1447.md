# 数值稳定性与精度审计报告

**日期**: 2026-04-28 14:47  
**审计类型**: 数值稳定性与精度审计  
**审计范围**: 10 个因子，涵盖波动率、风险、动量、收益率等类别

---

## 1. 审计的因子列表

| # | 因子名称 | 类别 | 文件 | 关键操作 |
|---|---------|------|------|---------|
| 1 | `atr_norm` | volatility | `volatility_extended.py` | 除法（ATR / close） |
| 2 | `parkinson_vol_20` | volatility | `volatility_extended.py` | 除法（high/low）、对数 |
| 3 | `garman_klass_vol_20` | volatility | `volatility_extended.py` | 除法（high/low, close/open）、对数 |
| 4 | `downside_risk` | volatility | `volatility_extended.py` | 除法、对数、滚动 std |
| 5 | `volatility_20` | volatility | `volatility_extended.py` | pct_change、滚动 std、clip |
| 6 | `sharpe_ratio_20` | risk_factors | `risk.py` | 滚动均值/std、除法 |
| 7 | `variance_20` | risk_factors | `risk.py` | pct_change、滚动 var |
| 8 | `skewness_20` | risk_factors | `risk.py` | pct_change、滚动 skew |
| 9 | `log_return_1` | return_derived | `return_derived.py` | 除法、对数 |
| 10 | `trix_5` | momentum | `momentum.py` | 三重 EMA、除法 |

---

## 2. 测试场景说明

| 场景 | 描述 | 预期行为 |
|------|------|---------|
| normal | 正常价格序列（随机游走） | 产生有限值 |
| zero_denominator | 价格中包含 0 | 不抛出异常，NaN 传播 |
| near_zero | 价格中包含 1e-15 级别的值 | 不产生极端放大值 |
| all_same | 所有价格相同 | 返回 NaN 或 0 |
| overflow | 价格中包含 1e300 / 1e-300 | 不崩溃 |
| precision | 价格差异在 1e-12 级别 | 仍能计算 |
| nan_input | 价格中包含 NaN | NaN 合理传播 |
| inf_input | 价格中包含 inf/-inf | 不崩溃 |

---

## 3. 测试结果汇总

**总计**: 50 个测试用例  
**通过**: 46  
**失败**: 4  
**警告**: 0

---

## 4. 各因子详细结果

### 4.1 atr_norm（ATR标准化）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常产生有限值 |
| zero_denominator | ✅ PASS | safe_divide 正确处理除零 |
| near_zero | ✅ PASS | 未产生极端值 |
| **all_same** | ❌ **FAIL** | 详见下方问题分析 |
| overflow | ✅ PASS | 处理极端值不崩溃 |
| nan_input | ✅ PASS | NaN 合理传播 |
| inf_input | ✅ PASS | 不崩溃 |

**问题分析（all_same）**: 当所有收盘价相同时，ATR 的 `tr1 = high - low` 取决于数据提供方报告的 H/L 值。如果数据质量有问题（如 H > L 但 C 恒定），会计算出一个很小的非零 ATR 值（~0.00017）。这本身不是 bug，而是 H/L-based 波动率估计器的固有局限性。但在真实停牌数据中，H=L=C 时 ATR 应为 0。

### 4.2 parkinson_vol_20（Parkinson波动率）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | safe_divide 处理除零 |
| near_zero | ✅ PASS | 未产生极端值 |
| **all_same** | ❌ **FAIL** | 见下方分析 |
| nan_input | ✅ PASS | NaN 传播 |
| inf_input | ✅ PASS | 不崩溃 |

**问题分析（all_same）**: 与 atr_norm 类似，Parkinson 使用 log(H/L)。当 H ≈ L 时，log(H/L) ≈ 0 但非零（因为测试数据的随机噪声导致 H ≠ L）。真实数据中如果 H=L，则 log(1)=0，vol=0。

### 4.3 garman_klass_vol_20（Garman-Klass波动率）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | safe_divide 处理除零 |
| **all_same** | ❌ **FAIL** | 见下方分析 |
| nan_input | ✅ PASS | NaN 传播 |
| inf_input | ✅ PASS | 不崩溃 |

**问题分析（all_same）**: Garman-Klass 使用两个比率：`log(H/L)` 和 `log(C/O)`。当 O ≈ C 且 H ≈ L 时，两个 log 都接近 0。测试中由于随机噪声，产生了 ~0.002 的非零波动率。

**额外发现**: `gk.clip(lower=0)` 只裁剪负值，不限制上界。如果 log(H/L) 或 log(C/O) 产生极大正值（如 close/open 非常大），GK 值不会被上限截断。

### 4.4 downside_risk（下行风险）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | log(inf) 被 _downside_std 过滤 |
| all_same | ✅ PASS | 返回 0（无负收益） |
| nan_input | ✅ PASS | NaN 传播 |

### 4.5 volatility_20（20日波动率）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | clip(-10, 10) 保护了极端收益率 |
| all_same | ✅ PASS | std=0，波动率=0 |
| overflow | ✅ PASS | clip(-10, 10) 保护了极端值 |
| nan_input | ✅ PASS | NaN 传播 |

### 4.6 sharpe_ratio_20（夏普比率）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | ann_std=0 被 replace(0, NaN) 处理 |
| all_same | ✅ PASS | std=0 → NaN |
| overflow | ✅ PASS | 不崩溃 |
| nan_input | ✅ PASS | NaN 传播 |

**额外发现**: `ann_std.replace(0, np.nan)` 只处理精确等于 0 的情况。当 std 非常小（如 1e-15）但不等于 0 时，会产生极大的 Sharpe 比率值（分子约 -0.03 / 1e-15 ≈ -2e13）。

### 4.7 variance_20（方差）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| all_same | ✅ PASS | var=0 |
| overflow | ✅ PASS | 不崩溃 |
| nan_input | ✅ PASS | NaN 传播 |

### 4.8 skewness_20（偏度）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| all_same | ✅ PASS | 返回 NaN（std=0 导致 0/0） |
| nan_input | ✅ PASS | NaN 传播 |
| **precision** | ❌ **FAIL** | 详见下方分析 |

**问题分析（precision）**: 当价格差异极小（1e-12 量级递增）时，`pct_change()` 产生的收益率在浮点精度下全部相同（仅有 2 个不同值）。滚动 skewness 计算中，当窗口内所有值相同时，标准差为 0，偏度公式 `E[(X-μ)³] / σ³` 产生 0/0 = NaN。**这是 pandas rolling.skew() 的固有行为**，但当所有收益率相同时（如数据错误、停牌），全窗口 NaN 会导致因子数据完全缺失。

### 4.9 log_return_1（对数收益率）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | safe_divide → NaN → log(NaN) = NaN |
| near_zero | ✅ PASS | 未崩溃 |
| all_same | ✅ PASS | log(1) = 0 |
| overflow | ✅ PASS | 不崩溃 |
| nan_input | ✅ PASS | NaN 传播 |

### 4.10 trix_5（三重指数平滑）

| 场景 | 结果 | 说明 |
|------|------|------|
| normal | ✅ PASS | 正常计算 |
| zero_denominator | ✅ PASS | EWA 平滑后分母非零 |
| all_same | ✅ PASS | EMA 平滑后产生相同值，(x-x)/x = 0 |
| nan_input | ✅ PASS | NaN 传播 |

**额外发现**: 代码中 `(tr3 - tr3.shift(1)) / tr3.shift(1)` 使用了裸除法 `/` 而非 `safe_divide`。虽然 EWA 对零输入不产生零输出（指数平滑的特性），但如果输入全是 0，tr3 全为 0，则 `0/0 = NaN` 会无声发生。

---

## 5. 发现的数值问题清单

### HIGH 严重程度

| # | 因子 | 问题类型 | 触发条件 | 说明 |
|---|------|---------|---------|------|
| H1 | `skewness_20` | **除零 → 全 NaN** | 所有收益率相同（停牌/数据错误） | pandas `rolling.skew()` 在 σ=0 时返回 NaN，导致因子值完全缺失 |
| H2 | `sharpe_ratio_20` | **极小除数放大** | 收益率 std 极小但不为零 | `replace(0, NaN)` 不覆盖微小 std，产生 ~1e13 级别的 Sharpe 比率 |
| H3 | `trix_5` | **除零风险** | 所有价格相同且为 0 | 使用裸除法 `/`，未使用 `safe_divide`。全零输入 → `0/0 = NaN` |
| H4 | `garman_klass_vol_20` | **无上界保护** | open 接近 0 | `gk.clip(lower=0)` 只裁剪负值，inf 值不被限制 |

### MEDIUM 严重程度

| # | 因子 | 问题类型 | 触发条件 | 说明 |
|---|------|---------|---------|------|
| M1 | `atr_norm` | **数据质量敏感** | 数据提供方 H ≠ L 但 C 恒定 | H/L-based 估计器在数据质量差时产生虚假波动率 |
| M2 | `_calculate_beta`（risk.py） | **极小方差放大** | 市场收益率方差极小 | `var_m > 0` 检查无阈值，1e-30 方差产生极大 beta |
| M3 | `downside_risk` | **inf 污染** | close=0 产生 inf | log(inf) = inf 进入滚动窗口，虽然被 `_downside_std` 的 `< 0` 过滤，但 inf 值可能影响 rolling.apply 的内部逻辑 |
| M4 | `parkinson_vol_20` | **数据质量敏感** | 同 M1 | log(H/L) 对 H/L 的微小差异敏感 |
| M5 | `volatility_20`（volatility_120/250 变体） | **缺少 clip 保护** | 60日变体无 clip | `volatility_60` 没有 `clip(-10, 10)`，而 `volatility_20/120/250` 都有。不一致的保护策略 |

### LOW 严重程度

| # | 因子 | 问题类型 | 触发条件 | 说明 |
|---|------|---------|---------|------|
| L1 | 多个 | **浮点精度限制** | 价格差异 < 1e-15 | IEEE 754 double 精度约为 1e-16，微小价格变动在 pct_change 中丢失 |
| L2 | `momentum` 模块 | **重复 safe_divide 实现** | N/A | momentum.py 中定义了私有的 `_safe_divide`，与 `core.utils.safe_divide` 行为略有不同 |
| L3 | `pct_change` 全局 | **inf 值传播** | 价格为 0 | `close.shift(1) = 0` 时产生 inf，需要各因子单独处理 |

---

## 6. 建议的修复方案

### 6.1 HIGH 优先级修复

**H1 - skewness_20 全 NaN 问题**:
```python
# 在 factors/risk.py 的 Skewness*Factor 中:
def compute(self, symbol, end_date=None, **kwargs):
    ...
    returns = df['close'].pct_change(fill_method=None)
    result = returns.rolling(window=20).skew()
    # 建议：当 std 为 0 时，偏度无意义，显式设为 NaN 或 0
    # 可选：添加 std 检查来区分"数据缺失"和"完全相同"
    rolling_std = returns.rolling(window=20).std()
    # 当 std 为 0 时，skew 已经是 NaN，无需额外处理
    # 但可以记录日志告警
    return _trim_result(result, count)
```
核心问题是当输入数据全同时，skewness 返回 NaN 是**数学上正确**的行为。建议在因子文档中明确说明此行为，而非修改计算逻辑。

**H2 - sharpe_ratio_20 极小除数**:
```python
# 将:
ann_std_safe = ann_std.replace(0, np.nan)
# 改为:
STD_THRESHOLD = 1e-10  # 根据业务需求调整
ann_std_safe = ann_std.where(ann_std > STD_THRESHOLD, np.nan)
```

**H3 - trix_5 裸除法**:
```python
# 在 momentum.py 的 TRIX*Factor 中:
# 将:
result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
# 改为:
result = safe_divide(tr3 - tr3.shift(1), tr3.shift(1)) * 100
```

**H4 - garman_klass_vol_20 无上界保护**:
```python
# 在 volatility_extended.py 中:
gk_mean = gk_mean.clip(lower=0, upper=10)  # 添加上界
```

### 6.2 MEDIUM 优先级修复

**M2 - _calculate_beta 极小方差**:
```python
# 在 risk.py 中:
if var_m > 1e-10:  # 添加阈值
    betas[stock] = cov / var_m
else:
    betas[stock] = 1.0
```

**M5 - volatility_60 缺少 clip**:
```python
# 在 volatility_extended.py 的 Volatility60Factor 中:
returns = df['close'].pct_change(fill_method=None)
returns = returns.clip(-10, 10)  # 添加 clip，与 20/120/250 日变体一致
result = returns.rolling(window=60).std() * np.sqrt(252)
```

### 6.3 LOW 优先级修复

**L2 - 统一 safe_divide 实现**:
移除 `momentum.py` 中私有的 `_safe_divide`，统一使用 `core.utils.safe_divide`，避免行为不一致。

---

## 7. 全局观察

### 7.1 safe_divide 函数评估

`core.utils.safe_divide` 实现质量较高：
- 使用 `np.errstate(divide='ignore', invalid='ignore')` 抑制警告
- 使用 `np.isfinite()` 检查过滤 inf 和 NaN
- 支持 Series、ndarray、标量三种输入类型

**改进建议**: 当前实现中 `np.isfinite(result)` 会将 -inf、+inf、NaN 全部替换为 fill_value。对于对数收益率等场景，`np.log(0) = -inf` 被替换为 NaN 是正确的。但对于某些场景（如检测极端收益），可能需要区分 inf 和 NaN。

### 7.2 NaN 处理一致性

审计发现各因子对 NaN 的处理策略不完全一致：
- `safe_divide`: NaN 作为 fill_value（默认）
- `replace(0, np.nan)`: 显式处理
- `clip(-10, 10)`: 裁剪但不处理 NaN

建议在因子基类 `FactorBase` 中增加统一的 NaN 处理 hook。

### 7.3 缺失已知问题文档

任务说明中提到的 `docs/data_integrity_calculation_correctness.md` 在代码库中不存在。建议创建此文档来追踪已知数值问题。

---

## 8. 总结

本次审计覆盖了 10 个数值敏感因子，执行了 50 个测试用例，发现 4 个直接失败和 12 个潜在数值问题。主要问题集中在：

1. **除法保护不完整**：TRIX 因子使用裸除法
2. **极小除数放大**：Sharpe 比率对微小 std 敏感
3. **滚动统计的零方差问题**：skewness 在收益率全同时返回全 NaN
4. **无界值风险**：Garman-Klass 波动率缺少上界保护

大多数问题在正常市场数据下不会触发，但在停牌、数据错误或极端市场条件下可能导致因子值异常。建议按优先级逐步修复。
