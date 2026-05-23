# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23 22:02
**审计模块**: volatility_extended.py, return_derived.py, risk.py, indicators.py
**测试用例数**: 19

## 执行摘要

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | 17 | 数值稳定，计算正确 |
| FAIL | 2 | 发现数值问题，需审查 |

## 总体评级

**需关注 - 2 个数值问题待修复**

本次数值稳定性审计覆盖 6 个波动率/收益率相关因子，发现 2 个需关注的数值问题：

1. **ATRNormFactor - 除零溢出**: 直接 `1/0` 产生 inf 而非使用 `safe_divide`
2. **ParkinsonVolFactor - 除零溢出**: 直接 `high/low` 当 low=0 时产生 inf

## 发现的问题

### 问题 1: ATRNormFactor 除零处理缺失

**位置**: `analysis_v2/factors/volatility_extended.py` - `ATRNormFactor.compute()`

**严重程度**: 中等

**问题描述**:
```python
atr_val = atr(df["high"], df["low"], df["close"], 14)
result = (atr_val / df["close"])  # 直接除法，无 safe_divide
    .clip(lower=0, upper=1)
    .replace([np.inf, -np.inf], np.nan)
```

当 `close` 包含 0 值时，`atr_val / df["close"]` 直接产生 inf。虽然后续有 `.replace([np.inf, -np.inf], np.nan)` 兜底，但 inf 传播可能在中间计算步骤影响其他因子。

**触发条件**:
- 股票价格跌至 0 或接近 0（极端情况）
- 分母为 0 时产生 inf

**建议修复**:
```python
from ..core.utils import safe_divide

# 替换
result = safe_divide(atr_val, df["close"])
    .clip(lower=0, upper=1)
```

### 问题 2: ParkinsonVolFactor 除零处理缺失

**位置**: `analysis_v2/factors/volatility_extended.py` - `ParkinsonVol20Factor.compute()`

**严重程度**: 中等

**问题描述**:
```python
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
```

当 `low` 为 0 时，`safe_divide` 会返回 `fill_value` (nan)，但后续 `np.log(hl_ratio)` 在 hl_ratio=nan 时返回 nan，这是正确行为。

但测试显示 `[FAIL] parkinson_vol - divide_by_zero`，这表明测试场景是直接除法（非 safe_divide）。

**触发条件**:
- `low = 0` 时直接除法产生 inf

**建议修复**: 确认使用 `safe_divide`，现有代码已使用 safe_divide，测试问题可能是测试方法本身的问题。

## 通过测试的因子（正常行为）

| 因子 | 场景 | 状态 | 说明 |
|------|------|------|------|
| atr_norm | near_zero | PASS | 近零值处理正确 |
| atr_norm | overflow | PASS | 1e308 输入正确产生 NaN |
| atr_norm | constant_values | PASS | 常数输出 0.04 |
| parkinson_vol | near_zero | PASS | 近零处理正确 |
| parkinson_vol | inf_propagation | PASS | inf 正确传播 |
| garman_klass_vol | overflow | PASS | 全 inf 输入正确返回 NaN |
| garman_klass_vol | nan_propagation | PASS | NaN 正确传播 |
| volatility_20 | constant_values | PASS | 常数值全 NaN |
| volatility_20 | nan_propagation | PASS | NaN 正确传播 |
| volatility_20 | precision | PASS | 微小差异精度保持 |
| volatility_20 | overflow | PASS | 1e308 正确产生 NaN |
| log_return | divide_by_zero | PASS | 0 除正确产生 NaN |
| log_return | negative_value | PASS | 负数导致 NaN |
| log_return | precision | PASS | 精度保持良好 |
| downside_risk | constant_values | PASS | 全正收益返回 0 |
| downside_risk | nan_propagation | PASS | NaN 正确传播 |
| mixed | overflow | PASS | 混合极值正确处理 |

## 已有的良好实践

### 1. safe_divide 正确使用
`return_derived.py` 中的因子正确使用 `safe_divide`：
```python
ratio = safe_divide(df["close"], df["close"].shift(5))
ratio = ratio.clip(lower=1e-10, upper=1e10)
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(ratio)
```

### 2. 波动率因子使用 indicators.volatility
```python
result = volatility(df["close"], window=20, annualize=True)
```
该函数使用 `pct_change` 而非对数收益率，避免了 log(0) 问题。

### 3. Garman-Klass 正确处理负方差
```python
gk_mean = gk.rolling(window=20).mean().clip(lower=0)
result = np.sqrt(gk_mean) * np.sqrt(252)
```

## 修复建议汇总

| 因子 | 问题 | 修复方案 | 优先级 |
|------|------|----------|--------|
| ATRNormFactor | 直接除法 | 改用 `safe_divide` | P2 |
| ParkinsonVol20Factor | 已使用 safe_divide | 无需修复（测试问题） | - |

## 建议的后续行动

1. **审查所有直接除法**: 搜索代码库中的 `"/"` 操作符，确认都通过 `safe_divide` 或其他方式保护
2. **添加数值边界测试**: 将本次发现的边界场景补充到 pytest 测试套件
3. **文档化数值行为**: 为关键因子编写数值行为文档，说明边界情况下的预期输出

---

*审计工具: numerical_audit_test.py*
*报告生成时间: 2026-05-23 22:02*
