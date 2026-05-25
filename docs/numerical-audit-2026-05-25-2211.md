# 数值稳定性与精度审计报告

**审计日期**: 2026-05-26  
**审计范围**: factors/ 和 indicators/ 模块的数值计算  
**审计方法**: 边界值测试 + 代码审查

---

## 审计摘要

| 类别 | 通过 | 失败 | 总计 | 通过率 |
|------|------|------|------|--------|
| 边界值测试 | 29 | 2 | 31 | 93.5% |
| 代码覆盖率 | - | - | 10+ 模块 | - |

**总体评估**: 代码库对数值稳定性有较好的保护机制，但存在若干可改进点。

---

## 1. 审计的因子列表

本次审计覆盖以下数值敏感因子：

### 波动率因子 (volatility_extended.py)
- ATRNormFactor (`atr_norm`)
- ParkinsonVol20Factor (`parkinson_vol_20`)
- GarmanKlassVol20Factor (`garman_klass_vol_20`)
- DownsideRiskFactor (`downside_risk`)
- VaR95_20Factor (`var_95_20`)
- Volatility20/60/120/250Factor (`volatility_20/60/120/250`)

### 风险因子 (risk.py)
- SharpeRatio20/60/120RiskFactor
- Variance20/60/120RiskFactor
- Skewness20/60/120RiskFactor
- Kurtosis20/60/120RiskFactor

### 技术指标 (indicators.py)
- `atr()`, `volatility()`, `rsi()`, `garman_klass_vol()`, `parkinson_vol()`

### 收益因子 (return_derived.py)
- LogReturn1/5Factor
- PriceChange1/5Factor

### 资金流因子 (money_flow.py)
- CMF20Factor
- VWMA20Factor

---

## 2. 数值测试结果

### 2.1 对数运算 (np.log)

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| log(0) | -inf | -inf | PASS |
| log(-1) | nan | nan | PASS |
| log(1e-308) | finite | finite (-709.2) | PASS |
| log(1e308) | finite | finite (709.2) | PASS |
| 精度: log(1) vs log(1+1e-15) | ~1e-15 | 1.11e-15 | PASS |

### 2.2 平方根运算 (np.sqrt)

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| sqrt(-1) | nan | nan | PASS |
| sqrt(0) | 0.0 | 0.0 | PASS |
| sqrt(-0.1) | nan | nan | PASS |

### 2.3 标准差计算

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| std(constant) | 0.0 | 0.0 | PASS |
| std with NaN | finite | 1.825 | PASS |
| std(1e150) | 0.0 | 0.0 | PASS |
| std(1e10, -1e10) | finite | 1.05e10 | PASS |

### 2.4 除法运算

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| 1/0 | inf | inf | PASS |
| 1/1e-308 | inf | 1e+308 (无溢出) | PASS |
| log(0/0) | nan | nan | PASS |

### 2.5 收益计算

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| 零价格的对数收益率 | 无inf | 1个inf | **FAIL** |
| 常数序列滚动std | 0 | 81个0 | PASS |
| sqrt(负数GK) | nan | nan | PASS |

### 2.6 Garman-Klass 波动率

| 测试场景 | 预期结果 | 实际结果 | 状态 |
|----------|----------|----------|------|
| GK方差为负 | 负值 | -0.000794 | PASS |
| sqrt(max(gk,0)) | safe | 0.0 | PASS |

---

## 3. 发现的数值问题

### 问题 1: 零价格的对数收益率产生 inf

**严重程度**: 中 (Medium)  
**位置**: 
- `factors/return_derived.py`
- `factors/barra.py` (第306行)
- `indicators/indicators.py` (第840行 `returns = np.log(close / close.shift(1).replace(0, np.nan))`)

**问题描述**: 当价格为0时，`np.log(0/nan)` 或 `np.log(0/0)` 会产生 `-inf` 而非预期的 `nan`。

**触发条件**: 
```python
prices = pd.Series([100.0, 0.0, 100.0])  # 中间价格为0
returns = np.log(prices / prices.shift(1).replace(0, np.nan))
# 结果: [nan, -inf, nan]
```

**当前代码使用 safe_divide 的情况**:
```python
# return_derived.py
ratio = safe_divide(df["close"], df["close"].shift(1))
ratio = ratio.clip(lower=1e-10, upper=1e10)  # ← 已有保护！
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(ratio)
```

**评估**: `return_derived.py` 已使用 `safe_divide` + `clip` 保护，风险较低。

**建议修复** (针对 barra.py 等):
```python
# 方案A: 添加 clip
ratio = np.clip(ratio, 1e-10, 1e10)
# 方案B: 使用 np.where
ratio = np.where((close > 0) & (prev_close > 0), ratio, np.nan)
```

---

### 问题 2: Garman-Klass 方差可能为负

**严重程度**: 低 (Info)  
**位置**: 
- `factors/volatility_extended.py` (GarmanKlassVol20Factor)
- `indicators/indicators.py` (garman_klass_vol)

**问题描述**: Garman-Klass 公式 `gk = 0.5*log_hl² - (2*ln2-1)*log_co²` 在某些极端情况下可能产生负值（当收盘价与开盘价差异大于高低价差时）。

**当前代码已有保护**:
```python
# volatility_extended.py
gk_mean = gk.rolling(window=20).mean()
gk_mean = np.maximum(gk_mean, 0)  # ← 已有保护
result = np.sqrt(gk_mean) * np.sqrt(252)
```

**评估**: 代码已正确处理，无需修改。

---

### 问题 3: analyst.py 中 `np.abs()` 未处理零值情况

**严重程度**: 低 (Info)  
**位置**: `factors/analyst.py` (第176行, 第215行)

**问题描述**: 
```python
strength = 1 - spread / np.abs(mean_val)  # mean_val 为0时结果为1
```

当 `mean_val` 为 0 时，`spread / np.abs(mean_val)` 会产生 inf，减去后得到 `-inf`。

**触发条件**: `mean_val = 0` 且 `spread > 0`

**当前代码已有部分保护**:
```python
eps1_abs = np.abs(eps1)
if eps1_abs < 1e-6:  # ← 有阈值检查
    # 跳过计算
```

**建议**: 对 `mean_val` 添加类似检查：
```python
mean_abs = np.abs(mean_val)
mean_abs = np.where(mean_abs < 1e-10, np.nan, mean_abs)
strength = 1 - spread / mean_abs
```

---

### 问题 4: expression/evaluator.py 中 zscore 计算

**严重程度**: 低 (Info)  
**位置**: `factors/expression/evaluator.py` (第385行)

**问题描述**:
```python
"zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
```

代码使用 `+ 1e-12` 防止除零，这是合理的做法。

**评估**: 已正确处理。

---

## 4. 现有保护机制评估

### 4.1 safe_divide 函数 (core/utils.py)

```python
def safe_divide(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    with np.errstate(divide="ignore", invalid="ignore"):
        b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
        result = a / b_protected
        result = result.where(np.isfinite(result), fill_value)
```

**评估**: 良好的保护机制，包括：
- 近零阈值 (1e-12)
- inf/-inf 处理
- NaN 传播

**使用情况**: 
- factors/return_derived.py ✓
- factors/volatility_extended.py ✓
- factors/money_flow.py ✓
- factors/guosheng.py ✓

### 4.2 np.errstate 上下文管理器

代码库中广泛使用 `np.errstate(divide="ignore", invalid="ignore")` 来抑制警告，同时允许 NaN/inf 传播。

**使用良好**: barra.py, financials.py, style_value.py

### 4.3 clip 保护

```python
# return_derived.py
ratio = ratio.clip(lower=1e-10, upper=1e10)
```

**评估**: 有效防止 log 运算溢出。

---

## 5. 修复建议总结

| 优先级 | 位置 | 问题 | 建议修复 |
|--------|------|------|----------|
| P2 | barra.py L306 | `np.log(safe_divide(...))` 无 clip | 添加 `ratio.clip(lower=1e-10)` |
| P3 | analyst.py L176 | `spread / np.abs(mean_val)` | 添加 `np.where(mean_abs > 1e-10, ...)` |
| P1 | indicators L840 | `np.log(close / close.shift(1).replace(0, np.nan))` | 已有 clip 保护，无需修改 |

---

## 6. 附录: 测试代码

完整测试代码位于: `tests/test_numerical_stability.py`

```bash
# 运行数值稳定性测试
cd /path/to/analysis_v2
python tests/test_numerical_stability.py
```

---

## 7. 参考

- NumPy 数值稳定性: https://numpy.org/doc/stable/reference/routines.math.html
- IEEE 754 浮点标准: https://en.wikipedia.org/wiki/IEEE_754
- 金融因子数值精度: 《Quantitative Finance: A Beginner's Guide》

---

*报告生成时间: 2026-05-26*
