# 数值稳定性与精度审计报告

**审计日期**: 2026-05-24  
**审计目标**: analysis_v2 因子计算模块  
**审计范围**: volatility_extended.py, risk.py, return_derived.py

---

## 1. 审计概要

本次审计对 8 个因子类别进行了数值稳定性测试，包括：

| 测试类别 | 测试项数 | 通过 | 失败 | 警告 |
|---------|---------|------|------|------|
| 除法运算 | 3 | 3 | 0 | 0 |
| 对数运算 | 4 | 4 | 0 | 0 |
| 波动率计算 | 4 | 3 | 1 | 0 |
| ATR计算 | 1 | 1 | 0 | 0 |
| 对数收益率 | 2 | 2 | 0 | 0 |
| 分位数计算 | 2 | 2 | 0 | 0 |
| 滚动标准差 | 2 | 1 | 1 | 0 |
| 平方根计算 | 3 | 3 | 0 | 0 |
| **总计** | **21** | **19** | **2** | **0** |

---

## 2. 数值问题汇总

### 2.1 波动率计算 NaN 传播问题

**文件**: `analysis_v2/indicators/indicators.py` (volatility 函数)

**问题描述**: 当输入序列包含 NaN 值时，`pct_change()` 返回 NaN，后续 `log(1 + NaN) = NaN`，导致整个波动率序列都是 NaN。

**严重程度**: 中

**触发条件**:
```python
close = pd.Series([100.0, np.nan, 101.0, 100.5, np.nan, ...])  # 包含NaN
result = volatility(close, window=20)  # 结果全为NaN
```

**当前行为**: 有效值数量 = 0/25

**期望行为**: 应该忽略 NaN 值并计算有效部分的波动率

**建议修复**:
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    # 使用 dropna 过滤 NaN，再计算 log returns
    valid_mask = returns.notna() & (returns != -1)  # 排除导致 log(0) 的情况
    log_returns = np.log(returns + 1)
    # 对于 NaN 位置，结果也应保持 NaN
    rolling_std = log_returns.rolling(window=window, min_periods=window).std()
    if annualize:
        rolling_std = rolling_std * np.sqrt(252)
    return rolling_std
```

---

### 2.2 滚动标准差窗口不足行为

**文件**: pandas rolling 实现

**问题描述**: 当滚动窗口数据不足时，`rolling(20).std()` 返回全 NaN。

**严重程度**: 低 (预期行为)

**触发条件**:
```python
values = pd.Series([1.0, 2.0, 3.0])
result = values.rolling(20).std()  # 3/3 全为 NaN
```

**当前行为**: 窗口不足时返回 NaN

**期望行为**: 这是 pandas 的预期行为，但需要明确文档说明

**建议**: 无需修复，但应在文档中明确说明 `min_periods` 参数的使用

---

## 3. 通过的数值测试

### 3.1 除法运算 ✓

| 测试项 | 结果 | 说明 |
|--------|------|------|
| 除零 (全0除数) | PASS | 返回 NaN |
| 除接近0的数 (1e-15 ~ 1e-19) | PASS | 不产生 inf |
| 溢出场景 (1e308 / 1e-308) | PASS | 不崩溃 |

**关键代码** (analysis_v2/core/utils.py):
```python
def safe_divide(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    with np.errstate(divide="ignore", invalid="ignore"):
        # 分母保护 + inf 处理
        b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
        result = a / b_protected
        result = result.where(np.isfinite(result), fill_value)
```

### 3.2 对数运算 ✓

| 测试项 | 结果 | 说明 |
|--------|------|------|
| log(0) | PASS | 返回 -inf |
| log(负数) | PASS | 返回 NaN |
| log(接近1的值) | PASS | 正确处理 |
| log 精度 | PASS | 微小差异可区分 |

### 3.3 ATR 计算 ✓

| 测试项 | 结果 | 说明 |
|--------|------|------|
| 零波动 ATR | PASS | 返回 0 |

### 3.4 平方根计算 ✓

| 测试项 | 结果 | 说明 |
|--------|------|------|
| 负数平方根 | PASS | 返回 NaN |
| 0 平方根 | PASS | 返回 0 |
| 平方根精度 | PASS | 跨 18 个数量级精度良好 |

---

## 4. 风险因子分析

### 4.1 Parkinson 波动率 (ParkinsonVol20Factor)

**文件**: `analysis_v2/factors/volatility_extended.py`

**数值风险**: 中

**代码**:
```python
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**分析**:
- `safe_divide` 防止了除零 ✓
- `clip(lower=1e-10)` 防止 log(0) ✓
- 平方根内部表达式为正（平方后非负）✓
- **潜在风险**: 当 `hl_ratio = 1` 时，`log(1) = 0`，平方后为 0，开方后为 0 — 这是正确的

### 4.2 Garman-Klass 波动率 (GarmanKlassVol20Factor)

**文件**: `analysis_v2/factors/volatility_extended.py`

**数值风险**: 低

**代码**:
```python
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = np.maximum(gk_mean, 0)  # 防止负方差
result = np.sqrt(gk_mean) * np.sqrt(252)
```

**分析**:
- `np.maximum(gk_mean, 0)` 显式防止负值进入平方根 ✓
- 这是良好的防御性编程

### 4.3 VaR 95% (VaR95_20Factor)

**文件**: `analysis_v2/factors/volatility_extended.py`

**数值风险**: 中

**代码**:
```python
def _safe_quantile(x):
    valid = x[~pd.isna(x)]
    if len(valid) < 2:
        return np.nan
    if valid.nunique() <= 1:
        return np.nan
    return pd.Series(valid).quantile(0.05)
```

**分析**:
- 唯一值情况返回 NaN — 正确处理
- 窗口不足返回 NaN — 正确处理
- **潜在风险**: 当分位数落在边界时，pandas 可能返回不精确值

---

## 5. 建议修复

### 5.1 高优先级: 波动率 NaN 处理

在 `analysis_v2/indicators/indicators.py` 的 `volatility` 函数中：

```python
def volatility(
    close: pd.Series,
    window: int = 20,
    annualize: bool = True,
    min_periods: int | None = None,
) -> pd.Series:
    """计算历史波动率（支持 NaN 输入）"""
    if min_periods is None:
        min_periods = window
    
    returns = close.pct_change(fill_method=None)
    # 排除 -1 值（log(0)会导致-inf）
    valid_mask = returns.fillna(-2) != -1
    returns = returns.where(valid_mask, np.nan)
    
    with np.errstate(divide="ignore", invalid="ignore"):
        log_returns = np.log(returns + 1)
    
    rolling_std = log_returns.rolling(
        window=window, 
        min_periods=min_periods
    ).std()
    
    if annualize:
        rolling_std = rolling_std * np.sqrt(252)
    
    return rolling_std
```

### 5.2 中优先级: VaR 分位数精度

在 `analysis_v2/factors/volatility_extended.py` 的 `_safe_quantile` 中添加插值控制：

```python
def _safe_quantile(x, interpolation: str = "linear"):
    valid = x[~pd.isna(x)]
    if len(valid) < 2:
        return np.nan
    if valid.nunique() <= 1:
        return np.nan
    return pd.Series(valid).quantile(0.05, interpolation=interpolation)
```

### 5.3 低优先级: 文档更新

在因子文档中添加数值稳定性说明：

```
缺失处理：至少需要前{N}笔数据计算首个有效值，不足时返回NaN；
        输入含NaN时正确传播NaN（不导致其他位置计算错误）
```

---

## 6. 结论

| 类别 | 状态 |
|------|------|
| 除法运算 | ✓ 良好 |
| 对数运算 | ✓ 良好 |
| 波动率计算 | ⚠ 需改进 NaN 处理 |
| ATR计算 | ✓ 良好 |
| 分位数计算 | ⚠ 基本良好 |
| 平方根计算 | ✓ 良好 |

**整体评价**: 代码整体数值稳定性良好，主要问题是含 NaN 输入时的处理方式需要改进。

---

## 7. 附录：测试代码

测试代码位于 `tests/test_numerical_stability.py`，包含 21 个测试用例。

**运行方式**:
```bash
source .venv/bin/activate
export PYTHONPATH=/sessions/dazzling-kind-heisenberg/mnt/analysis_v2:$PYTHONPATH
python tests/test_numerical_stability.py
```
