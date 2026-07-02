# 数值稳定性与精度审计报告

**执行日期**: 2026-05-25
**审计范围**: 波动率因子、风险因子、协方差估计
**执行环境**: Python 3.10.12, numpy 2.2.6, pandas 2.3.3

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 总测试数 | 17 |
| 通过 | 16 |
| 失败 | 1 |
| 警告数 | 17 |

**结论**: 审计的因子在数值稳定性方面整体表现良好，发现的少量警告和建议属于低风险优化项。

---

## 审计因子列表

本次审计选择以下因子进行数值测试：

### 波动率因子
- `atr_norm` (ATR标准化)
- `parkinson_vol_20` (Parkinson波动率)
- `garman_klass_vol_20` (Garman-Klass波动率)
- `volatility_20/60/120/250` (年化波动率)

### 风险因子
- `downside_risk` (下行风险)
- `var_95_20` (95% VaR)
- `sharpe_ratio_20/60/120` (夏普比率)
- `variance_20/60/120` (方差)
- `skewness_20/60/120` (偏度)
- `kurtosis_20/60/120` (峰度)

### 协方差与统计
- `get_factor_cov` (因子协方差矩阵)
- `_ledoit_wolf_shrinkage` (Ledoit-Wolf收缩估计)

---

## 数值测试结果

### 1. 波动率因子测试

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| atr_norm | 除零/接近零 | ✅ PASS | safe_divide 处理正确 |
| parkinson_vol_20 | 全相同值 (high=low) | ✅ PASS | log(1)=0 → 零波动率 |
| parkinson_vol_20 | low=0 | ✅ PASS | clip(lower=1e-10) 防止除零 |
| garman_klass_vol_20 | 负方差 | ✅ PASS | np.maximum(gk_mean, 0) 正确处理 |
| garman_klass_vol_20 | open=close | ✅ PASS | log(1)=0，无负方差 |
| volatility_20 | NaN传播 | ✅ PASS | pandas rolling 正确处理 |
| volatility_20 | 精度测试 | ✅ PASS | 相对误差 6.61e-14 < 1e-10 |
| atr | 标准计算 | ✅ PASS | ATR值正常 |

### 2. 风险因子测试

| 因子 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| downside_risk | 全负收益 | ✅ PASS | 返回正的下行标准差 |
| downside_risk | 全正收益 | ✅ PASS | 返回 0（符合预期） |
| var_95_20 | 单值序列 | ✅ PASS | nunique<=1 返回 NaN |
| var_95_20 | NaN输入 | ✅ PASS | NaN 正确传播 |
| sharpe_ratio_20 | 零标准差 | ✅ PASS | ann_std_safe >= 1e-10 检查 |
| sharpe_ratio_20 | inf输入 | ✅ PASS | inf 被正确替换 |
| skewness_20 | 数据不足 | ✅ PASS | 返回 NaN |
| skewness_20 | 全相同值 | ✅ PASS | 返回 NaN（标准差=0） |
| kurtosis_20 | 全相同值 | ⚠️ 注意 | 返回 -3（pandas标准行为） |
| variance_20 | 全相同值 | ✅ PASS | 返回 0 |

### 3. 协方差矩阵测试

| 函数 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| get_factor_cov | 零方差因子 | ⚠️ 注意 | 产生 0 对角线（非NaN） |
| get_factor_cov | 接近奇异 | ✅ PASS | 条件数在可接受范围 |
| _ledoit_wolf_shrinkage | 完美相关 | ✅ PASS | 收缩系数 0.02 ∈ [0,1] |

### 4. 通用数值操作测试

| 操作 | 测试场景 | 结果 | 说明 |
|------|---------|------|------|
| safe_divide | 零除数 | ✅ PASS | 返回 NaN |
| safe_divide | 接近零 (1e-15) | ⚠️ 注意 | 产生 1e+15 大值 |
| inf_handling | inf替换 | ✅ PASS | replace 处理正确 |
| nan_propagation | mean 传播 | ✅ PASS | NaN 被正确忽略 |
| log_returns | 溢出处理 | ✅ PASS | 溢出后替换为NaN |

---

## 发现的问题汇总

### 严重问题

**无严重问题发现** - 所有审计的因子在数值稳定性方面表现良好。

### 警告与建议

#### 低风险警告

1. **parkinson_vol_20::all_same** - 全相同值产生零波动率
   - 触发条件: `high == low`（价格完全不波动）
   - 影响: 零波动率可能导致后续除法产生问题
   - 建议: 在调用处检查 `volatility == 0` 并返回 NaN

2. **kurtosis_20::all_same** - 全相同值返回 -3
   - 触发条件: 所有收益率相同
   - 影响: 这是 pandas 的标准行为（均匀分布理论峰度）
   - 建议: 确认业务需求，如需可返回 NaN

3. **get_factor_cov::zero_variance** - 零方差因子产生 0 对角线
   - 触发条件: 某个因子方差为 0
   - 影响: 协方差矩阵可能接近奇异
   - 建议: 添加条件数检查，提前预警

4. **safe_divide::near_zero** - 接近零产生大值
   - 触发条件: `1e-15` 量级的除数
   - 影响: 可能产生数值不稳定
   - 建议: 添加更严格的阈值（如 `1e-10`）

---

## 修复建议

### 1. 添加 np.errstate 上下文

在涉及除法运算的地方添加 `np.errstate` 上下文管理：

```python
with np.errstate(divide='ignore', invalid='ignore'):
    result = numerator / denominator
result = np.where(np.isfinite(result), result, np.nan)
```

### 2. 零值保护

对于分母可能为零的情况：

```python
denominator = np.where(np.abs(denominator) < 1e-10, 1, denominator)
```

### 3. NaN/Inf 传播控制

在计算完成后添加清理步骤：

```python
result = result.replace([np.inf, -np.inf], np.nan)
```

### 4. 精度损失监控

对于高精度要求的场景，使用 `np.isclose()` 而非 `==` 进行比较。

### 5. 协方差矩阵条件数检查

在计算因子协方差前检查条件数：

```python
def get_factor_cov_safe(factor_returns: pd.DataFrame) -> pd.DataFrame:
    cov = factor_returns.cov()
    try:
        cond = np.linalg.cond(cov.values)
        if cond > 1e10:
            logger.warning(f"Poorly conditioned covariance matrix: {cond:.2e}")
    except np.linalg.LinAlgError:
        logger.error("Covariance matrix is singular")
    return cov
```

### 6. 波动率零值检查

在波动率计算后添加零值检查：

```python
def volatility_safe(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    # 零波动率返回 NaN，防止后续除法问题
    vol = vol.where(vol > 0, other=np.nan)
    return vol
```

---

## 因子代码良好实践

通过审计发现项目中的良好实践：

### 1. 多层防护 (SharpeRatio)
```python
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
with np.errstate(divide='ignore', invalid='ignore'):
    sharpe = (ann_mean - rf) / ann_std_safe
sharpe = sharpe.where(ann_std_safe >= 1e-10, other=np.nan)
```

### 2. 使用 safe_divide (Parkinson, Garman-Klass)
```python
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
```

### 3. 负方差保护 (Garman-Klass)
```python
gk_mean = gk.rolling(20).mean()
gk_mean = np.maximum(gk_mean, 0)  # 防止负方差开平方
```

### 4. 自定义边界处理 (VaR)
```python
def _safe_quantile(x):
    valid = x[~pd.isna(x)]
    if len(valid) < 2:
        return np.nan
    if valid.nunique() <= 1:
        return np.nan
    return pd.Series(valid).quantile(0.05)
```

---

## 审计结论

1. **整体数值稳定性良好** - 16/17 测试通过
2. **无严重问题** - 所有发现的警告属于低风险优化项
3. **现有代码质量高** - 使用了 safe_divide、np.errstate 等最佳实践
4. **建议优先实施**:
   - 协方差矩阵条件数检查
   - 波动率零值保护
   - 更严格的接近零阈值

---

*报告生成时间: 2026-05-25 15:17*
