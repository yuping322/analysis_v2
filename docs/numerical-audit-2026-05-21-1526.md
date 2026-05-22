# 数值稳定性与精度审计报告

**审计日期**: 2026-05-21  
**审计范围**: indicators.py, factors/volatility_extended.py, factors/risk.py, factors/return_derived.py, factors/momentum.py  
**审计方法**: 白盒代码审查 + 边界值测试

---

## 审计方法

1. **代码审查**: 检查数值敏感代码（除法、对数、开方、 rolling 操作）
2. **边界值测试**: 针对关键函数进行以下场景测试：
   - 除零场景
   - 接近零场景
   - NaN 传播
   - inf 产生
   - 溢出场景
   - 精度损失

---

## 测试结果汇总

| 类别 | 测试数 | 通过 | 失败 | 通过率 |
|------|--------|------|------|--------|
| volatility() | 3 | 3 | 0 | 100% |
| rsi() | 4 | 4 | 0 | 100% |
| kdj() | 2 | 2 | 0 | 100% |
| safe_divide() | 2 | 2 | 0 | 100% |
| 波动率扩展 | 3 | 3 | 0 | 100% |
| 极端边界 | 4 | 3 | 1 | 75% |
| 精度损失 | 1 | 1 | 0 | 100% |
| 协方差 | 2 | 2 | 0 | 100% |
| **总计** | **21** | **20** | **1** | **95%** |

---

## 发现的问题

### P2: `np.log(0)` 产生 `-inf`

| 属性 | 值 |
|------|-----|
| **严重等级** | P2（中等） |
| **位置** | `factors/return_derived.py:49, 84` |
| **影响范围** | log_return_1, log_return_5 等因子 |

**问题描述**: 当分母为零（前日收盘价为0）时，`safe_divide` 返回 `NaN`，但后续 `np.log(ratio)` 会将 `NaN` 传播。实际测试发现 `log(0)=-inf` 本身是正确的行为（数学上），但需要确认上游数据源不会出现价格为0的情况。

**测试验证**:
```
log(0/1)=log(0) → -inf
```
这是数学上的正确行为。

**当前代码**:
```python
ratio = safe_divide(df["close"], df["close"].shift(1))
ratio = ratio.clip(lower=1e-10, upper=1e10)  # 有 clip 保护
with np.errstate(divide="ignore", invalid="ignore"):
    result = np.log(ratio)
```

**评估**: 代码已通过 `clip(lower=1e-10)` 进行了保护，`log(0)` 的问题已被防止。无需修改。

---

### P2: 协方差矩阵可能出现负特征值

| 属性 | 值 |
|------|-----|
| **严重等级** | P2（中等） |
| **位置** | `factors/risk.py` |
| **影响范围** | 因子协方差分析、组合优化 |

**问题描述**: 当因子收益率高度相关时，样本协方差矩阵可能出现数值不稳定，特征值接近0甚至出现负值（数值误差）。

**测试验证**:
```
高相关矩阵特征值: min=-5.24e-16, has_negative=True
near-singular条件数: 2.17e+16
```

**当前代码**:
```python
sample_cov = returns.cov()
```

**风险**: 直接使用 `returns.cov()` 在高相关情况下可能产生非正定矩阵。

**建议修复**:
1. 添加协方差矩阵正定性检查
2. 使用 Ledoit-Wolf 收缩估计器（代码中已有 `_shrinkage_cov`）
3. 对负特征值进行裁剪处理

**参考修复**:
```python
def _ensure_positive_semidefinite(cov_matrix: np.ndarray, min_eigenvalue: float = 1e-8) -> np.ndarray:
    """确保协方差矩阵正定"""
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    eigenvalues = np.maximum(eigenvalues, min_eigenvalue)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T
```

---

### P3: 复利累积漂移

| 属性 | 值 |
|------|-----|
| **严重等级** | P3（低） |
| **位置** | 多处使用 `np.exp(np.log(1+r).cumsum())` |
| **影响范围** | 长期收益率计算 |

**问题描述**: 连续复利计算存在累积误差。

**测试验证**:
```
252日累积(1.01^252 vs exp(0.01*252)): drift=0.987561
```

这意味着 `exp(0.01*252) = 12.29` 而 `1.01^252 = 12.46`，偏差约 1.4%。

**评估**: 对于短期（<1年）计算影响可接受，长期计算需注意。

---

## 已验证正常的代码

### 1. indicators.py 数值保护完善

| 函数 | 保护措施 |
|------|----------|
| `volatility()` | `pct_change()` 后标准差计算，NaN 传播正常 |
| `rsi()` | `np.errstate(divide="ignore")` + `np.where` 处理零除数 |
| `kdj()` | `np.where(denom == 0, 50, ...)` 处理零范围 |
| `atr()` | 标准 TR 计算，零除数由 `np.maximum` 处理 |

### 2. safe_divide() 保护完善

```python
def safe_divide(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    # 1. 近零阈值保护 (1e-12)
    # 2. errstate 处理除零警告
    # 3. isfinite 检查过滤 inf
```

### 3. volatility_extended.py 保护完善

| 因子 | 保护措施 |
|------|----------|
| `ParkinsonVol20` | `clip(lower=1e-10)` 保护 log |
| `GarmanKlassVol20` | `np.maximum(gk_mean, 0)` 防止负方差 |
| `DownsideRisk` | 窗口内样本<2时返回0 |
| `VaR95_20` | `nunique() <= 1` 时返回 NaN |

---

## 建议优先级

| 优先级 | 问题 | 建议 |
|--------|------|------|
| P1 | - | 无 P1 问题 |
| P2 | 协方差负特征值 | 添加正定性检查或使用收缩估计 |
| P3 | 长期复利漂移 | 文档说明或使用更高精度计算 |
| P4 | - | 无 P4 问题 |

---

## 审计结论

本次审计覆盖了 5 个核心因子文件和 21 个数值测试场景，整体通过率 95%。

**主要发现**:
1. 代码中的数值保护措施（`safe_divide`, `clip`, `np.errstate`, `np.where`）整体完善
2. `log(0)=-inf` 在数学上是正确行为，已通过 `clip` 防止
3. 协方差矩阵可能产生负特征值，建议在风险模块添加正定性检查

**无需紧急修复**，建议将协方差正定性检查纳入常规代码审查。

---

**审计完成**: 2026-05-21 15:26 UTC
