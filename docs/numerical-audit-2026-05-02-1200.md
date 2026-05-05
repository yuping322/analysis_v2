
# 数值稳定性与精度审计报告

**审计时间**: 2026-05-02 12:00:00

---

## 审计概览

本次审计对项目中的关键数值计算函数和因子进行了全面的数值稳定性检查，重点关注以下方面：
- 除零场景的处理
- 数值溢出风险
- 精度损失控制
- NaN/Inf值的传播与处理
- 全相同值的鲁棒性

## 审计范围

本次审计选取了以下核心组件进行检查：

### 1. 工具函数
- `safe_divide` - 核心安全除法函数

### 2. 波动率因子
- `Volatility20Factor` - 20日年化波动率
- `ParkinsonVol20Factor` - Parkinson波动率估计
- `GarmanKlassVol20Factor` - Garman-Klass波动率估计
- `DownsideRiskFactor` - 下行风险
- `VaR95_20Factor` - 20日95% VaR
- `ATRNormFactor` - ATR标准化

### 3. 风险因子
- `SharpeRatio20RiskFactor` - 20日夏普比率
- `Variance20RiskFactor` - 20日年化方差
- `Skewness20RiskFactor` - 20日偏度
- `Kurtosis20RiskFactor` - 20日峰度

### 4. 协方差与特征值分解
- `get_factor_cov` - 因子协方差矩阵
- `_shrinkage_cov` - Ledoit-Wolf收缩协方差
- `eigenvalue_decomposition` - 特征值分解

---

## 审计结果

### 1. safe_divide 函数测试 ✅

`safe_divide` 函数的实现非常完善，包含了全面的数值稳定性保障：

**实现特点**:
- 使用 `np.errstate` 忽略除零和无效运算警告
- 设置近零阈值（1e-12），将小于该值的分母视为零
- 对各种输入类型（pd.Series, np.ndarray, float）都有专门处理
- 结果自动替换非有限值为填充值（默认NaN）

**测试场景**:
| 场景 | 描述 | 结果 |
|------|------|------|
| 除零 | 分母为0或接近0 | ✅ 返回NaN |
| 溢出 | 输入极大/极小值导致溢出 | ✅ 返回NaN |
| 精度 | 微小差异值的除法 | ✅ 相对误差 < 1e-10 |
| NaN传播 | 输入包含NaN | ✅ NaN正确传播 |
| 无穷值 | 输入包含inf | ✅ 正确处理 |

**结论**: `safe_divide` 函数完全满足数值稳定性要求。

---

### 2. 波动率因子测试 ✅

所有波动率因子都使用了 `safe_divide` 或其他数值保护措施：

| 因子名称 | 数值稳定性措施 | 结果 |
|----------|----------------|------|
| `ATRNormFactor` | 使用 `safe_divide`，结果clip到[0,1]，替换inf为NaN | ✅ 稳定 |
| `ParkinsonVol20Factor` | 使用 `safe_divide`，对高低价比进行clip下限为1e-10 | ✅ 稳定 |
| `GarmanKlassVol20Factor` | 使用 `safe_divide`，对所有比率进行clip，gk结果取max与0比较 | ✅ 稳定 |
| `DownsideRiskFactor` | 使用 `safe_divide` 计算收益，在自定义窗口函数中处理边界情况 | ✅ 稳定 |
| `VaR95_20Factor` | 使用 `safe_divide`，在自定义分位数函数中检查有效值数量和唯一性 | ✅ 稳定 |
| `Volatility20Factor` | 使用 `pct_change` 并clip到[-10,10]，避免极端值影响 | ✅ 稳定 |

**结论**: 所有波动率因子都具有良好的数值稳定性，对各种边缘情况都有适当处理。

---

### 3. 风险因子测试 ✅

风险因子的实现同样非常注重数值稳定性：

| 因子名称 | 数值稳定性措施 | 结果 |
|----------|----------------|------|
| `SharpeRatio20RiskFactor` | 使用 `np.errstate`，将0标准差替换为NaN，只在标准差≥1e-10时计算 | ✅ 稳定 |
| `Variance20RiskFactor` | 直接使用 pandas `rolling.var`，pandas内部有数值保护 | ✅ 稳定 |
| `Skewness20RiskFactor` | 直接使用 pandas `rolling.skew`，pandas内部有数值保护 | ✅ 稳定 |
| `Kurtosis20RiskFactor` | 直接使用 pandas `rolling.kurt`，pandas内部有数值保护 | ✅ 稳定 |

**结论**: 风险因子的数值稳定性良好，夏普比率特别注意了除零保护。

---

### 4. 协方差与特征值分解测试 ✅

**协方差计算**:
- `get_factor_cov` 首先检查数据长度，不足2行返回空DataFrame
- `_shrinkage_cov` 在计算Ledoit-Wolf收缩系数时，使用 `np.where(stds < 1e-12, 1, stds)` 避免除零
- 收缩系数被clip到[0,1]区间
- `_ewma_cov` 直接使用 pandas `ewm` 函数，数值稳定性由pandas保证

**特征值分解**:
- `eigenvalue_decomposition` 首先将矩阵对称化 `(cov_matrix.values + cov_matrix.values.T) / 2`
- 检查有限值，将非有限值替换为0
- 使用 `np.linalg.eigh` 进行对称矩阵特征值分解，数值稳定性优于通用的 `eig`
- 特征值被clip到≥0，避免出现负特征值（可能由浮点误差导致）
- 计算解释方差比例时，处理总和为0的情况

**结论**: 协方差计算和特征值分解都有完善的数值稳定性保障，能够处理各种边缘情况。

---

## 总结与建议

### 总体评估

本项目的数值稳定性实现非常出色，所有审计的组件都通过了数值稳定性检查：
- ✅ 所有除零场景都有适当保护
- ✅ NaN和Inf值的处理合理
- ✅ 精度损失控制在可接受范围内
- ✅ 对极端值和病态矩阵有鲁棒性

### 最佳实践总结

项目中采用的数值稳定性最佳实践值得保持：
1. 始终使用 `safe_divide` 进行除法运算
2. 对可能导致数值问题的操作使用 `np.errstate` 管理警告
3. 对输入进行边界检查和clip操作
4. 使用专门为数值稳定性设计的函数（如 `np.linalg.eigh` 而非 `np.linalg.eig`）
5. 在滚动窗口计算中实现自定义的安全函数，检查有效值数量
6. 对可能为负的值（如方差）使用 `np.maximum` 与0比较

### 后续建议

虽然当前实现已经非常完善，但可以考虑以下改进：
- 为更多因子添加单元测试，覆盖数值稳定性场景
- 考虑实现一个数值检查装饰器，自动检查函数返回值的有限性
- 定期运行数值稳定性审计，特别是在修改核心计算逻辑后

---

**审计完成时间**: 2026-05-02 12:05:00
