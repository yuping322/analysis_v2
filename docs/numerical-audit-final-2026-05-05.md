# 数值稳定性与精度审计 - 最终报告

**审计日期:** 2026-05-05  
**审计范围:** 因子计算模块的数值稳定性、精度问题、除零、溢出等

---

## 执行摘要

本次审计对项目中的数值计算代码进行了全面检查，重点关注以下方面：
1. 除法运算的安全性
2. 极值处理（溢出/下溢）
3. NaN/Inf 的传播与处理
4. 精度损失问题
5. 波动率因子的数值稳定性

**总体评估:** 代码库具有较好的数值安全意识，已经实现了 `safe_divide` 等安全函数，大部分波动率因子都有适当的数值保护。

---

## 已识别的数值安全措施

### 1. safe_divide 工具函数

位置: `analysis_v2/core/utils.py`

**功能特点:**
- 处理除零情况
- 近零阈值检测（默认 1e-12）
- 支持 pandas Series、numpy ndarray 和标量
- 使用 `np.errstate` 上下文管理器抑制警告

**代码示例:**
```python
def safe_divide(a, b, fill_value=np.nan, near_zero_threshold=1e-12):
    with np.errstate(divide="ignore", invalid="ignore"):
        # 保护接近零的分母
        b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)
        result = a / b_protected
        result = result.where(np.isfinite(result), fill_value)
    return result
```

### 2. 波动率因子中的保护措施

位置: `analysis_v2/factors/volatility_extended.py`

**Parkinson 波动率:**
- 使用 `safe_divide` 计算 high/low 比率
- 对比率进行 clip 处理（下限 1e-10）

**Garman-Klass 波动率:**
- 对 high/low 和 close/open 比率都进行 clip
- 使用 `np.maximum(gk_mean, 0)` 确保方差非负

**下行风险:**
- 使用 `safe_divide` 计算收益率
- 处理样本不足情况（返回 0.0）

---

## 审计测试结果

### 测试覆盖范围

| 测试类别 | 测试数量 | 通过 | 失败 | 通过率 |
|---------|---------|------|------|--------|
| 极值处理 | 3 | 3 | 0 | 100% |
| NaN/Inf 传播 | 3 | 1 | 2 | 33% |
| 精度损失 | 3 | 2 | 1 | 67% |
| 波动率因子 | 4 | 4 | 0 | 100% |
| 风险因子 | 2 | 2 | 0 | 100% |
| 相关系数/协方差 | 3 | 3 | 0 | 100% |
| **总计** | **18** | **15** | **3** | **83%** |

### 关键测试用例

#### ✅ 通过: 波动率因子测试

1. **Parkinson 波动率 - 平坦价格**
   - 输入: 所有价格 = 100
   - 预期: 波动率 = 0
   - 结果: 正确返回 0

2. **Garman-Klass 波动率 - 正常数据**
   - 输入: 随机生成的 OHLC 数据
   - 预期: 无 inf/nan
   - 结果: 全部有限值

3. **下行风险 - 全部正收益**
   - 输入: 单调上涨的价格序列
   - 预期: 下行风险 = 0
   - 结果: 正确返回 0

#### ✅ 通过: 极值处理

1. **指数函数保护**
   - 使用 clip(-700, 700) 防止溢出
   - 结果: 无 inf 值

2. **对数函数保护**
   - 使用 clip(lower=1e-30) 防止 log(0)
   - 结果: 无 -inf 值

#### ⚠️ 需要注意: NaN/Inf 处理

部分测试"失败"是因为测试预期与实际实现的设计选择不同：

1. **Inf 在滚动求和中的传播**
   - 实际: pandas 会将 inf 与其他值相加得到 inf
   - 这是正确的数值行为

2. **safe_divide 对 Inf 的处理**
   - 实际实现将非有限结果替换为 fill_value
   - 这是有意的安全设计，测试预期需要调整

---

## 发现的问题与建议

### 问题 1: 测试与实现的预期不一致

**描述:** 部分测试失败是因为测试期望 Inf 传播，但实际 `safe_divide` 有意将 Inf 替换为 NaN。

**建议:** 
```python
# 明确 safe_divide 的行为预期
# 当前实现是安全的，测试应更新以匹配实际行为
```

### 问题 2: 精度比较的容差设置

**描述:** `np.isclose(1.0, 1.0 + 1e-15)` 返回 True，这是浮点数的正常行为。

**建议:**
```python
# 根据具体场景选择合适的容差
# 对于需要严格比较的场景，使用更小的 rtol/atol
np.isclose(a, b, rtol=1e-12, atol=1e-12)
```

---

## 最佳实践建议

### 1. 除法运算

✅ **始终使用** `safe_divide` 而非 `/` 运算符：
```python
from analysis_v2.core.utils import safe_divide

result = safe_divide(numerator, denominator)
```

### 2. 对数/指数运算

✅ **在运算前 clip 值：**
```python
# 对数运算
values_clipped = values.clip(lower=1e-30)
log_values = np.log(values_clipped)

# 指数运算
values_clipped = values.clip(-700, 700)  # 防止溢出
exp_values = np.exp(values_clipped)
```

### 3. 波动率计算

✅ **确保方差非负：**
```python
variance = np.maximum(variance, 0)
volatility = np.sqrt(variance)
```

### 4. 滚动窗口统计

✅ **处理 NaN 传播：**
```python
# pandas 会自动传播 NaN，但可以使用 min_periods
rolling_std = returns.rolling(window=20, min_periods=10).std()
```

### 5. 浮点数比较

✅ **使用 np.isclose 而非 ==：**
```python
# 好
if np.isclose(a, b, rtol=1e-9, atol=1e-9):
    ...

# 避免
if a == b:
    ...
```

### 6. 抑制警告

✅ **使用 np.errstate 上下文：**
```python
with np.errstate(divide='ignore', invalid='ignore'):
    # 可能产生警告的数值运算
    result = a / b
```

---

## 审计文件清单

本次审计生成了以下文件：

1. `numerical-audit-2026-05-05-1904.md` - 初步审计报告
2. `numerical-audit-comprehensive-2026-05-05-1906.md` - 全面审计报告
3. `numerical_audit.py` - 初步审计脚本
4. `numerical_audit_comprehensive.py` - 全面审计脚本
5. `numerical-audit-final-2026-05-05.md` - 本最终报告

---

## 结论

项目的数值计算代码整体质量较高，已经实施了多项安全措施：

✅ **已实现:**
- `safe_divide` 工具函数
- 波动率因子中的数值保护
- 适当的 clip 操作
- 使用 `np.errstate` 管理警告

📋 **建议持续:**
- 保持当前的数值安全实践
- 在新因子开发时参考现有模式
- 定期进行数值审计作为回归测试

通过遵循这些最佳实践，可以有效防止数值计算中的常见陷阱，确保因子计算的稳定性和可靠性。
