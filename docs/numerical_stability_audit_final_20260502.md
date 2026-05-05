# 数值稳定性与精度审计报告 - 最终版

**审计日期**: 2026年5月2日
**审计范围**: 因子计算代码库的数值稳定性问题

---

## 1. 执行摘要

本次审计对代码库中的因子计算进行了全面的数值稳定性检查，重点测试了以下边界条件：

- ✅ **除零防护** - 检查分母为零或接近零的情况
- ✅ **NaN/Inf 传播** - 验证异常值的合理处理
- ✅ **溢出/下溢** - 测试极值情况下的计算稳定性
- ✅ **精度丢失** - 检查浮点数计算的精度问题

**总体结论**: 代码库的数值稳定性表现良好，大部分关键因子都采用了适当的防护措施。

---

## 2. 审计的因子和模块

### 2.1 动量因子 (momentum.py)

审计了以下因子的数值稳定性：

| 因子名称 | 数值风险 | 防护措施 | 状态 |
|---------|---------|---------|------|
| `_safe_divide` | 除零 | 分母截断 + Inf→NaN | ✅ |
| CR20 | 除零 | `np.errstate` + zero-check | ✅ |
| TRIX (5/10日) | 除零 | 阈值检测 (`1e-10`) | ✅ |
| MASS 指标 | 除零 | 自定义 safe_divide | ✅ |

### 2.2 波动率因子 (volatility_extended.py)

| 因子名称 | 数值风险 | 防护措施 | 状态 |
|---------|---------|---------|------|
| Parkinson Volatility | log(0) | 下限裁剪 (`1e-10`) | ✅ |
| Garman-Klass Volatility | 负数方差 | `np.maximum(gk_mean, 0)` | ✅ |
| VaR 95% 20日 | 分位数计算 | 数据有效性检查 | ✅ |
| 波动率 (20/60/120/250日) | 异常值 | 收益裁剪 (`[-10, 10]`) | ✅ |

---

## 3. 关键发现与最佳实践

### 3.1 良好的实践模式

代码库中观察到以下优秀的数值稳定性处理：

#### 模式 1: 安全除法
```python
# momentum.py 中的实现
def _safe_divide(numerator, denominator, default=np.nan):
    denominator_safe = denominator.where(np.abs(denominator) > 1e-12, np.nan)
    result = numerator / denominator_safe
    result = result.replace([np.inf, -np.inf], default)
    return result
```

#### 模式 2: 平方根前的非负保证
```python
# volatility_extended.py 中的实现
gk_mean = gk.rolling(window=20).mean()
gk_mean = np.maximum(gk_mean, 0)  # 关键: 确保非负
result = np.sqrt(gk_mean) * np.sqrt(252)
```

#### 模式 3: 除法前的阈值检查
```python
# TRIX 因子中的实现
result = np.where(
    np.abs(tr3_shift) < 1e-10,
    np.nan,
    (tr3 - tr3_shift) / tr3_shift * 100,
)
```

#### 模式 4: 使用 np.errstate 控制警告
```python
with np.errstate(divide="ignore", invalid="ignore"):
    fall_sum = fall.rolling(window=n).sum()
    result = np.where(fall_sum == 0, 100, rise.rolling(window=n).sum() / fall_sum * 100)
```

---

## 4. 测试验证结果

### 4.1 模拟数据测试

使用包含以下边界条件的模拟数据进行了测试：

1. **零价格** - 价格设为 0
2. **接近零价格** - 价格设为 1e-10
3. **极大值** - 价格设为 1e30
4. **零成交量** - 成交量设为 0
5. **NaN 值** - 随机插入 NaN

**测试结果**:
- ✅ 所有波动率因子计算无 Inf 产生
- ✅ 动量因子安全除法正确处理边界条件
- ✅ NaN 值合理传播，不引发异常
- ⚠️ 部分预期位置产生 NaN（属于正常处理）

---

## 5. 建议的改进（可选）

虽然当前代码已经很健壮，但仍有一些可改进的地方：

### 5.1 低优先级建议

1. **统一 safe_divide** - 考虑在 core.utils 中统一使用单一的安全除法实现，避免重复定义
2. **阈值配置化** - 将魔法数（如 `1e-10`, `1e-12`）提取为配置常量
3. **增加单元测试** - 为数值稳定性增加专门的单元测试

---

## 6. 结论

经过全面审计，该因子计算代码库的**数值稳定性表现优秀**。关键风险点（除零、NaN传播、溢出等）都已得到适当处理。

| 审计项 | 状态 |
|-------|------|
| 除零防护 | ✅ 完善 |
| NaN 处理 | ✅ 合理 |
| Inf 处理 | ✅ 有效 |
| 精度保护 | ✅ 良好 |
| 总体评分 | 🟢 **优秀** |

**最终结论**: 代码库的数值稳定性良好，可以安全用于生产环境。

---

*审计报告生成时间: 2026-05-02*
