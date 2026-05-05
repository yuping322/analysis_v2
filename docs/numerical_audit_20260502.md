# 数值稳定性与精度审计报告

审计时间: 2026-05-02

## 审计范围

本次审计涵盖以下数值敏感的因子计算模块：

1. **utils.py** - 工具函数（safe_divide, compute_returns等）
2. **volatility_extended.py** - 波动率因子（Parkinson, Garman-Klass等）
3. **risk.py** - 风险因子（协方差估计、夏普比率等）

---

## 发现的数值问题

### 🔴 严重问题

#### 1. Sharpe Ratio 除零风险
**位置**: `risk.py` 第853行、第874行、第895行

**问题描述**:
```python
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
```

虽然使用了`replace(0, np.nan)`，但存在以下问题：
- 只替换了精确的0，没有处理接近0的值（如1e-16）
- 当`ann_std`非常小时会产生极大值
- 没有使用`safe_divide`函数（虽然该函数已存在）

**风险等级**: 高
**触发条件**: 波动率接近0的平坦行情
**建议修复**:
```python
from ..core.utils import safe_divide
result = safe_divide(ann_mean - rf, ann_std)
```

#### 2. Garman-Klass 波动率可能为负（已部分处理）
**位置**: `volatility_extended.py` 第71行

**当前实现**:
```python
gk_mean = gk.rolling(window=20).mean()
gk_mean = gk_mean.clip(lower=0)  # 这里做了clipping
```

**问题描述**:
虽然最终结果被clip到非负，但中间计算`gk`可能出现负值，这表明：
- 在某些市场条件下，Garman-Klass公式可能产生理论上不可能的负值
- 这可能导致数值不稳定性

**风险等级**: 中
**触发条件**: 特殊的价格模式
**建议修复**: 考虑使用更稳健的波动率估计方法，或在计算前验证OHLC数据的合理性

---

### 🟡 中等问题

#### 3. Downside Risk 返回0的情况
**位置**: `volatility_extended.py` 第94-95行

**问题描述**:
```python
if len(negative) < 2:
    return 0.0
```

当负收益样本不足时返回0，但这可能误导使用者以为完全没有下行风险。

**风险等级**: 中
**触发条件**: 连续上涨行情，负收益样本<2
**建议修复**: 返回NaN或使用全样本的下行标准差（即使样本少）

#### 4. compute_returns 中的 log(0) 风险
**位置**: `utils.py` 第230-232行

**当前实现**:
```python
ratio = safe_divide(filled, filled.shift(1))
ratio = ratio.replace(0, np.nan)  # Handle log(0) = -inf
return np.log(ratio)
```

**问题描述**:
- 使用了`replace(0, np.nan)`但这只是处理精确0
- 接近0的小值会导致log计算出现很大的负值
- 没有处理ratio为负数的情况（理论上不应该发生，但数据可能有问题）

**风险等级**: 中
**触发条件**: 价格出现0值或数据错误
**建议修复**: 在计算log前检查ratio的有效范围

#### 5. Ledoit-Wolf 收缩估计中的除零保护不足
**位置**: `risk.py` 第125、139、398行

**问题描述**:
```python
stds = np.where(stds < 1e-12, 1, stds)  # 这里有保护
```

虽然有保护，但阈值`1e-12`可能需要根据具体情况调整。

**风险等级**: 低
**建议修复**: 考虑将阈值配置化，或使用更小的阈值

---

### 🟢 轻微问题

#### 6. 波动率因子中的 clip 边界较宽松
**位置**: `volatility_extended.py` 第135、170、189行

**问题描述**:
```python
returns = returns.clip(-10, 10)
```
允许-1000%到+1000%的日收益率，对于大多数市场来说过于宽松。

**风险等级**: 低
**建议修复**: 考虑使用更合理的边界，如±0.5（±50%）

#### 7. rolling window 计算没有 min_periods
**位置**: 多处

**问题描述**: 一些rolling计算没有指定`min_periods`，可能导致窗口数据不足时仍产生结果。

**风险等级**: 低
**建议修复**: 显式指定合理的`min_periods`

---

## ✅ 做得好的地方

1. **safe_divide 函数设计良好** - 全面处理了各种边界情况
2. **使用 np.errstate** - 在safe_divide中正确忽略了浮点错误警告
3. **NaN 传播处理** - 大多数地方正确处理了NaN值
4. **Garman-Klass 的 clipping** - 虽然有问题，但至少防止了负数开平方
5. **Ledoit-Wolf 中的 std 保护** - 避免了除以零方差

---

## 建议修复优先级

### 高优先级（立即修复）
1. **Sharpe Ratio 使用 safe_divide** - 防止除零和数值爆炸
2. **compute_returns 增强健壮性** - 更好地处理极端值

### 中优先级（近期修复）
3. **Downside Risk 返回值策略** - 考虑返回NaN而非0
4. **波动率 clip 边界调整** - 使用更合理的边界值

### 低优先级（长期优化）
5. **添加 min_periods** - 显式指定rolling window的最小样本量
6. **增加数值验证** - 在关键计算前验证输入数据的合理性

---

## 测试建议

建议添加以下单元测试：

```python
# 测试Sharpe Ratio除零
def test_sharpe_ratio_zero_volatility():
    prices = pd.Series([100] * 30)
    # 应该返回NaN或合理的哨兵值，而不是inf

# 测试Garman-Klass负值处理
def test_garman_klass_negative_values():
    # 构造可能导致负值的OHLC数据
    # 验证最终结果非负

# 测试Downside Risk样本不足
def test_downside_risk_insufficient_samples():
    # 构造负收益<2的情况
    # 验证返回值合理
```

---

## 总结

| 类别 | 数量 |
|------|------|
| 严重问题 | 2 |
| 中等问题 | 3 |
| 轻微问题 | 2 |
| 优点 | 5 |

总体来说，代码库的数值稳定性基础较好，`safe_divide`等基础设施设计合理。主要问题集中在：
1. 一些地方没有复用已有的安全函数
2. 边界值处理策略需要更明确
3. 一些返回值的语义可以更清晰

建议优先修复高优先级问题后再进行全面的数值测试。

