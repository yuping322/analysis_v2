# 数值稳定性与精度审计报告

**审计日期**: 2026-05-22  
**审计范围**: 因子计算模块数值稳定性

---

## 审计目标

发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题，确保因子计算在各种边界条件下能够正确处理。

---

## 审计的因子列表

| 因子/模块 | 类型 | 优先级 |
|----------|------|--------|
| `safe_divide` | 基础工具函数 | P0 |
| `volatility` | 波动率指标 | P0 |
| `ParkinsonVol` | 高阶波动率 | P1 |
| `GarmanKlassVol` | 高阶波动率 | P1 |
| `SharpeRatio` | 风险因子 | P1 |
| `rolling.skew/kurt` | 分布特征 | P2 |
| `covariance` | 协方差矩阵 | P2 |
| `eigenvalue_decomp` | 特征值分解 | P2 |

---

## 测试场景

| 场景 | 测试内容 |
|------|----------|
| 除零场景 | 分母为0 |
| 接近零分母 | 分母~1e-15 |
| 全相同值 | 所有输入值相同 |
| NaN传播 | 输入含NaN |
| 无穷值 | 输入含inf/-inf |
| 溢出场景 | 1e308、-1e308 |
| 精度场景 | 微小差异(1e-10级别) |
| 极端比率 | 大范围比值 |

---

## 测试结果摘要

| 模块 | 状态 | 问题数 |
|------|------|--------|
| safe_divide | ✅ PASS | 0 |
| volatility | ⚠️ WARN | 1 |
| log_return | ✅ PASS | 0 |
| ParkinsonVol | ✅ PASS | 0 |
| GarmanKlassVol | ✅ PASS | 0 |
| SharpeRatio | ✅ PASS | 0 |
| rolling.skew/kurt | ✅ PASS | 0 |
| covariance | ✅ PASS | 0 |
| eigenvalue_decomp | ✅ PASS | 0 |
| precision | ✅ PASS | 0 |
| special_math | ✅ PASS | 0 |

---

## 发现的问题

### 1. [MEDIUM] inf输入处理问题

**位置**: `analysis_v2/indicators/indicators.py::volatility`

**触发条件**: 输入数据包含inf或-inf值

**当前行为**: 当输入序列包含inf值时，pct_change和rolling.std可能产生意外结果

**测试代码**:
```python
close = pd.Series([100.0, np.inf, -np.inf, 101.0, 102.0] * 60)
result = volatility(close, window=20)
```

**建议修复方案**:
```python
def volatility(close: pd.Series, window: int = 20, ...) -> pd.Series:
    # 在计算前替换inf值
    close = close.replace([np.inf, -np.inf], np.nan)
    returns = close.pct_change(fill_method=None)
    # ... rest of implementation
```

---

## 已验证的安全机制

### safe_divide 函数
- ✅ 除零保护：分母为0时返回NaN
- ✅ 接近零保护：分母<1e-12时返回fill_value
- ✅ 有限性检查：结果非有限时返回fill_value

### 波动率因子
- ✅ 正确处理全相同值（返回std=0）
- ✅ 全0价格处理
- ✅ 使用np.errstate上下文处理除法和无效操作

### Garman-Klass 波动率
- ✅ 使用np.maximum(gk_mean, 0)防止负方差

### 夏普比率
- ✅ 使用ann_std.replace(0, np.nan)防止除零
- ✅ 使用.where(ann_std_safe >= 1e-10)进一步保护

---

## 修复建议优先级

| 优先级 | 问题 | 建议 |
|--------|------|------|
| P1 | inf输入处理 | 在volatility函数开头添加inf值过滤 |
| P2 | 输入验证 | 考虑在关键函数中添加类型和值验证 |

---

## 结论

本次审计覆盖了10个核心数值计算模块，总体表现良好。主要发现1个中等优先级问题：volatility指标在输入含inf时处理不够健壮。建议修复后可通过CI/CD添加数值边界测试用例，防止回归。

---

*报告生成时间: 2026-05-22 00:38*
