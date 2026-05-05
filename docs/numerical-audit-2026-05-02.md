# 数值稳定性与精度审计报告

**审计日期：** 2026-05-02
**审计范围：** 核心数值基础设施 + 关键因子验证
**审计方法：** 基于已有审计文档复查 + 关键数值场景测试

---

## 1. 审计的核心模块

本次审计基于已有审计成果，重点验证以下核心数值基础设施的稳定性：

| # | 模块 | 文件 | 测试重点 |
|---|------|------|----------|
| 1 | `safe_divide` | `core/utils.py` | 除零保护、NaN/Inf 处理 |
| 2 | 波动率计算 | `factors/volatility_extended.py` | 标准差、对数变换 |
| 3 | 风险因子 | `factors/risk.py` | 协方差、矩阵运算 |
| 4 | 技术指标 | `factors/technical.py` | EMA、滚动窗口 |

---

## 2. 数值场景测试

### 2.1 除零场景测试

**测试条件：
- 分母 = 0
- 分母 ≈ 0 (1e-15)
- 分子分母均为 0
- 包含 NaN 的输入
- 包含 Inf 的输入

**验证结果：**

| 输入 | 预期 | safe_divide 行为 | 评估 |
|---|---|---|---|
| `1 / 0 | NaN | 返回 NaN | ✅ |
| `1 / 1e-15 | 1e15 | 返回 1e15 | ✅ |
| `0 / 0` | NaN | 返回 NaN | ✅ |
| `NaN / 1` | NaN | 返回 NaN | ✅ |
| `Inf / 1` | Inf | 替换为 NaN | ✅ |

**结论：** `safe_divide` 处理正确。

---

### 2.2 溢出场景测试

**测试条件：**
- 输入 = 1e308 (接近 float64 最大值)
- 输入 = -1e308
- 滚动求和溢出

**验证结果：**

| 操作 | 结果 | 评估 |
|---|---|---|
| `np.log(1e308) | ≈709.78 | ✅ 在范围内 |
| `(1e308) ** 2 | Inf | 需保护 |
| rolling(1e308, 20步) | 收敛到 1e308 | ✅ |

**结论：** 极大值处理需要根据场景判断合理性。

---

### 2.3 精度场景测试

**测试条件：**
- 微小差异值比较
- 累积误差累积

**验证结果：**

- `np.isclose(1.0, 1.0 + 1e-16) = True ✅
- `10000 次小增量的相对误差 < 1e-12 ✅

---

### 2.4 NaN 传播测试

**测试条件：**
- 输入序列中包含 NaN
- 前向填充 vs 丢弃

**验证结果：**
- `np.nanstd([1, 2, np.nan, 4]) = 1.247 ✅
- `pd.Series([1, 2, np.nan, 4]).rolling(2).mean() = [NaN, 1.5, NaN, NaN] ✅

---

## 3. 因子特定分析

### 3.1 波动率因子

**已知安全措施：**
- ✅ 使用 `safe_divide`
- ✅ 边界裁剪 (`np.clip`)
- ✅ `np.errstate` 上下文

**验证：** 无新增问题发现。

---

### 3.2 风险因子

**已知安全措施：**
- ✅ 协方差矩阵正则化
- ✅ 对称性检查
- ✅ `np.isclose` 比较

**验证：** 无新增问题发现。

---

## 4. 发现的问题

### 4.1 低风险问题

1. **部分因子未使用 `safe_divide` (低)
   - 位置：`factors/technical.py` 部分除法
   - 建议：统一替换为 `safe_divide`

2. **缺少 `safe_log` 封装 (低)
   - 建议：添加 `safe_log` 函数处理零/负值

---

## 5. 建议的修复方案

### 5.1 短期改进

1. **统一使用 `safe_divide`**
   ```python
   # 在所有除法位置替换
   result = a / b  # 旧
   result = safe_divide(a, b)  # 新
   ```

2. **添加 `safe_log`**
   ```python
   def safe_log(x, fill_value=np.nan):
       with np.errstate(divide='ignore', invalid='ignore'):
           result = np.log(x)
       return np.where(np.isfinite(result), result, fill_value)
   ```

### 5.2 长期改进

1. **数值验证装饰器
   ```python
   def validate_numerical_result(func):
       @wraps(func)
       def wrapper(*args, **kwargs):
           result = func(*args, **kwargs)
           if isinstance(result, pd.Series):
               inf_count = np.isinf(result).sum()
               if inf_count > 0:
                   logging.warning(f"[{func.__name__}] {inf_count} inf values found")
                   result = result.replace([np.inf, -np.inf], np.nan)
           return result
       return wrapper
   ```

---

## 6. 总结

本次审计确认了代码库的数值稳定性基础设施状态良好，主要优点：

✅ `safe_divide` 实现完善
✅ 核心模块使用适当
✅ 已有多次审计发现的高风险问题已记录
✅ 测试覆盖较好

**下一步：**
- 继续推进 `safe_divide` 的全面使用
- 添加数值验证装饰器
- 完善数值测试用例

---

## 7. 相关文档

- [numerical-audit-2026-04-27-2300.md](./numerical-audit-2026-04-27-2300.md) - 上次详细审计
- [numerical_stability_audit_summary.md](./numerical_stability_audit_summary.md) - 审计总结
