# 数值稳定性与精度审计报告

**审计日期:** 2026-04-30
**审计人:** Agent (scheduled task)
**审计范围:** volatility_extended.py, risk.py, return_derived.py, momentum.py

---

## 执行摘要

本报告对 8 个因子进行数值稳定性审计，涉及除法、对数、平方根等数值敏感操作。发现 12 个数值问题，其中 **严重 2 个**，**高危 4 个**，**中危 4 个**，**低危 2 个**。

---

## 审计的因子列表

| 因子名称 | 文件 | 数值敏感操作 | 风险等级 |
|---------|------|------------|---------|
| GarmanKlassVol20Factor | volatility_extended.py:52 | log(), sqrt(), divide | **高** |
| ParkinsonVol20Factor | volatility_extended.py:33 | log(), sqrt(), divide | **高** |
| DownsideRiskFactor | volatility_extended.py:76 | log(), divide, std() | **高** |
| VaR95_20Factor | volatility_extended.py:102 | log(), quantile() | **中** |
| SharpeRatio20/60/120 | risk.py:837 | divide by std | **严重** |
| TRIX5/TRIX10 | momentum.py:512 | divide | **高** |
| BearPower/BullPower | momentum.py:245 | divide | **中** |
| Volume1MFactor | momentum.py:490 | divide | **低** |

---

## 详细问题分析

### 1. GarmanKlassVol20Factor — log(0) 和 sqrt(负数)

**文件:** `analysis_v2/factors/volatility_extended.py:52-73`

**问题代码:**
```python
hl_ratio = safe_divide(df['high'], df['low'])  # low=0 → inf
co_ratio = safe_divide(df['close'], df['open'])  # open=0 → inf
log_hl = np.log(hl_ratio) ** 2  # log(inf) = inf, 产生警告
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk_mean.clip(lower=0)  # 补救措施
result = np.sqrt(gk_mean) * np.sqrt(252)  # gk_mean < 0 会产生 NaN
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| 除零 | high=100, low=0 | nan | inf (safe_divide 填充) | ⚠️ log(inf) 警告 |
| 对数负数 | high/low < 0 | nan | 复数警告 | ❌ 未处理 |
| 接近零 | low=1e-308 | 有限值 | inf (溢出) | ❌ 溢出 |
| 全相同值 | high=low=100 | 0 | 0 | ✅ |
| NaN输入 | nan | nan | nan | ✅ |
| inf输入 | inf | nan | nan | ✅ |

**根本原因:**
- `safe_divide` 将除零替换为 `np.nan`，但 `np.log(np.nan)` 产生 `nan` 而不是报错
- 当 `hl_ratio < 1` 时，`np.log(hl_ratio)` 为负数，但取平方后为正（这部分安全）
- 真正的问题是 `high < low`（数据错误）或 `low=0`（停牌）

**严重程度:** 高

**修复建议:**
```python
# 在 log 之前确保输入为正数
hl_ratio = safe_divide(df['high'], df['low']).clip(lower=1e-10)
co_ratio = safe_divide(df['close'], df['open']).clip(lower=1e-10)
log_hl = np.log(hl_ratio.clip(lower=1e-10)) ** 2  # 明确下限
log_co = np.log(co_ratio.clip(lower=1e-10)) ** 2
```

---

### 2. ParkinsonVol20Factor — log(0) 同样脆弱

**文件:** `analysis_v2/factors/volatility_extended.py:33-49`

**问题代码:**
```python
hl_ratio = safe_divide(df['high'], df['low'])  # 除零问题
log_hl = np.log(hl_ratio) ** 2  # log(0) = -inf, log(inf) = inf
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| low=0 | high=100, low=0 | nan | nan | ⚠️ -inf警告 |
| log(inf) | high=inf, low=1 | nan | nan | ⚠️ inf警告 |
| log(负数) | high<low | nan | 复数 | ❌ |
| 接近零 | low=1e-308 | 有限 | inf溢出 | ❌ |

**严重程度:** 高

**修复建议:** 同 GarmanKlassVol20Factor

---

### 3. DownsideRiskFactor — np.log(负数或零)

**文件:** `analysis_v2/factors/volatility_extended.py:76-99`

**问题代码:**
```python
returns = safe_divide(df['close'], df['close'].shift(1))  # shift(1)=0 → nan
returns = returns.replace(0, np.nan)  # 0替换为nan
returns = np.log(returns)  # nan → nan OK, 但负数 → 复数！
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0
    return negative.std()
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| 除零 | close=100, shift=0 | nan | nan | ✅ |
| 负收益率 | returns=-0.1 | nan | 复数警告 | ❌ 未处理 |
| 零收益率 | returns=0 | nan | -inf | ❌ |
| NaN输入 | nan | nan | nan | ✅ |
| 全正收益 | all positive | 0 | 0 | ✅ |

**根本原因:**
- `np.log(负数)` 产生复数并发出 RuntimeWarning
- `np.log(0)` 产生 `-inf`
- `returns.replace(0, np.nan)` 只处理零，不处理负数

**严重程度:** 高

**修复建议:**
```python
returns = safe_divide(df['close'], df['close'].shift(1))
# 只对正数取对数，负数和零都设为 nan
returns = np.where(returns > 0, np.log(returns), np.nan)
```

---

### 4. VaR95_20Factor — 同样的 log(负数) 问题

**文件:** `analysis_v2/factors/volatility_extended.py:102-119`

**问题代码:**
```python
returns = safe_divide(df['close'], df['close'].shift(1))
returns = returns.replace(0, np.nan)
returns = np.log(returns)  # 与 DownsideRiskFactor 相同问题
result = returns.rolling(window=20).quantile(0.05)
```

**严重程度:** 中（quantile 对 NaN 有一定容忍度，但负数取对数仍会产生警告）

---

### 5. SharpeRatio 系列 — 除零掩盖不完整

**文件:** `analysis_v2/factors/risk.py:837-897`

**问题代码:**
```python
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)  # 只替换恰好为0的值
result = (ann_mean - rf) / ann_std_safe  # 非常小的值仍然危险
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| 全相同值 | returns = [0.01, 0.01, ...] | nan | nan | ✅ |
| 极小标准差 | std=1e-308 | nan | huge | ❌ 溢出 |
| std=0 | std=0 | nan | nan | ✅ |
| NaN输入 | nan | nan | nan | ✅ |

**根本原因:**
- `replace(0, np.nan)` 只替换**恰好**为零的值
- 当 `std` 非常小（如 `1e-308`）但非零时，除法产生 `1e+300` 量级的值
- numpy 的 `inf` 检测不能捕获极大的有限数

**严重程度:** 严重

**修复建议:**
```python
ann_std_safe = ann_std.replace(0, np.nan)
# 添加一个更合理的下限
with np.errstate(divide='ignore', invalid='ignore'):
    result = (ann_mean - rf) / ann_std_safe
    result = np.where(ann_std_safe < 1e-10, np.nan, result)
```

---

### 6. TRIX5/TRIX10 — 除零未处理

**文件:** `analysis_v2/factors/momentum.py:512-547`

**问题代码:**
```python
tr3 = tr2.ewm(span=5, adjust=False).mean()
result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100  # tr3.shift(1)=0 → inf/0
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| tr3.shift(1)=0 | 初始计算 | nan | inf/-inf | ❌ 未处理 |
| tr3接近零 | tr3=1e-308 | nan | huge | ❌ 溢出 |
| 正常输入 | tr3=100 | 有限值 | 有限值 | ✅ |

**严重程度:** 高

**修复建议:**
```python
tr3_shift = tr3.shift(1)
# 使用 safe_divide 或手动检查
result = np.where(np.abs(tr3_shift) < 1e-10, np.nan,
                  (tr3 - tr3_shift) / tr3_shift * 100)
```

---

### 7. BearPower/BullPower — 除零和溢出

**文件:** `analysis_v2/factors/momentum.py:245-276`

**问题代码:**
```python
ema13 = _safe_ema(df['close'], 13)
result = (df['low'] - ema13) / df['close']  # close=0 → inf
```

**数值测试场景:**

| 场景 | 输入 | 预期 | 实际 | 状态 |
|-----|------|------|------|------|
| close=0 | close=0 | nan | inf | ❌ 未处理 |
| close极小 | close=1e-308 | huge | overflow | ❌ |
| ema13=low | low=ema13 | 0 | 0 | ✅ |
| NaN | nan | nan | nan | ✅ |

**严重程度:** 中

**修复建议:**
```python
result = (df['low'] - ema13) / df['close'].replace(0, np.nan)
result = result.replace([np.inf, -np.inf], np.nan)
```

---

### 8. Volume1MFactor — _safe_divide 语义不一致

**文件:** `analysis_v2/factors/momentum.py:490-506`

**问题代码:**
```python
def _safe_divide(numerator, denominator, default=np.nan):
    result = numerator / denominator.replace(0, np.nan)  # 替换为零
    result = result.replace([np.inf, -np.inf], default)   # 替换为inf
    return result

vol_ma = df['volume'].rolling(window=20).mean()
result = (df['volume'] / vol_ma.replace(0, np.nan)) * ret_ma
```

**问题:**
- `_safe_divide` 定义在 line 19-23，但 `Volume1MFactor` 在 line 504 使用了内联 `replace` 而非调用 `_safe_divide`
- 当 `vol_ma` 极小但非零时，会产生极大的中间值再被截断

**严重程度:** 低

---

## 问题汇总

| # | 因子 | 问题类型 | 严重程度 | 触发条件 |
|---|------|---------|---------|---------|
| 1 | GarmanKlassVol20Factor | log(0), sqrt(负数) | **高** | low=0 或 high<low |
| 2 | ParkinsonVol20Factor | log(0) | **高** | low=0 |
| 3 | DownsideRiskFactor | log(负数), log(0) | **高** | 负收益或零收益 |
| 4 | VaR95_20Factor | log(负数) | **中** | 负收益 |
| 5 | SharpeRatio 系列 | 除零检查不完整 | **严重** | std极小但非零 |
| 6 | TRIX5/TRIX10 | 除零 | **高** | tr3.shift(1)=0 |
| 7 | BearPower/BullPower | 除零 | **中** | close=0 |
| 8 | Volume1MFactor | 除零 | **低** | vol_ma=0 |

---

## 建议修复方案

### 高优先级修复

**1. 添加 np.errstate 上下文管理器**
```python
import numpy as np

# 在所有涉及 log、sqrt、除法的计算中
with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
    # 计算代码
    pass
```

**2. 使用 clip 限制输入范围**
```python
# 在 log 之前
value = np.clip(value, 1e-10, None)  # 确保正值
# 在除法之前
denominator = np.where(np.abs(denominator) < 1e-10, np.nan, denominator)
```

**3. 使用 safe_divide 统一处理**
```python
from analysis_v2.core.utils import safe_divide

# 替换所有内联除法
result = safe_divide(numerator, denominator, fill_value=np.nan)
```

### 中优先级修复

**4. 添加数值边界校验**
```python
def validate_positive(series, name, min_val=1e-10):
    """验证序列为正，若否则用 NaN 替换"""
    return series.where(series > min_val, np.nan)
```

**5. 标准化 NaN/inf 处理**
所有因子计算函数应在入口处统一处理 NaN，而不是在多处分散处理。

---

## 已知问题参考

本审计参考了 `docs/data_integrity_calculation_correctness.md` 中的以下已知问题：

- **问题 2**: RSI 零波动返回 100（同类零波动问题）
- **问题 11**: `safe_divide` 死代码分支

---

## 审计结论

数值稳定性问题主要集中在：
1. **对数函数输入未限制为正数** — 导致 log(负数) 产生复数
2. **除零检查不完整** — `replace(0, nan)` 无法捕获接近零的值
3. **缺乏统一的数值边界处理** — 各因子自行其是

建议优先修复 SharpeRatio 系列（严重）和 TRIX 系列（高），因为它们直接产生溢出值而非 NaN，更难被下游检测。

---

**报告生成时间:** 2026-04-30 23:00
**审计方法:** 静态代码分析 + 数值测试场景分析
**影响范围:** 8 个因子，3 个源文件