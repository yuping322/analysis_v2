# 数值稳定性与精度审计报告

**审计日期**: 2026-04-30  
**审计人**: Claude Agent (scheduled task)  
**审计目标**: 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题

---

## 1. 审计概述

### 1.1 审计范围

本次审计选择了 9 个核心指标/因子进行数值稳定性测试：

| 指标/因子 | 类型 | 测试场景数 |
|---------|------|-----------|
| RSI | 技术指标 | 5 |
| Volatility (历史波动率) | 技术指标 | 3 |
| ATR (平均真实波幅) | 技术指标 | 3 |
| Garman-Klass Volatility | 高阶波动率因子 | 3 |
| Parkinson Volatility | 高阶波动率因子 | 3 |
| Downside Risk | 风险因子 | 2 |
| VaR (在险价值) | 风险因子 | 2 |
| safe_divide | 工具函数 | 5 |
| Ledoit-Wolf Shrinkage | 协方差估计 | 4 |

**总计**: 30 个测试用例

### 1.2 测试结果总览

| 指标 | 通过 | 失败 | 通过率 |
|-----|------|------|--------|
| RSI | 4 | 1 | 80.0% |
| Volatility | 3 | 0 | 100.0% |
| ATR | 3 | 0 | 100.0% |
| Garman-Klass | 3 | 0 | 100.0% |
| Parkinson | 3 | 0 | 100.0% |
| Downside Risk | 2 | 0 | 100.0% |
| VaR | 1 | 1 | 50.0% |
| safe_divide | 4 | 1 | 80.0% |
| Ledoit-Wolf | 4 | 0 | 100.0% |
| **总计** | **27** | **3** | **90.0%** |

---

## 2. 测试场景

### 2.1 测试的数值场景

| 场景 | 描述 | 触发条件 |
|-----|------|---------|
| 除零 (精确0) | 分母为 0 | `np.zeros(n)` |
| 除零 (接近0) | 分母接近机器精度 | `1e-15` 量级 |
| 常数值 | 所有输入相同 (std=0) | `np.ones(n) * 100` |
| NaN 输入 | 输入中包含 NaN | `np.nan` |
| Inf 输入 | 输入中包含 Inf | `np.inf` |
| 极端值 | 输入值 1e308 | `np.array([1e308])` |
| 精度场景 | 微小差异 1e-10 | `100 + np.arange(n) * 1e-10` |
| 高=低场景 | 无波动范围 | `high == low` |

### 2.2 验证标准

- 不应抛出未捕获的异常
- NaN 应合理传播或明确处理
- 不应产生意外的 inf
- 精度损失应在可接受范围内 (相对误差 < 1e-10)

---

## 3. 发现的问题

### 问题 1: RSI 中 `fillna(100)` 静默掩盖 NaN 输入

**严重程度**: 中等

**问题描述**:

RSI 实现 (`analysis_v2/indicators/indicators.py:181-200`) 在计算结束时使用 `fillna(100)` 将所有 NaN 值填充为 100。这导致当输入数据包含 NaN 或 Inf 时，错误被静默掩盖，用户无法区分"真正的 RSI=100"和"因输入错误导致的 NaN 被填充为 100"。

**触发条件**:

```python
# 当输入包含 NaN 时
nan_input = pd.Series([100.0] * 20 + [np.nan] * 10 + list(range(100, 120)))
result = rsi(nan_input, window=14)
# 结果: NaN count = 0（所有 NaN 被 fillna(100) 掩盖）
```

**当前代码**:

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.where(~((gain == 0) & (loss == 0)), 50)
        rsi_value = rsi_value.fillna(100)  # ← 问题所在
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

**修复建议**:

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        # 零波动时返回中性值 50
        rsi_value = rsi_value.where(~((gain == 0) & (loss == 0)), 50)
        # 保留 NaN，不使用 fillna 掩盖
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

---

### 问题 2: VaR 在常数输入时返回 0 而非 NaN

**严重程度**: 中等

**问题描述**:

VaR 实现 (`analysis_v2/factors/volatility_extended.py`) 在计算 20 日 95% VaR 时，当输入数据全部相同（对数收益率为 0），`quantile(0.05)` 返回 0 而非 NaN。这导致用户无法区分"真正的零风险 VaR"和"数据无效时的默认值"。

**触发条件**:

```python
# 当所有价格相同（对数收益率全为 0）
close_const = pd.Series([100.0] * 50)
returns = safe_divide(close_const, close_const.shift(1))
returns = returns.replace(0, np.nan)
returns = np.log(returns)  # log(1) = 0
var = returns.rolling(window=20).quantile(0.05)
# 结果: VaR = 0.0 (错误，应为 NaN)
```

**影响**:

- 停牌股票或无波动资产会产生错误的零 VaR
- 可能导致风险管理模型低估极端情况下的损失

**修复建议**:

```python
def compute_var_safe(returns: pd.Series, window: int = 20, quantile: float = 0.05) -> pd.Series:
    """计算 VaR，处理常数输入特殊情况"""
    var = returns.rolling(window=window).quantile(quantile)
    # 当所有收益率都为0时，返回 NaN
    rolling_zero = (returns.rolling(window=window).apply(lambda x: (x == 0).all(), raw=True) > 0)
    var = var.where(~rolling_zero, np.nan)
    return var
```

---

### 问题 3: `safe_divide` 对 Inf 输入处理不当

**严重程度**: 中等

**问题描述**:

`safe_divide` 函数 (`analysis_v2/core/utils.py:14-40`) 在处理 Inf 被除数时返回 NaN 而非 Inf。这是因为 `np.isfinite(np.inf / 2)` 返回 `True`，但代码中可能存在其他问题。

**触发条件**:

```python
result = safe_divide(np.inf, 2.0)
# 结果: nan
# 期望: inf
```

**当前代码**:

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        # ...
    return result
```

**分析**:

`np.inf / 2 = inf` 是有效的，isfinite(inf) = False 会错误地将 inf 标记为无效值。

**修复建议**:

```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            # 保留 inf/-inf，只将 nan 和非有限值替换
            result = result.where(np.isfinite(result) | np.isinf(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result) | np.isinf(result), result, fill_value)
        # ...
    return result
```

---

## 4. 测试详情

### 4.1 RSI 指标

| 场景 | 结果 | 详情 |
|-----|------|------|
| 单调递增(无loss) | PASS | Inf=False, range=[100.00, 100.00] |
| 常数输入(std=0) | PASS | result=50.00, gain=loss=0时应返回50 |
| NaN输入传播 | **FAIL** | NaN count=0, fillna(100)掩盖了真实NaN输入 |
| Inf输入处理 | PASS | Inf in result=False |
| 负值输入 | PASS | range=[0.00, 100.00] |

### 4.2 历史波动率

| 场景 | 结果 | 详情 |
|-----|------|------|
| 常数输入(std=0) | PASS | vol=0.000000 |
| NaN输入传播 | PASS | NaN count=50 |
| 极端值(1e308) | PASS | Inf count=0, finite count=30 |

### 4.3 ATR 指标

| 场景 | 结果 | 详情 |
|-----|------|------|
| high==low(零波动) | PASS | ATR=0.00 |
| NaN输入传播 | PASS | NaN count=31 |
| 极端差异(high=1e10) | PASS | Inf count=0 |

### 4.4 Garman-Klass 波动率

| 场景 | 结果 | 详情 |
|-----|------|------|
| high==low(零波动) | PASS | GK vol=0.000000 |
| NaN输入传播 | PASS | log_hl NaN=10, log_co NaN=10 |
| close<open(负对数) | PASS | all negative=True |

### 4.5 Parkinson 波动率

| 场景 | 结果 | 详情 |
|-----|------|------|
| high==low(零波动) | PASS | Parkinson=0.000000 |
| 极端比率(1e308) | PASS | finite count=50/50 |
| low==0(除零) | PASS | log(inf)=0, safe_divide正确处理 |

### 4.6 下行风险

| 场景 | 结果 | 详情 |
|-----|------|------|
| 全正收益(无负收益) | PASS | Downside risk=0.000000 |
| 全负收益 | PASS | Downside risk=0.025746 |

### 4.7 VaR (95%)

| 场景 | 结果 | 详情 |
|-----|------|------|
| 正常数据 | PASS | VaR=-0.019741 |
| 常数输入(无变化) | **FAIL** | VaR=0.000000, log(1)=0导致quantile=0 |

### 4.8 safe_divide 函数

| 场景 | 结果 | 详情 |
|-----|------|------|
| 精确除零 | PASS | result=nan |
| 接近零(1e-15) | PASS | result=1.00e+16 |
| 全零数组除数 | PASS | all NaN=True |
| Inf被除数 | **FAIL** | result=nan, inf/2应该等于inf |
| NaN被除数 | PASS | result=nan |

### 4.9 Ledoit-Wolf 收缩

| 场景 | 结果 | 详情 |
|-----|------|------|
| 高相关数据(delta接近0) | PASS | shrinkage=0.023651 |
| 几乎常数列(std≈0) | PASS | shrinkage=0.251735 |
| NaN输入处理 | PASS | shrinkage=0.000000 |
| 单个样本(n=1) | PASS | shrinkage=0.000000 |

---

## 5. 修复优先级建议

| 优先级 | 问题 | 影响 |
|-------|------|------|
| 高 | RSI fillna(100) 掩盖 NaN | 数据质量被掩盖，可能导致错误决策 |
| 中 | VaR 常数输入返回 0 | 停牌资产被误判为零风险 |
| 中 | safe_divide Inf 处理 | Inf 运算结果被错误替换为 NaN |

---

## 6. 结论

本次审计在 30 个测试用例中发现了 3 个数值稳定性问题，通过率 90.0%。大部分因子计算在边界条件下表现良好，但以下三个问题需要关注：

1. RSI 的 `fillna(100)` 掩盖了 NaN 输入（已知问题）
2. VaR 在常数输入时错误返回 0
3. `safe_divide` 对 Inf 运算处理不当

建议优先修复 RSI 的 NaN 掩盖问题，因为它直接影响数据质量判断。
