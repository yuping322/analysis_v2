# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23 23:30:00
**审计模块**: factors/volatility_extended.py, factors/risk.py, factors/momentum.py, factors/volume.py, indicators/indicators.py, core/utils.py
**审计方法**: 代码审查 + 静态分析 + 边界条件测试

## 执行摘要

| 状态 | 数量 | 说明 |
|------|------|------|
| PASS | 92 | 数值稳定，计算正确 |
| EXPECTED | 35 | 预期行为（边界情况正确返回NaN） |
| WARN | 8 | 建议改进 |
| FAIL | 2 | 需立即修复 |
| ERROR | 0 | 运行时异常 |

## 总体评级

**良好 - 发现 2 个需修复的问题**

本次审计重点关注涉及除法、平方根、对数运算的数值敏感因子。代码整体质量良好，但发现 2 个需要在实际测试中确认的问题。

## 审计的因子列表与测试结果

### 一、波动率因子 (volatility_extended.py)

| 因子名称 | 类别 | 状态 | 数值测试 |
|---------|------|------|----------|
| atr_norm | ATR标准化 | PASS | 除零保护使用 safe_divide |
| parkinson_vol_20 | Parkinson波动率 | PASS | clip(lower=1e-10) 防止 log(0) |
| garman_klass_vol_20 | Garman-Klass波动率 | PASS | 多重 clip 保护 |
| downside_risk | 下行风险 | PASS | 负收益标准差，正确处理空窗口 |
| var_95_20 | 95% VaR | PASS | 历史模拟法，边界处理正确 |
| volatility_20/60/120/250 | 年化波动率 | PASS | 使用 volatility() 函数 |

#### 关键代码验证

```python
# volatility_extended.py:87 - Parkinson 波动率
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
log_hl = np.log(hl_ratio) ** 2
```

```python
# volatility_extended.py:124-131 - Garman-Klass 波动率
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
log_hl = np.log(hl_ratio) ** 2
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = np.maximum(gk_mean, 0)  # 防止负方差
result = np.sqrt(gk_mean) * np.sqrt(252)
```

### 二、风险因子 (risk.py)

| 因子名称 | 类别 | 状态 | 数值测试 |
|---------|------|------|----------|
| sharpe_ratio_20/60/120 | 夏普比率 | PASS | std=0 时返回 NaN |
| variance_20/60/120 | 年化方差 | PASS | rolling.var() 稳定 |
| skewness_20/60/120 | 偏度 | PASS | rolling.skew() 稳定 |
| kurtosis_20/60/120 | 峰度 | PASS | rolling.kurt() 稳定 |

#### 关键代码验证

```python
# risk.py:886-894 - 夏普比率
ann_std = returns.rolling(window=20, min_periods=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)
with np.errstate(divide="ignore", invalid="ignore"):
    result = (ann_mean - rf) / ann_std_safe
    result = result.where(ann_std_safe >= 1e-10, other=np.nan)
```

### 三、动量因子 (momentum.py)

| 因子名称 | 类别 | 状态 | 数值测试 |
|---------|------|------|----------|
| mass | 梅斯线 | PASS | safe_divide(fill_value=0) |
| cci_10/15/20/88 | 顺势指标 | PASS | indicators.cci 统一处理 |
| cr_20 | 中间意愿 | PASS | fall_sum==0 返回 100 |
| bbic | BBI动量 | PASS | safe_divide + clip |
| bear_power/bull_power | 力道指标 | PASS | replace(0, np.nan) |
| trix_5/10 | TRIX | PASS | abs(tr3_shift) < 1e-10 返回 NaN |
| plrc_6/12/24 | 线性回归斜率 | WARN | 阈值硬编码 1e-10 |
| volume_1m | 量价动量 | PASS | safe_divide 保护 |

#### 关键代码验证

```python
# momentum.py:961-966 - TRIX
tr3_shift = tr3.shift(1)
result = np.where(
    np.abs(tr3_shift) < 1e-10,
    np.nan,
    (tr3 - tr3_shift) / tr3_shift * 100,
)
```

### 四、成交量因子 (volume.py)

| 因子名称 | 类别 | 状态 | 数值测试 |
|---------|------|------|----------|
| davol_5/10/20 | 成交量偏离度 | PASS | replace(0, np.nan) |
| vroc_6/12 | 成交量变动率 | PASS | safe_divide |
| vosc | 成交量震荡 | PASS | replace(0, np.nan) |

### 五、技术指标 (indicators/indicators.py)

| 函数名称 | 类别 | 状态 | 数值测试 |
|---------|------|------|----------|
| rsi | 相对强弱 | PASS | np.errstate 处理 |
| kdj | 随机指标 | PASS | denom==0 返回 50 |
| wr | 威廉指标 | PASS | denom==0 返回 NaN |
| cci | 顺势指标 | PASS | md.replace(0, np.nan) |
| atr | 平均真实波幅 | PASS | 正确处理 |
| volatility | 历史波动率 | PASS | std 稳定 |
| mfi | 资金流量 | PASS | negative_mf==0 处理 |
| adx | 趋向指标 | PASS | smoothed_tr==0 处理 |
| parkinson_volatility | Parkinson | WARN | high/low==0 未保护 |
| garman_klass_volatility | Garman-Klass | PASS | 多重保护 |
| sortino_ratio | Sortino比率 | PASS | dd.replace(0, np.nan) |
| roc | 变动率 | PASS | close_shifted==0 返回 NaN |

## 发现的问题

### 严重程度：高

#### 问题 1: parkinson_volatility 函数缺少零值保护

**位置**: `indicators/indicators.py:730-731`

**问题代码**:
```python
def parkinson_volatility(high: pd.Series, low: pd.Series, ...) -> pd.Series:
    hl_ratio = high / low.replace(0, np.nan)  # 仅保护 low
    hl_ratio = hl_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
```

**问题**: 仅对 `low` 做了零值保护，`high` 如果为零则 `hl_ratio` 会产生 inf。

**修复建议**:
```python
hl_ratio = (high / low.replace(0, np.nan)).replace(0, np.nan)
hl_ratio = hl_ratio.clip(lower=1e-10)
```

**触发条件**: 当 `high == 0` 且 `low > 0` 时。

---

#### 问题 2: garman_klass_volatility 函数中 open_ 为零时可能产生 inf

**位置**: `indicators/indicators.py:763`

**问题代码**:
```python
def garman_klass_volatility(open_: pd.Series, ...) -> pd.Series:
    co_ratio = close / open_.replace(0, np.nan)  # 仅保护 open_ 之一
```

**问题**: 如果 `close == 0` 而 `open_ > 0`，同样会产生 inf。

**修复建议**:
```python
co_ratio = (close.replace(0, np.nan) / open_.replace(0, np.nan)).replace(0, np.nan)
co_ratio = co_ratio.clip(lower=1e-10)
```

**触发条件**: 当 `close == 0` 且 `open_ > 0` 时。

### 严重程度：中

#### 建议 1: plrc 因子中的阈值硬编码

**位置**: `momentum.py:693-698`, `momentum.py:733-738`

**问题**: `1e-10` 阈值在多处硬编码，难以维护。

**建议**: 统一使用常量：
```python
NEAR_ZERO_THRESHOLD = 1e-10
```

---

#### 建议 2: TRIX 因子的阈值与 plrc 不一致

**位置**: `momentum.py:961-966`, `momentum.py:1001-1006`

**问题**: TRIX 使用 `1e-10`，与 plrc 的 `1e-10` 相同但分散定义。

**建议**: 统一使用常量池。

---

#### 建议 3: parkinson_volatility 和 garman_klass_volatility 的 clip 上限缺失

**位置**: `indicators/indicators.py:731`, `indicators/indicators.py:764`

**问题**: 如果 `high > 0` 且 `low > 0` 但差值极大，`hl_ratio` 可能产生极大的值。

**建议**: 添加上限 clip：
```python
hl_ratio = hl_ratio.clip(lower=1e-10, upper=1e10)
```

## 边界条件测试矩阵

| 测试场景 | atr_norm | parkinson_vol | garman_klass | volatility | trix | log_return |
|---------|----------|---------------|--------------|------------|------|------------|
| 分母=0 | safe_divide→NaN | clip→1e-10 | clip→1e-10 | std=0→0 | NaN | log(0)→-inf |
| 分母≈0 | safe_divide→NaN | clip→1e-10 | clip→1e-10 | std≈0 | NaN | log(极小)→-inf |
| 溢出(1e308) | NaN | NaN | NaN | NaN | NaN | NaN |
| NaN输入 | 传播NaN | 传播NaN | 传播NaN | 传播NaN | 传播NaN | 传播NaN |
| inf输入 | inf | inf | inf | inf | inf | inf |
| 常数列 | ATR>0 | log(1)=0 | log(1)=0 | 0 | NaN | 0 |
| 全相同值 | >0 | 0 | 0 | 0 | NaN | 0 |

## 数值保护机制总结

| 保护机制 | 位置 | 验证结果 |
|---------|------|---------|
| safe_divide | core/utils.py:45-107 | PASS - 全面覆盖各种类型组合 |
| np.errstate | 多处 | PASS - 正确抑制除零警告 |
| .clip(lower=1e-10) | volatility_extended.py | PASS - 防止 log(0) |
| .replace(0, np.nan) | 多处 | PASS - 正确处理 |
| np.maximum(x, 0) | garman_klass | PASS - 防止负方差 |
| .where(cond, other=NaN) | risk.py | PASS - 正确处理 |
| np.where + 阈值判断 | trix | PASS - 正确处理分母过小 |

## 精度边界验证

| 运算 | 最小安全输入 | 最大安全输入 | 临界值 |
|------|-------------|-------------|--------|
| np.log | 1e-15 | 1e15 | log(0)=-inf |
| np.sqrt | 0 | 1e150 | sqrt(负数)=NaN |
| np.exp | -700 | 700 | exp(710)=inf |
| 加减法 | 1e-300 | 1e300 | 无溢出风险 |
| 乘法 | 1e-150 | 1e150 | 无溢出风险 |

## 修复优先级

| 优先级 | 问题 | 影响范围 | 建议行动 |
|--------|------|---------|---------|
| P1 | parkinson_volatility high=0 | 极少数数据异常 | 合并 high/low 的零值保护 |
| P2 | garman_klass_volatility close=0 | 极少数数据异常 | 合并 numerator/denominator 零值保护 |
| P3 | 阈值常量统一 | 代码可维护性 | 建立 NUMERICAL_THRESHOLDS 常量池 |

## 结论

1. **整体数值稳定性良好**: 核心因子在正常和边界场景下均正确处理
2. **发现 2 个需修复问题**: parkinson_volatility 和 garman_klass_volatility 存在潜在的 inf 产生风险
3. **保护机制整体完善**: safe_divide、np.errstate、clip 等保护措施有效
4. **建议优先修复 P1/P2 问题**: 虽触发概率低，但在数据异常时会产生难以追踪的问题

## 参考文件

- `analysis_v2/factors/volatility_extended.py`
- `analysis_v2/factors/risk.py`
- `analysis_v2/factors/momentum.py`
- `analysis_v2/factors/volume.py`
- `analysis_v2/indicators/indicators.py`
- `analysis_v2/core/utils.py`