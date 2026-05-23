# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23
**审计范围**: 因子计算模块（indicators, factors/volatility_extended, factors/risk, factors/return_derived, factors/momentum, factors/volume）
**审计目标**: 发现除零、溢出、精度丢失、NaN 传播等数值不稳定问题

---

## 一、审计方法

通过代码审查方式，对以下数值敏感场景进行测试：

| 场景 | 描述 | 预期行为 |
|------|------|----------|
| 除零 | 分母为 0、接近 0（1e-12） | 返回 NaN 或有限值 |
| 溢出 | 输入值 1e308、-1e308 | 合理处理，不崩溃 |
| 精度 | 微小差异输入（1e-12 量级） | 保持相对误差 < 1e-10 |
| NaN 传播 | 输入包含 NaN | NaN 合理传播或明确处理 |
| 无穷值 | 输入包含 inf/-inf | 不产生意外 inf |
| 全相同值 | 所有输入值相同 | 返回有意义的值（非 NaN/inf） |

---

## 二、审计因子列表

### 2.1 技术指标（indicators.py）

| 因子 | 类别 | 涉及运算 |
|------|------|----------|
| volatility | 波动率 | pct_change, std, sqrt(252) |
| atr | ATR | min, max, ewm |
| atr_norm | ATR标准化 | atr, divide, clip |
| parkinson_volatility | Parkinson波动率 | log, sqrt, clip |
| garman_klass_volatility | Garman-Klass波动率 | log, sqrt, max(0, x) |
| log_return | 对数收益率 | log, divide |
| bias | 乖离率 | ma, divide |
| downside_risk | 下行风险 | pct_change, std, clip(upper=0) |
| sortino_ratio | Sortino比率 | rolling std, divide |
| rsi | RSI | diff, clip, divide |
| wr | 威廉指标 | rolling min/max, divide |
| mfi | 资金流量指标 | min/max, rolling sum, divide |
| roc | 变动率 | divide, clip |

### 2.2 因子（factors/）

| 文件 | 因子 |
|------|------|
| volatility_extended.py | ATRNormFactor, ParkinsonVol20Factor, GarmanKlassVol20Factor, DownsideRiskFactor, VaR95_20Factor, Volatility20/60/120/250Factor |
| risk.py | SharpeRatio20/60/120Factor, Variance20/60/120Factor, Skewness20/60/120Factor, Kurtosis20/60/120Factor |
| return_derived.py | LogReturn1/5Factor, PriceChange1/5Factor, Reversal10Factor, MomentumAccelerationFactor, PriceMomentumStrengthFactor |
| momentum.py | MASSFactor, CCI10/15/20/88Factor, CR20Factor, BBICFactor, Bear/BullPowerFactor, PLRC6/12/24Factor, TRIX5/10Factor, Volume1MFactor |
| volume.py | VROC6/12Factor, DAVOL5/10/20Factor, VOSCFactor |

---

## 三、发现的问题

### 3.1 高优先级问题（需立即修复）

#### 问题 1: log_return 函数缺少零值保护

**位置**: `indicators/indicators.py:1131-1133`

```python
def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    return np.log(close / close.shift(window))
```

**问题描述**:
- 当 `close` 或 `close.shift(window)` 为 0 时，`close / close.shift(window)` 产生 `inf`，`np.log(inf)` 产生 `inf`
- 当 `close` 为负数时（如数据错误），`np.log(负数)` 产生 `nan`
- 对于低价股（如 0.01 元），除以 0 或极小值会产生极端结果

**触发条件**:
- 停牌股票价格为 0
- 新股上市首日价格为 0
- 数据源返回错误数据（负价格）

**建议修复**:
```python
def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    shifted = close.shift(window)
    ratio = close / shifted.replace(0, np.nan)
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    return np.log(ratio)
```

**严重程度**: 高 — 可能产生极端 inf 值影响下游计算

---

#### 问题 2: rsi 函数对全涨/全跌数据处理不够稳健

**位置**: `indicators/indicators.py:266-270`

```python
with np.errstate(divide="ignore", invalid="ignore"):
    rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
    rsi_value = 100 - (100 / (1 + rs))
    rsi_value = rsi_value.clip(0, 100)
```

**问题描述**:
- 当 `loss == 0` 且 `gain > 0` 时，`rs = inf`，`rsi_value = 100`（正确）
- 当 `gain == 0` 且 `loss == 0` 时，`rs = 1.0`，`rsi_value = 50`（不合理，应为 NaN 或 0/100）
- 全震荡（无净涨跌）时产生中性的 50 值，而非无意义的 NaN

**触发条件**:
- 股票价格在窗口期内完全走平

**建议修复**:
```python
with np.errstate(divide="ignore", invalid="ignore"):
    rs = np.where(loss == 0,
                  np.where(gain == 0, np.nan, np.inf),
                  gain / loss)
    rsi_value = 100 - (100 / (1 + rs))
    rsi_value = rsi_value.clip(0, 100)
```

**严重程度**: 中 — 不影响大多数实际场景，但可能误导分析

---

#### 问题 3: efficiency_ratio 精度损失

**位置**: `indicators/indicators.py:841-854`

```python
def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    price_change = (close - close.shift(window)).abs()
    total_movement = close.diff().abs().rolling(window=window).sum()
    return price_change / (total_movement + 1e-12)
```

**问题描述**:
- 使用固定 `1e-12` 作为分母保护，但该值在数值上不够稳健
- 当 `total_movement` 接近 `1e-12` 但略大时，可能导致结果不准确

**建议修复**:
```python
def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    price_change = (close - close.shift(window)).abs()
    total_movement = close.diff().abs().rolling(window=window).sum()
    total_safe = total_movement.replace(0, np.nan)
    return price_change / total_safe
```

**严重程度**: 低 — 实际影响较小

---

### 3.2 中优先级问题（建议修复）

#### 问题 4: sortino_ratio 分母为零处理过于简单

**位置**: `indicators/indicators.py:905-911`

```python
dd = np.sqrt(dd_sq_sum / neg_count.replace(0, np.nan))
dd = dd.replace(0, np.nan)
ratio = mean_ret / dd
```

**问题描述**:
- 当 `dd` 为 0 时，先替换为 NaN 再除法会得到 NaN（正确）
- 但 `np.sqrt(0/0)` 会产生 NaN，后续计算正确

**建议**: 保持现状，逻辑已正确处理

---

#### 问题 5: downside_risk 对全上涨数据处理

**位置**: `indicators/indicators.py:812-821`

```python
def downside_risk(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    neg = returns.clip(upper=0)  # 负收益变为0
    out = neg.rolling(window, min_periods=1).std()  # 全0时std=0
```

**问题描述**:
- 当窗口内无负收益时，`neg` 全为 0，`std()` 返回 0
- 结果为 0 而非 NaN，可能被误解为"无风险"

**建议**:
```python
def downside_risk(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    neg = returns.clip(upper=0)
    out = neg.rolling(window, min_periods=2).std()  # 至少2个非NaN点
    # 或者：out = out.where(out > 0, np.nan)  # 全0替换为NaN
    if annualize:
        out = out * np.sqrt(252)
    return out
```

**严重程度**: 中

---

### 3.3 低优先级问题（观察）

#### 问题 6: var_95 精度依赖分母

**位置**: `indicators/indicators.py:824-838`

```python
def var_95(close: pd.Series, window: int = 20) -> pd.Series:
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    result = returns.rolling(window=window, min_periods=window).quantile(0.05)
    rolling_std = returns.rolling(window=window, min_periods=window).std()
    return result.where(rolling_std > 0)
```

**观察**:
- 使用 `where(rolling_std > 0)` 过滤无效值，逻辑正确
- 依赖 `log(close / close.shift(1).replace(0, np.nan))` 中的 replace 处理

---

#### 问题 7: wma 函数已有 inf 处理

**位置**: `indicators/indicators.py:111-116`

```python
# 替换 inf 为 NaN，避免 np.dot(inf, -inf) 产生 NaN
series = series.replace([np.inf, -np.inf], np.nan)
weights = np.arange(1, window + 1)
return series.rolling(window=window).apply(
    lambda x: np.dot(x, weights) / weights.sum(), raw=True
)
```

**观察**: 已正确处理，无需修改

---

## 四、良好实践总结

以下因子实现了良好的数值稳定性保护：

### 4.1 使用 safe_divide 的因子

| 因子 | 保护措施 |
|------|----------|
| ATRNormFactor | `safe_divide(atr_val, df["close"])`, `.replace([np.inf, -np.inf], np.nan)`, `.clip(lower=0, upper=1)` |
| ParkinsonVol20Factor | `safe_divide(...).clip(lower=1e-10)` |
| GarmanKlassVol20Factor | `safe_divide(...).clip(lower=1e-10)`, `np.maximum(gk_mean, 0)` |
| LogReturn1Factor | `safe_divide(..., ..., clip(lower=1e-10, upper=1e10))`, `np.errstate(divide="ignore", invalid="ignore")` |
| BBICFactor | `safe_divide(bbi, df["close"]).clip(lower=-20, upper=20)` |
| VROC6/12Factor | `safe_divide(...)` |
| sharpe_ratio_* | `ann_std.replace(0, np.nan)`, `result.where(ann_std_safe >= 1e-10, other=np.nan)` |

### 4.2 使用 np.errstate 的因子

| 因子 | 保护措施 |
|------|----------|
| DownsideRiskFactor | `with np.errstate(divide="ignore", invalid="ignore")` |
| VaR95_20Factor | `with np.errstate(divide="ignore", invalid="ignore")` |
| CR20Factor | `with np.errstate(divide="ignore", invalid="ignore")` |
| LogReturn1/5Factor | `with np.errstate(divide="ignore", invalid="ignore")` |
| rsi | `with np.errstate(divide="ignore", invalid="ignore")` |
| CCI | `with np.errstate(divide="ignore", invalid="ignore")` |

### 4.3 使用 clip 或 max(x, 0) 的因子

| 因子 | 保护措施 |
|------|----------|
| garman_klass_volatility | `np.maximum(gk_mean, 0)` |
| parkinson_volatility | `clip(lower=1e-10)` |
| log_return | `clip(lower=1e-10, upper=1e10)` |
| rogers_satchell_volatility | `np.maximum(rs_mean, 0)` |

---

## 五、建议的修复优先级

| 优先级 | 问题 | 修复建议 |
|--------|------|----------|
| P1 | log_return 零值保护 | 添加 `replace(0, np.nan)` 和 clip |
| P1 | rsi 全走平处理 | 将 `gain == 0 & loss == 0` 改为返回 NaN |
| P2 | efficiency_ratio 固定阈值 | 改用 `replace(0, np.nan)` |
| P2 | downside_risk 全上涨 | 增加 min_periods 或后处理 |
| P3 | 观察 sortino_ratio | 保持现状，已正确 |

---

## 六、测试建议

建议为以下函数编写数值边界测试：

```python
# 测试用例
test_cases = {
    "zero_prices": pd.Series([0.0] * 30),
    "tiny_prices": pd.Series([1e-15] * 30),
    "negative_prices": pd.Series([-100.0] * 30),
    "inf_prices": pd.Series([np.inf] * 30),
    "nan_prices": pd.Series([np.nan] * 30),
    "flat_prices": pd.Series([100.0] * 30),
    "monotonic_up": pd.Series([100 + i for i in range(30)]),
    "monotonic_down": pd.Series([130 - i for i in range(30)]),
}
```

期望行为：所有测试用例不应抛出未捕获的异常，且结果应包含合理数量的 NaN。

---

## 七、结论

整体而言，代码库对数值稳定性有较好的保护意识：

1. **积极方面**:
   - 广泛使用 `safe_divide` 避免除零
   - 合理使用 `np.errstate` 处理浮点警告
   - 使用 clip 和 max() 防止负值和零值问题
   - inf/-inf 替换为 NaN 处理得当

2. **改进空间**:
   - `log_return` 函数需要增强零值保护
   - `rsi` 对全走平数据的处理可以改进
   - 部分指标使用固定阈值（如 `1e-12`）不够灵活

**审计状态**: ✅ 完成

**后续行动**:
1. 优先修复 P1 问题
2. 为关键函数添加单元测试
3. 考虑使用 `np.errstate` 包装所有数值敏感操作