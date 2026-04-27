# 数值稳定性审计报告

**审计日期**: 2026-04-28
**审计人**: Automated Agent
**仓库**: analysis_v2
**分支**: main (commit on 2026-04-27)

---

## 1. 审计概要

本次审计针对因子计算模块中的数值稳定性问题进行了系统化测试。选取了 **10 个因子/指标**，在 **7 种数值边界场景**下进行了全面测试，覆盖了除法、对数、平方根、标准差等数值敏感操作。

### 审计因子列表

| # | 因子名称 | 类别 | 关键操作 | 文件位置 |
|---|---------|------|---------|---------|
| 1 | `rsi_14` | technical | 增益/损失比、除法 | `indicators/indicators.py` |
| 2 | `atr_norm` | volatility | ATR/收盘价、除法 | `factors/volatility_extended.py` |
| 3 | `parkinson_vol_20` | volatility | log(high/low)、平方根 | `factors/volatility_extended.py` |
| 4 | `garman_klass_vol_20` | volatility | log(H/L)、log(C/O)、平方根 | `factors/volatility_extended.py` |
| 5 | `cci_10` | momentum | 典型价格、MAD除法 | `factors/momentum.py` |
| 6 | `mass` | momentum | EMA比值除法、滚动求和 | `factors/momentum.py` |
| 7 | `log_return_1` | return_derived | log(close/shift)、除法 | `factors/return_derived.py` |
| 8 | `volatility_20` | volatility | pct_change、rolling.std | `factors/volatility_extended.py` |
| 9 | `downside_risk` | volatility | log returns、条件std | `factors/volatility_extended.py` |
| 10 | `reversal_10` | return_derived | close/shift(close)、除法 | `factors/return_derived.py` |

### 测试场景

| 场景 | 描述 | 测试目的 |
|------|------|---------|
| normal | 随机游走数据（均值~10，波动~0.05） | 基准行为 |
| zero_close | 收盘价全为 0 | 除零、log(0) 行为 |
| near_zero_close | 收盘价 = 1e-15 | 极小分母精度 |
| all_same_values | 所有 OHLC = 10 | 零波动/零方差行为 |
| contains_nan | 3 个注入 NaN | NaN 传播范围 |
| contains_inf | 2 个注入 inf/-inf | 无穷值传播 |
| large_values | 所有价格 = 1e300 | 溢出行为 |
| tiny_differences | 价格差异 ~1e-12 | 浮点精度 |

### 审计结果摘要

| 严重级别 | 数量 | 说明 |
|---------|------|------|
| CRITICAL | 0 | 无未捕获异常或崩溃 |
| HIGH | 6 | 除零产生 inf/全 NaN、RSI 零→100 映射错误 |
| MEDIUM | 6 | 零波动场景下全 NaN 输出 |
| LOW | 9 | NaN/inf 传播范围超出预期 |

---

## 2. 详细测试结果

### 2.1 RSI (rsi_14)

**文件**: `indicators/indicators.py`

**关键代码**:
```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        rsi_value = rsi_value.fillna(100)  # ← 问题所在
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 0 | 0 | 正常 |
| all_same_values | 0 | 0 | **RSI = 100** (零波动被映射为极端超买) |
| contains_nan | 1 | 0 | NaN 传播 1 个 (预期内) |
| contains_inf | 0 | 0 | inf 被 clip 到 [0, 100] 范围 (正确) |

**问题**: 当 gain=0 且 loss=0 时（零波动），rs = 0/0 → NaN，rsi_value = NaN，然后 `fillna(100)` 将其填充为 100。RSI=100 表示极端超买，但零波动的股票实际上表示"市场无交易意愿"，完全不同于超买。

**严重程度**: HIGH
**影响**: 停牌股、新股上市初期、交易量极低的股票会产生错误 RSI=100，导致下游因子和信号系统误判。

**修复建议**:
```python
def rsi_fixed(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

    # 零波动时返回 50（中性值），而非 100
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        # 仅在 gain>0 且 loss=0 时（单边上涨）才填充 100
        # gain=0 且 loss=0 时（零波动）填充 50
        rsi_value = rsi_value.fillna(50)
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

---

### 2.2 ATRNorm (atr_norm)

**文件**: `factors/volatility_extended.py`

**关键代码**:
```python
result = atr_val / df['close']
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 13 | 0 | 13 个初始 NaN (ATR warm-up，预期内) |
| zero_close | 13 | 87 | **除零产生 87 个 inf** |
| near_zero_close | 13 | 0 | 1e-15 分母产生极大但有限值 |
| contains_nan | 13 | 0 | NaN 传播未放大 |

**问题**: 当收盘价为 0 时，ATR/0 → inf。代码没有使用 `np.errstate` 或 `safe_divide` 来处理除法。

**严重程度**: HIGH
**影响**: 停牌股票恢复交易后若前收盘为 0（极端场景），或数据质量问题导致 close=0，会产生 inf 值并传播到下游。

**修复建议**:
```python
from analysis_v2.core.utils import safe_divide
result = safe_divide(atr_val, df['close'])
```

---

### 2.3 Parkinson Volatility (parkinson_vol_20)

**文件**: `factors/volatility_extended.py`

**关键代码**:
```python
hl_ratio = df['high'] / df['low']
hl_ratio = hl_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 19 | 0 | 19 个初始 NaN (warm-up，预期内) |
| zero_close | 19 | 0 | low≠0 时无除零问题 |
| all_same_values | 19 | 0 | 19 个 NaN (high=low → log(1)²=0 → sqrt(0)=0) |
| contains_nan | 49 | 0 | NaN 传播到 49 个值 (3 注入 → 49) |

**问题**:
1. 当 high=low 时，hl_ratio=1，log(1)²=0，滚动均值=0，sqrt(0)=0。这在数学上是正确的（零波动率）。
2. NaN 传播范围较大：3 个注入 NaN 传播到 49 个值（由于滚动窗口叠加 NaN 到 log 计算）。

**严重程度**: MEDIUM (NaN 传播)
**影响**: 数据质量差（NaN 多）时，输出中 NaN 比例会显著放大。

---

### 2.4 Garman-Klass Volatility (garman_klass_vol_20)

**文件**: `factors/volatility_extended.py`

**关键代码**:
```python
hl_ratio = df['high'] / df['low']
co_ratio = df['close'] / df['open']
hl_ratio = hl_ratio.replace(0, np.nan)
co_ratio = co_ratio.replace(0, np.nan)
log_hl = np.log(hl_ratio) ** 2
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = gk_mean.clip(lower=0)
result = np.sqrt(gk_mean) * np.sqrt(252)
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 19 | 0 | 正常 |
| zero_close | 100 | 0 | **open=10, close=0 时 co_ratio=0 → NaN** |
| all_same_values | 19 | 0 | 正常（与 Parkinson 相同行为） |
| contains_nan | 50 | 0 | NaN 传播到 50 个值 (3 注入 → 50) |

**问题**: 在 zero_close 场景下（close=0 但 open=10），co_ratio = 0/10 = 0，被 replace(0, nan) 处理为 NaN，但 NaN 在 log 和 rolling 中传播。

**严重程度**: HIGH (zero_close 全 NaN)
**影响**: 当 open≠0 但 close=0 时，整个输出变为 NaN。

---

### 2.5 CCI (cci_10)

**文件**: `factors/momentum.py`

**关键代码**:
```python
tp = (high + low + close) / 3
tp_mean = tp.rolling(window=window).mean()
tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 9 | 0 | 9 个初始 NaN (warm-up，预期内) |
| all_same_values | 100 | 0 | **TP MAD = 0 → 全部 NaN** |
| contains_nan | 39 | 0 | NaN 传播到 39 个值 |

**问题**: 当所有价格相同时，TP MAD = 0（典型价格没有偏离均值），replace(0, nan) 后整个 CCI 变为 NaN。

**严重程度**: MEDIUM
**影响**: 停牌股或极低波动股票 CCI 全为 NaN，可能影响因子排序和筛选。

---

### 2.6 MASS (mass)

**文件**: `factors/momentum.py`

**关键代码**:
```python
ema1 = _safe_ema(df['high'] - df['low'], n1)  # high - low = 0
ema2 = _safe_ema(ema1, n2)                     # ema1 全 0 → ema2 全 0
ratio = _safe_divide(ema1, ema2)               # 0 / 0 → NaN
result = ratio.rolling(window=m).sum()         # 滚动 NaN 求和 → NaN
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 5 | 0 | 5 个初始 NaN (warm-up，预期内) |
| all_same_values | 100 | 0 | **0/0 → 全部 NaN** |
| contains_nan | 5 | 0 | NaN 传播未放大 |

**问题**: 当 high = low（零振幅）时，ema1 = 0，ema2 = 0，ratio = 0/NaN = NaN，整个 MASS 输出全 NaN。

**严重程度**: MEDIUM
**影响**: 零振幅股票 MASS 因子全为 NaN。

---

### 2.7 Log Return (log_return_1)

**文件**: `factors/return_derived.py`

**关键代码**:
```python
result = np.log(df['close'] / df['close'].shift(1))
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 1 | 0 | 1 个 NaN (shift(1) 导致，预期内) |
| zero_close | 100 | 0 | **0/0 → NaN → log(NaN) → NaN** |
| contains_nan | 3 | 0 | NaN 传播 3 个 (预期内) |
| contains_inf | 1 | 2 | 2 个 inf 传播 (预期内)，有 RuntimeWarning |
| large_values | 1 | 0 | 1e300/1e300 = 1, log(1) = 0 (正常) |

**问题**: 当 close 全为 0 时，close/shift(close) = 0/0 → NaN → log(NaN) → NaN，全部输出为 NaN。

**严重程度**: HIGH
**影响**: 价格为 0 时 log_return 全部为 NaN。虽然这在实际市场中不太可能（价格不会为 0），但在数据质量差或测试场景中可能触发。

---

### 2.8 Volatility 20 (volatility_20)

**文件**: `factors/volatility_extended.py`

**关键代码**:
```python
returns = df['close'].pct_change()
result = returns.rolling(window=20).std() * np.sqrt(252)
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 20 | 0 | 20 个初始 NaN (warm-up，预期内) |
| all_same_values | 20 | 0 | 20 个 NaN (pct_change = 0, std = 0 → 正常) |
| contains_nan | 20 | 0 | NaN 传播未放大 |

**注意**: 存在 FutureWarning —— `pct_change` 的默认 `fill_method='pad'` 将在未来版本中废弃。

**严重程度**: LOW (deprecation warning only)

---

### 2.9 Downside Risk (downside_risk)

**文件**: `factors/volatility_extended.py`

**关键代码**:
```python
returns = np.log(df['close'] / df['close'].shift(1))
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return np.nan
    return negative.std()
result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 20 | 0 | 20 个初始 NaN (warm-up，预期内) |
| all_same_values | 100 | 0 | **无负收益 → negative 为空 → 全部 NaN** |
| contains_nan | 31 | 0 | NaN 传播到 31 个值 |

**问题**: 当所有收益都非负（如单边上涨）时，negative 数组为空或只有 1 个元素，`_downside_std` 返回 NaN，导致全部输出为 NaN。

**严重程度**: MEDIUM
**影响**: 单边上涨的股票下行风险全部为 NaN，这可能被误解释为"无数据"而非"无下行风险"。

---

### 2.10 Reversal 10 (reversal_10)

**文件**: `factors/return_derived.py`

**关键代码**:
```python
ret_10 = df['close'] / df['close'].shift(10) - 1
result = -ret_10
```

**测试结果**:

| 场景 | NaN | inf | 问题 |
|------|-----|-----|------|
| normal | 10 | 0 | 10 个初始 NaN (shift，预期内) |
| zero_close | 100 | 0 | **0/0 → NaN → 全部 NaN** |
| contains_nan | 12 | 0 | NaN 传播到 12 个值 (10 初始 + 2 传播) |

**问题**: 与 log_return 类似，close=0 时除零产生 NaN。

**严重程度**: HIGH (zero_close 全 NaN)

---

## 3. 已知问题验证

本次审计验证了 `docs/data_integrity_calculation_correctness.md` 中记录的已知问题：

### 问题 2: RSI 零波动返回 100 — **已确认**

测试结果显示，当输入全为相同值（零波动）时，RSI 返回 **100.0**，与已知问题描述一致。

### safe_divide 缺失 — **已确认**

多个因子（atr_norm、cci、reversal_10 等）直接使用 `a / b` 进行除法运算，未使用 `core.utils.safe_divide`，也未使用 `np.errstate` 上下文管理。

---

## 4. 问题汇总与建议

### 4.1 HIGH 级别问题

| # | 因子 | 问题类型 | 触发条件 | 建议修复 |
|---|------|---------|---------|---------|
| 1 | rsi_14 | 零波动映射错误 | 所有价格相同 | `fillna(100)` 改为区分 `gain>0,loss=0` (→100) 和 `gain=0,loss=0` (→50) |
| 2 | atr_norm | 除零产生 inf | close = 0 | 使用 `safe_divide(atr_val, close)` |
| 3 | garman_klass_vol_20 | close=0 导致全 NaN | close = 0, open ≠ 0 | 添加 co_ratio 零值处理 |
| 4 | log_return_1 | close=0 导致全 NaN | close = 0 | 使用 `np.log(df['close'].replace(0, np.nan) / ...)` |
| 5 | reversal_10 | close=0 导致全 NaN | close = 0 | 同 log_return_1 |

### 4.2 MEDIUM 级别问题

| # | 因子 | 问题类型 | 触发条件 | 建议修复 |
|---|------|---------|---------|---------|
| 6 | cci_10 | 零波动全 NaN | 所有价格相同 | 可接受 (CCI 在无波动时无意义) |
| 7 | mass | 零波动全 NaN | high = low | 可接受 (MASS 需要振幅) |
| 8 | downside_risk | 全正收益全 NaN | 无负收益 | 建议: 返回 0 而非 NaN |
| 9 | parkinson_vol_20 | NaN 传播放大 | 输入含 NaN | 可接受 |
| 10 | garman_klass_vol_20 | NaN 传播放大 | 输入含 NaN | 可接受 |

### 4.3 LOW 级别问题

NaN/inf 传播行为符合预期，范围可接受。

### 4.4 跨因子修复建议

**通用模式**: 大部分除法操作可以通过统一使用 `safe_divide` 来修复：

```python
# analysis_v2/core/utils.py 中的 safe_divide
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if isinstance(a, pd.Series) and isinstance(b, pd.Series):
            result = a / b
            result = result.where(np.isfinite(result), fill_value)
        elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            result = np.divide(a, b)
            result = np.where(np.isfinite(result), result, fill_value)
        else:
            result = a / b if b != 0 else fill_value
            if not np.isfinite(result):
                result = fill_value
    return result
```

建议在所有涉及除法的因子中统一使用此函数。

---

## 5. 测试方法说明

### 测试框架

测试采用合成数据驱动方法，不依赖外部数据源，确保可重复性和隔离性。

### 测试脚本位置

`tests/test_numerical_audit_20260428.py`

### 测试覆盖

- 10 个因子
- 7 种数值场景
- 40 个测试用例

每个测试用例捕获：
- 是否抛出异常
- 输出中的 NaN 数量和位置
- 输出中的 inf 数量和位置
- 任何运行时警告

---

## 6. 附录：完整测试结果

详细 JSON 结果保存在 `docs/audit_results.json` 中。

### 通过率统计

| 场景 | 通过 | 有问题 |
|------|------|--------|
| normal | 10/10 | 0 (仅有预期内 warm-up NaN) |
| zero_close | 2/6 | 4 个问题 (除零) |
| near_zero_close | 1/1 | 0 |
| all_same_values | 4/10 | 6 个问题 (零波动) |
| contains_nan | 9/9 | 0 (传播行为可接受) |
| contains_inf | 1/1 | 0 |
| large_values | 3/3 | 0 (未溢出) |
| tiny_differences | 2/2 | 0 |

### 关键发现

1. **正常数据场景下所有因子行为正确** —— 无意外 NaN、inf 或异常。
2. **零价格场景是最大的数值稳定性风险** —— 6 个因子中有 4 个在 close=0 时产生 inf 或全 NaN。
3. **RSI 零波动→100 映射已确认为 bug** —— 与已知问题文档一致。
4. **NaN 传播范围在可接受范围内** —— 滚动窗口因子（如 Parkinson、Garman-Klass）的 NaN 传播稍大，但没有出现失控传播。
5. **无溢出问题** —— 即使在 1e300 级别输入下，所有因子也能正确处理（得益于 log 运算的压缩效应和比率的抵消效应）。
