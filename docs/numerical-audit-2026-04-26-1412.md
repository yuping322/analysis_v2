# 数值稳定性与精度审计报告

**审计日期：** 2026-04-26 14:12
**审计目标：** 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题
**审计范围：** 14 个数值敏感因子 × 10 个测试场景 = 140 个测试用例

---

## 1. 审计的因子列表

| # | 因子名称 | 文件路径 | 数值敏感操作 | 优先级理由 |
|---|---------|---------|-------------|-----------|
| 1 | `parkinson_vol_20` | `factors/volatility_extended.py` | `log(high/low)`, 除法, 平方根 | 涉及对数 + 除法 |
| 2 | `garman_klass_vol_20` | `factors/volatility_extended.py` | `log(high/low)`, `log(close/open)`, sqrt(负数 clip) | 涉及多个对数 + sqrt |
| 3 | `atr_norm` | `factors/volatility_extended.py` | ATR / close 除法 | 简单除法 |
| 4 | `downside_risk` | `factors/volatility_extended.py` | `log(close/shift)`, 滚动 std 带条件过滤 | 对数 + rolling apply |
| 5 | `sharpe_ratio_20` | `factors/risk.py` | (mean - rf) / std, std 可能为 0 | 除法 + 标准差 |
| 6 | `cci_20` | `factors/momentum.py` | (tp - mean) / (0.015 * MAD), MAD 可能为 0 | 除法 + MAD |
| 7 | `cr_20` | `factors/momentum.py` | rise_sum / fall_sum, fall_sum 可能为 0 | 除法 |
| 8 | `cmf_20` | `factors/money_flow.py` | MFM / (high - low), sum(volume) 可能为 0 | 双重除法 |
| 9 | `skewness_20` | `factors/risk.py` | 三阶矩计算, 小窗口样本偏度 | 高阶统计量 |
| 10 | `variance_20` | `factors/risk.py` | var * 252 年化放大 | 乘法溢出风险 |
| 11 | `volatility_20` | `factors/volatility_extended.py` | std * sqrt(252) | 标准差 |
| 12 | `rsi_14` | `factors/technical.py` | gain / loss, loss 为 0 时 fillna(100) | 除法 + 已知语义问题 |
| 13 | `trix_5` | `factors/momentum.py` | (tr3 - shift) / shift, shift 可能为 0 | 除法 |
| 14 | `mass_index` | `factors/momentum.py` | ema1 / ema2, ema2 可能为 0 | 除法 |

---

## 2. 测试场景设计

| 场景 ID | 场景描述 | 模拟条件 | 验证目标 |
|---------|---------|---------|---------|
| `normal_market` | 正常市场数据 | 300 个交易日, 正常波动率 | 基准行为确认 |
| `zero_prices` | 全零价格 | OHLC 全为 0 | 除零行为 |
| `near_zero_prices` | 接近零价格 | 价格 ~1e-15 | 精度 + 除零 |
| `extreme_prices` | 极端价格 | close 含 1e308, -1e308 | 溢出行为 |
| `nan_injection` | 注入 NaN | close, high, volume 含 NaN | NaN 传播 |
| `inf_injection` | 注入 Infinity | close 含 inf, -inf | 无穷值传播 |
| `all_same_prices` | 近似相同价格 | close 恒定, high/low 微差 | 零波动场景 |
| `exact_same_prices` | 完全相同价格 | OHLC 全部相同 | 零 range 除法 |
| `zero_volume` | 零成交量 | volume 全为 0 | 量价因子行为 |
| `very_small_data` | 极少数据点 | 仅 5 行数据 | 窗口不足场景 |

---

## 3. 数值测试结果汇总

### 3.1 总体统计

```
总测试用例: 140
通过 (PASS):  10  (7.1%)
低级别 (LOW): 88  (62.9%)
中级别 (MEDIUM): 0  (0.0%)
高级别 (HIGH):  2   (1.4%)
严重 (CRITICAL): 40 (28.6%)
```

### 3.2 各场景详细结果

#### 3.2.1 normal_market — 正常市场数据

所有因子在正常数据下均无异常抛出，数值范围合理。预期内的 NaN 来自滚动窗口初期不足。

| 因子 | NaN 数/比例 | 数值范围 | 判定 |
|------|------------|---------|------|
| parkinson_vol_20 | 19 / 6.3% | [0.128, 0.203] | OK（窗口期 NaN 合理） |
| garman_klass_vol_20 | 19 / 6.3% | [0.143, 0.231] | OK |
| atr_norm | 13 / 4.3% | [0.018, 0.035] | OK |
| downside_risk | 20 / 6.7% | [0.067, 0.315] | OK |
| sharpe_ratio_20 | 20 / 6.7% | [-10.1, 7.08] | OK |
| cci_20 | 19 / 6.3% | [-229, 364] | OK |
| cr_20 | 20 / 6.7% | [23.6, 304] | OK |
| cmf_20 | 19 / 6.3% | [-0.42, 0.29] | OK |
| skewness_20 | 20 / 6.7% | [-1.02, 1.43] | OK |
| variance_20 | 20 / 6.7% | [0.042, 0.187] | OK |
| volatility_20 | 20 / 6.7% | [0.206, 0.433] | OK |
| rsi_14 | 0 / 0% | 正常 | **PASS** |
| trix_5 | 1 / 0.3% | [-1.16, 1.57] | OK（仅首个 NaN） |
| mass_index | 5 / 1.7% | [4.28, 8.10] | OK |

#### 3.2.2 zero_prices — 全零价格

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| parkinson_vol_20 | 100% NaN | CRITICAL |
| garman_klass_vol_20 | 100% NaN | CRITICAL |
| atr_norm | 100% NaN | CRITICAL |
| downside_risk | 100% NaN | CRITICAL |
| sharpe_ratio_20 | 100% NaN | CRITICAL |
| cci_20 | 100% NaN | CRITICAL |
| cr_20 | 100% NaN | CRITICAL |
| cmf_20 | 100% NaN | CRITICAL |
| skewness_20 | 100% NaN | CRITICAL |
| variance_20 | 100% NaN | CRITICAL |
| volatility_20 | 100% NaN | CRITICAL |
| trix_5 | 100% NaN | CRITICAL |
| mass_index | 100% NaN | CRITICAL |
| rsi_14 | 全部 fillna(100) | PASS（但语义存疑） |

**分析：** 全零价格导致所有除法运算产生 NaN。除零处理依赖 `.replace(0, np.nan)` 和 `np.errstate`，未抛出异常，NaN 静默传播。**rsi_14** 通过 `fillna(100)` 将零波动映射为 RSI=100（极端超买），语义不正确（参见数据完整性审计报告第 2 节）。

#### 3.2.3 near_zero_prices — 接近零价格 (~1e-15)

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| downside_risk | 100% NaN（log 返回 NaN） | CRITICAL |
| sharpe_ratio_20 | 100% NaN（pct_change 不稳定） | CRITICAL |
| cr_20 | 100% NaN（shift 后数值不稳定） | CRITICAL |
| cmf_20 | 100% NaN | CRITICAL |
| mass_index | 100% NaN（ema 为零导致除 NaN） | CRITICAL |
| 其余因子 | 正常 NaN（窗口期）+ 有限值全为 0 | LOW |

**分析：** 极小价格导致 `log(high/low)` 计算中 high/low 比率接近 1，log 值接近 0，方差因子结果为 0。但 `log(close/shift(1))` 在 close 为 1e-15 时，`close - shift(1)` 的微小差异在浮点精度下丢失，导致 pct_change 不稳定。

#### 3.2.4 extreme_prices — 极端价格 (1e308, -1e308)

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| atr_norm | 60% NaN + **1 inf** | HIGH |
| variance_20 | NaN 20%, **max=1.59e+17** | HIGH |
| 其余因子 | NaN 比例升高，有限值仍在合理范围 | LOW |

**分析：**
- **atr_norm**：在 -1e308 处产生 inf（负价格导致 TR 计算异常）
- **variance_20**：乘以 252 后极端值放大到 1.59e+17，虽未溢出但精度丢失严重
- 未出现未捕获异常，但 `volatility_20` 在极端价格下有限值最大达 3.98e+08，`trix_5` 达 4.06e+08

#### 3.2.5 nan_injection — 注入 NaN

NaN 通过滚动窗口传播，影响幅度取决于窗口大小：

| 因子 | 额外 NaN（对比正常场景） | 传播模式 |
|------|------------------------|---------|
| cmf_20 | +31（16.7% vs 6.3%） | NaN 在 sum 中累积 |
| cr_20 | +21 | NaN 在 rolling sum 中传播 |
| cci_20 | +21 | NaN 在 MAD 计算中传播 |
| garman_klass_vol_20 | +21 | log(NaN) = NaN |

**分析：** NaN 传播行为符合预期，未产生意外的 inf 或异常值。滚动窗口在遇到 NaN 时返回 NaN，影响窗口大小的时间段。

#### 3.2.6 inf_injection — 注入 Infinity

与 nan_injection 类似，inf 被转换为 NaN 或传播为 NaN，未发现新的 inf 产生（除 atr_norm 在 extreme_prices 中已记录）。

#### 3.2.7 all_same_prices — 近似相同价格

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| downside_risk | 100% NaN（无负收益） | CRITICAL |
| sharpe_ratio_20 | 100% NaN（std = 0, 除零） | CRITICAL |
| cci_20 | 100% NaN（MAD = 0, 除零） | CRITICAL |
| 其余因子 | 正常窗口期 NaN + 有限值为 0 或常量 | LOW |

**分析：** 零波动场景下，所有涉及标准差或 MAD 的除法因子返回 NaN。`sharpe_ratio_20` 中 `std.replace(0, np.nan)` 正确处理了零标准差。

#### 3.2.8 exact_same_prices — 完全相同价格

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| downside_risk | 100% NaN | CRITICAL |
| sharpe_ratio_20 | 100% NaN | CRITICAL |
| cci_20 | 100% NaN | CRITICAL |
| cr_20 | 100% NaN（rise=0, fall=0） | CRITICAL |
| cmf_20 | 100% NaN（high-low=0） | CRITICAL |
| mass_index | 100% NaN（ema(high-low)=0） | CRITICAL |
| parkinson_vol_20 | 100% 有限值为 **0.0** | LOW |
| garman_klass_vol_20 | 100% 有限值为 **0.0** | LOW |

**分析：** 与 all_same_prices 类似，但 cr_20 和 cmf_20 也变为 100% NaN（因为 high==low==close==open，rise/fall 和 high-low 均为 0）。Parkinson 和 Garman-Klass 正确返回 0.0（log(1) = 0）。

#### 3.2.9 zero_volume — 零成交量

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| cmf_20 | 100% NaN（volume = 0 导致 mfv = 0，vol_sum = 0） | CRITICAL |
| 其余因子 | 正常（不依赖 volume） | LOW |

**分析：** 仅有 `cmf_20` 受影响，因为 MFM 计算正确（volume * mfm = 0），但后续除以 0 产生 NaN。

#### 3.2.10 very_small_data — 极少数据点（5 行）

所有依赖滚动窗口的因子返回 100% NaN，因为窗口大小（14-250）均大于数据量。这是预期行为。

---

## 4. 发现的数值问题

### 4.1 CRITICAL 级别

| ID | 问题 | 严重程度 | 触发条件 | 影响因子 | 根因 |
|----|------|---------|---------|---------|------|
| C-01 | 零价格导致全 NaN | CRITICAL | 所有价格为 0 | 全部 13 个 | 0/0 = NaN，依赖 `.replace(0, np.nan)` |
| C-02 | 零波动时 downside_risk 全 NaN | CRITICAL | close 无变化 | downside_risk | `x[x < 0]` 为空，返回 NaN |
| C-03 | 零波动时 sharpe_ratio 全 NaN | CRITICAL | std = 0 | sharpe_ratio_* | 虽有 replace(0, nan) 但所有值均为 NaN |
| C-04 | 零波动时 CCI 全 NaN | CRITICAL | MAD = 0 | cci_* | `tp_mad.replace(0, np.nan)` 但 tp_mean 也为常量 |
| C-05 | 完全相同时 CR 全 NaN | CRITICAL | OHLC 完全相同 | cr_20 | fall_sum = 0, rise_sum = 0 |
| C-06 | 零成交量时 CMF 全 NaN | CRITICAL | volume = 0 | cmf_20 | vol_sum = 0 |
| C-07 | RSI 零波动映射为 100 | CRITICAL | 无价格波动 | rsi_14 | `fillna(100)` 语义错误 |
| C-08 | 极小价格导致 log 计算不稳定 | CRITICAL | 价格 ~1e-15 | downside_risk, sharpe_ratio | pct_change 在浮点精度下不稳定 |
| C-09 | Mass Index 在零/极小价格下全 NaN | CRITICAL | price = 0 或 ~1e-15 | mass_index | ema1/ema2 均为 0 |

### 4.2 HIGH 级别

| ID | 问题 | 严重程度 | 触发条件 | 影响因子 | 根因 |
|----|------|---------|---------|---------|------|
| H-01 | 极端价格产生 inf | HIGH | close 含 -1e308 | atr_norm | 负价格导致 TR 为负，后续运算产生 inf |
| H-02 | 方差年化放大产生极端值 | HIGH | 极端价格波动 | variance_20 | var * 252 放大极端差异到 1.59e+17 |

### 4.3 LOW 级别

所有 `normal_market` 场景下的因子 NaN 来自滚动窗口初始化期，属预期行为，判定为 LOW。

---

## 5. 建议修复方案

### 5.1 统一除零处理模式

当前代码中除零处理分散在多个模式：
- `.replace(0, np.nan)` — 多数因子使用
- `np.errstate(divide='ignore', invalid='ignore')` — RSI 使用
- `safe_divide()` — risk.py 中使用

**建议：** 在 `core/utils.py` 中统一使用 `safe_divide()` 函数，确保一致行为。所有因子中的除法操作应通过此函数或等效模式处理。

### 5.2 添加输入数据校验

在每个因子的 compute 方法入口处添加数据有效性检查：

```python
def compute(self, symbol, end_date=None, **kwargs):
    df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
    if df.empty:
        return pd.Series(dtype=float)

    # 新增：输入数据校验
    if (df['close'] <= 0).any():
        logger.warning(f"Non-positive close prices for {symbol}")
        df = df[df['close'] > 0].copy()
        if df.empty:
            return pd.Series(dtype=float)

    if (df['high'] < df['low']).any():
        logger.warning(f"High < Low for {symbol}")
        df.loc[df['high'] < df['low'], 'high'] = df.loc[df['high'] < df['low'], 'low']
```

### 5.3 修复 RSI 零波动语义

**当前行为：** 零波动时 RSI = 100（错误表示极端超买）

**建议修复：**

```python
def rsi(close, window=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()

    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        # 修复：gain=0 且 loss=0 时返回 50（中性），而非 100
        mask = (gain == 0) & (loss == 0)
        rsi_value[mask] = 50.0
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

### 5.4 Sharpe Ratio 零标准差处理

**当前行为：** std = 0 时返回 NaN（所有值）

**建议：** 在零标准差时返回有意义的值（如 0 表示无超额收益风险比）：

```python
def sharpe_ratio(returns, window, rf=0.03):
    ann_mean = returns.rolling(window=window).mean() * 252
    ann_std = returns.rolling(window=window).std() * np.sqrt(252)
    # 改进：std 接近 0 且 mean > rf 时，Sharpe 应趋近 inf，而非 NaN
    # 但为避免 inf，设置上限
    eps = 1e-12
    ann_std_safe = ann_std.clip(lower=eps)
    result = (ann_mean - rf) / ann_std_safe
    # 对于 std 确实为 0 的情况，如果 mean != rf，返回符号*上限值
    result = result.clip(-100, 100)
    return result
```

### 5.5 CCI 的 MAD 为零处理

**建议：** 当 MAD 为 0 时（所有 TP 相同），CCI 应为 0（无偏离）：

```python
def cci(high, low, close, window=20):
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(
        lambda x: np.abs(x - x.mean()).mean(), raw=True
    )
    denominator = 0.015 * tp_mad
    # MAD 为 0 时 CCI 应为 0（无偏离）
    result = np.where(denominator == 0, 0, (tp - tp_mean) / denominator)
    return pd.Series(result, index=close.index)
```

### 5.6 方差/波动率溢出防护

**建议：** 添加数值裁剪：

```python
def safe_volatility(returns, window):
    std = returns.rolling(window=window).std() * np.sqrt(252)
    # 防止极端值（年化波动率 > 1000% 通常表示数据异常）
    return std.clip(upper=10.0)  # 1000% 年化
```

### 5.7 添加 np.errstate 上下文

建议在包含除法和对数运算的代码块中使用 `np.errstate`：

```python
def parkinson_vol(high, low, window=20):
    hl_ratio = high / low
    hl_ratio = hl_ratio.replace(0, np.nan)

    with np.errstate(divide='ignore', invalid='ignore'):
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2))) * np.sqrt(252)

    return result
```

---

## 6. 代码审计中发现的额外数值问题

### 6.1 `safe_divide` 死代码分支

`core/utils.py` 中 `safe_divide` 的第三个分支永远不会执行。应简化为三个分支：Series/Series、ndarray、标量。

### 6.2 `.values` 静默数据错位

`factors/batch_compute.py` 中多处使用 `.values` 赋值，丢弃索引信息，依赖行序一致。建议改为 `.join()` 或 `.loc` 赋值。

### 6.3 对数收益率的 NaN 放大

使用 `np.log(close / close.shift(1))` 的因子（downside_risk, VaR）中，第一个值总是 NaN（shift(1) 产生 NaN）。这是预期行为，但如果数据中存在真正的零价格，log(0) = -inf 会传播。

---

## 7. 总结

| 类别 | 数量 | 说明 |
|------|------|------|
| CRITICAL | 9 | 零价格/零波动/极小价格下的全 NaN 输出和 RSI 语义错误 |
| HIGH | 2 | 极端价格产生 inf 和方差溢出 |
| LOW | 滚动窗口初始化 NaN | 预期行为 |
| PASS | 10 | rsi_14 在所有场景下稳定（但零波动语义存疑） |

**核心发现：**
1. 因子计算在正常市场数据下数值行为良好
2. 主要风险来自极端输入（零价格、极端价格、极小价格）
3. 除零处理不一致，部分因子使用 `.replace(0, np.nan)`，部分未处理
4. RSI 在零波动时返回 100 是语义错误（已在数据完整性审计报告中标注）
5. 方差年化乘以 252 可能在极端场景下产生数值溢出
6. 所有 NaN 均静默传播，无明确日志告警

**建议优先级：**
1. **立即修复：** RSI 零波动语义（C-07）
2. **高优先级：** 统一除零处理模式（5.1），添加输入校验（5.2）
3. **中优先级：** Sharpe Ratio 零标准差处理（5.4），CCI MAD 为零处理（5.5）
4. **低优先级：** 方差溢出防护（5.6），添加 errstate 上下文（5.7）
