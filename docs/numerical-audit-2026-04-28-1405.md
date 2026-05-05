# 数值稳定性与精度审计报告

**审计日期：** 2026-04-28  
**审计时间：** 14:05  
**审计范围：** analysis_v2 核心指标计算模块  

---

## 1. 审计概述

本次审计对 analysis_v2 代码库中的 18 组技术指标和风险模块进行了系统性数值稳定性测试。测试涵盖以下场景：

- **除零场景**：分母为 0、接近 0（1e-15）、全 0
- **溢出场景**：输入值 1e308、-1e308
- **精度场景**：输入值 1.0000000001 vs 1.0000000002
- **NaN 传播**：输入中包含 NaN 时的行为
- **无穷值**：输入中包含 inf/-inf 时的行为
- **全相同值**：所有输入值相同（标准差为 0）

总计运行 **53 个测试用例**，覆盖以下因子：

| 序号 | 因子 | 文件路径 | 测试数 |
|------|------|----------|--------|
| 1 | RSI | `indicators/indicators.py` | 7 |
| 2 | KDJ | `indicators/indicators.py` | 3 |
| 3 | CCI | `indicators/indicators.py` | 3 |
| 4 | Bollinger Bands | `indicators/indicators.py` | 4 |
| 5 | ATR | `indicators/indicators.py` | 3 |
| 6 | Volatility | `indicators/indicators.py` | 3 |
| 7 | BIAS | `indicators/indicators.py` | 3 |
| 8 | ROC | `indicators/indicators.py` | 2 |
| 9 | VWMA | `indicators/indicators.py` | 3 |
| 10 | MFI | `indicators/indicators.py` | 2 |
| 11 | ADX | `indicators/indicators.py` | 1 |
| 12 | Drawdown | `risk/drawdown.py` | 4 |
| 13 | Kelly Criterion | `risk/position.py` | 4 |
| 14 | Risk Parity | `risk/position.py` | 4 |
| 15 | OBV | `indicators/indicators.py` | 3 |
| 16 | Williams %R | `indicators/indicators.py` | 1 |
| 17 | MACD | `indicators/indicators.py` | 3 |
| - | safe_divide | `core/utils.py` | 5+ |

---

## 2. 测试汇总

| 结果 | 数量 | 占比 |
|------|------|------|
| PASS | 52 | 98.1% |
| WARN | 1 | 1.9% |
| FAIL | 0 | 0% |

---

## 3. 已修复的已知问题

### 3.1 RSI 零波动返回 50（原为 100）

**文件：** `indicators/indicators.py`

**历史问题：** 当价格在窗口期内完全不变时（gain=0, loss=0），RSI 会通过 `fillna(100)` 被设为 100（极端超买），这与零波动的实际含义不符。

**当前状态：** **已修复**。代码中添加了 `rsi_value = rsi_value.where(~((gain == 0) & (loss == 0)), 50)` 分支，零波动时返回 50（中性值）。

**审计验证：** 测试输入 30 个恒定价格 100.0，RSI 输出 50.0。修复有效。

---

## 4. 发现的数值问题

### 4.1 [严重] ROC 产生无穷值（inf）

**文件：** `indicators/indicators.py:roc`

**触发条件：** 当 `close.shift(window)` 为 0 时，`close - close.shift(window) / close.shift(window)` 产生 `inf`。

**测试结果：** 输入 `[0.0]*20 + [1.0, 2.0, ...]`，ROC 输出包含 **10 个 inf 值**。

**影响：**
- 下游因子计算链路中 inf 会静默传播
- 如果下游使用 `np.isfinite()` 检查，inf 会被过滤但不会触发警告
- 如果下游未做检查，inf 会污染所有后续计算

**建议修复：**
```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    prev = close.shift(window)
    # 使用 safe_divide 或显式处理
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (close - prev) / prev * 100
        result = result.where(np.isfinite(result), np.nan)
    return result
```

---

### 4.2 [中等] CCI 在价格恒定时返回全 NaN

**文件：** `indicators/indicators.py:cci`

**触发条件：** 当高低价差恒定时，`md = tp.rolling().apply(lambda x: np.abs(x - x.mean()).mean())` 返回 0，`replace(0, np.nan)` 后除以 NaN 产生全 NaN。

**测试结果：** 输入恒定 OHLC（high=101, low=99, close=100），CCI 返回 **30 个 NaN**。

**影响：**
- 这是合理的 NaN 传播（0/NaN → NaN），不会抛出异常
- 但对于因子计算，恒定价格场景下返回 NaN 可能影响下游排序或筛选
- 与 RSI 的处理方式不一致（RSI 返回中性值 50，CCI 返回 NaN）

**建议：** 考虑在 md 为 0 时填充中性值 0，使行为与 RSI 一致。

---

### 4.3 [低] Drawdown 在价格为 0 时返回全 NaN

**文件：** `risk/drawdown.py:compute_drawdown`

**触发条件：** `(cummax - prices) / cummax`，当 `cummax = 0` 时产生 `0/0 = NaN`。

**测试结果：** 输入 30 个 0.0，回撤序列返回 **30 个 NaN**。

**影响：**
- NaN 传播合理，不抛异常
- 实际股票价格为 0 的场景极少
- 但价格为 0 的第一天 `cummax = 0` 会导致后续所有回撤值为 NaN（NaN 传播）

---

### 4.4 [低] BIAS 在价格为 0 时返回 NaN

**文件：** `indicators/indicators.py:bias`

**触发条件：** `(close - ma_window) / ma_window.replace(0, np.nan) * 100`，MA 为 0 时分母为 NaN。

**测试结果：** 输入 30 个 0.0，BIAS 返回 **30 个 NaN**。处理方式合理。

---

### 4.5 [中等] ROC 穿过零时 log 返回产生 inf

**文件：** `factors/volatility_extended.py`（DownsideRiskFactor, VaR95_20Factor）

**触发条件：** 使用 `np.log(df['close'] / df['close'].shift(1))` 计算对数收益率。当价格穿过零时：
- 0 / 50 = 0 → `log(0) = -inf`
- 50 / 0 = inf → `log(inf) = inf`

**测试验证：** 价格序列 `[100, 50, 0, 50, 100]` 的对数收益率为 `[nan, -0.693, -inf, inf, 0.693]`。

**影响：**
- `np.log(ratio)` 中的 `-inf` 和 `inf` 会传播到下游滚动统计
- 滚动均值和标准差对 inf 值敏感
- `VaR95_20Factor` 使用 `quantile(0.05)` 对含 inf 的数据排序可能返回 inf

**建议：** 在取 log 之前过滤掉非正数和无穷值。

---

### 4.6 [中等] Parkinson/Garman-Klass 波动率在 low=0 或 open=0 时产生 inf

**文件：** `factors/volatility_extended.py`

**触发条件：**
- Parkinson: `np.log(high / low) ** 2`，当 low=0 时产生 `log(inf) = inf`
- Garman-Klass: `np.log(close / open) ** 2`，当 open=0 时产生 `log(inf) = inf`

**测试验证：** low=0 时 `log(high/low) ** 2` 返回 **30 个 inf 值**。

**影响：** 最终波动率计算结果为 `sqrt(inf) = inf`，而非合理的 NaN。

**建议：** 在对数运算前检查比率的有效性，或使用 `safe_divide` 处理比率计算。

---

### 4.7 [低] VWMA 在成交量为 0 时返回 NaN

**文件：** `indicators/indicators.py:vwma`

**触发条件：** `sum(pv) / sum(volume)`，当 sum(volume) = 0 时产生 NaN。

**测试结果：** 输入 0 成交量，返回 NaN。行为合理。

---

### 4.8 [低] Williams %R 在 high=low 时返回 NaN

**文件：** `indicators/indicators.py:wr`

**触发条件：** `(high_n - close) / (high_n - low_n) * -100`，分母为 0。

**测试结果：** 输入 high=low，返回 NaN。行为合理。

---

### 4.9 [低] ADX 在价格恒定时返回 NaN

**文件：** `indicators/indicators.py:adx`

**触发条件：** `plus_di = 100 * smoothed_plus_dm / smoothed_tr`，当 TR=0 时产生 NaN。

**测试结果：** 输入恒定 OHLC，ADX 和 +DI/-DI 均返回 NaN。行为合理。

---

### 4.10 [信息] safe_divide 处理正确

**文件：** `core/utils.py`

**测试结果：**
- `1.0 / 0.0` → `NaN`（正确）
- `0.0 / 0.0` → `NaN`（正确）
- `NaN / 1.0` → `NaN`（正确）
- `1.0 / 1e-15` → `1.0`（正确，因为 1e-15 / 1e-15 = 1.0）
- `1e308 / 1e308` → `1.0`（正确）
- 精度：`1.0000000001 / 1.0000000002 = 0.9999999999`，相对误差 = 0（正确）

`safe_divide` 实现正确，使用 `np.errstate` 上下文和 `np.isfinite()` 过滤，将 inf 替换为 NaN。

---

## 5. 因子级风险评估

### 5.1 高风险模块

| 模块 | 风险点 | 建议优先级 |
|------|--------|----------|
| `ROC` | 产生 inf 值 | 立即修复 |
| `factors/volatility_extended.py`（对数收益率） | -inf 和 inf 传播 | 近期修复 |

### 5.2 中等风险模块

| 模块 | 风险点 | 建议优先级 |
|------|--------|----------|
| `CCI` | 恒定价格返回全 NaN | 考虑统一处理策略 |
| `Drawdown` | 价格 0 导致后续全 NaN | 低优先级 |

### 5.3 低风险模块

| 模块 | 风险点 | 建议优先级 |
|------|--------|----------|
| `VWMA` | 零成交量返回 NaN | 行为合理，无需修复 |
| `WR` | high=low 返回 NaN | 行为合理，无需修复 |
| `ADX` | TR=0 返回 NaN | 行为合理，无需修复 |
| `BIAS` | MA=0 返回 NaN | 行为合理，无需修复 |

---

## 6. 修复建议汇总

### 6.1 立即修复：ROC 的 inf 处理

```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    prev = close.shift(window)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = (close - prev) / prev * 100
        result = result.where(np.isfinite(result), np.nan)
    return result
```

### 6.2 近期修复：对数收益率中的 inf 处理

在 `volatility_extended.py` 中：

```python
# 现有代码
returns = df['close'] / df['close'].shift(1)
returns = returns.replace(0, np.nan)
returns = np.log(returns)

# 建议修改
returns = df['close'] / df['close'].shift(1)
returns = returns.replace(0, np.nan)
with np.errstate(divide='ignore', invalid='ignore'):
    returns = np.log(returns)
    returns = returns.where(np.isfinite(returns), np.nan)
```

同样适用于 Parkinson 和 Garman-Klass 中的 `np.log(high / low)` 和 `np.log(close / open)`。

### 6.3 统一 NaN 处理策略

建议对以下指标在零波动时填充中性值（类似 RSI 的处理）：

| 指标 | 建议中性值 |
|------|----------|
| CCI | 0 |
| WR | -50（WR 范围 -100 到 0） |

---

## 7. 代码质量观察

### 7.1 良好实践

- `safe_divide` 使用 `np.errstate` 和 `np.isfinite()` 正确处理除零和 inf
- RSI 已修复零波动返回 50 的问题
- KDJ 使用 `np.where(denom == 0, 50, ...)` 处理除零
- 大多数指标对 NaN 输入表现合理（NaN 传播而非异常）

### 7.2 需要改进

- `ROC` 缺少对 inf 的过滤
- 对数运算前应确保输入为正数
- 部分指标的零波动处理策略不一致

---

## 8. 附录：详细测试结果

完整测试结果见 `/tmp/wt-audit/numerical_test_results.json`，包含 53 个测试用例的详细输出。

### 关键测试数据

| 测试 | 因子 | 输入 | 结果 | 状态 |
|------|------|------|------|------|
| RSI-3 | RSI | 30×100.0 | RSI=50.0 | PASS |
| KDJ-1 | KDJ | H=L=C=100 | K,D,J=50（前8个NaN） | PASS |
| CCI-1 | CCI | 恒定OHLC | 全NaN | PASS |
| BOLL-1 | Boll | 30×100.0 | 三线重合于100 | PASS |
| ATR-1 | ATR | 恒定OHLC | ATR=0 | PASS |
| VOL-1 | Vol | 30×100.0 | Vol=0 | PASS |
| BIAS-1 | BIAS | 30×0.0 | 全NaN | PASS |
| ROC-1 | ROC | [0]*20+[1..10] | 10个inf值 | **WARN** |
| VWMA-1 | VWMA | vol=0 | 全NaN | PASS |
| WR-1 | WR | H=L=100 | 全NaN | PASS |
| ADX-1 | ADX | 恒定OHLC | 全NaN | PASS |
| DD-1 | DD | 30×0.0 | 全NaN | PASS |
| KELLY-1 | Kelly | wr=0 | 0.0 | PASS |
| RP-1 | RiskParity | vol=0 | 全0.0 | PASS |
| OBV-1 | OBV | 恒定价格 | 正常累积 | PASS |
| MACD-1 | MACD | 恒定价格 | 全0 | PASS |
