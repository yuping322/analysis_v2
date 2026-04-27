# 数值稳定性与精度审计报告

**审计日期：** 2026-04-26 16:30
**审计目标：** 发现因子计算中的数值不稳定、精度丢失、除零、溢出等问题
**审计范围：** 18 个技术指标 × 10 个测试场景 = 180 个基础测试 + 12 个除法模式隔离测试 = 192 个测试用例

---

## 1. 审计的因子列表

| # | 因子名称 | 来源文件 | 数值敏感操作 | 优先级理由 |
|---|---------|---------|-------------|-----------|
| 1 | `rsi_14`, `rsi_6` | `indicators/indicators.py:181-200` | gain/loss 除法, fillna(100) | 已知语义问题：零波动返回100 |
| 2 | `volatility_20`, `volatility_60` | `indicators/indicators.py:310-326` | pct_change, std * sqrt(252) | 标准差在极端值下传播 inf |
| 3 | `atr_14` | `indicators/indicators.py:285-307` | TR 计算依赖 shift(1) | 负价格导致 TR 异常 |
| 4 | `macd` | `indicators/indicators.py:73-96` | EMA 指数加权 | 极端价格下 EMA 产生 e+306 级数值 |
| 5 | `boll` | `indicators/indicators.py:99-119` | mid ± 2*std, std 计算 | 极端价格产生 inf |
| 6 | `kdj` | `indicators/indicators.py:203-231` | RSV 除法: (close-low)/(high-low) | high=low 时除零 |
| 7 | `cci_20` | `indicators/indicators.py:258-280` | 除以 0.015*MAD | MAD=0 时全 NaN |
| 8 | `wr_14` | `indicators/indicators.py:234-255` | 除以 (high_n - low_n) | high=low 时除零 |
| 9 | `roc_12` | `indicators/indicators.py:482-493` | 除以 close.shift(12) | 零价格或 inf 时异常 |
| 10 | `bias_20` | `indicators/indicators.py:467-479` | 除以 ma_window | 零 MA 时异常 |
| 11 | `adx_14` | `indicators/indicators.py:510-547` | DI 除法: smoothed_plus_dm / smoothed_tr | TR=0 时除零 |
| 12 | `vwma_20` | `indicators/indicators.py:347-364` | pv_sum / vol_sum | volume=0 时全 NaN |
| 13 | `obv` | `indicators/indicators.py:331-344` | cumsum 累积 | 方向硬编码 bias |
| 14 | `momentum_10` | `indicators/indicators.py:496-507` | close - close.shift | inf 传播 |
| 15 | `mfi_14` | `indicators/indicators.py:367-394` | positive_mf / negative_mf | negative_mf=0 时异常 |
| 16 | `sar` | `indicators/indicators.py:122-176` | 迭代 SAR 计算 | SAR 累积误差 |
| 17 | `parkinson_vol` (代码审计) | `factors/volatility_extended.py` | log(high/low) | 对数 + 除法 |
| 18 | `garman_klass_vol` (代码审计) | `factors/volatility_extended.py` | log(high/low), log(close/open) | 对数 + sqrt(负数 clip) |

---

## 2. 测试场景设计

| 场景 ID | 场景描述 | 模拟条件 | 验证目标 |
|---------|---------|---------|---------|
| `normal_market` | 正常市场数据 | 300 个交易日, 几何布朗运动, σ=2% | 基准行为确认 |
| `zero_prices` | 全零价格 | OHLC 全为 0, volume 为 0 | 除零行为 |
| `near_zero_prices` | 接近零价格 | 价格 ~1e-15, 波动 ~0.1% | 精度 + 除零 |
| `extreme_prices` | 极端价格 | close 含 1e308, -1e308 | 溢出行为 |
| `nan_injection` | 注入 NaN | close[10:15]=NaN, high[100]=NaN, volume[200]=NaN | NaN 传播 |
| `inf_injection` | 注入 Infinity | close[50]=inf, close[150]=-inf, high[250]=inf | 无穷值传播 |
| `all_same_prices` | 完全相同价格 | OHLC 全部 = 10.0 | 零波动场景 |
| `near_same_prices` | 近似相同价格 | 价格 ~10.0 ± 1e-12 | 微小差异精度 |
| `zero_volume` | 零成交量 | volume 全为 0 | 量价因子行为 |
| `very_small_data` | 极少数据点 | 仅 5 行数据 | 窗口不足场景 |

---

## 3. 数值测试结果

### 3.1 总体统计

```
总测试用例: 260 (18 因子 × 10 场景，含多输出因子的子项)
通过 (无异常): 260
带 inf 值:     11  (4.2%)
>90% NaN:      42  (16.2%，排除 very_small_data 场景后)
抛出异常:      0   (0.0%)
```

### 3.2 各场景详细结果

#### 3.2.1 normal_market — 正常市场数据

所有 18 个因子在正常数据下数值行为良好。NaN 仅来自滚动窗口初始化期，属预期行为。

| 因子 | NaN 数/比例 | 数值范围 | 判定 |
|------|------------|---------|------|
| rsi_14 | 0/300 | [13.14, 100.0] | OK |
| rsi_6 | 0/300 | [0.0, 100.0] | OK |
| volatility_20 | 20/300 (6.7%) | [0.205, 0.431] | OK（窗口期 NaN 合理） |
| volatility_60 | 60/300 (20.0%) | [0.274, 0.384] | OK |
| atr_14 | 13/300 (4.3%) | [0.251, 0.406] | OK |
| macd_dif/dea/hist | 0/300 | 正常范围 | OK |
| boll_upper/mid/lower | 19/300 (6.3%) | 正常范围 | OK |
| kdj_k/d/j | 8/300 (2.7%) | K:[10.9, 93.0], D:[18.3, 88.3], J:[-13.4, 111.4] | OK |
| cci_20 | 19/300 (6.3%) | [-220.3, 349.2] | OK |
| wr_14 | 13/300 (4.3%) | [-98.4, -1.18] | OK |
| roc_12 | 12/300 (4.0%) | [-14.6, 18.6] | OK |
| bias_20 | 19/300 (6.3%) | [-9.5, 13.6] | OK |
| adx_14 | 0-15/300 | ADX:[4.8, 58.2], +DI:[0, 40.3], -DI:[0, 38.5] | OK |
| vwma_20 | 19/300 (6.3%) | [7.92, 10.33] | OK |
| obv | 0/300 | [-6.1e8, 9.4e8] | OK |
| momentum_10 | 10/300 (3.3%) | [-1.60, 1.73] | OK |
| mfi_14 | 13/300 (4.3%) | [20.3, 82.7] | OK |
| sar | 0/300 | [7.44, 10.54] | OK |

#### 3.2.2 zero_prices — 全零价格

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| rsi_14, rsi_6 | 全部 = 100.0 | **CRITICAL**（语义错误：零波动映射为极端超买） |
| volatility_20, volatility_60 | 100% NaN | CRITICAL |
| atr_14 | 13/300 NaN，其余 = 0.0 | HIGH |
| macd (dif/dea/hist) | 全部 = 0.0 | OK（EMA 在零输入下合理返回 0） |
| boll (upper/mid/lower) | 19/300 NaN，其余 = 0.0 | OK |
| kdj (k/d/j) | 100% NaN | CRITICAL（RSV 分母 high_n - low_n = 0） |
| cci_20 | 100% NaN | CRITICAL（MAD = 0） |
| wr_14 | 100% NaN | CRITICAL（high_n - low_n = 0） |
| roc_12 | 100% NaN | CRITICAL（close.shift(12) = 0） |
| bias_20 | 100% NaN | CRITICAL（ma = 0） |
| adx_14 (adx/+/−DI) | 100% NaN | CRITICAL（smoothed_tr = 0） |
| vwma_20 | 100% NaN | CRITICAL（vol_sum = 0） |
| obv | 全部 = 0.0 | OK |
| momentum_10 | 10/300 NaN，其余 = 0.0 | OK |
| mfi_14 | 100% NaN | CRITICAL（negative_mf = 0） |
| sar | 全部 = 0.0 | OK |

**分析：** 全零价格导致 10 个因子产生 100% NaN 输出。核心根因是除法运算中的 0/0 产生 NaN，随后通过滚动窗口传播。RSI 的 fillna(100) 掩盖了零波动情况，产生语义上不正确的结果。

#### 3.2.3 near_zero_prices — 接近零价格 (~1e-15)

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| volatility_20 | NaN 6.7%，有限值范围 [1.42e-12, 3.23e-12] | OK |
| atr_14 | NaN 4.3%，有限值范围 [3.47e-18, 4.78e-18] | OK |
| cci_20 | NaN 6.3%，有限值范围 [-212.2, 306.0] | OK |
| wr_14 | NaN 4.3%，有限值范围 [-83.2, -15.6] | OK |
| roc_12 | NaN 4.0%，有限值范围 [-0.57, 0.38] | OK |
| bias_20 | NaN 6.3%，有限值范围 [-0.32, 0.36] | OK |
| kdj (k/d/j) | NaN 2.7%，有限值范围合理 | OK |
| adx_14 | NaN 4.7%，有限值范围合理 | OK |
| mfi_14 | NaN 4.3%，有限值范围 [16.6, 74.0] | OK |

**分析：** 极小价格 (~1e-15) 场景下，所有因子均未产生 inf 或异常。volatility 结果量级 ~1e-12（正确反映零波动），atr 结果量级 ~1e-18。对数收益率在极小价格下 `close/shift(1)` 的比率仍在合理范围，未触发 log 数值不稳定。

#### 3.2.4 extreme_prices — 极端价格 (1e308, -1e308)

| 因子 | inf 数量 | 有限值范围 | 严重程度 |
|------|---------|-----------|---------|
| volatility_20 | **250** | [0.258, 0.323] | **CRITICAL** |
| volatility_60 | **240** | 无有限值 | **CRITICAL** |
| atr_14 | **1** | [0.276, 7.17e+306] | **HIGH** |
| boll_upper | **250** | [9.32, 11.35] | **CRITICAL** |
| boll_mid | 0 | [-5e+306, 5e+306] | **HIGH** |
| boll_lower | **250** | [7.81, 9.35] | **CRITICAL** |
| roc_12 | **3** | [-100.0, 18.6] | **HIGH** |
| adx_14_plus_di | **57** | [0.0, 52.5] | **HIGH** |
| adx_14_minus_di | **57** | [0.0, 51.4] | **HIGH** |
| macd_dif/dea/hist | 0 | ±1e+307 量级 | HIGH（数值极端但未溢出） |
| momentum_10 | 0 | [-1e+308, 1e+308] | HIGH |
| wr_14 | 0 | [-102.8, -1.36e-307] | OK |

**分析：** 极端价格（1e308, -1e308）触发大规模 inf 传播。`pct_change()` 在 -1e308 之后产生异常值，进而影响所有基于收益率的因子（volatility, boll）。ATR 在负价格处产生 1 个 inf 值（TR 计算中 `abs(high - close.shift(1))` 在 close=-1e308 时异常）。ADX 的 DI 计算中 `smoothed_tr` 在极端价格后变为 NaN，导致除法产生 inf。

#### 3.2.5 nan_injection — 注入 NaN

NaN 通过滚动窗口传播，影响幅度取决于窗口大小。未产生意外的 inf。

| 因子 | 额外 NaN 数（对比 normal） | 传播模式 |
|------|------------------------|---------|
| boll (upper/mid/lower) | +15 (34 vs 19) | NaN 在 mean/std 中传播 |
| cci_20 | +35 (54 vs 19) | NaN 在 MAD rolling.apply 中传播 |
| vwma_20 | +35 (54 vs 19) | NaN 在 sum 中传播 |
| roc_12 | +8 (20 vs 12) | NaN 在 pct_change 中传播 |
| bias_20 | +15 (34 vs 19) | NaN 在 rolling.mean 中传播 |
| wr_14 | +16 (29 vs 13) | NaN 在 rolling min/max 中传播 |
| obv | +7 (7 vs 0) | NaN 通过 cumsum 传播 |
| mfi_14 | +14 (27 vs 13) | NaN 在 rolling sum 中传播 |

**分析：** NaN 传播行为基本符合预期。rolling 运算在遇到 NaN 时返回 NaN，影响窗口大小的时间段。`cumsum` 在遇到 NaN 后后续全部为 NaN。

#### 3.2.6 inf_injection — 注入 Infinity

| 因子 | inf 数量 | 判定 |
|------|---------|------|
| wr_14 | 2 | 在 inf 注入点附近，high 或 close 为 inf 时 (high_n - low_n) 可能为 inf |
| roc_12 | 2 | close.shift(12) = inf 时 (close - inf) / inf 产生 NaN，但 close = inf 时产生 inf |
| momentum_10 | 4 | close - close.shift(10) 在 inf 附近直接传播 inf |
| 其余因子 | 0 | NaN 吸收了 inf |

**分析：** inf 在大多数场景下被 pct_change() 和 rolling 运算转换为 NaN。但 wr, roc, momentum 等直接进行减法的运算会传播 inf。

#### 3.2.7 all_same_prices — 完全相同价格

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| rsi_14, rsi_6 | 全部 = 100.0 | **CRITICAL**（零波动映射为超买，语义错误） |
| kdj (k/d/j) | 100% NaN | CRITICAL（RSV 分母 = 0） |
| cci_20 | 100% NaN | CRITICAL（MAD = 0） |
| wr_14 | 100% NaN | CRITICAL（high_n - low_n = 0） |
| adx_14 (adx/+/−DI) | 100% NaN | CRITICAL（smoothed_tr = 0） |
| mfi_14 | 100% NaN | CRITICAL（positive_mf = 0, negative_mf = 0） |
| volatility_20 | NaN 20/300，其余 = 0.0 | OK |
| boll (upper/mid/lower) | NaN 19/300，其余 = 10.0 | OK |
| bias_20 | NaN 19/300，其余 = 0.0 | OK |
| macd (dif/dea/hist) | 全部 = 0.0 | OK |
| roc_12 | NaN 12/300，其余 = 0.0 | OK |
| momentum_10 | NaN 10/300，其余 = 0.0 | OK |
| obv | 线性增长 [1e7, 1e7*n] | **LOW**（方向硬编码为 1，持续累积 +volume） |

**分析：** 零波动场景下，所有涉及除法且分母依赖价格差异的因子（KDJ, CCI, WR, ADX, MFI）返回 100% NaN。RSI 的 fillna(100) 将所有零波动窗口映射为 100。

#### 3.2.8 near_same_prices — 近似相同价格

所有因子均未产生 inf，有限值量级正确（volatility ~1e-12, atr ~1e-13, bias ~1e-11）。CCI 和 WR 在极小差异下仍能产生有意义的值（CCI: [-216.6, 319.5], WR: [-99.8, -0.25]）。

#### 3.2.9 zero_volume — 零成交量

| 因子 | 结果 | 严重程度 |
|------|------|---------|
| vwma_20 | 100% NaN | CRITICAL（vol_sum = 0） |
| mfi_14 | 100% NaN | CRITICAL（positive_mf = 0, negative_mf = 0） |
| obv | 全部 = 0.0 | OK |
| 其余因子 | 正常（不依赖 volume） | OK |

**分析：** 仅 vwma 和 mfi 受零成交量影响。这两个因子在分母中直接或间接使用 volume，当 volume 全为 0 时产生 NaN。

#### 3.2.10 very_small_data — 极少数据点（5 行）

所有依赖大窗口的因子（volatility_20, atr_14, boll, cci_20, wr_14, roc_12, bias_20, adx_14, vwma_20, mfi_14, momentum_10）返回 100% NaN。这是预期行为，因为窗口大小（12-60）均大于数据量（5）。

MACD 在小窗口下仍能计算（EMA 从第一个值开始），KDJ 在 window=9 下 100% NaN。

---

## 4. 除法模式隔离测试结果

### 4.1 核心除法模式

| 模式 | 场景 | 结果 | 备注 |
|------|------|------|------|
| **Parkinson: log(H/L)** | low=0 | NaN | 0 除产生 inf，替换为 NaN 后 log(NaN) = NaN |
| | H=L | 0.0 | log(1)^2 = 0，正确 |
| | near-zero low | 1360.88 | high/low 比率极大，log^2 放大 |
| **Garman-Klass** | low=0 或 open=0 | NaN | 任一零导致 NaN |
| | 全相同 | 0.0 | 正确 |
| **CCI: MAD 除法** | 全相同 | NaN | MAD = 0 → 除零 |
| | 近似相同 (1e-15 差异) | -83.33 | 仍可计算，但数值不稳定 |
| **Sharpe: std 除法** | 零收益 | NaN | std = 0 |
| | 近似零收益 (1e-15) | -1.9e13 | 极端放大，数值不稳定 |
| **CR: fall_sum 除法** | 全相同 | NaN | fall = 0 |
| | 近似相同 (1e-15 差异) | 100.0 | 分子分母相等，正确 |
| **TRIX: shift(1) 除法** | 全零 | 100% NaN | tr3 = 0, shift = 0 |
| **BIAS: ma 除法** | 全零 | 0 inf | (0-0)/0 被 pandas 处理为 NaN，非 inf |
| **VWMA: vol_sum 除法** | 零成交量 | 0 inf | vol_sum = 0 被 replace(0, NaN) 处理 |
| **WR: (H-L) 除法** | H=L | NaN | 分母 = 0 |
| **KDJ RSV** | H=L | NaN | 分母 = 0 |
| **ROC: shift(n) 除法** | 全零 | 0 inf | 0/0 = NaN，非 inf |
| **BOLL width: /mid** | 全零 | 0 inf | mid = 0 被 replace(0, NaN) 处理 |

---

## 5. 发现的数值问题

### 5.1 CRITICAL 级别

| ID | 问题 | 触发条件 | 影响因子 | 根因 |
|----|------|---------|---------|------|
| **C-01** | RSI 零波动返回 100（语义错误） | close 无波动 | rsi_6, rsi_14 | `gain = 0, loss = 0` → `rs = NaN` → `100 - 100/(1+NaN) = NaN` → `fillna(100)` |
| **C-02** | KDJ 在高=低时全 NaN | high = low | kdj_k, kdj_d, kdj_j | RSV 分母 `(high_n - low_n) = 0`，未做安全处理 |
| **C-03** | CCI 在价格相同时全 NaN | high = low = close | cci_* | MAD = 0 → 分母 = 0 → NaN |
| **C-04** | WR 在价格相同时全 NaN | high = low | wr_* | 分母 `(high_n - low_n) = 0` |
| **C-05** | ADX 在无波动时全 NaN | high = low = close | adx_*, +DI, -DI | smoothed_tr = 0 → DI 除零 |
| **C-06** | MFI 在无波动或零量时全 NaN | tp 不变或 volume = 0 | mfi_* | positive_mf = 0, negative_mf = 0 → 0/0 |
| **C-07** | VWMA 在零成交量时全 NaN | volume = 0 | vwma_* | vol_sum = 0 → replace(0, NaN) |
| **C-08** | volatility 在极端价格下大规模 inf | close 含 1e308 或 -1e308 | volatility_*, boll_* | `pct_change()` 在极端值后产生 inf，传播至 std 计算 |
| **C-09** | Bollinger Bands 在极端价格下 inf | close 含 1e308 | boll_upper, boll_lower | std 计算传播 inf 至 upper/lower |

### 5.2 HIGH 级别

| ID | 问题 | 触发条件 | 影响因子 | 根因 |
|----|------|---------|---------|------|
| **H-01** | ATR 在负价格时产生 inf | close = -1e308 | atr_* | `abs(low - close.shift(1))` 中 close 为 -1e308 时 TR 为 inf |
| **H-02** | ROC 在极端价格/inf 时产生 inf | close 含 1e308 或 inf | roc_* | `(close - shift) / shift` 中 shift = 0 或 close = inf |
| **H-03** | ADX DI 在极端价格后产生 inf | close 含 1e308/-1e308 | adx_plus_di, adx_minus_di | smoothed_tr 在极端值后变 NaN，DI = DM / NaN = inf |
| **H-04** | MACD 在极端价格下产生 e+307 量级值 | close 含 1e308 | macd_* | EMA 在极端值后产生 e+306 级输出，hist 达 e+307 |
| **H-05** | momentum 在 inf 注入时传播 inf | close 含 inf/-inf | momentum_* | `close - close.shift(n)` 直接传播 inf |

### 5.3 LOW 级别

| ID | 问题 | 触发条件 | 影响因子 | 说明 |
|----|------|---------|---------|------|
| L-01 | OBV 初始方向硬编码为 +1 | 任意数据起始点 | obv | `direction.iloc[0] = 1` 假设第一天为上涨 |
| L-02 | rolling 窗口 NaN 为预期行为 | 数据量 < 窗口 | 多个因子 | 正常设计，但调用方应知晓 |
| L-03 | NaN 在 cumsum 中完全阻断 | obv 中任意 NaN | obv | NaN 之后的所有累积值为 NaN |

---

## 6. 建议修复方案

### 6.1 统一除零处理模式

当前代码中除零处理存在多种模式，行为不一致：

- `.replace(0, np.nan)` — 多数因子使用
- `np.errstate(divide='ignore', invalid='ignore')` — RSI 使用
- `safe_divide()` — risk.py 中使用
- 无保护 — KDJ, WR, ADX 中直接除法

**建议：** 统一使用 `np.errstate(divide='ignore', invalid='ignore')` 上下文 + 对关键分母显式 replace(0, np.nan) 的模式。对于有明确语义的场景（如 CCI 中 MAD=0 时应返回 0 而非 NaN），使用 `np.where` 处理。

### 6.2 修复 RSI 零波动语义

**当前行为：** 零波动时 RSI = 100（错误表示极端超买）

**建议修复：**

```python
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    with np.errstate(divide='ignore', invalid='ignore'):
        rs = gain / loss
        rsi_value = 100 - (100 / (1 + rs))
        # 修复：gain=0 且 loss=0 时返回 50（中性），而非 100
        mask = (gain == 0) & (loss == 0)
        rsi_value = rsi_value.fillna(50.0)  # 或保持 NaN 由调用方决定
        rsi_value = rsi_value.clip(0, 100)
    return rsi_value
```

### 6.3 修复 KDJ 零 range 除法

**当前行为：** high_n = low_n 时 RSV 产生 NaN，传播至 K/D/J 全 NaN

**建议：**

```python
def kdj(high, low, close, n=9, m1=3, m2=3):
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    denom_safe = denom.replace(0, np.nan)
    rsv = (close - low_n) / denom_safe * 100
    # 当 range 为 0 时，RSV 应为 50（中间位置）
    rsv = rsv.fillna(50.0)
    k = rsv.ewm(alpha=1/m1, adjust=False).mean()
    d = k.ewm(alpha=1/m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j
```

### 6.4 修复 CCI 零 MAD 处理

**当前行为：** MAD = 0 时 CCI 全 NaN

**建议：** MAD 为 0 时（所有 TP 相同），CCI 应为 0（无偏离）：

```python
def cci(high, low, close, window=14):
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    md = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    denom = 0.015 * md
    result = (tp - ma_tp) / denom.replace(0, np.nan)
    # MAD 为 0 时 CCI 应为 0（无偏离）
    result = result.fillna(0.0)
    return result
```

### 6.5 修复 WR 零 range 除法

**建议：** high_n = low_n 时 WR 应为 0（价格处于区间中间）：

```python
def wr(high, low, close, window=14):
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    denom = high_n - low_n
    result = (high_n - close) / denom.replace(0, np.nan) * -100
    result = result.fillna(0.0)  # 零 range 时 WR = 0
    return result
```

### 6.6 极端价格输入校验

**建议：** 在因子计算入口处添加输入数据校验：

```python
def validate_ohlcv_for_factors(df):
    """校验 OHLCV 数据用于因子计算的适用性"""
    issues = []
    if (df['close'] <= 0).any():
        issues.append("Non-positive close prices detected")
    if (df['high'] < df['low']).any():
        issues.append("High < Low detected")
    if (df['close'] > 1e100).any():
        issues.append("Extremely large close prices detected (>1e100)")
    if np.isinf(df['close']).any():
        issues.append("Infinite close prices detected")
    return issues
```

### 6.7 方差/波动率溢出防护

**建议：** 添加数值裁剪：

```python
def safe_volatility(close, window, annualize=True):
    returns = close.pct_change()
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    # 防止极端值（年化波动率 > 1000% 通常表示数据异常）
    return vol.clip(upper=10.0)
```

### 6.8 添加 np.errstate 上下文

建议在所有包含除法和对数运算的代码块中使用 `np.errstate` 抑制警告并防止异常中断：

```python
with np.errstate(divide='ignore', invalid='ignore'):
    # 除法和对数运算
```

---

## 7. 代码审计中发现的额外数值问题

### 7.1 因子源码中的数值敏感点

| 文件 | 代码 | 问题 |
|------|------|------|
| `factors/volatility_extended.py:42-44` | `hl_ratio = df['high'] / df['low']` → `np.log(hl_ratio)**2` | low=0 时 log 未防护（虽然后面有 replace(0, nan)） |
| `factors/volatility_extended.py:84` | `np.log(df['close'] / df['close'].shift(1))` | close=0 或 shift=0 时 log(-inf/inf) |
| `factors/momentum.py:197` | `rise.rolling().sum() / fall.rolling().sum().replace(0, np.nan)` | rise=0, fall=0 时 0/NaN = 0，非 NaN |
| `factors/momentum.py:480` | `(tr3 - tr3.shift(1)) / tr3.shift(1) * 100` | tr3=0 时无防护 |
| `factors/money_flow.py:26-27` | `hl = hl.replace(0, np.nan)` → MFM / hl | 正确处理了 high=low 场景 |
| `indicators/indicators.py:279` | `(tp - ma_tp) / (0.015 * md)` | md=0 时无 replace，直接产生 inf |

### 7.2 safe_divide 中的死代码

`core/utils.py:34` 的第三个分支 `isinstance(a, pd.Series) or isinstance(b, pd.Series)` 永远不会执行（第二个分支已覆盖 ndarray 情况）。应删除以简化代码。

### 7.3 `.values` 静默数据错位

`factors/batch_compute.py` 中多处使用 `.values` 赋值，丢弃索引信息，依赖行序一致。一旦行序不一致，值会被静默分配到错误的股票或日期上。

---

## 8. 总结

| 类别 | 数量 | 说明 |
|------|------|------|
| CRITICAL | 9 | 零波动/全相同价格下的全 NaN 输出、RSI 语义错误、极端价格 inf 大规模传播 |
| HIGH | 5 | 负价格 inf、极端价格溢出、DI 除 NaN |
| LOW | 3 | OBV 方向硬编码、rolling 窗口 NaN、cumsum NaN 阻断 |

**核心发现：**

1. 因子计算在正常市场数据下数值行为良好，无异常
2. 主要风险来自极端输入（全零价格、极端价格、完全相同价格）
3. 除零处理不一致：部分因子有 replace(0, nan)，部分（KDJ, WR, ADX, CCI）无防护
4. RSI 在零波动时返回 100 是语义错误（已在数据完整性审计报告中标注）
5. 极端价格下 volatility 和 bollinger bands 产生大规模 inf 传播
6. 所有 NaN 均静默传播，无明确日志告警

**建议优先级：**

1. **立即修复：** RSI 零波动语义（C-01），KDJ 零 range 除法（C-02）
2. **高优先级：** 统一除零处理模式（6.1），添加输入校验（6.6），CCI/WWR 零 MAD 处理（6.4, 6.5）
3. **中优先级：** 极端价格防护（6.6），方差溢出裁剪（6.7），ADX DI 除零处理（6.1）
4. **低优先级：** 添加 errstate 上下文（6.8），清理 safe_divide 死代码（7.2），修复 .values 赋值（7.3）
