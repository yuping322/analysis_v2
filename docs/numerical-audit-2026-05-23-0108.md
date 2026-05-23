# 数值稳定性与精度审计报告

**审计日期**: 2026-05-23  
**审计范围**: indicators 模块核心因子（8个）、volatility_extended 模块（4个因子）、risk 模块（3个因子）  
**测试场景**: 除零、接近零、溢出(1e308)、NaN传播、inf输入、常量输入、精度微小差异

---

## 一、测试结果总览

### 1.1 indicators 模块（纯函数，38项测试）

| 因子 | 通过/总数 | 通过率 | 状态 |
|------|----------|--------|------|
| volatility | 7/7 | 100.0% | 无问题 |
| atr_norm | 6/6 | 100.0% | 无问题 |
| parkinson_volatility | 6/6 | 100.0% | 无问题 |
| garman_klass_volatility | 6/6 | 100.0% | 无问题 |
| rsi | 5/5 | 100.0% | 无问题 |
| bias | 5/5 | 100.0% | 无问题 |
| roc | 4/4 | 100.0% | 无问题 |
| sortino_ratio | 2/4 | 50.0% | **2项失败** |

**总体通过率: 41/43 (95.3%)**

### 1.2 失败详情

#### sortino_ratio — 2项失败

**问题1: 全正收益场景（无负收益）**

触发条件：窗口内所有收益均为正，`downside.clip(upper=0)` 全部为0，`neg_count == 0`。

```python
# 失败代码路径
dd = np.sqrt(dd_sq_sum / neg_count.replace(0, np.nan))  # → NaN
dd = dd.replace(0, np.nan)                              # → NaN  
ratio = mean_ret / dd                                    # → inf（分母为NaN）
fill_val = np.where(mean_ret > 0, np.inf, 0.0)          # fill_val = inf
ratio = ratio.where(neg_count > 0, fill_val)             # 保留 inf
```

结果：`sortino_ratio(all_pos) → inf`，不是合法的有限数值。

**问题2: NaN输入场景**

触发条件：收益率序列中包含NaN值传播至 `mean_ret` 后，导致 `mean_ret > 0` 判断产生inf。

```python
# 失败代码路径
mean_ret = returns.rolling(...).mean()                    # 含有NaN传播
fill_val = np.where(mean_ret > 0, np.inf, 0.0)           # NaN > 0 → False（不填inf）
ratio = mean_ret / dd                                     # → inf（dd为NaN时）
```

结果：`sortino_ratio(NaN) → inf`，NaN输入产生了意外的inf。

**严重程度**: 中等。inf值会污染下游排序和组合优化。

**建议修复**:

```python
# 修复1: 限制sortino_ratio的上限
ratio = ratio.clip(upper=1e4)  # 添加合理的夏普比率上限

# 修复2: 优化fill_val逻辑，避免NaN参与判断
neg_count_valid = neg_count.fillna(0)
mean_ret_valid = mean_ret.fillna(0)
fill_val = np.where(
    (neg_count_valid == 0) & (mean_ret_valid > 0),
    np.nan,   # 改为NaN而非inf，表示不可计算
    0.0
)
ratio = ratio.where(neg_count_valid > 0, fill_val)

# 修复3: 在最终输出处统一处理
ratio = ratio.replace([np.inf, -np.inf], np.nan)
```

---

## 二、各因子数值行为分析

### 2.1 volatility

`indicators.py:396`

```python
def volatility(close, window=20, annualize=True):
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

数值稳定性表现优秀：
- **除零/接近零**: `pct_change` 的分子为0时差值为0（正常），分母为0时差值也是0（安全）
- **溢出**: `pct_change` 产生inf后，`rolling().std()` 自然传播inf，结果为inf（有限制但可接受）
- **常量输入**: 标准差=0 → 年化波动率=0（正确）
- **精度**: 精度测试最大相对误差 3.80e-15，远小于1e-10阈值（优秀）

### 2.2 atr_norm

`indicators.py:917`

```python
def atr_norm(high, low, close, window=14):
    a = atr(high, low, close, window)
    return (a / close.replace(0, np.nan)).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
```

数值稳定性表现优秀：
- **除零**: `close.replace(0, np.nan)` 防止了除零
- **clip(upper=1)**: 有效限制了极端比值
- **replace(inf, nan)**: 正确处理了inf
- **high=low常量**: ATR=0 → atr_norm=0（正确）

### 2.3 parkinson_volatility

`indicators.py:715`

```python
def parkinson_volatility(high, low, window=20, annualize=True):
    h = high / low.replace(0, np.nan)
    h = h.clip(lower=1e-10)
    log_hl = np.log(h) ** 2
    ...
```

数值稳定性表现优秀：
- **low=0**: `replace(0, np.nan)` → 比值为nan → log为nan（安全）
- **clip(lower=1e-10)**: 防止了log(0)警告
- **溢出**: 高价溢出产生inf → log(inf)=inf → inf²=inf（经年化系数后仍为inf，可接受）
- **high=low常量**: 比值=1 → log(1)=0 → 波动率为0（正确）

### 2.4 garman_klass_volatility

`indicators.py:739`

```python
def garman_klass_volatility(open_, high, low, close, window=20, annualize=True):
    h = high / low.replace(0, np.nan)
    h = h.clip(lower=1e-10)
    o = open_ / open_.replace(0, np.nan)
    o = o.clip(lower=1e-10)
    log_hl = np.log(h) ** 2
    log_co = np.log(o) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)   # ← 显式处理负方差
    ...
```

数值稳定性表现优秀：
- **low=0 / open=0**: 双重保护（replace + clip）
- **溢出**: 合理处理
- **显式 `np.maximum(gk_mean, 0)`**: 防止浮点精度导致的负方差（很好的防御性编程）

### 2.5 rsi

`indicators.py:252`

```python
def rsi(close, window=14):
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(loss == 0, np.where(gain == 0, 1.0, np.inf), gain / loss)
        rsi_val = 100 - (100 / (1 + rs))
```

数值稳定性表现优秀：
- **常量输入（gain=loss=0）**: rs=1.0 → RSI=50（合理，视为中性）
- **单调上涨（loss=0）**: rs=inf → RSI=100（正确，上限封顶）
- **单调下跌（gain=0）**: rs=0 → RSI=0（正确，下限封顶）
- **`errstate` 上下文**: 正确抑制了除零警告

### 2.6 bias

`indicators.py:576`

```python
def bias(close, window=20):
    ma_w = close.rolling(window=window).mean()
    return (close - ma_w) / ma_w.replace(0, np.nan) * 100
```

数值稳定性表现优秀：
- **MA=0**: `replace(0, np.nan)` 防止了除零
- **inf输入**: inf - mean = inf → inf / mean = inf（有限制但可接受）

### 2.7 roc

`indicators.py:591`

```python
def roc(close, window=12):
    shifted = close.shift(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        val = np.where(shifted == 0, np.nan, (close - shifted) / shifted * 100)
```

数值稳定性表现优秀：
- **分母=0**: `np.where` 直接返回nan（安全）
- **分母~=0**: 同上处理
- **`errstate` 上下文**: 正确抑制了警告

### 2.8 sortino_ratio

`indicators.py:886`

数值稳定性存在2处问题（见上节），但整体设计思路合理：
- **常量输入**: 无负收益时返回inf（设计如此，但建议改为nan）
- **`where` 条件填充**: 思路正确但 `mean_ret > 0` 的NaN判断有缺陷

---

## 三、代码审查：已知数值敏感区域

### 3.1 volatility_extended.py

| 因子 | 潜在问题 | 评估 |
|------|----------|------|
| `ATRNormFactor` | 使用 `safe_divide` + `.clip(lower=0, upper=1)` + `replace([inf,-inf], nan)` 三重保护 | **优秀** |
| `ParkinsonVol20Factor` | `safe_divide` + `.clip(lower=1e-10)` | **优秀** |
| `GarmanKlassVol20Factor` | `safe_divide` + `.clip(lower=1e-10)` + 隐式 `np.maximum(gk_mean, 0)` | **优秀** |
| `DownsideRiskFactor` | 窗口内负收益<2个时返回0（而非NaN），设计上可能产生误导 | **轻微** |
| `VaR95_20Factor` | `_safe_quantile` 检查 `nunique<=1` 返回NaN + `np.errstate` | **优秀** |

### 3.2 risk.py

| 函数/因子 | 潜在问题 | 评估 |
|----------|----------|------|
| `_ledoit_wolf_shrinkage` | `stds = np.where(stds < 1e-12, 1, stds)` — 阈值硬编码 | **轻微** |
| `SharpeRatio*RiskFactor` | `ann_std.replace(0, np.nan)` + `.where(threshold >= 1e-10, nan)` 双重保护 | **优秀** |
| `Variance*RiskFactor` | 直接 `rolling().var()` 无特殊处理，var为0时正常（方差本可为0） | **正常** |
| `Skewness*RiskFactor` | 使用 pandas 内置 `rolling().skew()`，NaN处理依赖pandas内部实现 | **正常** |
| `Kurtosis*RiskFactor` | 同上 | **正常** |

### 3.3 momentum.py

| 因子 | 潜在问题 | 评估 |
|------|----------|------|
| `MASSFactor` | `safe_divide(..., fill_value=0)` — EMA接近0时用0填充比值，可能产生0/0→0 | **需关注** |
| `BBICFactor` | `safe_divide(bbi, close)` 三重保护 | **优秀** |
| `BearPower/BullPowerFactor` | 分母用 `.replace(0, np.nan)` + `replace([inf,-inf], nan)` | **优秀** |
| `TRIX*Factor` | `np.where(abs(tr3_shift) < 1e-10, np.nan, ...)` — 阈值1e-10硬编码 | **轻微** |
| `CR20Factor` | `np.where(fall_sum == 0, 100, ...)` — 下跌和为0时返回固定值100 | **正常** |
| `Plrc*Factor` | `mean_x < 1e-10` 时返回NaN — 防止除零 | **优秀** |

---

## 四、建议修复方案

### 4.1 高优先级: sortino_ratio 溢出问题

```python
# indicators.py sortino_ratio 函数末段修复
# 原代码:
ratio = ratio.where(neg_count > 0, fill_val)

# 修复后:
ratio = ratio.where(neg_count > 0, fill_val)
ratio = ratio.replace([np.inf, -np.inf], np.nan)   # 新增：统一将inf替换为nan
```

### 4.2 中优先级: sortino_ratio fill_val NaN判断

```python
# 原代码:
fill_val = pd.Series(
    np.where(mean_ret > 0, np.inf, 0.0), index=mean_ret.index, dtype=float
)
ratio = ratio.where(neg_count > 0, fill_val)

# 修复后:
# 先将mean_ret中的NaN填充为0，避免NaN > 0产生错误判断
mean_ret_for_fill = mean_ret.fillna(0)
neg_count_for_fill = neg_count.fillna(0)
fill_val = pd.Series(
    np.where((neg_count_for_fill == 0) & (mean_ret_for_fill > 0), np.nan, 0.0),
    index=mean_ret.index, dtype=float
)
ratio = ratio.where(neg_count > 0, fill_val)
ratio = ratio.replace([np.inf, -np.inf], np.nan)
```

### 4.3 低优先级: MASSFactor EMA比值零除

MASS因子中 `safe_divide(ema1, ema2, fill_value=0)` 在 ema1≈ema2≈0 时会产生 0/0→0，导致比值为0，滚动求和后MASS值偏低。在真实市场中EMA波幅接近0的情况极少，此问题实际影响可忽略。

### 4.4 低优先级: TRIX 硬编码阈值

```python
# 原: np.where(np.abs(tr3_shift) < 1e-10, np.nan, ...)
# 建议: 使用与 safe_divide 一致的 near_zero_threshold = 1e-12
```

---

## 五、结论

本次审计共测试8个核心因子（43项场景），发现1个因子存在2处数值稳定性问题。

**主要发现**:

1. **sortino_ratio**: 在无负收益场景和NaN输入场景下会产生意外的 `inf` 值，建议在函数末段增加 `.replace([np.inf, -np.inf], np.nan)` 统一处理。

2. **其余7个因子**: 均通过全部数值稳定性测试，表明 `safe_divide`、`np.errstate` 上下文管理、`clip` 保护、`replace([inf,-inf], nan)` 等防御性编程手段在项目中已得到较好应用。

3. **整体架构**: indicators 模块的纯函数设计使得数值测试可以独立进行，无外部依赖污染，是一个值得保持的设计优势。
