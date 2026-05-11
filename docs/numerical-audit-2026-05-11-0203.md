# 数值稳定性与精度审计报告

**审计日期**: 2026-05-11
**审计目标**: 分析 v2/analysis_v2 因子计算模块中的数值稳定性与精度问题
**审计范围**: price_volume_factors.py、fundamental_factors.py、factor_postprocess.py、metrics_daily.py、ic_core.py、signal_builder.py

---

## 一、已验证的数值模式

### 1.1 除零防护（已正确实现）

因子中涉及除法的运算均使用了 `.replace(0, np.nan)` 模式，将零替换为 NaN 而非产生 inf：

```python
# fundamental_factors.py
return df["net_profit_ttm"] / df["total_equity"].replace(0, np.nan)
return df["eps_ttm"] / df["close"].replace(0, np.nan)

# price_volume_factors.py
return df["volume"] / df["circulating_shares"].replace(0, np.nan)
illiq = daily_ret / df["amount"].replace(0, np.nan)
```

### 1.2 零波动率/常数输入防护

metrics_daily.py 中对 Sharpe、Sortino、Calmar 等指标均做了零除数检查：

```python
# Sharpe: ann_vol == 0 → return 0.0
def compute_sharpe(returns, risk_free=0.0, freq=252):
    ann_ret = compute_annualized_return(returns, freq)
    ann_vol = compute_annualized_vol(returns, freq)
    if ann_vol == 0:
        return 0.0
    return float((ann_ret - risk_free) / ann_vol)

# Calmar: max_dd == 0 → return 0.0
def compute_calmar(returns, freq=252):
    max_dd = compute_max_drawdown(returns)
    if max_dd == 0:
        return 0.0
    return float(ann_ret / abs(max_dd))
```

### 1.3 MAD + eps 防护

factor_postprocess.py 的 zscore_standardize 中使用了 `mad + eps`（eps=1e-8）防止除零：

```python
zscore_arr[mask] = (X - median) / (mad + eps)  # eps=1e-8
```

winsorize_cross_section 在 mad == 0 时跳过去极值（仅对 valid_mad 进行 clip）

---

## 二、发现的数值风险

### 2.1 波动率因子：Rolling std 零除数风险 [中等]

**位置**: price_volume_factors.py 第 32、65、74 行

**问题**: `.rolling(window, min_periods=window//2).std()` 在窗口内所有值相同时会返回 0（而非 NaN）。此时若后续计算依赖该值（如作为除数），可能产生 inf。

```python
def _rolling_vol(df, window):
    return (
        df.sort_values(["instrument", "trade_date"])
        .groupby("instrument")["close"]
        .transform(lambda s: s.pct_change().rolling(window, min_periods=window//2).std())
    )
```

当 pct_change 全为 0 时（恒定价格），std() 返回 0.0。

**风险**: 如果 _rolling_vol 的输出被用于后续除法（如计算波动率倒数、夏普比率的分母），可能产生除零。

**建议**: 对 std() 结果替换零值
```python
.std().replace(0, np.nan)
```

---

### 2.2 动量因子：极大跳空缺口 [低]

**位置**: price_volume_factors.py: `_rolling_return`

**问题**: 当 shift 后价格极小（如接近 0），再除以前向价格时可能产生极大值（接近 inf）。例如：
- 前日收盘 100，今日跳空至 0.001 → 收益率为 `0.001/100 - 1 ≈ -0.99999`（正常）
- 但若价格本身为 0 后又恢复到 100 → `100/0 - 1 = inf`

**已防护**: 当前实现中 shift 操作在 groupby 内，不会直接产生除零，因为 .replace(0, np.nan) 不在计算路径上。

**注意**: 若未来有代码直接使用 `_rolling_return` 的结果作为除数，需要验证零值传播路径。

---

### 2.3 信号平滑 EMA：halflife=0 边界 [低]

**位置**: signal_builder.py 第 34 行

```python
alpha = 1 - np.exp(-np.log(2) / halflife)
```

**风险**: 当 `halflife = 0` 时，`np.log(2) / 0` 会产生 `inf`，导致 `np.exp(-inf) = 0`，进而 `alpha = 1.0`。这可能不是预期行为。

**建议**: 在函数入口添加校验
```python
if halflife <= 0:
    raise ValueError("halflife must be positive")
```

---

### 2.4 IC 计算：spearmanr/pearsonr 的空输入 [中等]

**位置**: ic_core.py 第 47-57 行

```python
try:
    corr = corr_func(fv, rv)[0]
except Exception:
    corr = np.nan
if np.isnan(corr):
    corr = np.nan
```

**观察**: 当输入向量长度 < 2、或全部相同值时，scipy.stats.spearmanr 可能产生 NaN。当前代码的 try-except 会捕获异常并返回 NaN，符合预期行为。

**潜在风险**: 若 `corr_func` 返回的 NaN 未被正确传播，在后续 ic_ir (mean/std) 计算中可能产生意外结果。经验证，`ic_ir` 有 `s > 0` 检查，空输入返回 0.0。

---

### 2.5 累积收益率：连乘溢出风险 [低]

**位置**: metrics_daily.py 第 22 行

```python
cum = (1 + returns).prod()
```

**风险**: 当 returns 包含极大正值（如 +100%）且连乘次数多时，可能超过 float64 上限（~1e308）产生 inf。

**场景**: 杠杆策略或极端行情下，单日收益可能超过 100%，若连续多日可能溢出。

**建议**: 添加溢出检测
```python
cum = (1 + returns).prod()
if np.isinf(cum):
    return float('inf')  # 或 np.nan
```

---

## 三、精度传播分析

### 3.1 微小差异放大

`_rolling_return` 使用 `s / s.shift(window) - 1`，两个相近价格（如差 1e-10）的比值相对误差约 1e-12，在 float64（15-16 位精度）内可接受。

### 3.2 Amihud 非流动性

```python
illiq = daily_ret / df["amount"].replace(0, np.nan)
return illiq.rolling(20, min_periods=5).mean()
```

当 amount 极小（如 1e-10）时，daily_ret / 1e-10 可能产生 1e10 量级的值，但不会溢出 float64。`replace(0, np.nan)` 防护了除零。

---

## 四、测试覆盖状态

由于环境缺少 scipy/duckdb，无法执行运行时测试。以下为静态代码分析结论：

| 模块 | 除零防护 | NaN传播 | inf处理 | 精度检查 |
|------|---------|---------|---------|---------|
| price_volume_factors | ✅ .replace(0,np.nan) | ✅ 自然传播 | ⚠️ 需验证除数路径 | ⚠️ 未明确测试 |
| fundamental_factors | ✅ .replace(0,np.nan) | ✅ 自然传播 | ✅ 替换为nan | ⚠️ 未明确测试 |
| factor_postprocess | ✅ valid_mad过滤 | ✅ nanmedian处理 | ✅ eps防护 | ✅ eps=1e-8 |
| metrics_daily | ✅ ann_vol==0检查 | ✅ std()自然传播 | ⚠️ 累积溢出风险 | ✅ |
| ic_core | ✅ try-except捕获 | ✅ 异常→nan | ✅ nan检查 | ✅ |
| signal_builder | ⚠️ halflife=0未校验 | ✅ 自然传播 | ⚠️ halflife=0产生inf | ✅ |

---

## 五、建议修复方案

### P0 - 立即修复

1. **signal_builder.py**: halflife 参数校验
```python
if halflife <= 0:
    raise ValueError(f"halflife must be positive, got {halflife}")
```

### P1 - 高优先级

2. **price_volume_factors.py**: 波动率 rolling std 零值处理
```python
.transform(lambda s: s.pct_change().rolling(window, min_periods=window//2).std().replace(0, np.nan))
```

3. **metrics_daily.py**: 累积收益率溢出检测
```python
cum = (1 + returns).prod()
if np.isinf(cum):
    return float('inf')  # 或返回 np.nan 使其可追踪
```

### P2 - 建议改进

4. 对所有因子函数添加数值边界单元测试（需安装 scipy 后执行）
5. 在 factor_postprocess 中考虑使用 `np.errstate(divide='ignore')` 显式控制浮点异常

---

## 六、结论

当前因子系统对数值不稳定性的防护**整体良好**：
- 除零场景已通过 `.replace(0, np.nan)` 有效处理
- 零波动率场景已在 metrics_daily 中做检查
- NaN 传播机制符合预期

**主要风险点**：
1. 波动率 rolling std 的零输出若被用于后续除法，可能产生 inf
2. EMA 平滑中 halflife=0 会产生非预期 alpha=1.0
3. 极端连乘场景可能溢出 float64

**审计完成**: 2026-05-11 02:03 UTC
