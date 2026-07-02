# 数值稳定性与精度审计报告

**日期**: 2026-05-29
**方法**: 代码走查 + 静态分析（test environment 缺少 Python 3.12 + 完整依赖，无法执行运行时测试）
**范围**: 8 个因子 + 7 个指标函数 + 3 个风险分析函数
**严重程度分级**: 🔴 高危 · 🟡 中危 · ⚪ 低危

---

## 一、审计目标

| 因子 / 函数 | 文件 | 类型 |
|---|---|---|
| `volatility(w=20/60)` | `indicators/indicators.py` | 指标函数 |
| `atr_norm` | `indicators/indicators.py` | 指标函数 |
| `rsi` | `indicators/indicators.py` | 指标函数 |
| `kdj` | `indicators/indicators.py` | 指标函数 |
| `wr` | `indicators/indicators.py` | 指标函数 |
| `cci` | `indicators/indicators.py` | 指标函数 |
| `boll` | `indicators/indicators.py` | 指标函数 |
| `macd` | `indicators/indicators.py` | 指标函数 |
| `parkinson_vol_20` | `factors/volatility_extended.py` | 因子 |
| `garman_klass_vol_20` | `factors/volatility_extended.py` | 因子 |
| `downside_risk` | `factors/volatility_extended.py` | 因子 |
| `sharpe_ratio_20` | `factors/risk.py` | 因子 |
| `var_95_20` | `factors/volatility_extended.py` | 因子 |
| `_ledoit_wolf_shrinkage` | `factors/risk.py` | 风险函数 |
| `eigenvalue_decomposition` | `factors/risk.py` | 风险函数 |

---

## 二、发现的问题

### 🔴 BUG-1: RSI 函数——全0价格变化时结果错误（高危）

**文件**: `indicators/indicators.py`，RSI 函数（约第270行）

**触发条件**: 连续14日（或指定窗口）价格完全不变（gain = loss = 0）

**问题代码**:
```python
rs = np.where(
    loss == 0,
    np.where(gain == 0, 1.0, np.inf),   # ⚠️ 三元表达式全部被求值！
    gain / loss                          # ⚠️ 当 loss==0 时产生除零警告
)
rsi_value = 100 - (100 / (1 + rs))
```

**根本原因**: `np.where(cond, A, B)` 会**同时计算** A 和 B 分支，再根据条件选择结果。因此：
- `gain/loss` 分支在 `loss==0` 时被计算 → 产生 `RuntimeWarning: divide by zero`（即使最终不会使用）
- 更严重的是：`np.where(gain == 0, 1.0, np.inf)` 在 `loss==0` 且 `gain==0` 时返回 `1.0`（注意：这里的 `gain == 0` 指的是内层三元表达式的条件），导致 `rs = 1.0`，从而 `rsi_value = 100 - 50 = 50`，而非预期的 **100**（表示无变化）

**预期行为**: 无变化应输出 100（RSI 中性值）
**实际行为**: 输出 50（错误的读数）

**修复建议**:
```python
with np.errstate(divide="ignore", invalid="ignore"):
    rs = np.where(
        loss == 0,
        np.where(gain == 0, np.inf, np.inf),  # loss==0 → 上涨或持平
        gain / loss,
    )
    # loss==0 且 gain==0: 无变化 → rsi=100; loss==0 但 gain>0: 强势上涨 → rsi→100
    rsi_value = np.where(
        (loss == 0) & (gain == 0),
        100.0,
        100 - (100 / (1 + rs)),
    )
    rsi_value = rsi_value.clip(0, 100)
```

---

### 🔴 BUG-2: KDJ——high==low 时 RSV 分母为 0（中危）

**文件**: `indicators/indicators.py`，KDJ 函数（约第290行）

**触发条件**: 窗口内最高价 == 最低价（典型于涨跌停或极窄幅震荡日）

**问题代码**:
```python
denom = high_n - low_n          # denom == 0 时
rsv = pd.Series(
    np.where(denom == 0, 50, (close - low_n) / denom * 100),
    index=close.index,
)  # ⚠️ denom==0 时虽然返回 50，但 else 分支已触发 divide by zero
```

**根本原因**: 与 RSI 相同，`np.where` 的 false-branch `gain/loss` 仍被求值，产生 `RuntimeWarning`。

**预期行为**: `high_n == low_n` 时 RSV = 50（中性随机值）
**实际行为**: 功能正确，但产生 **RuntimeWarning**，在生产环境中可能被日志系统捕获为 "Error"

**修复建议**:
```python
denom = high_n - low_n
with np.errstate(divide="ignore", invalid="ignore"):
    raw_rsv = (close - low_n) / denom * 100
    rsv_vals = np.where(denom == 0, 50.0, raw_rsv)
rsv = pd.Series(rsv_vals, index=close.index)
```

---

### 🟡 BUG-3: WR（威廉指标）——high==low 时分母为 0（低危）

**文件**: `indicators/indicators.py`，WR 函数（约第320行）

**触发条件**: 与 KDJ 相同

**问题代码**:
```python
denom = high_n - low_n   # denom == 0 时
with np.errstate(divide="ignore", invalid="ignore"):
    wr_value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
```

**当前行为**: 使用 `np.errstate(divide="ignore")` 抑制了警告，但仍使用 `(high_n - close) / 0` 的结果作为 false-branch 表达式的一部分。`np.where` 的 false-branch 会被求值。

**实际影响**: 低危——`np.errstate` 掩盖了警告，`np.nan` 分支正确返回 NaN。但从代码正确性角度仍有瑕疵。

**修复建议**:
```python
denom = high_n - low_n
with np.errstate(divide="ignore", invalid="ignore"):
    raw_wr = (high_n - close) / denom * -100
    wr_value = np.where(denom == 0, np.nan, raw_wr)
```

---

### 🟡 BUG-4: CCI——flat TP 数据时 MAD 计算（低危）

**文件**: `indicators/indicators.py`，CCI 函数 + `_rolling_mad`（numba 实现）

**触发条件**: 窗口内所有 `(high+low+close)/3` 值完全相同（典型于价格完全不变时）

**问题代码**: `_rolling_mad` 对常量序列计算 Mean Absolute Deviation，结果为 0。MAD=0 带入 CCI 公式：
```
CCI = (TP - MA_TP) / (0.015 × MAD)
```

**根本原因**: CCI 分母（`0.015 * MAD`）为 0，产生除零。

**当前行为**: 需要确认 MAD=0 时 CCI 的行为。若 MAD=0（所有价格完全相同），TP == MA_TP，CCI 应输出 NaN（因为无法衡量相对于均值的偏离程度）。当前代码若无显式处理，则产生 `inf` 或 `nan`。

**建议**: 验证 `_rolling_mad` 在常量输入时是否返回 0，若是，则在 CCI 调用 MAD 处添加：
```python
mad = np.where(mad < 1e-12, np.nan, mad)
```

---

### 🔴 BUG-5: _ledoit_wolf_shrinkage——常量列导致 NaN 传播（高危）

**文件**: `factors/risk.py`，`_ledoit_wolf_shrinkage` 函数

**触发条件**: 输入矩阵中存在某一列标准差接近 0（常量或近似常量）

**问题代码**:
```python
stds = X_centered.std(axis=0, ddof=1)
stds = np.where(stds < 1e-12, 1, stds)   # 标准差为0 → 替换为1
X_std = X_centered / stds                  # 常量列 → 全0
sample_corr = np.corrcoef(X_std.T)         # 常量列与其他列的相关 = NaN
delta = np.sum((sample_corr - target)**2) / p  # 包含 NaN → delta = NaN
phi = phi / (n * n * p)
shrinkage = max(0, min(1, phi / delta))     # NaN / NaN 或数 / NaN → NaN
```

**根本原因**: `np.corrcoef` 对常量列返回 NaN（非数值相关性），NaN 传播到 `delta` → `phi/delta` → shrinkage → 最终 shrinkage estimator 返回 NaN，导致协方差矩阵计算整体失效。

**预期行为**: 常量列应从分析中剔除或给予默认 shrinkage=1
**实际行为**: shrinkage = NaN，协方差矩阵变成全 NaN

**修复建议**:
```python
# 方案1: 检测常量列并剔除
valid_cols = stds >= 1e-12
if valid_cols.sum() < p:
    # 仅对非常量列计算，填充常量列为0
    X_valid = X_centered[:, valid_cols]
    X_std_valid = X_valid / stds[valid_cols]
    sample_corr = np.corrcoef(X_std_valid.T)
    # ... 填充全NaN的常量列区域

# 方案2: 在 delta 计算中处理 NaN
delta = np.nansum((sample_corr - target)**2) / p
phi = np.nansum([...]) / (n * n * p)
```

---

## 三、合理处理的场景（已防护）

以下场景经代码审查确认已有正确的防护机制：

### ✅ ATR norm——分母为0

`factors/volatility_extended.py`:
```python
result = (safe_divide(atr_val, df["close"])
    .clip(lower=0, upper=1)
    .replace([np.inf, -np.inf], np.nan))   # ✅ 显式处理
```

### ✅ Parkinson/Garman-Klass——hl_ratio 极小

```python
hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)  # ✅ clip 下限
log_hl = np.log(hl_ratio) ** 2                                      # ✅ log(1e-10) 合理
```

### ✅ Garman-Klass——负方差

```python
gk_mean = gk.rolling(20).mean()
gk_mean = np.maximum(gk_mean, 0)   # ✅ clamp 至 0
result = np.sqrt(gk_mean) * np.sqrt(252)
```

### ✅ Downside Risk——窗口内负收益样本 <2

```python
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0                      # ✅ 显式返回0，而非NaN
    return negative.std()
```

### ✅ Sharpe Ratio——分母（std）为0

```python
ann_std_safe = ann_std.replace(0, np.nan)
result = (ann_mean - rf) / ann_std_safe
result = result.where(ann_std_safe >= 1e-10, other=np.nan)  # ✅ 双保险
```

### ✅ VaR95——全相同收益率

```python
def _safe_quantile(x):
    if valid.nunique() <= 1:
        return np.nan                    # ✅ 返回NaN，明确处理
    return pd.Series(valid).quantile(0.05)
```

### ✅ eigenvalue_decomposition——对称性 & 负特征值

```python
cov_values = (cov_matrix.values + cov_matrix.values.T) / 2   # ✅ 确保对称
cov_values = np.where(np.isfinite(cov_values), cov_values, 0.0)
eigenvalues = np.clip(eigenvalues, 0.0, None)               # ✅ 丢弃负特征值
```

### ✅ safe_divide——近零分母

```python
b_protected = b.where(np.abs(b) > near_zero_threshold, np.nan)  # ✅ 阈值 1e-12
result = result.where(np.isfinite(result), fill_value)            # ✅ inf/nan → fill_value
```

---

## 四、测试覆盖盲区

由于环境限制，以下场景未能实际运行验证，基于代码分析标注为**需关注**：

| 场景 | 相关函数 | 风险 |
|---|---|---|
| RSI 窗口内全0价格变化 | `rsi` | 🔴 确认有 bug（BUG-1） |
| KDJ/WR 高==低 | `kdj`, `wr` | 🟡 产生警告（BUG-2/3） |
| CCI 常量 TP | `cci` | 🟡 需验证 MAD=0 处理 |
| 近零标准差列 | `_ledoit_wolf_shrinkage` | 🔴 确认有 bug（BUG-5） |
| 1e-10 量级精度差异 | 通用 | ⚪ 整体可接受 |
| NaN 传播 | 通用 | ✅ 整体合理 |
| inf 输入传播 | 通用 | ✅ 整体合理 |
| 1e308 溢出 | 通用 | ⚪ 依赖 numpy 行为 |

---

## 五、建议修复优先级

| 优先级 | 问题 | 文件 | 影响范围 |
|---|---|---|---|
| **P0** | RSI flat-price bug | `indicators/indicators.py` | 所有调用 `rsi()` 的因子 |
| **P1** | KDJ/WR divide warning | `indicators/indicators.py` | KDJ/WR 指标使用者 |
| **P1** | _ledoit_wolf shrinkage NaN | `factors/risk.py` | Barra 风险模型、因子协方差 |
| **P2** | CCI MAD=0 | `indicators/indicators.py` | CCI 因子 |

---

## 六、测试脚本

测试脚本已保存至 `numerical_audit_test.py`，待环境具备 Python 3.12 + 完整依赖后可通过以下命令执行：

```bash
cd /Users/fengzhi/Downloads/git2/analysis_v2
uv run python numerical_audit_test.py
```

测试覆盖 5 个数值场景 × 15 个函数：
- 除零（分母=0、分母≈0）
- 溢出（1e308）
- NaN/inf 传播
- 精度损失（1e-10 量级）
- 全相同输入（std=0）

---

*报告生成时间: 2026-05-29 20:03 UTC*
