# 数值稳定性与精度审计报告

**审计时间**: 2026-05-01 19:03
**审计范围**: 因子计算中的数值不稳定、精度丢失、除零、溢出等问题

---

## 审计汇总

| 指标 | 数值 |
|------|------|
| 总测试数 | 84 |
| 通过 | 30 |
| 失败 | 54 |
| 高严重性 | 2 |
| 中严重性 | 1 |
| 低严重性 | 82 |

---

## 审计的因子列表

- `safe_divide` - 安全除法工具函数
- `rsi` - 相对强弱指标
- `atr` - 平均真实波幅
- `cci`, `kdj`, `wr`, `mfi` - 随机/超买超卖指标
- `bias` - 乖离率
- `roc` - 变动率指标
- `volatility` - 历史波动率
- `volatility_20/60/120/250` - 滚动波动率因子
- `parkinson_vol_20`, `garman_klass_vol_20` - 高阶波动率
- `downside_risk` - 下行风险
- `var_95_20` - 95%在险价值
- `macd` - 移动平均收敛散度

---

## 发现的数值问题

### 1. ROC 因子溢出问题 [HIGH]

**触发条件**: 输入包含负溢出值(-1e308)或Inf值时

**问题代码**:
```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    return (close - close.shift(window)) / close.shift(window) * 100
```

**修复建议**:
```python
def roc(close: pd.Series, window: int = 12) -> pd.Series:
    denominator = close.shift(window).replace([0, np.inf, -np.inf], np.nan)
    result = (close - denominator) / denominator * 100
    return result.replace([np.inf, -np.inf], np.nan)
```

---

### 2. Volatility 因子溢出问题 [HIGH]

**触发条件**: 输入包含负溢出值(-1e308)

**问题代码**:
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

**修复建议**:
```python
def volatility(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    returns = close.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol
```

---

### 3. safe_divide 极小除数问题 [MEDIUM]

**触发条件**: 除数极小(1e-15)时可能产生精度问题

**问题代码**:
```python
def safe_divide(a, b, fill_value=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = result.where(np.isfinite(result), fill_value)
    return result
```

**修复建议**:
```python
def safe_divide(a, b, fill_value=np.nan):
    b_safe = np.where(np.abs(b) < 1e-10, 1e-10, b)
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b_safe
        result = np.where(np.isfinite(result), result, fill_value)
    return result
```

---

### 4. Parkinson/Garman-Klass 零价问题 [MEDIUM]

**触发条件**: 当 high/low/close 为全零时产生大量NaN

**说明**: `volatility_extended.py` 中在价格为全零时safe_divide产生零值，log(0)产生-inf

**修复建议**: 在计算前添加零值检测和替换

---

### 5. RSI 零波动填充问题 [LOW]

**文档参考**: `docs/data_integrity_calculation_correctness.md`

**问题**: RSI在零波动（全零价格）时静默填充为100，语义不正确（零波动≠超买）

---

## 修复建议汇总

### 紧急修复 (HIGH)
1. **ROC因子**: 添加溢出值保护
2. **Volatility因子**: pct_change后添加replace([np.inf, -np.inf], np.nan)

### 建议优化 (MEDIUM)
1. **safe_divide**: 添加极小除数阈值保护
2. **Parkinson/Garman-Klass**: 添加零值检测保护

### 代码规范
1. 所有除法计算使用 `np.errstate(divide='ignore', invalid='ignore')`
2. 数值运算后清理inf和-inf值
3. 使用 `np.isclose()` 而非 `==` 进行浮点比较

