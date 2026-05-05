
# 数值稳定性与精度审计报告

**审计时间**: 2026-05-03 17:00:00

## 审计因子列表

1. `safe_divide` - 安全除法工具函数
2. `parkinson_vol_20` - Parkinson波动率
3. `garman_klass_vol_20` - Garman-Klass波动率
4. `volatility_*` - 标准差波动率（20日等）
5. `atr_norm` - ATR标准化因子
6. `downside_risk` - 下行风险因子

## 代码审查结果

### 1. safe_divide 函数 (analysis_v2/core/utils.py)
**状态**: ✅ 良好

- 正确处理除零情况，使用 `near_zero_threshold`（1e-12）判断接近零的值
- 使用 `np.errstate(divide="ignore", invalid="ignore")` 抑制数值警告
- 支持 pd.Series、np.ndarray 和标量的组合
- 返回 NaN 作为默认填充值，行为合理

### 2. Parkinson 波动率 (analysis_v2/factors/volatility_extended.py)
**状态**: ✅ 良好

```python
hl_ratio = safe_divide(df['high'], df['low']).clip(lower=1e-10)
log_hl = np.log(hl_ratio) ** 2
result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(252)
```

- 使用 `safe_divide` 进行除法
- 使用 `clip(lower=1e-10)` 确保对数输入为正数
- 未发现数值问题

### 3. Garman-Klass 波动率 (analysis_v2/factors/volatility_extended.py)
**状态**: ✅ 良好

```python
hl_ratio = safe_divide(df['high'], df['low']).clip(lower=1e-10)
co_ratio = safe_divide(df['close'], df['open']).clip(lower=1e-10)
log_hl = np.log(hl_ratio) ** 2
log_co = np.log(co_ratio) ** 2
gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
gk_mean = gk.rolling(window=20).mean()
gk_mean = np.maximum(gk_mean, 0)  # 关键：确保非负
result = np.sqrt(gk_mean) * np.sqrt(252)
```

- 使用 `safe_divide` 和 `clip` 处理输入
- 使用 `np.maximum(gk_mean, 0)` 防止出现负数平方根
- 数值稳定性良好

### 4. 标准差波动率 (analysis_v2/factors/volatility_extended.py)
**状态**: ✅ 良好

```python
returns = df['close'].pct_change(fill_method=None)
returns = returns.clip(-10, 10)  # 限制极端值
result = returns.rolling(window=20).std() * np.sqrt(252)
```

- 使用 `clip(-10, 10)` 限制极端收益率
- pandas  rolling std 内部已处理数值稳定性
- 未发现问题

### 5. ATR 标准化因子 (analysis_v2/factors/volatility_extended.py)
**状态**: ✅ 良好

```python
atr_val = atr(df['high'], df['low'], df['close'], 14)
result = safe_divide(atr_val, df['close']).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
```

- 使用 `safe_divide` 进行除法
- 结果限制在 [0, 1] 范围内
- 显式替换 inf 为 NaN

### 6. 下行风险因子 (analysis_v2/factors/volatility_extended.py)
**状态**: ✅ 良好

```python
returns = safe_divide(df['close'], df['close'].shift(1))
returns = np.where(returns > 0, np.log(returns), np.nan)  # 只处理正收益比
returns = pd.Series(returns, index=df.index)

def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0  # 样本不足时返回 0
    return negative.std()

result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(252)
```

- 使用 `safe_divide` 和对数计算
- `_downside_std` 函数处理样本不足情况
- 数值稳定性良好

## 发现的问题

未发现明显的数值稳定性问题。

## 建议

1. **继续使用 `safe_divide`**: 所有除法运算都应继续使用该工具函数
2. **对数运算保护**: 保持使用 `clip(lower=1e-10)` 或类似方式保护对数输入
3. **`np.errstate`**: 在涉及复杂数值运算时，考虑使用 `np.errstate` 上下文管理器
4. **极端值处理**: 继续使用 `clip` 限制极端值（如收益率限制在 [-10, 10]）
5. **平方根保护**: 保持使用 `np.maximum(x, 0)` 确保平方根输入非负

