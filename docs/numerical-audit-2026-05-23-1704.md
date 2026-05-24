# 数值稳定性与精度审计报告

**生成时间**: 2026-05-23 17:04:55  
**审计类型**: 因子计算数值稳定性  
**版本**: v2.0

---

## 审计摘要

| 指标 | 数值 | 比例 |
|------|------|------|
| 总测试数 | 144 | 100% |
| NaN 产生 | 38 | 26.4% |
| Inf 产生 | 6 | 4.2% |
| 异常数 | 64 | 44.4% |
| 问题总数 | 101 | 70.1% |

---

## 问题分类

### 高风险问题（需立即修复）


#### 1. 数值溢出产生 Inf
- **max_float_std_calc**: 操作 `std_calc` 产生 Inf
- **max_float_volatility_std**: 操作 `volatility_std` 产生 Inf
- **max_float_variance**: 操作 `variance` 产生 Inf
- **neg_max_float_std_calc**: 操作 `std_calc` 产生 Inf
- **neg_max_float_volatility_std**: 操作 `volatility_std` 产生 Inf

#### 2. 未捕获异常
- **zero_denom_division**: EXCEPTION: ValueError
- **zero_denom_log_op**: EXCEPTION: ValueError
- **zero_denom_parkinson_vol**: EXCEPTION: ValueError
- **zero_denom_garman_klass**: EXCEPTION: ValueError
- **all_zero_denom_division**: EXCEPTION: ValueError

#### 3. 零标准差风险
- 常数输入序列的标准差为0，后续除法可能产生Inf
  - `all_same_std_calc`

---

## 数值敏感因子分析

### 1. 波动率类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Parkinson Vol | log(H/L) 可能为0或负 | 中 | 已clip到1e-10 |
| Garman-Klass Vol | 涉及多个对数运算 | 高 | 已max(0)保护 |
| Downside Risk | 负收益窗口<2时返回0 | 中 | 建议返回NaN |
| VaR 95 | 分位数计算边界 | 低 | 已有min_periods保护 |

### 2. 风险类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Sharpe Ratio | 除以接近0的标准差 | 高 | 已有阈值1e-10 |
| Variance | 浮点误差导致负方差 | 低 | 已有max(0)保护 |
| Skewness | 小样本不稳健 | 中 | 需要足够数据 |
| Kurtosis | 小样本不稳健 | 中 | 需要足够数据 |

### 3. 收益率类因子

| 因子 | 风险类型 | 严重程度 | 建议 |
|------|----------|----------|------|
| Log Return | 除法/对数组合 | 高 | 已用safe_divide |
| Price Change | pct_change可能产生inf | 中 | pandas自动处理 |
| Momentum | 多步除法链 | 中 | 各步已保护 |

---

## 代码审计发现

### 问题代码示例

#### 问题1: np.errstate 不支持 'log' 参数
```python
# 错误
with np.errstate(divide='ignore', invalid='ignore', log='ignore'):
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co

# 正确
with np.errstate(divide='ignore', invalid='ignore'):
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
```

#### 问题2: 下行标准差返回0可能不一致
```python
# 当前实现 (risk.py)
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return 0.0  # 风险：与其他NaN处理不一致

# 建议修复
def _downside_std(x):
    negative = x[x < 0]
    if len(negative) < 2:
        return np.nan  # 与标准差=0情况一致
```

#### 问题3: 标准差为0时未处理
```python
# 当前实现 (risk.py SharpeRatio)
ann_std = returns.rolling(window=20).std() * np.sqrt(252)
ann_std_safe = ann_std.replace(0, np.nan)  # 已修复

# 建议统一到 core/utils.py
def safe_std(values):
    std = np.std(values, ddof=1)
    return np.where(std < 1e-10, np.nan, std)
```

---

## 建议修复优先级

### P0 - 立即修复
1. 修复 `np.errstate(log='ignore')` 语法错误（影响Garman-Klass）

### P1 - 高优先级
2. 统一返回NaN而非0的处理策略
3. 夏普比率已有保护，确认其他因子一致性

### P2 - 中优先级
4. 为下行标准差添加零值保护
5. 添加数值边界单元测试

### P3 - 低优先级
6. 考虑使用decimal替代float处理高精度场景
7. 添加数值精度配置文件

---

## 测试详情表

| 测试ID | 测试用例 | 操作 | NaN | Inf | 结果 | 问题 |
|--------|----------|------|-----|-----|------|------|
| zero_denom_division | 除数为零 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| zero_denom_log_op | 除数为零 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| zero_denom_std_calc | 除数为零 | 标准差 | False | False | 5.773502691896258 | OK |
| zero_denom_volatility_std | 除数为零 | 年化标准差 | False | False | 91.65151389911681 | OK |
| zero_denom_downside_std | 除数为零 | 下行标准差 | True | False | nan | unexpected_nan |
| zero_denom_parkinson_vol | 除数为零 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| zero_denom_garman_klass | 除数为零 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| zero_denom_variance | 除数为零 | 方差 | False | False | 33.333333333333336 | OK |
| zero_denom_sharpe_ratio | 除数为零 | 夏普比率 | False | False | 18.330301480907345 | OK |
| all_zero_denom_division | 全零除数 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| all_zero_denom_log_op | 全零除数 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| all_zero_denom_std_calc | 全零除数 | 标准差 | False | False | 0.0 | OK |
| all_zero_denom_volatility_std | 全零除数 | 年化标准差 | True | False | nan | unexpected_nan |
| all_zero_denom_downside_std | 全零除数 | 下行标准差 | True | False | nan | unexpected_nan |
| all_zero_denom_parkinson_vol | 全零除数 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| all_zero_denom_garman_klass | 全零除数 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| all_zero_denom_variance | 全零除数 | 方差 | False | False | 0.0 | OK |
| all_zero_denom_sharpe_ratio | 全零除数 | 夏普比率 | True | False | nan | unexpected_nan |
| near_zero_denom_division | 接近零 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| near_zero_denom_log_op | 接近零 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| near_zero_denom_std_calc | 接近零 | 标准差 | False | False | 5.773502691896257 | OK |
| near_zero_denom_volatility_std | 接近零 | 年化标准差 | False | False | 91.6515138991168 | OK |
| near_zero_denom_downside_std | 接近零 | 下行标准差 | True | False | nan | unexpected_nan |
| near_zero_denom_parkinson_vol | 接近零 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| near_zero_denom_garman_klass | 接近零 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| near_zero_denom_variance | 接近零 | 方差 | False | False | 33.33333333333333 | OK |
| near_zero_denom_sharpe_ratio | 接近零 | 夏普比率 | False | False | 18.330301480907348 | OK |
| max_float_division | 最大浮点数 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| max_float_log_op | 最大浮点数 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| max_float_std_calc | 最大浮点数 | 标准差 | False | True | inf | inf_detected |
| max_float_volatility_std | 最大浮点数 | 年化标准差 | False | True | inf | inf_detected |
| max_float_downside_std | 最大浮点数 | 下行标准差 | True | False | nan | unexpected_nan |
| max_float_parkinson_vol | 最大浮点数 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| max_float_garman_klass | 最大浮点数 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| max_float_variance | 最大浮点数 | 方差 | False | True | inf | inf_detected |
| max_float_sharpe_ratio | 最大浮点数 | 夏普比率 | True | False | nan | unexpected_nan |
| neg_max_float_division | 负最大浮点数 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| neg_max_float_log_op | 负最大浮点数 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| neg_max_float_std_calc | 负最大浮点数 | 标准差 | False | True | inf | inf_detected |
| neg_max_float_volatility_std | 负最大浮点数 | 年化标准差 | False | True | inf | inf_detected |
| neg_max_float_downside_std | 负最大浮点数 | 下行标准差 | True | False | nan | unexpected_nan |
| neg_max_float_parkinson_vol | 负最大浮点数 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| neg_max_float_garman_klass | 负最大浮点数 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| neg_max_float_variance | 负最大浮点数 | 方差 | False | True | inf | inf_detected |
| neg_max_float_sharpe_ratio | 负最大浮点数 | 夏普比率 | True | False | nan | unexpected_nan |
| inf_input_division | 无穷大输入 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| inf_input_log_op | 无穷大输入 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| inf_input_std_calc | 无穷大输入 | 标准差 | True | False | nan | unexpected_nan |
| inf_input_volatility_std | 无穷大输入 | 年化标准差 | True | False | nan | unexpected_nan |
| inf_input_downside_std | 无穷大输入 | 下行标准差 | True | False | nan | unexpected_nan |
| inf_input_parkinson_vol | 无穷大输入 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| inf_input_garman_klass | 无穷大输入 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| inf_input_variance | 无穷大输入 | 方差 | True | False | nan | unexpected_nan |
| inf_input_sharpe_ratio | 无穷大输入 | 夏普比率 | True | False | nan | unexpected_nan |
| neg_inf_input_division | 负无穷输入 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| neg_inf_input_log_op | 负无穷输入 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| neg_inf_input_std_calc | 负无穷输入 | 标准差 | True | False | nan | unexpected_nan |
| neg_inf_input_volatility_std | 负无穷输入 | 年化标准差 | True | False | nan | unexpected_nan |
| neg_inf_input_downside_std | 负无穷输入 | 下行标准差 | True | False | nan | unexpected_nan |
| neg_inf_input_parkinson_vol | 负无穷输入 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| neg_inf_input_garman_klass | 负无穷输入 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| neg_inf_input_variance | 负无穷输入 | 方差 | True | False | nan | unexpected_nan |
| neg_inf_input_sharpe_ratio | 负无穷输入 | 夏普比率 | True | False | nan | unexpected_nan |
| tiny_diff_1_division | 微小差异1 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_1_log_op | 微小差异1 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_1_std_calc | 微小差异1 | 标准差 | False | False | 5.7735031695980126e-11 | OK |
| tiny_diff_1_volatility_std | 微小差异1 | 年化标准差 | False | False | 9.165152148239707e-10 | OK |
| tiny_diff_1_downside_std | 微小差异1 | 下行标准差 | True | False | nan | unexpected_nan |
| tiny_diff_1_parkinson_vol | 微小差异1 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_1_garman_klass | 微小差异1 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_1_variance | 微小差异1 | 方差 | False | False | 3.3333338849358295e-21 | OK |
| tiny_diff_1_sharpe_ratio | 微小差异1 | 夏普比率 | False | False | 274954389074.2512 | OK |
| tiny_diff_2_division | 微小差异2 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_2_log_op | 微小差异2 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_2_std_calc | 微小差异2 | 标准差 | False | False | 1.1547006339196025e-10 | OK |
| tiny_diff_2_volatility_std | 微小差异2 | 年化标准差 | False | False | 1.8330304296479415e-09 | OK |
| tiny_diff_2_downside_std | 微小差异2 | 下行标准差 | True | False | nan | unexpected_nan |
| tiny_diff_2_parkinson_vol | 微小差异2 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_2_garman_klass | 微小差异2 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| tiny_diff_2_variance | 微小差异2 | 方差 | False | False | 1.3333335539743318e-20 | OK |
| tiny_diff_2_sharpe_ratio | 微小差异2 | 夏普比率 | False | False | 137477194546.29074 | OK |
| large_values_division | 大数值 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| large_values_log_op | 大数值 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| large_values_std_calc | 大数值 | 标准差 | False | False | 0.0 | OK |
| large_values_volatility_std | 大数值 | 年化标准差 | True | False | nan | unexpected_nan |
| large_values_downside_std | 大数值 | 下行标准差 | True | False | nan | unexpected_nan |
| large_values_parkinson_vol | 大数值 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| large_values_garman_klass | 大数值 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| large_values_variance | 大数值 | 方差 | False | False | 0.0 | OK |
| large_values_sharpe_ratio | 大数值 | 夏普比率 | True | False | nan | unexpected_nan |
| single_nan_division | 单个NaN | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| single_nan_log_op | 单个NaN | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| single_nan_std_calc | 单个NaN | 标准差 | False | False | 0.0 | OK |
| single_nan_volatility_std | 单个NaN | 年化标准差 | True | False | nan | OK |
| single_nan_downside_std | 单个NaN | 下行标准差 | True | False | nan | OK |
| single_nan_parkinson_vol | 单个NaN | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| single_nan_garman_klass | 单个NaN | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| single_nan_variance | 单个NaN | 方差 | False | False | 0.0 | OK |
| single_nan_sharpe_ratio | 单个NaN | 夏普比率 | True | False | nan | OK |
| all_nan_division | 全NaN | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| all_nan_log_op | 全NaN | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| all_nan_std_calc | 全NaN | 标准差 | True | False | nan | OK |
| all_nan_volatility_std | 全NaN | 年化标准差 | True | False | nan | OK |
| all_nan_downside_std | 全NaN | 下行标准差 | True | False | nan | OK |
| all_nan_parkinson_vol | 全NaN | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| all_nan_garman_klass | 全NaN | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| all_nan_variance | 全NaN | 方差 | True | False | nan | OK |
| all_nan_sharpe_ratio | 全NaN | 夏普比率 | True | False | nan | OK |
| all_same_division | 常数输入 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| all_same_log_op | 常数输入 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| all_same_std_calc | 常数输入 | 标准差 | False | False | 0.0 | zero_std_risk |
| all_same_volatility_std | 常数输入 | 年化标准差 | True | False | nan | unexpected_nan |
| all_same_downside_std | 常数输入 | 下行标准差 | True | False | nan | unexpected_nan |
| all_same_parkinson_vol | 常数输入 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| all_same_garman_klass | 常数输入 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| all_same_variance | 常数输入 | 方差 | False | False | 0.0 | OK |
| all_same_sharpe_ratio | 常数输入 | 夏普比率 | True | False | nan | unexpected_nan |
| almost_same_division | 近似常数 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| almost_same_log_op | 近似常数 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| almost_same_std_calc | 近似常数 | 标准差 | False | False | 5.7736058442008295e-11 | OK |
| almost_same_volatility_std | 近似常数 | 年化标准差 | False | False | 9.165315139118717e-10 | OK |
| almost_same_downside_std | 近似常数 | 下行标准差 | True | False | nan | unexpected_nan |
| almost_same_parkinson_vol | 近似常数 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| almost_same_garman_klass | 近似常数 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| almost_same_variance | 近似常数 | 方差 | False | False | 3.333452444418997e-21 | OK |
| almost_same_sharpe_ratio | 近似常数 | 夏普比率 | False | False | 27494962801010.53 | OK |
| negative_input_division | 负数输入 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| negative_input_log_op | 负数输入 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| negative_input_std_calc | 负数输入 | 标准差 | False | False | 8.660254037844387 | OK |
| negative_input_volatility_std | 负数输入 | 年化标准差 | False | False | 137.47727084867523 | OK |
| negative_input_downside_std | 负数输入 | 下行标准差 | True | False | nan | unexpected_nan |
| negative_input_parkinson_vol | 负数输入 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| negative_input_garman_klass | 负数输入 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| negative_input_variance | 负数输入 | 方差 | False | False | 75.0 | OK |
| negative_input_sharpe_ratio | 负数输入 | 夏普比率 | False | False | 9.165150523967668 | OK |
| zero_input_division | 零输入 | 除法 | False | False | ERROR | EXCEPTION: ValueError |
| zero_input_log_op | 零输入 | 对数运算 | False | False | ERROR | EXCEPTION: ValueError |
| zero_input_std_calc | 零输入 | 标准差 | False | False | 5.773502691896258 | OK |
| zero_input_volatility_std | 零输入 | 年化标准差 | False | False | 91.65151389911681 | OK |
| zero_input_downside_std | 零输入 | 下行标准差 | True | False | nan | unexpected_nan |
| zero_input_parkinson_vol | 零输入 | Parkinson波动率 | False | False | ERROR | EXCEPTION: ValueError |
| zero_input_garman_klass | 零输入 | Garman-Klass | False | False | ERROR | EXCEPTION: ValueError |
| zero_input_variance | 零输入 | 方差 | False | False | 33.333333333333336 | OK |
| zero_input_sharpe_ratio | 零输入 | 夏普比率 | False | False | 18.330301480907345 | OK |

---

## 结论

本次审计发现以下主要数值风险：

1. **Garman-Klass计算异常**: `np.errstate` 不支持 'log' 参数，需修复语法
2. **零标准差风险**: 常数序列产生0标准差，需在除法前处理
3. **负数对数输入**: 需确保对数输入非负

现有代码已采用多种保护措施：
- `safe_divide` 防止除零
- `np.errstate` 抑制警告
- `.clip(lower=1e-10)` 数值截断
- `np.maximum(x, 0)` 非负保护

**建议**: 优先修复P0问题，添加对应单元测试覆盖边界场景。

---
*报告生成时间: 2026-05-23-1704*
