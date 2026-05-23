# 刁钻角度测试用例报告

**日期**: 2026-05-23 00:06  
**测试文件**: `tests/test_edge_case_calendar_rsrs_20260523.py`  
**测试数量**: 16 个测试用例

---

## 测试角度选择

本次测试从以下角度池中选择：

| 角度 | 选择原因 |
|------|----------|
| **日历信号跨年边界** | 12月31日/1月1日、闰年2月29日是量化系统的隐含陷阱，容易触发日期计算错误 |
| **RSRS信号平坦价格** | 当 high=low 时斜率无定义，是技术分析的经典边界情况 |
| **回测指标极端值** | 极端夏普/零波动可能导致数值溢出或精度丢失 |

---

## 测试结果摘要

| 测试类别 | 总数 | 通过 | 失败 | 跳过 |
|----------|------|------|------|------|
| 日历信号边界 | 5 | 5 | 0 | 0 |
| RSRS信号边界 | 4 | 3 | 1 | 0 |
| 回测指标边界 | 7 | 0 | 0 | 7 |

---

## 详细结果

### 1. 日历信号跨年边界测试 (5/5 通过)

| 测试用例 | 状态 | 说明 |
|----------|------|------|
| `test_seasonal_signal_on_dec_31_boundary` | ✅ PASS | 12月31日季节性信号正常处理 |
| `test_seasonal_signal_on_feb_29_leap_year` | ✅ PASS | 闰年2月29日未触发 date.replace bug |
| `test_seasonal_signal_on_jan_1_boundary` | ✅ PASS | 1月1日正常处理 |
| `test_pre_holiday_signal_year_boundary` | ✅ PASS | 节前信号年末边界正常 |
| `test_weekday_effect_dec_31_monday` | ✅ PASS | 周效应12月31日正常 |

**结论**: `SeasonalPatternSignal` 的 `replace(year=...)` 在当前测试场景下未发现问题，可能是因为代码中的 `try/except ValueError` 正确处理了边界情况。

---

### 2. RSRS信号边界测试 (3/4 通过)

| 测试用例 | 状态 | 说明 |
|----------|------|------|
| `test_rsrs_flat_price_slope_zero` | ❌ FAIL | **发现 BUG** |
| `test_rsrs_perfect_correlation` | ✅ PASS | 完美线性关系正常处理 |
| `test_rsrs_negative_slope` | ✅ PASS | 负斜率数据正常处理 |
| `test_rsrs_window_exceeds_data` | ✅ PASS | 窗口超过数据长度正常处理 |

#### BUG-RSRS-1: 平坦价格数据导致 linregress 崩溃

**错误信息**:
```
ValueError: Cannot calculate a linear regression if all x values are identical
```

**触发条件**:
- 当股票价格完全平坦（所有 high=low=close）
- 例如：期货合约到期日、ETF 套利期间、股票停牌但模拟数据

**错误位置**:
```
analysis_v2/signals/rsrs.py:80: in detect
    slope, intercept, r_value, p_value, std_err = stats.linregress(
```

**根因分析**:
RSRS 信号使用 `scipy.stats.linregress` 对 high 和 low 进行线性回归。当 high 序列中所有值相同时，linregress 会抛出 ValueError。

**建议修复方案**:
```python
# 在 linregress 前添加检查
if np.std(high_window) < 1e-10 or np.std(low_window) < 1e-10:
    betas.append(np.nan)
    rsquared.append(0.0)
    continue
```

---

### 3. 回测指标极端值测试 (7 skipped)

| 测试用例 | 状态 | 说明 |
|----------|------|------|
| `test_extreme_sharpe_precision` | ⏭ SKIP | 模块导入失败 |
| `test_negative_sharpe_calculation` | ⏭ SKIP | 模块导入失败 |
| `test_zero_volatility_sharpe` | ⏭ SKIP | 模块导入失败 |
| `test_single_return_metrics` | ⏭ SKIP | 模块导入失败 |
| `test_empty_returns_metrics` | ⏭ SKIP | 模块导入失败 |
| `test_calmar_division_by_zero` | ⏭ SKIP | 模块导入失败 |
| `test_sortino_zero_downside` | ⏭ SKIP | 模块导入失败 |

**跳过原因**:
`ModuleNotFoundError: No module named 'statsmodels'`

这是测试环境的依赖问题，而非被测代码的问题。metrics 模块依赖 `analysis_v2.backtesting.attribution`，后者需要 statsmodels。

**环境问题**: 测试环境的 Python 版本和依赖与项目不匹配（项目使用 uv 管理的虚拟环境）。

---

## 发现的 BUG 汇总

| BUG ID | 模块 | 描述 | 严重性 |
|--------|------|------|--------|
| BUG-RSRS-1 | signals/rsrs.py | 平坦价格数据导致 linregress 抛出 ValueError | 中 |

---

## 代码薄弱环节分析

### 1. RSRS 信号的数值稳定性问题

**问题**: 缺乏对输入数据质量的检查

**影响**: 
- 股票停牌期间（价格不变）
- 期货合约到期（价格收敛）
- 数据错误（重复值未清理）

**建议**:
1. 在计算前检查 high/low 的方差
2. 添加数值稳定性保护
3. 当数据异常时返回空结果而不是崩溃

### 2. 依赖管理问题

**问题**: 间接依赖导致测试环境复杂化

**影响**:
- `backtesting/__init__.py` 导入 `attribution.py`
- `attribution.py` 依赖 `statsmodels`
- 测试无法在精简环境中运行

**建议**:
- 使用懒加载避免循环导入
- 或者使用 pytest fixture 提供模拟对象

---

## 测试覆盖率分析

| 模块 | 已有测试覆盖 | 本次新增测试 | 覆盖缺口 |
|------|-------------|-------------|----------|
| signals/calendar | 部分覆盖 | 5 | 季节性信号边界 |
| signals/rsrs | 部分覆盖 | 4 | 平坦价格边界 |
| backtesting/metrics | 部分覆盖 | 7 (skipped) | 极端值精度 |

---

## 结论

本次刁钻角度测试成功发现了 **1 个真实 BUG**：

**BUG-RSRS-1**: RSRS 信号在平坦价格数据时崩溃，需要添加输入数据验证。

日历信号的跨年边界处理良好，未发现问题。回测指标测试因环境依赖问题跳过，需要在完整环境中验证。
