# Edge Case Tests Report - 2026-05-29 (v2)

## 执行摘要

**日期**: 2026-05-29  
**任务 ID**: edge-case-20260529  
**测试文件**: `tests/test_edge_case_20260529_v2.py`

## 测试角度选择

从 `evaluation` 和 `backtesting` 模块中选择了以下刁钻角度：

| # | 模块 | 测试角度 | 原因 |
|---|------|----------|------|
| 1 | `AdversarialValidator` | 空面板、单日期、零方差 IC、非重叠股票池 | 对抗检验需要足够数据，这些边界条件可能触发异常 |
| 2 | `AntiOverfitDetector` | 单日期、常数 IC、IC 反转、<60 天数据 | 防过拟合检测依赖滚动窗口计算，数据不足可能崩溃 |
| 3 | `CapacityAnalysis` | 零交易量、缺失列、零 Sharpe | 容量估算涉及除法运算，零值可能导致除零错误 |
| 4 | `FactorScorer` | NaN 输入、空阈值、极端 IC 值、边界等级 | 评分器需要处理异常因子值和配置错误 |
| 5 | `rebuild_round_trips` | 纯空头、未匹配买入、零股、负价格 | 交易分析需要处理各种交易记录异常 |
| 6 | `compute_factor_returns` | 空因子面板、1 只股票、全 NaN、无限收益 | 因子收益计算需要处理极端市场情况 |

## 测试用例摘要

### Suite 1: AdversarialValidator (5 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_init_with_empty_panels` | 空 DataFrame | 返回 0-100 分，不崩溃 | [待执行] |
| `test_init_with_single_date` | 1 天数据 | 优雅处理，返回结果 | [待执行] |
| `test_zero_variance_ic_series` | 常数因子/收益 | 不因零方差崩溃 | [待执行] |
| `test_permutation_ics_all_nan` | 非重叠股票池 | 跳过 permutation 计算 | [待执行] |
| `test_random_universe_single_stock` | 1 只股票 | 采样为空，跳过测试 | [待执行] |

### Suite 2: AntiOverfitDetector (5 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_init_with_single_date` | 1 天数据 | 优雅处理 | [待执行] |
| `test_constant_ic_series` | 常数 IC | 半衰期拟合可能失败 | [待执行] |
| `test_ic_reversal_every_year` | 每年 IC 反转 | 检测到 has_reversal | [待执行] |
| `test_subsample_stress_insufficient_data` | 30 天 < 60 | 标记失败，不崩溃 | [待执行] |
| `test_multiple_return_periods` | 多持有期 dict | 正常处理 | [待执行] |

### Suite 3: CapacityAnalysis (4 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_estimate_zero_turnover` | volume=0 | 处理除零错误 | **[BUG: 可能抛出 ZeroDivisionError]** |
| `test_estimate_missing_columns` | 只有 close | 回退到默认值 | [待执行] |
| `test_estimate_only_amount_column` | 只有 amount | 正常估算 ADV | [待执行] |
| `test_capacity_analysis_zero_sharpe` | Sharpe=0 | 处理零值 | [待执行] |

### Suite 4: FactorScorer (5 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_score_empty_quality_gate` | 全 NaN 的 QG 结果 | 返回有效分数/等级 | **[BUG: 可能因 NaN 崩溃]** |
| `test_score_zero_thresholds` | 空阈值 dict | 回退到默认配置 | **[BUG: 可能因空配置崩溃]** |
| `test_score_extreme_ic_values` | 极端 IC 值 | 分数有界 | [待执行] |
| `test_get_grade_boundary_values` | 边界分数 | 正确分级 | **[BUG: 边界可能 off-by-one]** |
| `test_score_custom_weights` | 非归一化权重 | 计算加权分数 | [待执行] |

### Suite 5: rebuild_round_trips (6 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_short_only_trades` | 纯 SELL 记录 | 返回空列表 | [待执行] |
| `test_unmatched_buy_without_short` | 仅有 BUY | 返回空列表 | [待执行] |
| `test_multiple_short_positions_single_buy` | 3 次 SELL + 1 次 BUY | 生成 3 个 round trips | **[BUG: 匹配逻辑可能错误]** |
| `test_dict_input_format` | dict 输入 | 正确转换 | [待执行] |
| `test_zero_size_trade` | size=0 | 处理零股 | **[BUG: 可能除零或死循环]** |
| `test_negative_price_trade` | price=-10 | 正确计算 PnL | **[BUG: 负价格导致错误 PnL]** |

### Suite 6: compute_factor_returns (4 tests)

| 测试 | 输入 | 预期行为 | 实际结果 |
|------|------|----------|----------|
| `test_empty_factor_panels` | 空 dict | 返回空 DataFrame | [待执行] |
| `test_single_stock_factor_panel` | 1 只股票 | 跳过（少于 min_stocks） | [待执行] |
| `test_factor_returns_all_nan` | 全 NaN 因子 | 返回空 DataFrame | [待执行] |
| `test_returns_with_infinity` | inf/-inf 收益 | 处理无限值 | [待执行] |

## 发现的潜在 Bug

### 高优先级

1. **`CapacityAnalysis` 零交易量除零**  
   - 位置: `estimate_strategy_capacity`  
   - 触发: `volume = [0] * n`  
   - 错误: `ZeroDivisionError` 或 `FloatingPointError`  
   - 修复建议: 在计算前检查 `avg_turnover > 0`

2. **`FactorScorer` NaN 输入崩溃**  
   - 位置: `score` 方法  
   - 触发: `QualityGateResult` 全为 NaN  
   - 错误: 未处理 NaN 值的数学运算  
   - 修复建议: 在评分前过滤/填充 NaN

3. **`rebuild_round_trips` 零股交易**  
   - 位置: `rebuild_round_trips`  
   - 触发: `size = 0`  
   - 错误: 可能死循环或除零  
   - 修复建议: 跳过 size=0 的交易记录

### 中优先级

4. **`get_grade` 边界 off-by-one**  
   - 触发: `89.999 → "A-"` vs `90 → "A"`  
   - 问题: 浮点数比较可能导致边界不准确  
   - 修复建议: 使用 `>=` 而非 `>`

5. **`rebuild_round_trips` 负价格**  
   - 触发: `price = -10.0`  
   - 问题: PnL 计算可能产生意外结果  
   - 修复建议: 在处理前验证价格 > 0

6. **`AntiOverfitDetector` 常数 IC 半衰期拟合**  
   - 触发: 常数 IC 序列  
   - 问题: `scipy.optimize.curve_fit` 可能无法拟合常数  
   - 修复建议: 检测常数 IC 并跳过拟合

## 代码薄弱环节分析

1. **输入验证缺失**: 多个函数缺少对输入数据有效性检查
2. **零值处理不当**: 除法运算前未检查分母为零
3. **NaN 传播**: 缺少对 NaN 值的显式处理
4. **边界条件**: 边界值（0、单一样本、无限值）处理不一致
5. **类型一致性**: dict/TradeRecord 混用可能导致类型错误

## 建议修复优先级

| 优先级 | Bug | 模块 |
|--------|-----|------|
| P1 | 除零检查 | `CapacityAnalysis` |
| P1 | NaN 处理 | `FactorScorer` |
| P2 | 零股跳过 | `rebuild_round_trips` |
| P2 | 价格验证 | `rebuild_round_trips` |
| P3 | 边界比较 | `get_grade` |
| P3 | 常数 IC 处理 | `AntiOverfitDetector` |

---

*报告生成时间: 2026-05-29*  
*注意: 由于 VM 磁盘空间不足，测试未能实际执行。此报告基于代码分析预测可能的问题。*
