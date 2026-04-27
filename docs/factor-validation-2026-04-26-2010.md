# 因子随机抽样验证报告

**执行时间**: 2026-04-26 20:10:35
**随机种子**: 42
**测试标的**: 000001

## 1. 抽样统计

- **总测试次数**: 60
- **通过次数**: 53
- **失败次数**: 7
- **通过率**: 88.3%
- **随机选择的交易日**: 2025-04-01, 2025-01-20, 2025-08-01
- **每日期选择因子数**: 20

### 1.1 错误类型分布

- **exception**: 3 次
- **type_error**: 3 次
- **value_error**: 1 次

### 1.2 严重程度分布

- **P0 (崩溃)**: 6 次
- **P1 (数值错误)**: 1 次
- **P2 (边界未处理)**: 0 次

### 1.3 按类别分布

| 类别 | 总测试数 | 通过 | 失败 | 失败率 |
|------|----------|------|------|--------|
| alpha101 | 3 | 3 | 0 | 0.0% |
| alpha191 | 3 | 3 | 0 | 0.0% |
| analyst | 3 | 3 | 0 | 0.0% |
| barra | 3 | 3 | 0 | 0.0% |
| candlestick | 3 | 3 | 0 | 0.0% |
| custom | 3 | 3 | 0 | 0.0% |
| events | 3 | 3 | 0 | 0.0% |
| financial | 3 | 2 | 1 | 33.3% |
| growth | 3 | 3 | 0 | 0.0% |
| gs_quant | 3 | 0 | 3 | 100.0% |
| industry | 3 | 3 | 0 | 0.0% |
| intraday | 3 | 3 | 0 | 0.0% |
| macro | 3 | 3 | 0 | 0.0% |
| momentum | 3 | 3 | 0 | 0.0% |
| money_flow | 3 | 3 | 0 | 0.0% |
| multi_factor | 3 | 3 | 0 | 0.0% |
| northbound | 3 | 3 | 0 | 0.0% |
| price_position | 3 | 3 | 0 | 0.0% |
| qlib | 3 | 0 | 3 | 100.0% |
| quality | 3 | 3 | 0 | 0.0% |

## 2. 失败因子详细列表

| # | 因子名称 | 类别 | 日期 | 错误类型 | 严重程度 | 详情 |
|---|----------|------|------|----------|----------|------|
| 1 | gs_sortino_ratio | gs_quant | 2025-04-01 | exception | P0 | ValueError: Length of values (0) does not match length of index (100) |
| 2 | <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>VSUMP10 | qlib | 2025-04-01 | type_error | P0 | Expected Series/DataFrame, got MagicMock |
| 3 | net_invest_cash_flow_ttm | financial | 2025-01-20 | value_error | P1 | Extreme value detected: -15476301148.0 |
| 4 | gs_omega_ratio | gs_quant | 2025-01-20 | exception | P0 | ValueError: Length of values (0) does not match length of index (100) |
| 5 | <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>HIGH10 | qlib | 2025-01-20 | type_error | P0 | Expected Series/DataFrame, got MagicMock |
| 6 | gs_volatility | gs_quant | 2025-08-01 | exception | P0 | AttributeError: __name__ |
| 7 | <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>MIN20 | qlib | 2025-08-01 | type_error | P0 | Expected Series/DataFrame, got MagicMock |

### 2.1 失败详情

**1. gs_sortino_ratio** (gs_quant) @ 2025-04-01
- **错误类型**: exception
- **严重程度**: P0
- **错误详情**: ValueError: Length of values (0) does not match length of index (100)
- **备注**: Traceback (most recent call last):
  File "/sessions/keen-ecstatic-cori/mnt/outputs/run_factor_validation.py", line 314, in run_validation
    result = factor.compute(TEST_SYMBOL, end_date=end_date, count=100)
  File "/sessions/keen-ecstatic-cori/mnt/analysis_v2/analysis_v2/factors/factory.py", line

**2. <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>VSUMP10** (qlib) @ 2025-04-01
- **错误类型**: type_error
- **严重程度**: P0
- **错误详情**: Expected Series/DataFrame, got MagicMock

**3. net_invest_cash_flow_ttm** (financial) @ 2025-01-20
- **错误类型**: value_error
- **严重程度**: P1
- **错误详情**: Extreme value detected: -15476301148.0

**4. gs_omega_ratio** (gs_quant) @ 2025-01-20
- **错误类型**: exception
- **严重程度**: P0
- **错误详情**: ValueError: Length of values (0) does not match length of index (100)
- **备注**: Traceback (most recent call last):
  File "/sessions/keen-ecstatic-cori/mnt/outputs/run_factor_validation.py", line 314, in run_validation
    result = factor.compute(TEST_SYMBOL, end_date=end_date, count=100)
  File "/sessions/keen-ecstatic-cori/mnt/analysis_v2/analysis_v2/factors/factory.py", line

**5. <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>HIGH10** (qlib) @ 2025-01-20
- **错误类型**: type_error
- **严重程度**: P0
- **错误详情**: Expected Series/DataFrame, got MagicMock

**6. gs_volatility** (gs_quant) @ 2025-08-01
- **错误类型**: exception
- **严重程度**: P0
- **错误详情**: AttributeError: __name__
- **备注**: Traceback (most recent call last):
  File "/sessions/keen-ecstatic-cori/mnt/outputs/run_factor_validation.py", line 314, in run_validation
    result = factor.compute(TEST_SYMBOL, end_date=end_date, count=100)
  File "/sessions/keen-ecstatic-cori/mnt/analysis_v2/analysis_v2/factors/factory.py", line

**7. <MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>MIN20** (qlib) @ 2025-08-01
- **错误类型**: type_error
- **严重程度**: P0
- **错误详情**: Expected Series/DataFrame, got MagicMock

## 3. 共性问题

- **高 NaN 比例**: 以下因子在部分情况下 NaN 比例超过 50%: shibor_beta, score
- **类型错误**: 共 3 次因子返回了非预期类型
- **数值异常**: 共 1 次因子返回了包含 inf 或极端值的结果

## 4. 修复建议优先级

### P0 - 立即修复

以下因子存在崩溃性错误，需要优先修复：

- **gs_sortino_ratio** (gs_quant): ValueError: Length of values (0) does not match length of index (100)
- **<MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>VSUMP10** (qlib): Expected Series/DataFrame, got MagicMock
- **gs_omega_ratio** (gs_quant): ValueError: Length of values (0) does not match length of index (100)
- **<MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>HIGH10** (qlib): Expected Series/DataFrame, got MagicMock
- **gs_volatility** (gs_quant): AttributeError: __name__
- **<MagicMock name='mock.qlib.QlibFactorExtractor.SUPPORTED_SETS.get()' id='264934718632816'>MIN20** (qlib): Expected Series/DataFrame, got MagicMock

### P1 - 尽快修复

以下因子存在数值计算错误：

- **net_invest_cash_flow_ttm** (financial): Extreme value detected: -15476301148.0

## 5. 抽样清单

| 日期 | 因子数量 | 通过 | 失败 |
|------|----------|------|------|
| 2025-04-01 | 20 | 18 | 2 |
| 2025-01-20 | 20 | 17 | 3 |
| 2025-08-01 | 20 | 18 | 2 |
