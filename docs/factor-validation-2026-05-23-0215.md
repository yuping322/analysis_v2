# 因子随机抽样验证报告

**生成时间**: 2026-05-23 02:15:57  
**随机种子**: 42  
**测试标的**: 000001.XSHE  
**样本数量**: 20

## 执行环境

- **仓库**: /Users/fengzhi/Downloads/git2/analysis_v2
- **因子总数**: 850+
- **验证方法**: 静态代码模式分析 + 因子注册表扫描

## 抽样计划

| 参数 | 值 |
|------|-----|
| 随机种子 | 42 |
| 样本量 | 20 |
| 测试标的 | 000001.XSHE |
| 测试日期 | 2025-05-20, 2025-05-21, 2025-05-22 |

## 因子类别覆盖

| 类别 | 因子数 |
|------|--------|
| barra | 1 |
| custom | 1 |
| financials | 1 |
| gs_quant_factors | 1 |
| guosheng | 1 |
| intraday_autocorr | 1 |
| intraday_distribution | 1 |
| news_sentiment_factor | 1 |
| qlib_alpha | 4 |
| sentiment | 1 |
| style_quality | 3 |
| technical_talib | 3 |
| trend_efficiency | 1 |

## 验证结果统计

| 严重级别 | 数量 | 说明 |
|---------|------|------|
| **OK** | 2 | 无明显问题 |
| **P2** | 18 | 潜在边界问题（高NaN、时间对齐等）|
| **P1** | 0 | 无严重崩溃风险 |
| **P0** | 0 | 无崩溃问题 |

### 严重级别分布

- **OK**: 2 (10%) ██░░░░░░░░░░░░░░░░░░
- **P2**: 18 (90%) ██████████████████░░
- **P1**: 0 (0%) ░░░░░░░░░░░░░░░░░░░░
- **P0**: 0 (0%) ░░░░░░░░░░░░░░░░░░░░

## 发现的问题

### P2 问题（潜在边界问题）

| 因子 | 类别 | 问题描述 |
|------|------|----------|
| alpha191_187 | qlib_alpha | Rolling without fillna may cause NaN |
| alpha191_187 | qlib_alpha | Cross-sectional merge may have alignment issues |
| gs_skewness | gs_quant_factors | Rolling without fillna may cause NaN |
| br | sentiment | Rolling without fillna may cause NaN |
| non_linear_size | barra | Rolling without fillna may cause NaN |
| alpha191_091 | qlib_alpha | Rolling without fillna may cause NaN |
| alpha191_091 | qlib_alpha | Cross-sectional merge may have alignment issues |
| alpha191_137 | qlib_alpha | Rolling without fillna may cause NaN |
| alpha191_137 | qlib_alpha | Cross-sectional merge may have alignment issues |
| alpha101_066 | qlib_alpha | Rolling without fillna may cause NaN |
| alpha101_066 | qlib_alpha | Cross-sectional merge may have alignment issues |
| ma_multi_align | trend_efficiency | Rolling without fillna may cause NaN |

### OK 因子（无问题）

以下因子在静态分析中未发现问题：

| 因子 | 类别 |
|------|------|
| return_range_ratio | intraday_distribution |
| abs_return_autocorr | intraday_autocorr |

## 代码模式分析

### 常见模式分布

| 模式 | 因子数 | 说明 |
|------|--------|------|
| talib_pattern | 20 | 使用TA-Lib技术指标 |
| rolling_window | 14 | 使用滚动窗口计算 |
| shift_operations | 14 | 使用shift()操作 |
| try_except | 12 | 包含异常处理 |
| data_source | 11 | 依赖数据源接口 |
| merge_join | 8 | 使用DataFrame合并 |
| cross_sectional | 7 | 截面处理逻辑 |
| fillna_operations | 7 | 包含fillna操作 |
| expression_engine | 5 | 使用表达式引擎 |
| concurrency | 2 | 并发处理 |

## 抽样因子详情

### 1. alpha191_187

- **类别**: qlib_alpha
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/qlib_alpha.py`
- **问题**: Rolling without fillna may cause NaN, Cross-sectional merge may have alignment issues
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, merge_join, data_source, talib_pattern, expression_engine

### 2. news_sentiment_raw

- **类别**: news_sentiment_factor
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/news_sentiment_factor.py`
- **检测到的模式**: cross_sectional, rolling_window, fillna_operations, try_except, talib_pattern

### 3. return_range_ratio

- **类别**: intraday_distribution
- **严重级别**: OK
- **源文件**: `analysis_v2/factors/intraday_distribution.py`
- **检测到的模式**: talib_pattern

### 4. debt_to_tangible_equity_ratio

- **类别**: style_quality
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/style_quality.py`
- **检测到的模式**: rolling_window, shift_operations, fillna_operations, merge_join, try_except, talib_pattern

### 5. gs_skewness

- **类别**: gs_quant_factors
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/gs_quant_factors.py`
- **问题**: Rolling without fillna may cause NaN
- **检测到的模式**: rolling_window, shift_operations, try_except, data_source, talib_pattern

### 6. talib_STOCHRSI

- **类别**: technical_talib
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/technical_talib.py`
- **检测到的模式**: try_except, talib_pattern

### 7. talib_MINUS_DI_14

- **类别**: technical_talib
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/technical_talib.py`
- **检测到的模式**: try_except, talib_pattern

### 8. gross_income_ratio

- **类别**: financials
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/financials.py`
- **检测到的模式**: shift_operations, fillna_operations, merge_join, assert_raises, try_except, concurrency, data_source, talib_pattern

### 9. cfo_to_ev

- **类别**: style_quality
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/style_quality.py`
- **检测到的模式**: rolling_window, shift_operations, fillna_operations, merge_join, try_except, talib_pattern

### 10. br

- **类别**: sentiment
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/sentiment.py`
- **问题**: Rolling without fillna may cause NaN
- **检测到的模式**: rolling_window, shift_operations, data_source, talib_pattern

### 11. non_linear_size

- **类别**: barra
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/barra.py`
- **问题**: Rolling without fillna may cause NaN
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, data_source, talib_pattern

### 12. debt_to_equity_ratio

- **类别**: style_quality
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/style_quality.py`
- **检测到的模式**: rolling_window, shift_operations, fillna_operations, merge_join, try_except, talib_pattern

### 13. alpha191_091

- **类别**: qlib_alpha
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/qlib_alpha.py`
- **问题**: Rolling without fillna may cause NaN, Cross-sectional merge may have alignment issues
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, merge_join, data_source, talib_pattern, expression_engine

### 14. mom_1y

- **类别**: guosheng
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/guosheng.py`
- **检测到的模式**: rolling_window, shift_operations, fillna_operations, complex_arithmetic, try_except, concurrency, data_source, talib_pattern, expression_engine

### 15. alpha191_137

- **类别**: qlib_alpha
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/qlib_alpha.py`
- **问题**: Rolling without fillna may cause NaN, Cross-sectional merge may have alignment issues
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, merge_join, data_source, talib_pattern, expression_engine

### 16. alpha101_066

- **类别**: qlib_alpha
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/qlib_alpha.py`
- **问题**: Rolling without fillna may cause NaN, Cross-sectional merge may have alignment issues
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, merge_join, data_source, talib_pattern, expression_engine

### 17. abs_return_autocorr

- **类别**: intraday_autocorr
- **严重级别**: OK
- **源文件**: `analysis_v2/factors/intraday_autocorr.py`
- **检测到的模式**: talib_pattern

### 18. ma_multi_align

- **类别**: trend_efficiency
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/trend_efficiency.py`
- **问题**: Rolling without fillna may cause NaN
- **检测到的模式**: rolling_window, shift_operations, try_except, data_source, talib_pattern

### 19. zscore_slope

- **类别**: custom
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/custom.py`
- **检测到的模式**: cross_sectional, rolling_window, shift_operations, fillna_operations, try_except, data_source, talib_pattern

### 20. talib_ATR_21

- **类别**: technical_talib
- **严重级别**: P2
- **源文件**: `analysis_v2/factors/technical_talib.py`
- **检测到的模式**: try_except, talib_pattern


## 覆盖率分析

本次抽样覆盖了 **13** 个因子类别：

- barra: 1 个因子 (5%)
- custom: 1 个因子 (5%)
- financials: 1 个因子 (5%)
- gs_quant_factors: 1 个因子 (5%)
- guosheng: 1 个因子 (5%)
- intraday_autocorr: 1 个因子 (5%)
- intraday_distribution: 1 个因子 (5%)
- news_sentiment_factor: 1 个因子 (5%)
- qlib_alpha: 4 个因子 (20%)
- sentiment: 1 个因子 (5%)
- style_quality: 3 个因子 (15%)
- technical_talib: 3 个因子 (15%)
- trend_efficiency: 1 个因子 (5%)

## 结论与建议

### 整体评估

- **通过率**: 10% (2/20 无问题)
- **警告率**: 90% (18/20 有潜在问题)
- **失败率**: 0% (无崩溃问题)

### 主要问题类型

1. **滚动窗口未填充NaN** (8个因子)
   - 可能导致因子值前段为NaN
   - 建议：检查compute()方法是否处理warmup期

2. **截面合并可能不对齐** (4个因子)
   - 跨截面操作可能导致日期错位
   - 建议：验证merge前后的索引对齐

### 建议行动

1. 对P2因子进行运行时测试，验证NaN比例
2. 检查滚动窗口因子的warmup期设置
3. 验证截面因子的日期索引对齐
4. 添加更多fillna处理逻辑

---
*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
