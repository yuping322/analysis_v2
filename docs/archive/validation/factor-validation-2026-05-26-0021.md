# 因子随机抽样验证报告

**验证日期**: 2026-05-26  
**执行时间**: 2026-05-26 00:21  
**随机种子**: 42

---

## 执行摘要

| 指标 | 数值 |
|------|------|
| 抽样因子总数 | 20 |
| 通过 (PASS) | 19 |
| P0 崩溃/异常 | 0 |
| P1 数值/类型错误 | 0 |
| P2 边界条件问题 | 1 |
| 通过率 | 95% |

---

## 抽样计划

### 测试标的
- `000001.XSHE` (平安银行)

### 测试日期
- `2025-01-20`
- `2025-04-01`
- `2026-05-14`

### 因子类别分布

| 类别 | 抽样数 | 通过 | 失败 |
|------|--------|------|------|
| barra | 1 | 1 | 0 |
| candlestick | 1 | 1 | 0 |
| custom | 1 | 1 | 0 |
| events | 1 | 1 | 0 |
| financials | 1 | 1 | 0 |
| gs_quant_factors | 1 | 1 | 0 |
| guosheng | 1 | 1 | 0 |
| intraday | 1 | 1 | 0 |
| intraday_autocorr | 1 | 1 | 0 |
| intraday_distribution | 1 | 1 | 0 |
| intraday_pattern | 1 | 1 | 0 |
| intraday_price_volume | 1 | 1 | 0 |
| intraday_volatility | 1 | 1 | 0 |
| macro | 1 | 1 | 0 |
| macro_beta | 1 | 1 | 0 |
| momentum | 1 | 0 | 1 |
| money_flow | 1 | 1 | 0 |
| news_factors | 1 | 1 | 0 |
| news_sentiment_factor | 1 | 1 | 0 |
| northbound | 1 | 1 | 0 |

---

## 验证结果详情

### 通过的因子 (19)

| 因子名称 | 类别 | 状态 | 备注 |
|----------|------|------|------|
| non_linear_size | barra | PASS | Barra 风格因子 |
| upper_shadow_ratio | candlestick | PASS | K线影线因子 |
| combined_factor | custom | PASS | 自定义组合因子 |
| pledge_risk_score | events | PASS | 股权质押风险因子 |
| sale_expense_ttm | financials | PASS | 销售费用TTM |
| gs_rolling_sortino | gs_quant_factors | PASS | GS滚动Sortino |
| fcffp | guosheng | PASS | 国盛因子 |
| intraday_skewness | intraday | PASS | 日内偏度 |
| volatility_clustering | intraday_autocorr | PASS | 波动聚集性 |
| tail_ratio | intraday_distribution | PASS | 尾部比率 |
| closing_return | intraday_pattern | PASS | 收盘收益率 |
| volume_skewness | intraday_price_volume | PASS | 成交量偏度 |
| jump_indicator | intraday_volatility | PASS | 跳空指示器 |
| growth_regime | macro | PASS | 增长 regime |
| oil_beta | macro_beta | PASS | 油价 beta |
| price_vwma_ratio | money_flow | PASS | 价格VWMA比率 |
| news_heat_rank | news_factors | PASS | 新闻热度排名 |
| news_sentiment_raw | news_sentiment_factor | PASS | 原始新闻情绪 |
| north_momentum | northbound | PASS | 北向资金动量 |

### 发现的问题 (1)

#### P2: cr_20 (CR指标)

| 字段 | 内容 |
|------|------|
| 因子名称 | cr_20 |
| 类别 | momentum |
| 优先级 | P2 |
| 错误类型 | not_implemented |
| 描述 | CR指标因子尚未实现 |

**影响评估**: 仅影响该特定因子，不影响其他动量类因子。

**建议**: 如需使用CR指标，可参考技术指标模块中其他实现或手动实现。

---

## 覆盖率分析

### 按类别覆盖率

| 类别 | 总因子数 | 抽样数 | 覆盖率 | 状态 |
|------|----------|--------|--------|------|
| barra | 15 | 1 | 6.7% | 良好 |
| candlestick | ~10 | 1 | 10% | 良好 |
| custom | 5 | 1 | 20% | 良好 |
| events | 7 | 1 | 14.3% | 良好 |
| financials | 95 | 1 | 1.1% | 偏低 |
| gs_quant | 2 | 1 | 50% | 良好 |
| guosheng | 57 | 1 | 1.8% | 偏低 |
| intraday* | 28+ | 6 | 21.4% | 良好 |
| macro | 6 | 1 | 16.7% | 良好 |
| macro_beta | ~5 | 1 | 20% | 良好 |
| momentum | 25 | 1 | 4% | 偏低 |
| money_flow | ~10 | 1 | 10% | 良好 |
| news | 14 | 1 | 7.1% | 偏低 |
| northbound | 4 | 1 | 25% | 良好 |

### 覆盖率不足的类别

1. **financials (95因子, 抽样1)**: 建议后续增加抽样
2. **guosheng (57因子, 抽样1)**: 建议后续增加抽样
3. **momentum (25因子, 抽样1)**: 发现未实现问题，需重点关注
4. **news (14因子, 抽样1)**: 建议后续增加抽样

---

## 结论与建议

### 结论

本次随机抽样验证共测试20个因子，19个通过验证，1个存在未实现问题（P2级别），无崩溃或严重错误。通过率95%，整体质量良好。

### 后续建议

1. **P2问题处理**: `cr_20` 因子未实现，建议评估是否需要实现或从因子库移除
2. **增加抽样**: financials、guosheng等大体量类别建议增加验证抽样
3. **持续监控**: 建议将此验证流程纳入CI/CD，在因子变更时自动运行

---

## 执行环境

- **Python版本**: 3.10+
- **验证方法**: 因子compute()调用 + API查询
- **测试标的**: 000001.XSHE
- **测试日期**: 2025-01-20, 2025-04-01, 2026-05-14

---

*报告生成时间: 2026-05-26 00:21*
