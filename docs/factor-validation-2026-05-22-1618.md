# 因子随机抽样验证报告

**生成时间**: 2026-05-22 16:18:59
**验证方法**: 静态代码分析

## 执行环境

- 工作目录: /tmp/wt-factor-validation-20260523 (隔离 worktree)
- 因子总数: 478
- 抽样数量: 20
- 随机种子: 42
- 覆盖模块数: 9

## 抽样计划

从 478 个因子中随机抽取 20 个进行验证。

### 抽样因子列表

| 因子名 | 模块 | 类别 | 装饰器 | compute | issues |
|--------|------|------|--------|---------|--------|
| news_sentiment_trend | news_factors | news | 是 | 是 | 0 |
| roc_12 | technical | technical | 是 | 是 | 0 |
| residual_volatility | barra | barra | 是 | 是 | 0 |
| yoy_ocf | guosheng | guosheng | 是 | 是 | 0 |
| long_debt_to_asset_ratio | style_quality | quality | 是 | 是 | 0 |
| equity_ratio | style_quality | quality | 是 | 是 | 0 |
| accounts_payable_turnover_rate | style_quality | quality | 是 | 是 | 0 |
| emac_12 | technical | technical | 是 | 是 | 0 |
| yoy_or_q | guosheng | guosheng | 是 | 是 | 0 |
| vol_ratio | technical | technical | 是 | 是 | 0 |
| open_to_high_low | intraday_autocorr | intraday | 是 | 是 | 0 |
| price_1y | momentum | momentum | 是 | 是 | 0 |
| net_operate_cash_flow_ttm | financials | financial | 是 | 是 | 0 |
| MAC20 | technical | technical | 是 | 是 | 0 |
| retained_profit_per_share | financials | financial | 是 | 是 | 0 |
| lower_shadow_ratio | candlestick | technical | 是 | 是 | 0 |
| earnings_yield | barra | barra | 是 | 是 | 0 |
| liquidity_barra | barra | barra | 是 | 是 | 0 |
| average_share_turnover_annual | technical | technical | 是 | 是 | 0 |
| account_receivable_turnover_days | style_quality | quality | 是 | 是 | 0 |

## 验证结果统计

| 类别 | 数量 | 比例 |
|------|------|------|
| P0 (崩溃风险) | 0 | 0.0% |
| P1 (功能缺失) | 0 | 0.0% |
| P2 (文档缺失) | 0 | 0.0% |
| 通过 (结构完整) | 20 | 100.0% |
| **总计** | **20** | 100% |

## 模块覆盖率

- **barra**: 3 个因子 (residual_volatility, earnings_yield, liquidity_barra)
- **candlestick**: 1 个因子 (lower_shadow_ratio)
- **financials**: 2 个因子 (net_operate_cash_flow_ttm, retained_profit_per_share)
- **guosheng**: 2 个因子 (yoy_ocf, yoy_or_q)
- **intraday_autocorr**: 1 个因子 (open_to_high_low)
- **momentum**: 1 个因子 (price_1y)
- **news_factors**: 1 个因子 (news_sentiment_trend)
- **style_quality**: 4 个因子 (long_debt_to_asset_ratio, equity_ratio, accounts_payable_turnover_rate, account_receivable_turnover_days)
- **technical**: 5 个因子 (roc_12, emac_12, vol_ratio, MAC20, average_share_turnover_annual)

## 发现的问题

### P2: 文档/结构警告 (1 个)

#### `open_to_high_low` (intraday_autocorr)

- ⚠ 仅有 compute 方法，无 evaluate 方法（可能是旧风格）


## 结论

✓ 所有抽样的因子代码结构完整，无崩溃风险。
  - 通过率: 20/20 (100.0%)

## 注意事项

- 本报告基于静态代码分析，未执行实际的因子计算
- 运行时崩溃、NaN 泛滥、时间对齐等问题需要完整环境复现
- 建议在完整环境中运行 `analysis-v2 factor validate` 进行深度验证
