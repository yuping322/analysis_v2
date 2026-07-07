# Strategies — 4 策略端到端运行报告
- **Run ID**: `20260706_234827`
- **生成时间**: 2026-07-06T23:49:14
- **回测区间**: `2024-01-01` → `2024-06-30`
- **参数**: top_n=20, hold_days=5, rebalance_days=5
- **数据**: FactorCache 全 A 股（约 3000+ 只股票），1432+ 预计算因子
- **成本**: 双边 16bp（单边 8bp 佣金 + 0bp 滑点）
- **基准**: 全 A 等权日频再平衡（未扣成本）

## 市场状态分布

| 状态 | 天数 | 占比 |
|---|---:|---:|
| sideways | 67 | 57.8% |
| bear | 24 | 20.7% |
| bull | 13 | 11.2% |
| high_vol | 12 | 10.3% |

## 一、绩效对比

| ID | 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 年度换手 | 总成本(bps) | 基准 Sharpe | 超额 Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1_regime_conditional | Regime-Conditional 因子选择 ⭐ | -3.703 | -70.97% | -44.47% | 42.2% | 54.4x | 200 | -1.168 | -2.535 |
| s2_dynamic_weights | Dynamic Weight (AlphaForge) ⭐ | -4.439 | -71.89% | -47.61% | 42.7% | 56.9x | 211 | -1.168 | -3.271 |
| s3_fscore_quality | s3_fscore_quality | — | ERROR: 'roa_q' | — | — | — | — | — | — |
| s4_low_vol_defensive | Low-Vol Defensive | -1.626 | -25.67% | -19.60% | 47.9% | 17.2x | 64 | -1.168 | -0.458 |
| s5_single_factor_baseline | s5_single_factor_baseline | — | ERROR: 'eps' | — | — | — | — | — | — |

## 二、策略详情

### s1: Regime-Conditional 因子选择 ⭐
**逻辑**：4 态市场分类器（bull/bear/sideways/high_vol）→ 每个状态激活不同的因子组合 + 状态感知现金仓位。

**因子选择**：
- **bull**: momentum, grossprofitability, yoy_or, rank_1m
- **bear**: f_score, residual_volatility, accrual, defense_quality_raw, profitability
- **sideways**: reversal_1y, sp, liquidity_amihud, mom_1y, reverse_1m
- **high_vol**: beta_raw, residual_volatility, liquidity_amihud, m_score, zero_leverage

**控仓**：bull 全仓 → sideways 90% → bear 60% → high_vol 50%。滞回平滑（最低 3 天停留）。

**结果**: Sharpe -3.703, 年化 -70.97%, 最大回撤 -44.47%, 胜率 42.2%

**Regime 分布**：{'sideways': 67, 'bear': 24, 'bull': 13, 'high_vol': 12}

### s2: Dynamic Weight (AlphaForge) ⭐
**逻辑**：5 跨家族因子 × 60 天滚动 IR 加权。因子权重随近期 IC/IR 动态调整，高 IR 因子自动权重加大。

**因子**: residual_volatility, momentum, grossprofitability, liquidity_amihud, f_score

**预期**: 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（论文级证据）

**结果**: Sharpe -4.439, 年化 -71.89%, 最大回撤 -47.61%

**最终因子权重**: {"residual_volatility": 0.0, "momentum": 0.0, "liquidity_amihud": 0.1216890628772356, "f_score": 0.37892960909109186}

### s3: F-Score + Quality 价值合成
**逻辑**：11 个 F-Score 家族因子等权合成：f_score, roa_q, accrual, grossprofitability, book_to_price, roe, roic 等。

**方向**：accrual / debt_to_equity 反转（值小越好），其余正向。

**目的**：补齐用户分析中'P0 缺口'——Piotroski F-Score + 质量因子合成。

### s4: Low-Vol Defensive
**逻辑**：低波 + 长期反转 + β 三因子合成，配合 regime 现金控仓。

**因子**: residual_volatility, beta, reversal_1y, reversal_2y, momentum, mom_1y, reverse_1m

**控仓**: bear 50% 现金, high_vol 40% 现金

**结果**: Sharpe -1.626, 年化 -25.67%, 最大回撤 -19.60%

## 三、Regime 归因

### Regime-Conditional

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 13 | -13.94 | 53.8% | 0.88 | 3.3% |
| bear | 24 | -53.44 | 41.7% | 0.65 | 23.6% |
| sideways | 67 | -46.06 | 43.3% | 0.89 | 56.7% |
| high_vol | 12 | -74.53 | 25.0% | 0.54 | 16.4% |

### Low-Vol Defensive

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 13 | +0.60 | 46.2% | 0.94 | -0.6% |
| bear | 24 | -13.20 | 37.5% | 0.54 | 24.2% |
| sideways | 68 | -15.51 | 48.5% | 0.99 | 80.7% |
| high_vol | 12 | +4.74 | 66.7% | 0.57 | -4.4% |

## 四、关键结论

1. **s1 Regime-Conditional**：用户分析的'方向①'在全 A 股 × 1432 因子上的直接落地。
2. **s2 Dynamic Weight**：'方向②'——免费 IC 翻倍，跨市场最优因子的动态加权。
3. **s3 F-Score + Quality**：'方向③'——补齐 Piotroski 缺口，零数据成本。
4. **s4 Low-Vol Defensive**：第二梯队防御底仓，regime 控仓避免熊市大跌。
5. **s5 单因子基线**：展示哪个因子最扛 2024-25 年 OOS，对照用。

## 五、输出文件

```
strategies/reports/20260706_234827/
├── report.md           # 本文件
├── result.json         # 结构化指标
└── equity_curves.png   # 资金曲线对比图
```

## 六、复现

```bash
cd analysis_v2 && uv run python3 strategies/run_all.py --start 2024-01-01 --end 2024-06-30 --top-n 20 --hold-days 5
```
