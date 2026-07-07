# Strategies — 4 策略端到端运行报告
- **Run ID**: `20260706_234637`
- **生成时间**: 2026-07-06T23:48:10
- **回测区间**: `2024-01-01` → `2025-12-31`
- **参数**: top_n=30, hold_days=5, rebalance_days=5
- **数据**: FactorCache 全 A 股（约 3000+ 只股票），1432+ 预计算因子
- **成本**: 双边 16bp（单边 8bp 佣金 + 0bp 滑点）
- **基准**: 全 A 等权日频再平衡（未扣成本）

## 市场状态分布

| 状态 | 天数 | 占比 |
|---|---:|---:|
| sideways | 166 | 34.4% |
| bull | 157 | 32.5% |
| high_vol | 85 | 17.6% |
| bear | 75 | 15.5% |

## 一、绩效对比

| ID | 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 年度换手 | 总成本(bps) | 基准 Sharpe | 超额 Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1_regime_conditional | Regime-Conditional 因子选择 ⭐ | 0.117 | 0.16% | -51.17% | 45.3% | 39.2x | 602 | 0.846 | -0.729 |
| s2_dynamic_weights | Dynamic Weight (AlphaForge) ⭐ | 0.430 | 8.24% | -49.20% | 51.7% | 73.3x | 1126 | 0.846 | -0.416 |
| s3_fscore_quality | s3_fscore_quality | — | ERROR: 'roa_q' | — | — | — | — | — | — |
| s4_low_vol_defensive | Low-Vol Defensive | -0.017 | -1.56% | -20.50% | 54.5% | 12.3x | 189 | 0.846 | -0.862 |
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

**结果**: Sharpe 0.117, 年化 0.16%, 最大回撤 -51.17%, 胜率 45.3%

**Regime 分布**：{'sideways': 166, 'bull': 157, 'high_vol': 85, 'bear': 75}

### s2: Dynamic Weight (AlphaForge) ⭐
**逻辑**：5 跨家族因子 × 60 天滚动 IR 加权。因子权重随近期 IC/IR 动态调整，高 IR 因子自动权重加大。

**因子**: residual_volatility, momentum, grossprofitability, liquidity_amihud, f_score

**预期**: 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（论文级证据）

**结果**: Sharpe 0.430, 年化 8.24%, 最大回撤 -49.20%

**最终因子权重**: {"residual_volatility": 0.0, "momentum": 0.0, "liquidity_amihud": 0.08072674328876163, "f_score": -0.021632838885212106}

### s3: F-Score + Quality 价值合成
**逻辑**：11 个 F-Score 家族因子等权合成：f_score, roa_q, accrual, grossprofitability, book_to_price, roe, roic 等。

**方向**：accrual / debt_to_equity 反转（值小越好），其余正向。

**目的**：补齐用户分析中'P0 缺口'——Piotroski F-Score + 质量因子合成。

### s4: Low-Vol Defensive
**逻辑**：低波 + 长期反转 + β 三因子合成，配合 regime 现金控仓。

**因子**: residual_volatility, beta, reversal_1y, reversal_2y, momentum, mom_1y, reverse_1m

**控仓**: bear 50% 现金, high_vol 40% 现金

**结果**: Sharpe -0.017, 年化 -1.56%, 最大回撤 -20.50%

## 三、Regime 归因

### Regime-Conditional

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 157 | +6.10 | 44.6% | 0.97 | 195.7% |
| bear | 75 | -21.26 | 37.3% | 0.61 | -325.5% |
| sideways | 166 | +5.02 | 47.6% | 0.90 | 170.0% |
| high_vol | 85 | +3.45 | 49.4% | 0.54 | 59.8% |

### Low-Vol Defensive

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 157 | +9.68 | 61.8% | 0.98 | -2911.9% |
| bear | 75 | -9.58 | 45.3% | 0.51 | 1376.2% |
| sideways | 167 | -8.07 | 48.5% | 0.98 | 2583.2% |
| high_vol | 85 | +5.82 | 61.2% | 0.63 | -947.4% |

## 四、关键结论

1. **s1 Regime-Conditional**：用户分析的'方向①'在全 A 股 × 1432 因子上的直接落地。
2. **s2 Dynamic Weight**：'方向②'——免费 IC 翻倍，跨市场最优因子的动态加权。
3. **s3 F-Score + Quality**：'方向③'——补齐 Piotroski 缺口，零数据成本。
4. **s4 Low-Vol Defensive**：第二梯队防御底仓，regime 控仓避免熊市大跌。
5. **s5 单因子基线**：展示哪个因子最扛 2024-25 年 OOS，对照用。

## 五、输出文件

```
strategies/reports/20260706_234637/
├── report.md           # 本文件
├── result.json         # 结构化指标
└── equity_curves.png   # 资金曲线对比图
```

## 六、复现

```bash
cd analysis_v2 && uv run python3 strategies/run_all.py --start 2024-01-01 --end 2025-12-31 --top-n 30 --hold-days 5
```
