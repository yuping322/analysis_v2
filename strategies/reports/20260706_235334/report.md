# Strategies — 4 策略端到端运行报告
- **Run ID**: `20260706_235334`
- **生成时间**: 2026-07-06T23:54:08
- **回测区间**: `2024-06-01` → `2024-12-31`
- **参数**: top_n=30, hold_days=5, rebalance_days=5
- **数据**: FactorCache 全 A 股（约 3000+ 只股票），1432+ 预计算因子
- **成本**: 双边 16bp（单边 8bp 佣金 + 0bp 滑点）
- **基准**: 全 A 等权日频再平衡（未扣成本）

## 市场状态分布

| 状态 | 天数 | 占比 |
|---|---:|---:|
| sideways | 63 | 44.1% |
| bull | 45 | 31.5% |
| bear | 18 | 12.6% |
| high_vol | 17 | 11.9% |

## 一、绩效对比

| ID | 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 年度换手 | 总成本(bps) | 基准 Sharpe | 超额 Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1_regime_conditional | Regime-Conditional 因子选择 ⭐ | -0.441 | -21.70% | -25.42% | 44.8% | 46.4x | 211 | 1.193 | -1.634 |
| s2_dynamic_weights | Dynamic Weight (AlphaForge) ⭐ | 2.659 | 138.55% | -14.66% | 53.5% | 63.4x | 290 | 1.193 | +1.466 |
| s3_fscore_quality | F-Score + Quality 价值合成 | 1.378 | 50.15% | -10.52% | 51.4% | 11.5x | 53 | 1.193 | +0.186 |
| s4_low_vol_defensive | Low-Vol Defensive | 0.134 | 0.86% | -9.44% | 50.7% | 10.5x | 48 | 1.193 | -1.059 |
| s5_single_factor_baseline | Single Factor Baselines | 0.000 | 0.00% | 0.00% | 0.0% | 0.0x | 0 | 1.193 | -1.193 |

## 二、策略详情

### s1: Regime-Conditional 因子选择 ⭐
**逻辑**：4 态市场分类器（bull/bear/sideways/high_vol）→ 每个状态激活不同的因子组合 + 状态感知现金仓位。

**因子选择**：
- **bull**: momentum, grossprofitability, yoy_or, rank_1m
- **bear**: f_score, residual_volatility, accrual, defense_quality_raw, profitability
- **sideways**: reversal_1y, sp, liquidity_amihud, mom_1y, reverse_1m
- **high_vol**: beta_raw, residual_volatility, liquidity_amihud, m_score, zero_leverage

**控仓**：bull 全仓 → sideways 90% → bear 60% → high_vol 50%。滞回平滑（最低 3 天停留）。

**结果**: Sharpe -0.441, 年化 -21.70%, 最大回撤 -25.42%, 胜率 44.8%

**Regime 分布**：{'sideways': 63, 'bull': 45, 'bear': 18, 'high_vol': 17}

### s2: Dynamic Weight (AlphaForge) ⭐
**逻辑**：5 跨家族因子 × 60 天滚动 IR 加权。因子权重随近期 IC/IR 动态调整，高 IR 因子自动权重加大。

**因子**: residual_volatility, momentum, grossprofitability, liquidity_amihud, f_score

**预期**: 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（论文级证据）

**结果**: Sharpe 2.659, 年化 138.55%, 最大回撤 -14.66%

**最终因子权重**: {"liquidity_amihud": -0.16826207591212036, "f_score": 0.10542437776550448}

### s3: F-Score + Quality 价值合成
**逻辑**：11 个 F-Score 家族因子等权合成：f_score, roa_q, accrual, grossprofitability, book_to_price, roe, roic 等。

**方向**：accrual / debt_to_equity 反转（值小越好），其余正向。

**目的**：补齐用户分析中'P0 缺口'——Piotroski F-Score + 质量因子合成。

**结果**: Sharpe 1.378, 年化 50.15%, 最大回撤 -10.52%

### s4: Low-Vol Defensive
**逻辑**：低波 + 长期反转 + β 三因子合成，配合 regime 现金控仓。

**因子**: residual_volatility, beta, reversal_1y, reversal_2y, momentum, mom_1y, reverse_1m

**控仓**: bear 50% 现金, high_vol 40% 现金

**结果**: Sharpe 0.134, 年化 0.86%, 最大回撤 -9.44%

### s5: 单因子基线

| 因子 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 日 IC |
|---|---:|---:|---:|---:|---:|
| f_score | 1.296 | 50.50% | -13.58% | 52.1% | +0.0073 |
| reversal_2y | 1.471 | 1.06% | -0.33% | 45.1% | +nan |
| liquidity_amihud | 1.408 | 47.20% | -10.42% | 54.9% | +0.0004 |
| rank_1m | 1.402 | 1.03% | -0.33% | 46.5% | +nan |

## 三、Regime 归因

### Regime-Conditional

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 45 | +44.50 | 57.8% | 0.89 | -205.2% |
| bear | 18 | -17.41 | 38.9% | 0.63 | 32.1% |
| sideways | 63 | -35.21 | 36.5% | 0.87 | 227.3% |
| high_vol | 17 | -26.29 | 47.1% | 0.76 | 45.8% |

### Low-Vol Defensive

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 45 | +23.23 | 57.8% | 0.94 | 826.3% |
| bear | 18 | -3.40 | 50.0% | 0.53 | -48.3% |
| sideways | 64 | -10.44 | 46.9% | 0.95 | -528.3% |
| high_vol | 17 | -11.14 | 47.1% | 0.88 | -149.7% |

## 四、关键结论

1. **s1 Regime-Conditional**：用户分析的'方向①'在全 A 股 × 1432 因子上的直接落地。
2. **s2 Dynamic Weight**：'方向②'——免费 IC 翻倍，跨市场最优因子的动态加权。
3. **s3 F-Score + Quality**：'方向③'——补齐 Piotroski 缺口，零数据成本。
4. **s4 Low-Vol Defensive**：第二梯队防御底仓，regime 控仓避免熊市大跌。
5. **s5 单因子基线**：展示哪个因子最扛 2024-25 年 OOS，对照用。

## 五、输出文件

```
strategies/reports/20260706_235334/
├── report.md           # 本文件
├── result.json         # 结构化指标
└── equity_curves.png   # 资金曲线对比图
```

## 六、复现

```bash
cd analysis_v2 && uv run python3 strategies/run_all.py --start 2024-06-01 --end 2024-12-31 --top-n 30 --hold-days 5
```
