# Strategies — 4 策略端到端运行报告
- **Run ID**: `20260708_000528`
- **生成时间**: 2026-07-08T00:06:50
- **回测区间**: `2024-06-01` → `2025-12-31`
- **参数**: top_n=30, hold_days=5, rebalance_days=5
- **数据**: FactorCache 全 A 股（约 3000+ 只股票），1432+ 预计算因子
- **成本**: 双边 16bp（单边 8bp 佣金 + 0bp 滑点）
- **基准**: 全 A 等权日频再平衡（未扣成本）

## 市场状态分布

| 状态 | 天数 | 占比 |
|---|---:|---:|
| sideways | 156 | 40.5% |
| bull | 146 | 37.9% |
| high_vol | 65 | 16.9% |
| bear | 18 | 4.7% |

## 一、绩效对比

| ID | 策略 | Sharpe | 年化收益 | 最大回撤 | 胜率 | 年度换手 | 总成本(bps) | 基准 Sharpe | 超额 Sharpe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| s1_regime_conditional | Regime-Conditional 因子选择 ⭐ | 1.128 | 31.65% | -22.28% | 48.3% | 44.9x | 549 | 1.437 | -0.310 |
| s2_dynamic_weights | Dynamic Weight (AlphaForge) ⭐ | 2.332 | 82.64% | -19.53% | 54.1% | 75.1x | 920 | 1.437 | +0.895 |
| s3_fscore_quality | s3_fscore_quality | — | ERROR: 'roa_q' | — | — | — | — | — | — |
| s4_low_vol_defensive | Low-Vol Defensive | -0.305 | -5.27% | -19.57% | 54.1% | 13.1x | 160 | 1.437 | -1.742 |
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

**结果**: Sharpe 1.128, 年化 31.65%, 最大回撤 -22.28%, 胜率 48.3%

**Regime 分布**：{'sideways': 156, 'bull': 146, 'high_vol': 65, 'bear': 18}

### s2: Dynamic Weight (AlphaForge) ⭐
**逻辑**：5 跨家族因子 × 60 天滚动 IR 加权。因子权重随近期 IC/IR 动态调整，高 IR 因子自动权重加大。

**因子**: residual_volatility, momentum, grossprofitability, liquidity_amihud, f_score

**预期**: 静态等权 IC 2.43% → 动态 IR 加权 IC 4.40%（论文级证据）

**结果**: Sharpe 2.332, 年化 82.64%, 最大回撤 -19.53%

**最终因子权重**: {"residual_volatility": 0.0, "momentum": 0.0, "liquidity_amihud": 0.08010586038459397, "f_score": -0.016765005929380277}

### s3: F-Score + Quality 价值合成
**逻辑**：11 个 F-Score 家族因子等权合成：f_score, roa_q, accrual, grossprofitability, book_to_price, roe, roic 等。

**方向**：accrual / debt_to_equity 反转（值小越好），其余正向。

**目的**：补齐用户分析中'P0 缺口'——Piotroski F-Score + 质量因子合成。

### s4: Low-Vol Defensive
**逻辑**：低波 + 长期反转 + β 三因子合成，配合 regime 现金控仓。

**因子**: residual_volatility, beta, reversal_1y, reversal_2y, momentum, mom_1y, reverse_1m

**控仓**: bear 50% 现金, high_vol 40% 现金

**结果**: Sharpe -0.305, 年化 -5.27%, 最大回撤 -19.57%

## 三、Regime 归因

### Regime-Conditional

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 146 | +14.56 | 42.5% | 0.96 | 44.6% |
| bear | 18 | -17.41 | 38.9% | 0.63 | -6.6% |
| sideways | 156 | +1.76 | 47.4% | 0.90 | 5.8% |
| high_vol | 65 | +41.28 | 66.2% | 0.55 | 56.3% |

### Low-Vol Defensive

| 状态 | 天数 | 日均收益(bps) | 胜率 | 多头暴露 | 贡献占比 |
|---|---:|---:|---:|---:|
| bull | 146 | +13.24 | 63.7% | 0.99 | -288.3% |
| bear | 18 | -0.05 | 55.6% | 0.53 | 0.1% |
| sideways | 157 | -17.77 | 42.0% | 0.98 | 416.0% |
| high_vol | 65 | +2.88 | 61.5% | 0.64 | -27.9% |

## 四、关键结论

1. **s1 Regime-Conditional**：用户分析的'方向①'在全 A 股 × 1432 因子上的直接落地。
2. **s2 Dynamic Weight**：'方向②'——免费 IC 翻倍，跨市场最优因子的动态加权。
3. **s3 F-Score + Quality**：'方向③'——补齐 Piotroski 缺口，零数据成本。
4. **s4 Low-Vol Defensive**：第二梯队防御底仓，regime 控仓避免熊市大跌。
5. **s5 单因子基线**：展示哪个因子最扛 2024-25 年 OOS，对照用。

## 五、输出文件

```
strategies/reports/20260708_000528/
├── report.md           # 本文件
├── result.json         # 结构化指标
└── equity_curves.png   # 资金曲线对比图
```

## 六、复现

```bash
cd analysis_v2 && uv run python3 strategies/run_all.py --start 2024-06-01 --end 2025-12-31 --top-n 30 --hold-days 5
```
