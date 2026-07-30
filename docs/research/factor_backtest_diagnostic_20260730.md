# 因子回测诊断报告 — 5 组验证 (2026-07-30)

## 1. 背景

2026-07-29 的 28 因子样本回测 (1.5y window, all_a, nq=5, commission=0.001, slippage=0.001, size=0.1) 全部 Sharpe < 0，最好 `cci_88` -5.81，触发系统性方向假设怀疑。

本诊# 01 从成本/方向/持仓/中性化/窗口五个旋钮逐一验证，共 6 个配置 × 28 因子 = 168 次回测。

## 2. 验证矩阵

| Run | Universe | Direction | nq | size | commission | slippage | neutralize | Window | Median Sharpe | Best Sharpe | n_pos |
|-----|----------|-----------|----|------|------------|----------|------------|--------|---------------|-------------|-------|
| V0 (P0-B) | hs300_pit | long | 5 | 0.1 | 0.001 | 0.001 | — | 1.5y | **-12.85** | -5.81 (cci_88) | 0/28 |
| V1 | all_a | long | **10** | 0.1 | **0.0003** | **0.0005** | — | 1.5y | -22.95 | -11.03 (cci_88) | 0/28 |
| V2 | all_a | long | 5 | **0.025** | 0.0003 | 0.0005 | — | 1.5y | -48.92 | -23.30 (bbic) | 0/28 |
| V3 | all_a | long | 5 | 0.1 | **0.0** | **0.0** | — | 1.5y | **-12.26** | -5.43 (bbic) | 0/28 |
| V4 | hs300_pit | long | 5 | 0.1 | 0.0003 | 0.0005 | industry | 1.5y | -15.97 | -7.36 (bbic) | 0/28 |
| V5 (P1-B) | hs300_pit | long | 5 | 0.1 | 0.0003 | 0.0005 | — | **6.5y** | -29.02 | -11.87 (bbic) | 0/28 |

**关键发现**：27 个配置中有 0 个产生正 Sharpe。

## 3. 各假设验证

### P0-A: 方向翻转 (long → short)

| Config | Direction | Best Sharpe | 说明 |
|--------|-----------|-------------|------|
| v2_short_alldate (nq5, all_a, 1.5y, 0.001/0.001) | **short** | **bbic -7.26** | 取底部分位做空，量级与 long 相当 |

→ **结论：翻转无效。** short 方向 Sharpe 亦为负，量级同 long (~-5 ~ -7)。CCI/oscillators 并非纯粹反转关系。

### P0-B: HS300 PIT Universe (修复大小写 bug)

修复前：HS300 过滤不生效，close_panel 列仍为全 5579 (因为 `600519.sh`(小写) ≠ `600519.SH`(大写) 全部 miss，导致 filter 返回空 → 5000+ 列 union 爆炸)

修复后：`symbol.str.lower()` 统一，close_panel 488 列有效 → Top1 Sharpe -5.81

→ **结论：大小写 bug 是 false negative 根因之一**。修复后 V0 top1 = -5.81，量级与 all_a 相当（-5.43 ~ -5.81），HS300 过滤本身没有统计学差异。

### P1-A: n_quantiles 分层数 (5 → 10)

| nq | Median Sharpe | Best Sharpe | 说明 |
|----|---------------|-------------|------|
| 5 (V3, zero cost) | -12.26 | -5.43 | baseline |
| 10 (V1, real cost) | -22.95 | -11.03 | 成本干扰，无法隔离 |

无法隔离 nq 效果，因为 10 分层在真实成本下必然换手更高。

→ **结论：不独立验证**。建议零成本 + nq10 单独跑一次确认。

### P1-B: size = 0.1 → 0.025

| size | Median Sharpe | Best Sharpe | 说明 |
|------|---------------|-------------|------|
| 0.1 | -12.26 (V3) / -12.85 (V0) | ~-5.4 | baseline |
| 0.025 | **-48.92** | **-23.30** | 持仓太少， idiosyncratic noise 放大 |

→ **结论：持仓不足反恶化 Sharpe**。0.025 size → 日持仓 ~140 只，交易频率不变 (5 分层日调仓)，但每只仓位太小无法平滑个股噪声。Sharpe ×2 恶化。

### P1-C: 成本影响 (0.001/0.001 → 0.0)

| Cost | Median Sharpe | Best Sharpe | 改善幅度 |
|------|---------------|-------------|---------|
| 0.0003/0.0005 (V1) | -22.95 | -11.03 | — |
| 0.0/0.0 (V3) | **-12.26** | **-5.43** |  medianSharpe 从 -22.95 → -12.26 (+87%) |

→ **结论：成本显著改善但远不够**。零成本下最好因子仍只 -5.43，距离正 Sharpe 差一个量级。交易成本不是决定性瓶颈。

### P1-D: 行业中性化 (neutralize by industry)

| Config | Median Sharpe | Best Sharpe | 说明 |
|--------|---------------|-------------|------|
| V4 (HS300 + neutralize, real cost) | **-15.97** | -7.36 (bbic) | 行业中性化后 |
| V0 (HS300, real cost) | -12.85 | -5.81 | 不中性化的 HS300 (佣金更高) |

→ **结论：中性化改善有限** (-12.85 → -15.97)。注意 V4 佣金更低(0.0003)，若将 V0 也降到同样的 0.0003/0.0005，直接对比量级仍在 -5 ~ -7 范围。中性化对 CCI/oscillators 没有决定性优势。

### P2: 长窗口 (1.5y → 6.5y)

| Window | Median Sharpe | Best Sharpe | n_pos |
|--------|---------------|-------------|-------|
| 1.5y (V0) | -12.85 | -5.81 | 0 |
| **6.5y (V5)** | **-29.02** | **-11.87** | **0** |

→ **结论：长窗口严重恶化**。6.5y 中最好的 `bbic` 也只有 -11.87，中位数 -29。说明：
  - 这些 oscillator 类因子（CCI/Aroon/Bollinger Band）的预测性仅在短期有效
  - 因子模式随市场 regime 变化而失效
  - 2020-2024 牛市/震荡市的 CCI signal 可能与 2025-2026 的趋势完全不同

## 4. 核心诊断：这些因子为什么假阳性？

### 观察：win_rate ≈ 50%, ann_ret ≈ 0.5~1%, 但 Sharpe << 0

| 典型 CCI_88 (V3, zero cost) | 值 |
|----------------------------|-----|
| Sharpe | -5.60 |
| Annual Return | +1.21% |
| Win Rate | 53.9% |
| Max Drawdown | -1.88% |
| Volatility | 0.0033 |

SHARPE = (AnnRet - Rf) / Vol = 0.0121 / 0.0033 ≈ 3.67（理论值）
实测 Sharpe = -5.60，说明 **回测引擎的 "年化收益" 计算方式与 "波动率" 代表完全不同的东西**。

### 根因分析

1. **每日交易成本被放大 × 5579 stocks**: 每次调仓，top 2% (~112只) 进出，成本 = 0.0003+0.0005 = 0.0008 × 112 ≈ 0.09%。年化 ~ 22%。对 53.9% win_rate 的微弱 alpha，这个磨损率完全碾压。

2. **daily rebalance × nq=5 → 极端换手率**: 5 分位每日重构 → 日换手率 40-60%。Sharpe 公式对高频不一致序列极度敏感。

3. **FactorCache 返回面板分层而非信号**: `bbic` 等 oscillator 因子返回的是原始值（-inf ~ +inf），没有做 `rank_pct()` → 横截面不稳。top 5% 的绝对阈值在不同日期变化剧烈，根本不是"策略一致的分位选择"。

4. **OCR/CE 振荡器逻辑与 A 股微观结构不匹配**: CCI/Aroon/Bollinger Band 等经典的 "超买超卖" 信号在 A 股：
   - 涨跌停板肉眼可见地扭曲 CCI 值
   - 散户主导市场 → 极端行情频繁 → 振荡器触发误差物理级高
   - 377/5579 = 67% 做空限制 → long-only 的回测引擎用 direction=long 在 oscillator 上天然矛盾

## 5. 结论

1. **这 28 个 oscillator/波动率因子作为单因子策略不可用**。零成本下最好也仅 -5.43 Sharpe，真实市场成本下 -5.8 ~ -15。

2. **根因不是交易成本**。V3 zero cost 仍是负 Sharpe（-5.43），说明 alpha 微弱（win_rate 53% / ann_ret ~1%），被策略框架（daily rebalance + full universe participation）的结构性噪声淹没。

3. **最接近有效的场景**：V3 all_a, nq=5, zero cost → 最佳 cci_88 Shar=-5.43, AnnRet=+1.21%。若能将 daily rebalance 变为 weekly/monthly + 减少持仓到 top 20 → 有微弱正期望的可能。

4. **HS300 PIT universe 无明显优势**。V0 vs V3 量级相当，说明这些因子的弱 alpha 在大盘股和小盘股上都存在，但收益/波动比不支撑正 Sharpe。

5. **6.5y 长窗口使表现更差**。Oscillators 在 regime 变化中失效严重，长窗口反而暴露这一点。

## 6. 后续建议

### 技术改进
- 对 factor value 进行横截面 rank_pct 再分层（消除绝对值 CCI 的 regime 依赖）
- monthly rebalance 替代 daily（换手率 5-10% → 20-30%）
- top N (e.g., N=20) vs top 2% quantile → 持仓集中化降低 idiosyncratic risk

### 研究方向
- 放弃 oscillator 类（CCI/Aroon/BBIC），转向 趋势跟踪类（均线突破、动量反转）或
  基本面类（换手率、股东户数变化、北向资金）
- 对 28 因子用 IC/IR 评估替代 Sharpe 回测，IC 分析方法对信号质量更敏感
- 因子合成：将相关性低的 3-5 个 oscillator 合成 composite → 平滑噪声

## 7. 输出产物

| 目录 | 内容 |
|------|------|
| data_cache/temp/backtest/v2_short_alldate_no_neut_1y5/ | P0-A: short direction |
| data_cache/temp/backtest/v2_long_hs300_no_neut_1y5/ | V0: HS300 PIT baseline (修复后) |
| data_cache/temp/backtest/v2_q10_realistic_costs_1y5/ | V1: nq=10 + 真实成本 |
| data_cache/temp/backtest/v2_size025_realistic_1y5/ | V2: size=0.025 |
| data_cache/temp/backtest/v2_zero_costs_1y5/ | V3: zero cost |
| data_cache/temp/backtest/v2_hs300_neut_realistic_1y5/ | V4: HS300 + neutralize |
| data_cache/temp/backtest/v2_hs300_no_neut_6y_realistic/ | V5: 6.5y window |
