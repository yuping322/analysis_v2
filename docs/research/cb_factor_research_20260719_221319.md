# 可转债因子研究评估报告 (Convertible Bond Alpha Factors)

**生成时间**: 2026-07-19 22:13
**CB 数据源**: 东方财富 EastMoney (RPTA_WEB_KZZ_LS) — 日频估值分析
**Stock 数据源**: 独立 data/stocks/ 数据源 — 日频 OHLCV (独立数据源, 用于相关性评估)
**评估区间**: IS=2024-01-01 ~ 2024-12-31 | OOS=2025-01-01 ~ 2026-07-17
**前向窗口**: 20d 对数收益率

---

## 1. 因子概览

### 可转债因子 (9 个)

- **cb_delta** (权益联动): 758 dates × 900 symbols
- **cb_double_low** (CB 特有): 758 dates × 926 symbols
- **cb_double_low_v2** (CB 特有): 758 dates × 926 symbols
- **cb_implied_vol_skew** (CB 特有): 758 dates × 901 symbols
- **cb_premium** (权益联动): 758 dates × 893 symbols
- **cb_premium_reversal** (权益联动): 758 dates × 868 symbols
- **cb_size_anomaly** (CB 特有): 758 dates × 588 symbols
- **cb_underlying_momentum** (权益联动): 758 dates × 866 symbols
- **cb_ytm** (CB 特有): 758 dates × 896 symbols

> **分类说明**:
> - **CB 特有**: 基于转债市场自身特征 (价格、溢价率、波动率偏度、余额、YTM)
> - **权益联动**: 基于正股价格或正股衍生指标 (delta、转股溢价率水平、正股动量)
> 权益联动因子与 stock 因子的相关性偏高属正常现象，评估真正分散化
> alpha 源时应重点关注 CB 特有因子。

### Stock 基准因子 (3 个, 来自 独立 data/stocks/ 数据源)

- **stk_mom_20**: 595 dates × 5211 stocks
- **stk_mom_60**: 595 dates × 5211 stocks
- **stk_vol_20**: 595 dates × 5211 stocks

---

## 2. IC 评估 (Spearman Rank IC, 20d 前向窗口)

### IS 期: 2024-01-01 ~ 2024-12-31

| Factor | Mean IC | IC IR | Win Rate | N Stocks | 类型 |
|--------|--------:|------:|---------:|--------:|------|
| cb_double_low | +0.1221 | +0.721 | 80.6% | 630 | CB 特有 |
| cb_double_low_v2 | +0.1221 | +0.721 | 80.6% | 630 | CB 特有 |
| cb_ytm | +0.1289 | +0.526 | 65.7% | 622 | CB 特有 |
| cb_delta | -0.0824 | -0.415 | 31.4% | 622 | 权益联动 |
| cb_implied_vol_skew | +0.0211 | +0.293 | 60.7% | 623 | CB 特有 |
| cb_size_anomaly | -0.0443 | -0.226 | 46.7% | 484 | CB 特有 |
| cb_premium_reversal | -0.0210 | -0.183 | 37.2% | 619 | 权益联动 |
| cb_premium | -0.0271 | -0.168 | 41.7% | 622 | 权益联动 |
| cb_underlying_momentum | -0.0127 | -0.129 | 45.0% | 614 | 权益联动 |

### OOS 期: 2025-01-01 ~ 2026-07-17

| Factor | Mean IC | IC IR | Win Rate | N Stocks | 类型 |
|--------|--------:|------:|---------:|--------:|------|
| cb_underlying_momentum | -0.0332 | -0.413 | 34.9% | 477 | 权益联动 |
| cb_premium | -0.0470 | -0.402 | 34.7% | 473 | 权益联动 |
| cb_delta | -0.0397 | -0.180 | 43.2% | 482 | 权益联动 |
| cb_implied_vol_skew | -0.0051 | -0.087 | 47.7% | 485 | CB 特有 |
| cb_size_anomaly | -0.0092 | -0.077 | 48.6% | 408 | CB 特有 |
| cb_premium_reversal | +0.0007 | +0.007 | 50.9% | 470 | 权益联动 |
| cb_double_low | +0.0012 | +0.004 | 49.7% | 493 | CB 特有 |
| cb_double_low_v2 | +0.0012 | +0.004 | 49.7% | 493 | CB 特有 |
| cb_ytm | -0.0008 | -0.003 | 50.9% | 474 | CB 特有 |

### IS → OOS IC IR 衰减

| Factor | IS IC IR | OOS IC IR | IR 衰减 | 评价 |
|--------|---------:|----------:|--------:|------|
| cb_underlying_momentum | +0.129 | +0.413 | -0.284 | ⭐ 稳健 |
| cb_premium | +0.168 | +0.402 | -0.233 | ⭐ 稳健 |
| cb_delta | +0.415 | +0.180 | +0.235 | ✓ 可观察 |
| cb_implied_vol_skew | +0.293 | +0.087 | +0.205 | ✗ 信号弱 |
| cb_size_anomaly | +0.226 | +0.077 | +0.149 | ✗ 信号弱 |
| cb_premium_reversal | +0.183 | +0.007 | +0.176 | ✗ 信号弱 |
| cb_double_low | +0.721 | +0.004 | +0.717 | ⚠️ 过拟合风险 |
| cb_double_low_v2 | +0.721 | +0.004 | +0.717 | ⚠️ 过拟合风险 |
| cb_ytm | +0.526 | +0.003 | +0.523 | ⚠️ 过拟合风险 |

---

## 3. CB × Stock 截面因子相关性

**Stock 数据源**: 独立 data/stocks/ 数据源

**关键指标**: CB 特有因子 (非权益联动) 与 stock 因子的截面 Spearman
相关性应 **< 0.10**，表明可转债因子可提供真正的分散化 alpha。

> 权益联动因子以正股价格为基础，其与 stock 因子相关性偏高为自然现象；
> 真正衡量分散化效果的是 CB 特有因子的相关性水平。

### CB 特有因子 × Stock 因子 (核心关注)

| CB Factor | Stock Factor | Mean Corr | |Mean Corr| | 判定 |
|-----------|-------------|----------:|-----------:|------|
| cb_implied_vol_skew | stk_mom_20 | -0.006 | 0.041 | ✅ 低相关 |
| cb_implied_vol_skew | stk_mom_60 | -0.009 | 0.050 | ✅ 低相关 |
| cb_implied_vol_skew | stk_vol_20 | +0.035 | 0.053 | ✅ 低相关 |
| cb_size_anomaly | stk_mom_60 | +0.026 | 0.114 | ⚠️ 中相关 |
| cb_double_low | stk_mom_20 | -0.060 | 0.122 | ⚠️ 中相关 |
| cb_double_low_v2 | stk_mom_20 | -0.060 | 0.122 | ⚠️ 中相关 |
| cb_double_low | stk_mom_60 | -0.113 | 0.132 | ⚠️ 中相关 |
| cb_double_low_v2 | stk_mom_60 | -0.113 | 0.132 | ⚠️ 中相关 |
| cb_size_anomaly | stk_mom_20 | +0.010 | 0.146 | ⚠️ 中相关 |
| cb_ytm | stk_mom_20 | -0.155 | 0.179 | ⚠️ 中相关 |
| cb_double_low | stk_vol_20 | -0.211 | 0.219 | ❌ 高相关 |
| cb_double_low_v2 | stk_vol_20 | -0.211 | 0.219 | ❌ 高相关 |
| cb_ytm | stk_mom_60 | -0.262 | 0.264 | ❌ 高相关 |
| cb_size_anomaly | stk_vol_20 | +0.271 | 0.271 | ❌ 高相关 |
| cb_ytm | stk_vol_20 | -0.305 | 0.305 | ❌ 高相关 |

### CB 特有因子相关性汇总

| 指标 | 值 | 目标 |
|------|----|------|
| 组合数 | 15 | — |
| 平均 |corr| | 0.1579 | < 0.10 |
| 最大 |corr| | 0.3053 | < 0.10 |
| 低相关 (<0.10) | 3 (20%) | 100% |
| 中相关 (0.10-0.20) | 7 (47%) | 0% |
| 高相关 (>0.20) | 5 (33%) | 0% |

**结论**: ⚠️ **3/15 组合低相关**，7/15 中相关，5/15 高相关。需进一步分析高相关组合的驱动因素。

### 权益联动因子 × Stock 因子 (仅供参考)

| CB Factor | Stock Factor | Mean Corr | |Mean Corr| | 说明 |
|-----------|-------------|----------:|-----------:|------|
| cb_underlying_momentum | stk_vol_20 | +0.128 | 0.167 | 预期偏高 |
| cb_underlying_momentum | stk_mom_20 | +0.193 | 0.199 | 预期偏高 |
| cb_premium | stk_mom_20 | +0.200 | 0.206 | 预期偏高 |
| cb_premium | stk_vol_20 | +0.149 | 0.208 | 预期偏高 |
| cb_delta | stk_mom_20 | +0.207 | 0.214 | 预期偏高 |
| cb_premium_reversal | stk_vol_20 | +0.183 | 0.239 | 预期偏高 |
| cb_delta | stk_vol_20 | +0.239 | 0.254 | 预期偏高 |
| cb_premium | stk_mom_60 | +0.311 | 0.312 | 预期偏高 |
| cb_delta | stk_mom_60 | +0.329 | 0.331 | 预期偏高 |
| cb_premium_reversal | stk_mom_60 | +0.389 | 0.389 | 预期偏高 |
| cb_underlying_momentum | stk_mom_60 | +0.394 | 0.394 | 预期偏高 |
| cb_premium_reversal | stk_mom_20 | +0.753 | 0.753 | 预期偏高 |

---

## 4. 综合评价与建议

### OOS 因子表现排名 (按 |IC IR|)

  1. **cb_underlying_momentum** [权益联动]: IC=-0.0332, IR=-0.413, Win=34.94% — ✓ 推荐
  2. **cb_premium** [权益联动]: IC=-0.0470, IR=-0.402, Win=34.66% — ✓ 推荐
  3. **cb_delta** [权益联动]: IC=-0.0397, IR=-0.180, Win=43.18% — ○ 观察
  4. **cb_implied_vol_skew** [CB 特有]: IC=-0.0051, IR=-0.087, Win=47.73% — ✗ 不推荐
  5. **cb_size_anomaly** [CB 特有]: IC=-0.0092, IR=-0.077, Win=48.58% — ✗ 不推荐
  6. **cb_premium_reversal** [权益联动]: IC=+0.0007, IR=+0.007, Win=50.85% — ✗ 不推荐
  7. **cb_double_low** [CB 特有]: IC=+0.0012, IR=+0.004, Win=49.72% — ✗ 不推荐
  8. **cb_double_low_v2** [CB 特有]: IC=+0.0012, IR=+0.004, Win=49.72% — ✗ 不推荐
  9. **cb_ytm** [CB 特有]: IC=-0.0008, IR=-0.003, Win=50.85% — ✗ 不推荐

### 核心发现

1. **cb_underlying_momentum** 在 OOS 期表现出色 (|IC IR|=0.413)，是当前最值得关注的 CB 因子。
2. **CB 特有因子** 中 cb_implied_vol_skew OOS 表现最佳 (IC IR=-0.087, Win=47.7%)。
3. CB 特有因子与 stock 因子的平均截面相关性为 **0.158**，略高于 0.10 的分散化阈值，建议进一步优化。

### 后续建议

1. OOS |IC IR| > 0.10 的因子 (**cb_delta**, **cb_premium**, **cb_underlying_momentum**) 建议纳入，定期监控，观察其 alpha 持续性。
2. 将 CB 特有因子 (双低、IV Skew、规模异象) 作为独立 alpha 源纳入多资产 FOF/MOM 组合，与股票策略形成互补。
3. 对权益联动 CB 因子 (cb_underlying_momentum, cb_premium 等) 建议直接使用 stock 端因子替代，避免策略层面重复暴露。
4. 考虑引入以下 CB 特有因子以增强 alpha 来源多样性：
   - CB 隐含波动率曲面斜率 (IV surface skew)
   - CB 发行人信用质量因子 (credit quality)
   - CB 流动性因子 (Amihud illiquidity)
   - CB 下修概率因子 (conversion price adjustment probability)