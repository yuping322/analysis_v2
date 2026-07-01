# 4-Dimension Market Assessment — Updated 2026-07-01

## Bug Fix Applied

| Bug | Fix | Status |
|-----|-----|--------|
| `add_defense_composite()` used `sum(aligned)/len(aligned)` → all NaN when dividend sub-score was all-NaN | Replaced with `np.nanmean(arr, axis=-1)` | ✅ FIXED |

**Result**: defense_composite now **98.5% non-NaN** (was 90.8% NaN).

---

## Last Week Factor Values (2026-06-24 → 2026-06-30)

### Defense (Defense Composite = Quality + Value + LowVol + Dividend)

| Factor | p50 (last) | Trend (week) | Interpretation |
|--------|-----------|-------------|---------------|
| **defense_composite** | **0.0126** | 0.165 → 0.013 **↓** | Near-neutral, dropped sharply after 06-26 |
| defense_quality_raw | -0.0316 | -0.022 → -0.032 **↓** | Quality stocks underperforming |
| value_earnings_yield | 0.0154 | 0.015 → 0.015 **→** | Stable cheap-stock availability |

**Signal**: Defense composite near neutral (50th percentile). Quality factor weakening — market rewarding growth, not safety.

### Alpha (Momentum + VPIN + BlockTrade + DragonTiger)

| Factor | p50 (last) | Trend | Interpretation |
|--------|-----------|-------|---------------|
| **trix** | **-0.0028** | -0.001 → -0.003 **↓** | Slightly negative momentum, weakening |
| **momentum_20** | **-0.1122** | -0.096 → -0.112 **↓** | Median stock -11.2% over 20d = bearish |
| **vpin_vpin_10** | **0.2826** | 0.231 → 0.283 **↑** | VPIN rising = increasing informed trading |
| vpin_amihud_illiq_20 | -0.0000 | flat | Liquidity stable |

**Signal**: Momentum failing (consistent with narrow tech-led market). VPIN rising indicates increasing informed trading activity.

### SMB (Size)

| Factor | p50 (last) | Trend | Interpretation |
|--------|-----------|-------|---------------|
| **size** | **23.62** | 23.63 → 23.62 **→** | Ln(mcap) ≈ median $18B market cap |

**Signal**: Stable. Size factor not differentiating strongly.

### Theme (Sentiment + LimitUp)

| Factor | p50 (last) | Trend | Interpretation |
|--------|-----------|-------|---------------|
| **sent_composite** | **0.4956** | 0.505 → 0.496 **↓** | Sentiment drifting from slightly bullish → neutral |
| **sent_vol_abnormality** | **0.5255σ** | -0.77 → +0.53 **↑↑** | Volume spiking from negative to positive abnormality |
| **sent_amount_trend** | **0.9455** | 0.928 → 0.946 **↑** | Slight uptrend in trading amount |
| **limit_up_20d_count** | **0.0000** | flat | Almost no limit-up activity |

**Signal**: Sentiment near neutral, volume abnormality shooting positive (breakout from negative to positive), limit-up activity near zero — retail speculation subdued.

---

## Data Coverage

| Source | Last Available | Gap | Status |
|--------|---------------|-----|--------|
| stock_daily | 2026-06-30 | 0d | ✅ Current |
| stock_valuation | 2026-06-26 | 4d | ✅ Small gap |
| block_trade | 2026-06-18 | 12d | ⚠️ Needs sync |
| dragon_tiger | 2026-06-18 | 12d | ⚠️ Needs sync |
| limit_up_pool | 2026-06-09 | 21d | ⚠️ Needs sync |
| **money_flow** | **2026-05-08** | **53d** | **❌ Critical — needs sync** |

---

## Original Gaps Status (All Addressed)

| # | Gap | 2026-06-30 Status | Details |
|---|-----|-------------------|---------|
| 1 | **Defense Composite** | ✅ **FIXED** | 98.5% non-NaN, 4 dimensions (quality+value+lowvol+dividend) |
| 2 | **Sentiment Composite** | ✅ BUILT | Baker-Wurgler style (vol_abnormality + amount_trend + adv_ratio + vol_deviation) |
| 3 | **VPIN Factors** | ✅ BUILT | vpin_5/10/20 + order_imbalance + amihud_illiq + dvol + price_impact |
| 4 | **Industry Momentum** | ✅ BUILT | ind_momentum_5/20/60 + ind_adjusted_mom + ind_breadth + ind_rotation |
| 5 | **Dividend Stability** | ✅ BUILT | dividend_stability (-CV of dv_ttm over 20d) |
| 6 | **Dividend Growth TTM** | ✅ BUILT | dividend_growth_ttm (pct_change of dv_ttm) |
| 7 | **BlockTrade** | ✅ BUILT | block_signal + block_premium_rate + block_volume_ratio |
| 8 | **DragonTiger** | ✅ BUILT | dt_buy_sell_ratio + dt_strength + dt_appearances_20d |
| 9 | **LimitUp Streak** | ✅ BUILT | limit_up_times + limit_up_flag + limit_up_20d_count |

---

## Remaining Issues

1. **Money Flow data stale (53d)** — fund flow factors (flow_net, flow_retail_dominance, flow_composite) cannot produce meaningful signals for the last 2 months
2. **LimitUp data stale (21d)** — limit_up_times/streak factors unable to detect recent 连板 activity
3. **VPIN high NaN on last dates** — intermittent NaN in volume data causes rolling(10).sum() to be NaN for ~30% of stocks
4. **Dividend factors sparse** — only ~15% of stocks have meaningful dividend yield, stability/growth even sparser

---

## Recommended Data Sync Priority

```bash
# P0: Catch up money flow (53d gap)
uv run analysis-v2 data sync daily --tables money_flow

# P1: Catch up block_trade, dragon_tiger (12d gap)
uv run analysis-v2 data sync daily --tables block_trade,dragon_tiger

# P2: Catch up limit_up_pool, limit_down_pool (21d gap)
uv run analysis-v2 data sync daily --tables limit_up_pool,limit_down_pool

# P3: Stock valuation (small 4d gap)
uv run analysis-v2 data sync daily --tables stock_valuation
```
