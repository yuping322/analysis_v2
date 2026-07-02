# Trend/Momentum Factor Analysis
> **状态**: 活跃 | **类别**: 分析报告 | **更新**: 2026-07-02

## 1. Factors Inventory

### 1.1 Time-Series Momentum (Raw Price Change)

| Factor | Horizon | Definition | Source |
|--------|---------|------------|--------|
| `momentum_10` | 10d | `Close_t - Close_{t-10}` (price difference, not %) | `technical.py` |
| `roc_6,10,12,20,60,120` | 6/10/12/20/60/120d | `(Close_t / Close_{t-n} - 1) × 100` | `technical.py` |
| `fifty_two_week_close_rank` | 250d | % of past 250d closes ≤ current close | `momentum.py` |
| `price_1m,3m,1y` | 21/61/250d | `Close / SMA(N) - 1` (deviation from moving avg) | `momentum.py` |

Properties: Long-horizon ROC (60, 120) is classical time-series momentum. The 52-week price rank is a non-parametric variant — it measures *where* price sits in its historical distribution rather than *how much* it moved.

### 1.2 Cross-Sectional / Relative Momentum

| Factor | Horizon | Definition | Source |
|--------|---------|------------|--------|
| `rank_1m` | 20d | Cross-sectional percentile rank of 20d return across all stocks | `momentum.py` |
| `industry_relative_momentum_20` | 20d | Stock 20d return minus industry 20d return | `portfolio_industry_momentum.py` |
| `industry_relative_momentum_60` | 60d | Same, 60d window | `portfolio_industry_momentum.py` |
| `industry_rotation_score` | 20d | Percentile rank of industry 20d return among 31 Shenwan Level-1 industries | `portfolio_industry_momentum.py` |

Properties: `rank_1m` is true Jegadeesh-Titman style cross-sectional momentum (within-sample rank). The industry-relative variants strip out industry beta, isolating the stock-specific momentum component. Rotation score captures sector-level momentum flows.

### 1.3 Moving Average Based (Trend Following)

| Factor | Definition | Source |
|--------|------------|--------|
| `ma_5,10,20,60,120` | SMA of close | `technical.py` |
| `ema_5,10,12,20,26` | EMA of close | `technical.py` |
| `mac_5,10,20,60,120` | `SMA(N) / Close` (ratio > 1 → price below MA → bearish) | `technical.py` |
| `emac_5,10,12,20,26,60,120` | `EMA(N) / Close` | `technical.py` |
| `bias_5,6,10,12,20,24,60` | `(Close - MA(N)) / MA(N) × 100` | `technical.py` |
| `price_1m,3m,1y` | `Close / SMA(N) - 1` | `momentum.py` |

Properties: The ratio variants (MAC, EMAC) are scale-free. BIAS measures deviation in %, directly comparable across stocks. The paired MA factors at 5/10/20/60/120 form a "moving average ribbon" for crossover signals.

### 1.4 MACD Based

| Factor | Definition | Source |
|--------|------------|--------|
| `macd` | 3-column: DIF, DEA, histogram | `technical.py` |
| `macdc` | `histogram / Close` (normalized) | `technical.py` |

Properties: MACD = EMA(12) - EMA(26), DEA = EMA(DIF, 9), Hist = 2 × (DIF - DEA). `macdc` normalizes by price for cross-sectional comparability. The MACD histogram measures trend acceleration/deceleration.

### 1.5 DMI/ADX Based (Trend Strength)

| Factor | Definition | Source |
|--------|------------|--------|
| `ADX` (expression) | `indicators.adx(high, low, close, 14)` | `expression/functions.py` |
| `talib_ADX_14`, `talib_ADXR_14/21` | TA-Lib ADX/ADXR | `factor_batch/panel_utils.py` |

Properties: ADX is *not* directional — it measures trend strength regardless of direction. ADXR is smoothed ADX. Used in `signals/regime.py` for trend/ranging regime detection (threshold = 25).

### 1.6 Linear Regression Slope Based

| Factor | Window | Definition | Source |
|--------|--------|------------|--------|
| `plrc_6` | 6d | Normalized OLS slope: `close/mean(close) = β·t + α` | `momentum.py` |
| `plrc_12` | 12d | Same, 12d window | `momentum.py` |
| `plrc_24` | 24d | Same, 24d window | `momentum.py` |

Properties: Normalizes by mean price to make slope comparable across stocks (scale-free). Equivalent to fitting a trend line to standardized prices. PLRC = Price Linear Regression Coefficient.

### 1.7 TRIX (Triple Exponential Moving Average)

| Factor | Window | Definition | Source |
|--------|--------|------------|--------|
| `trix_5` | 5d | Triple EMA: `EMA(EMA(EMA(close,5),5),5)`, then % change | `momentum.py` |
| `trix_10` | 10d | Same, 10d window | `momentum.py` |

Properties: Triple smoothing eliminates noise more aggressively than MACD. Measures *trend acceleration*, not just direction. Each EMA layer reduces lag by ≈50%.

### 1.8 BBI (Bull and Bear Index)

| Factor | Definition | Source |
|--------|------------|--------|
| `bbic` | `(MA3+MA6+MA12+MA24)/4 / Close`, clipped to [-20, 20] | `momentum.py` |

Properties: Composite of 4 moving averages (3/6/12/24). Equivalent to a multi-timeframe trend composite. BBIC normalizes by close for cross-sectional use.

### 1.9 Aroon

| Factor | Definition | Source |
|--------|------------|--------|
| `aroon_up_25` | `(25 - DaysSinceHigh) / 25 × 100` | `momentum.py` |
| `aroon_down_25` | `(25 - DaysSinceLow) / 25 × 100` | `momentum.py` |

Properties: Measures *how recently* price made a new high/low. Not magnitude-based. Aroon Up > 70 → strong uptrend. High-low spread > 50 → trending regime.

### 1.10 CCI (Commodity Channel Index)

| Factor | Window | Definition | Source |
|--------|--------|------------|--------|
| `cci_10,15,20,88` | 10/15/20/88 | `(TP - SMA(TP)) / (0.015 × MAD(TP))` | `momentum.py` |

Properties: Measures deviation from statistical norm. Functions as both trend and mean-reversion signal (dual nature). CCI > +100 = strong momentum (but also overbought).

### 1.11 CR20 (Energy Ratio)

| Factor | Window | Definition | Source |
|--------|--------|------------|--------|
| `cr_20` | 20d | `Σrise / Σfall × 100` where rise = max(high - mid, 0), fall = max(mid - low, 0) | `momentum.py` |

Properties: Measures buying vs selling pressure over 20d. > 100 = buying pressure dominant. Less known outside Chinese markets.

### 1.12 Bull/Bear Power (Elder Ray)

| Factor | Definition | Source |
|--------|------------|--------|
| `bull_power` | `(High - EMA(13)) / Close` | `momentum.py` |
| `bear_power` | `(Low - EMA(13)) / Close` | `momentum.py` |

Properties: Alexander Elder's force index. Bull Power > 0 = buyers in control. Bear Power < 0 = sellers in control. Intersection of the two signals trend exhaustion.

### 1.13 MASS Index (梅斯线)

| Factor | Parameters | Definition | Source |
|--------|------------|------------|--------|
| `mass` | N1=9, N2=9, M=25 | `Σ(EMA(HL_spread,9) / EMA(EMA(HL_spread,9),9), 25)` | `momentum.py` |

Properties: Reversal warning indicator (not trend-following). Rapid rise above 27 warns of impending reversal. Contrarian — it predicts trend *exhaustion*, not continuation.

### 1.14 Price-Volume Trend Factors

| Factor | Definition | Source |
|--------|------------|--------|
| `single_day_vpt` | `Return_t × Volume_t` | `momentum.py` |
| `single_day_vpt_6` | SMA(VPT, 6) | `momentum.py` |
| `single_day_vpt_12` | SMA(VPT, 12) | `momentum.py` |
| `volume_1m` | `(Volume / SMA(Volume,20)) × SMA(Return,20)` | `momentum.py` |

Properties: VPT combines return magnitude with volume confirmation. Volume_1m is a volume-weighted momentum signal — high when both volume and average return are elevated.

### 1.15 KDJ (Chinese Stochastic Oscillator)

| Factor | Definition | Source |
|--------|------------|--------|
| `kdj` | 3-column: K, D, J lines | `technical.py` |

Properties: Variant of stochastic oscillator widely used in A-share markets. J = 3K - 2D provides more sensitive signals. Not strictly trend/momentum — has mean-reversion properties too.

---

## 2. Economic Rationale for Trend Alpha

### 2.1 Behavioral Explanations

**Underreaction (slow information diffusion):**
- Hong & Stein (1999): Information diffuses gradually across investors. Private information → initial underreaction → gradual price adjustment → positive serial correlation.
- **Status:** Most empirically supported. Explains short-to-medium horizon momentum (1-12 months). A-share evidence: information travels slower due to retail dominance, amplifying this channel.

**Anchoring:**
- Investors anchor to recent prices or purchase prices. When new information arrives, they adjust estimates insufficiently → prices drift.
- **Status:** Well-documented in experimental settings. Harder to isolate in field data because it co-occurs with other biases.

**Herding:**
- Institutional and retail investors buy what has gone up (feedback trading), pushing prices beyond fundamental value → trend continuation.
- **Status:** More of a *propagation* mechanism than an *initiation* one. Herding amplifies trends started by fundamentals or underreaction.

**Disposition Effect (Shefrin & Statman, 1985):**
- Investors sell winners too early (lock in gains) and hold losers too long (hope for recovery). This *delays* price discovery in both directions, creating temporary underreaction.
- **Status:** explains why momentum reverses at very long horizons (12+ months), but predicts *selling pressure* on winners, which should weaken momentum. Net effect unclear.

**Representativeness Heuristic:**
- Investors extrapolate recent past too far into the future → overreaction → continuation, then eventual reversal.
- **Status:** Explains long-run reversal (De Bondt & Thaler, 1985) better than medium-term momentum.

### 2.2 Structural Explanations

**Order Flow Fragmentation:**
- Markets are not frictionless. Large trades split across time → delayed price impact → serial correlation in order flow → serial correlation in returns.
- **Status:** Explains very short-horizon momentum (days to weeks). Less relevant for 6-12 month horizons.

**Delayed Price Discovery:**
- Stocks with higher information ambiguity (small caps, high-idiosyncratic-volatility) have slower information incorporation → stronger momentum.
- **Status:** Confirmed. Momentum is stronger in stocks with higher analyst forecast dispersion, higher IVOL, smaller market cap.

**Market Frictions:**
- Transaction costs, short-sale constraints, and limited attention prevent arbitrageurs from fully exploiting momentum → momentum persists as an equilibrium phenomenon.
- **Status:** Important for explaining *why momentum survives* despite being well-known. Not an explanation for why it exists.

### 2.3 Risk-Based Explanations

**Trend as Crash Risk Premium:**
- Momentum strategies have negative skew — they crash during sharp reversals (e.g., 2009). The momentum premium compensates for bearing this crash risk.
- **Evidence:** Mixed. Momentum does have crash risk, but the premium is too large relative to crash risk magnitude. Also, crash risk is concentrated in the short leg (losers), not the long leg (winners).

**Trend as Liquidity Risk Premium:**
- Winners attract more liquidity; losers become illiquid. The momentum premium compensates the liquidity provision.
- **Evidence:** Partial. Pastor & Stambaugh (2003) show liquidity risk is priced, but it does not fully explain momentum.

**Macroeconomic Risk:**
- Momentum profits are higher following expansions and lower following recessions (Chordia & Shivakumar, 2002). This suggests a business-cycle component.
- **Evidence:** Disputed. Griffin, Ji & Martin (2003) find momentum is not explained by macroeconomic risk.

### 2.4 Which Theories Actually Make Economic Sense?

**Strongest: Underreaction + Herding (combined)**

The most coherent story is a two-stage process:
1. **Initiation:** Gradual information diffusion (Hong & Stein) and anchoring cause initial underreaction to news.
2. **Propagation:** Feedback trading / herding by momentum-chasing investors pushes prices beyond fundamental value.
3. **Termination:** Eventually, arbitrageurs step in (or fundamentals revert), causing the longer-term reversal.

This nested theory explains: (a) why momentum exists at 3-12 month horizons, (b) why it reverses at 24+ months, (c) why it is stronger in stocks with higher information frictions, and (d) why crash risk is asymmetric.

**Weakest: Pure Risk-Based**

Bearing crash risk or liquidity risk is unlikely to be the *primary* explanation, because:
- Momentum profits are large relative to any reasonable risk premium.
- Momentum is present in futures, currencies, and commodities where risk channels differ.
- The time-series behavior of momentum profits does not align with business cycle risk factors.

---

## 3. Is It Real Alpha or Not?

### 3.1 ROC / Time-Series Momentum (roc_6 to roc_120)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Mixed — partially true alpha, partially risk premium |
| **Decay rate** | Fast. Half-life ≈ 1-3 months for short-horizon ROC; 6-12 months for long-horizon |
| **Capacity** | High for long-horizon (120d); moderate for short-horizon (6d) due to turnover |
| **A-share specific** | Short-horizon momentum (< 1 month) tends to *reverse* in A-shares (retail-driven noise). Medium horizon (3-12 month) positive but weaker than US. |
| **Verdict** | Real alpha but heavily crowded. Most of the premium has been traded away since 2010s. The remaining edge comes from (a) A-share specific implementation nuances, (b) combining with volume confirmation, (c) regime-dependent timing (momentum works in trending regimes, fails in choppy ones). |

### 3.2 Cross-Sectional / Rank Momentum (rank_1m, industry-relative)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Yes — classical Jegadeesh-Titman alpha |
| **Decay rate** | Moderate. 3-6 month half-life. Reverses at 12+ months |
| **Capacity** | High. Thousands of stocks, low-per-name turnover |
| **A-share specific** | CS momentum exists but is weaker than US (Novy-Marx, 2012). Industry-relative variants perform better because A-share momentum is largely driven by sector rotation. |
| **Verdict** | The most robust momentum factor. Even after 30 years of discovery, CS momentum generates 5-8% p.a. globally. Industry-relative is the smart version — it strips out sector noise which is large in A-shares. The rotation score adds orthogonal value by capturing sector-level fund flows. |

### 3.3 Moving Average Deviation / BIAS

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Very low — these are close to AR(1) of price. The signal is mostly redundant with raw ROC. |
| **Decay rate** | Days to weeks |
| **Capacity** | High |
| **A-share specific** | BIAS has a dual nature: extreme values (|BIAS| > 10%) predict mean reversion, not continuation. This makes BIAS a poor pure-momentum factor — it mixes trend-following and contrarian signals. |
| **Verdict** | Not standalone alpha. Use only as input to combination signals (e.g., BIAS + volume + ADX). On its own, it is a data-mining artifact of re-packaging ROC with a different normalization. |

### 3.4 MACD / MACDC

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Low. MACD is widely known and traded. |
| **Decay rate** | Weeks. MACD crossover signals decay extremely fast post-publication. |
| **Capacity** | Moderate |
| **A-share specific** | MACD is one of the most popular indicators among Chinese retail traders. This creates self-fulfilling signals but also front-running risk. The normalized version (macdc) is slightly better because it enables cross-sectional comparisons. |
| **Verdict** | MACD's alpha is not from its information content but from its *coordination value* — it generates self-fulfilling signals because many traders act on it. This is fragile alpha: it disappears if the consensus shifts to a different indicator. |

### 3.5 ADX / Trend Strength

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Not alpha alone — it is a *conditioning variable*, not a signal. |
| **Decay rate** | Slow (conditioning variables decay slowly) |
| **Capacity** | Unlimited |
| **A-share specific** | ADX is underused in A-shares relative to MA crossovers and MACD. It adds genuine value by filtering regimes. |
| **Verdict** | ADX is not a factor to trade directly. It is a regime filter. The alpha comes from *conditioning* other signals on ADX — e.g., only trade ROC signals when ADX > 25. This is the most intellectually honest use and likely the most profitable. |

### 3.6 PLRC (Linear Regression Slope)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Low. Highly correlated with ROC over the same window. |
| **Decay rate** | Days to weeks |
| **Capacity** | High |
| **A-share specific** | PLRC smooths noise better than raw ROC for short windows (6d, 12d). The normalization (divide by mean price) makes it cross-sectionally comparable. |
| **Verdict** | Redundant with ROC for all practical purposes. If you have ROC(6), PLRC(6) adds negligible information. The only advantage is the normalization for cross-sectional ranking. |

### 3.7 TRIX

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Low. Triple smoothing = triple lag. The signal is too slow for anything but long-term trend following. |
| **Decay rate** | Slow (months) |
| **Capacity** | High |
| **A-share specific** | TRIX is less followed than MACD in A-shares, which gives it some informational edge. |
| **Verdict** | TRIX is a lagging indicator of trend acceleration. It is a "confirmation" factor, not a "prediction" factor. Use it to avoid false signals rather than to generate entries. |

### 3.8 Aroon

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Very low. Simple counting statistic — no magnitude information. |
| **Decay rate** | Days |
| **Capacity** | High |
| **A-share specific** | Aroon is rarely used in A-shares. However, the "days since high/low" concept is useful for detecting breakouts. |
| **Verdict** | Weak factor on its own. Aroon Up + Aroon Down spread combined with volume can detect breakout/breakdown. But the spread = 1 - Aroon Down - Aroon Up already loses information. Not recommended as a standalone factor. |

### 3.9 CCI

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Mixed — depends on horizon |
| **Decay rate** | Days |
| **Capacity** | High |
| **A-share specific** | CCI(88) is genuinely useful for long-cycle regime detection. CCI(10/15/20) is mostly noise. |
| **Verdict** | Short CCI is oscillating noise — buy/sell signals at ±100 are unreliable in trending markets. Long CCI (88) works as a *slow* momentum indicator. The constant 0.015 denominator means it is not truly normalized across stocks — use with caution in cross-sectional contexts. |

### 3.10 BBI (bbic)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Low. Composite MA is still just MA — no new information. |
| **Decay rate** | Weeks |
| **Capacity** | High |
| **A-share specific** | BBI is Chinese-origin and widely followed by retail. Self-fulfilling like MACD. |
| **Verdict** | Redundant with the individual MA factors (ma_3, 6, 12, 24) or MAC(3,6,12,24) averaged. Only useful as a summary statistic to reduce dimensionality. |

### 3.11 Bull/Bear Power

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Low. Closely related to price position relative to EMA. |
| **Decay rate** | Days |
| **Capacity** | High |
| **A-share specific** | Useful for detecting intra-period strength (high vs. close relationship) |
| **Verdict** | The insight is that *intra-period* range (high/low vs. EMA) reveals hidden strength/weakness that close-only momentum misses. However, the signal is noisy. Smoothed versions would be more useful. |

### 3.12 VPT / Volume-Volume Momentum (volume_1m)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Moderate — volume confirmation adds orthogonal information |
| **Decay rate** | Weeks |
| **Capacity** | High |
| **A-share specific** | Volume is extremely informative in retail-dominated A-shares. Price moves without volume are unreliable. |
| **Verdict** | VPT and volume_1m are among the most promising factors in this category. They combine price direction with volume confirmation. In A-shares, volume confirms retail herding (which drives trends). A pure price momentum signal can be noise; a price+volume momentum signal is more reliable. |

### 3.13 MASS Index

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Not alpha — this is a reversal predictor (contrarian to momentum) |
| **Decay rate** | N/A (not a directional signal) |
| **Capacity** | High |
| **A-share specific** | Useful as a regime switch warning |
| **Verdict** | MASS predicts trend *exhaustion*, not continuation. In a pure trend/momentum portfolio, MASS should be given a *negative* weight — it is a hedge against momentum crash risk. |

### 3.14 Industry Momentum (rotation_score)

| Assessment | Detail |
|------------|--------|
| **Alpha?** | Yes — sector momentum is a distinct source from stock momentum |
| **Decay rate** | Slow (3-6 months for sector trends) |
| **Capacity** | Very high (broad sector ETFs) |
| **A-share specific** | A-shares exhibit strong sector rotation dynamics driven by policy and retail flows. This is arguably stronger than stock-level momentum. |
| **Verdict** | The highest-quality momentum factor in this system. Industry rotation combined with stock-level relative strength (irm_20/60) forms a complete sector-stock momentum pair. The rotation score is a natural input for sector-timing strategies. |

### Summary Matrix

| Factor Category | True Alpha? | Risk Premium? | Mining Artifact? | Decay | Capacity | Recommendation |
|-----------------|-------------|---------------|------------------|-------|----------|---------------|
| ROC (short, ≤20d) | No | No | Yes | Days | High | Avoid (reverses in A-shares) |
| ROC (medium, 60-120d) | Partial | Yes | No | Months | High | Use — conditioned on ADX |
| Rank CS Momentum | Yes | Partial | No | Months | High | Core factor |
| Industry Momentum | Yes | No | No | Months | Very High | Core factor |
| MA Deviation/BIAS | No | No | Yes | Days | High | Redundant with ROC |
| MACD | No | No | Yes | Weeks | Moderate | Self-fulfilling, fragile |
| ADX (conditioning) | N/A | N/A | N/A | Slow | Unlimited | Essential regime filter |
| PLRC | No | No | Yes | Days | High | Redundant with ROC |
| TRIX | No | No | Yes | Slow | High | Lagging, for confirmation |
| Aroon | No | No | Yes | Days | High | Weak standalone |
| CCI | Partial | No | Yes | Days | High | Only CCI(88) useful |
| Bull/Bear Power | Partial | No | No | Days | High | Hidden intra-period info |
| VPT / Volume_1M | Yes | No | No | Weeks | High | **Best price-volume factor** |
| MASS | Contrarian | Partial | No | N/A | High | Use as crash hedge |

---

## 4. Key Academic References

### Foundational Papers

| Paper | Key Finding | Relevance to This System |
|-------|-------------|--------------------------|
| Jegadeesh & Titman (1993) — "Returns to Buying Winners and Selling Losers" | CS momentum: top decile winners outperform bottom decile losers by ~1%/month over 3-12 month holding periods | Directly maps to `rank_1m` |
| Moskowitz, Ooi & Pedersen (2012) — "Time Series Momentum" | TSMOM: a security's own past 12-month return predicts its future return across 58 futures markets | Directly maps to `roc_60`, `roc_120`, `price_1y` |
| Asness, Moskowitz & Pedersen (2013) — "Value and Momentum Everywhere" | Momentum is pervasive across asset classes (equities, bonds, currencies, commodities) | Supports the cross-asset validity of all momentum factors |
| Carhart (1997) — "On Persistence in Mutual Fund Performance" | Added a momentum factor (WML) to the Fama-French 3-factor model | Industry standard for momentum-adjusted returns |

### Behavioral

| Paper | Key Finding |
|-------|-------------|
| Hong & Stein (1999) — "A Unified Theory of Underreaction, Momentum Trading, and Overreaction" | Gradual information diffusion + momentum traders → initial underreaction followed by overreaction |
| Daniel, Hirshleifer & Subrahmanyam (1998) — "Investor Psychology and Security Market Under- and Overreactions" | Investor overconfidence and biased self-attribution → short-term momentum, long-term reversal |
| Barberis, Shleifer & Vishny (1998) — "A Model of Investor Sentiment" | Conservatism → underreaction → momentum; representativeness → overreaction → reversal |
| Grinblatt & Han (2005) — "The Disposition Effect and Momentum" | The disposition effect generates a spread between price and fundamental value that predicts returns |

### Risk-Based

| Paper | Key Finding |
|-------|-------------|
| Chordia & Shivakumar (2002) — "Momentum, Business Cycle, and Time-Varying Expected Returns" | Momentum profits explained by business cycle variables |
| Pastor & Stambaugh (2003) — "Liquidity Risk and Expected Stock Returns" | Stocks with higher liquidity beta have higher expected returns — partially explains momentum |
| Daniel & Moskowitz (2016) — "Momentum Crashes" | Momentum crashes are predictable — occur in panic states after bear markets |

### A-Share Specific

| Paper | Key Finding |
|-------|-------------|
| Pan, Tang & Xu (2013) — "Momentum in the Chinese Stock Market" | CS momentum exists but is weaker than US; reverses faster |
| Cakici, Chatterjee & Topyan (2015) — "Momentum in Emerging Markets" | A-share momentum is present but not as strong as developed markets |
| Liu, Stambaugh & Yuan (2019) — "Size and Value in China" | China-specific factor model; momentum is distinct but interacts with state-ownership and size |

### Implementation & Capacity

| Paper | Key Finding |
|-------|-------------|
| Novy-Marx (2012) — "Is Momentum Really Momentum?" | Intermediate horizon (7-12 months) momentum is stronger than short horizon — industry momentum important component |
| Goyal & Wahal (2015) — "Is Momentum an Echo?" | Momentum returns are clustered around earnings announcements — consistent with underreaction to earnings news |
| Korajczyk & Sadka (2004) — "Are Momentum Profits Robust to Trading Costs?" | Momentum survives transaction costs but capacity is limited (~$5B for long-short) |
