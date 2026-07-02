# Data-Invariant Relationships & Factor Mining Methodology
> **状态**: 活跃 | **类别**: 领域设计 | **更新**: 2026-07-02

## PART 1: Data-Invariant Relationships

### Core Insight

The most reliable alpha comes from **measuring deviations from structural relationships that cannot break**. Every relationship below has a "null hypothesis" — find assets where the null fails.

---

### 1.1 Financial Accounting Identities (100% Invariant)

| Identity | Null Hypothesis | Deviation = Alpha Signal | Existing Coverage |
|---|---|---|---|
| `A = L + E` | Assets = funded by debt + equity | Balance sheet inflation → Sloan accruals | `financials.py` has balance/income/cashflow normalizers |
| `CFO ≠ Net Profit` | CFO must differ from NP (accruals exist) | Large gap = earnings quality concern | `ACCA` in `style_quality.py` (CFO/A - ROA) |
| `ROE = ROA × Leverage` | DuPont identity must hold | High ROE but low ROA = financial engineering, not quality | Components exist but **no DuPont decomposition factor** |
| `ΔRevenue × ΔMargin × ΔLeverage = ΔROE` | ROE change decomposes cleanly | When components tell different stories | **MISSING** — this would be a powerful diagnostic |
| `Revenue growth ≠ Quality growth` | Growing revenue should grow profit | Revenue up, margins down = price competition, not quality | `degm_ttm` in `style_quality.py` tracks margin trend |

**Actionable gaps:**

1. **DuPont decomposition factor** (`style_quality.py`): `ROE = NPM × AT × EM` where:
   - NPM = Net Profit / Revenue
   - AT = Revenue / Assets  
   - EM = Assets / Equity
   - Three sub-components let us pinpoint ROE driver: margin expansion vs. asset turnover vs. leverage.
   - Already have all components (`roa_ttm`, `roe_ttm`, total_assets, total_equity, revenue, net_profit).

2. **Earnings quality composite** (new `style_quality.py` factor):
   - `ACCA` + `DSRI` + `GMI` + `LVGI` + `SGAI` + `SGI` from M-Score
   - Already have all 6 components in `style_quality.py` — just need a composite `BeneishMScore` factor.

---

### 1.2 Economic Laws (Highly Invariant)

| Law | Null | Deviation | System State |
|---|---|---|---|
| Law of One Price | Same risk → same expected return | Pairs/ETF arbitrage | `signals/divergence.py` has cointegration signals |
| Risk-Return Tradeoff | Higher β → higher return | Low-vol anomaly (low β outperforms) | `barra.py` has `beta` factor |
| Present Value | `P = Σ CF / (1+r)^t` | Value anomalies | `barra.py` has `book_to_price`, `earnings_yield` |
| No Free Lunch | Persistent anomalies get arbitraged | Anomaly decay monitoring | `evaluation/factor_quality/` has IC decay tracking |

**Key invariant**: The **direction** of these relationships may flip (e.g., value premium varies), but the **existence** of the relationship is structural. The mechanism (mean reversion, discount rate adjustment) always exists.

---

### 1.3 Behavioral Constants (Slowly Evolving)

| Bias | Mechanism | Factor Expression | Existing |
|---|---|---|---|
| Loss aversion | Losses hurt 2x gains | Disposition effect → momentum + reversal | `momentum.py` has trend + reversal |
| Anchoring | Anchor on recent prices | Support/resistance, round-number effects | `signals/support_resistance.py` exists |
| Herding | Follow the crowd | Momentum initiation, then reversal | `momentum.py` price_1m/3m/1y |
| Overconfidence | Overestimate skill | Excessive trading, IPO overvaluation | `sentiment.py` has psychological indicators |

**Invariance claim**: These biases are **hardwired** into human cognition. They cannot be arbitraged away because new market participants inherit the same biases. The **magnitude** varies by market maturity (A-share retail dominance = stronger effects), but the **direction** is universal.

---

### 1.4 Statistical Invariants

| Phenomenon | Evidence | Factor Usage | System State |
|---|---|---|---|
| Volatility clustering (Engle 1982) | High vol → high vol | GARCH, vol forecasting | `volatility_extended.py` has vol factors |
| Fat tails | Excess kurtosis in all markets | Tail-risk hedging | `intraday_distribution.py` has skew/kurtosis |
| Volume-vol correlation (Karpoff 1987) | `corr(Volume, |r|) > 0` always | Price-volume divergence | `volume.py` vosc, vroc; `signals/volume_signals.py` |
| Mean reversion (weak) | Negative autocorrelation | Short-term reversal | `signals/divergence.py` |

**Actionable gap**: The **volume-vol correlation** (`|return| ~ volume`) is one of the most robust invariants in finance. Current system has components but **no dedicated bimodal volume factor** that flags when this relationship breaks (high vol + low volume = unreliable move, or low vol + high volume = accumulation).

---

### 1.5 Market Microstructure Invariants

| Invariant | Effect | Alpha Source | System State |
|---|---|---|---|
| Bid-ask bounce | Negative autocorrelation at tick level | Reversal at microstructure freq | `intraday_autocorr.py` exists |
| Price impact | Large orders move price | VPIN, order flow imbalance | `intraday_price_volume.py` exists |
| Information asymmetry | Informed traders in all markets | Adverse selection, spread widening | `signals/smart_money.py` exists |
| Spread widening pre-event | Bid-ask expands before news | Event-driven alpha | `signals/events.py` exists |

---

### 1.6 Practical Invariance Heatmap for This System

| Factor Type | Invariance | Why | Existing Module | Gap |
|---|---|---|---|---|
| SMA crosses | **HIGH** — structural | Trending markets always produce crosses | `signals/cross.py` | OK |
| Volatility (ATR, std) | **HIGH** — structural | Clustering is universal | `volatility_extended.py` | OK |
| Volume-|return| **HIGH** — structural | Karpoff 1987, always positive | Components exist | **No composite VRP factor** |
| Accruals (ACCA) | **HIGH** — accounting | CFO ≠ NP always | `style_quality.py` ACCA | OK |
| DuPont decomposition | **HIGH** — identity | ROE = NPM × AT × EM always | Components in `style_quality.py` | **No composite** |
| M-Score components | **HIGH** — accounting | All 6 ratios always computable | 6/6 exist in `style_quality.py` | **No composite** |
| Leverage (D/E) | **MED** — structural | Capital structure varies by industry | `barra.py` leverage | OK |
| Fat tails | **MED** — distributional | Always fat, skew direction varies | `intraday_distribution.py` | OK |
| Momentum (trend) | **MED** — behavioral | Trends in all markets, duration varies | `momentum.py` | OK |
| Value (BP, EP) | **MED** — economic | PV identity always holds, premium varies | `barra.py`, `style_value.py` | OK |
| Size | **LOW** — decayed | Effect significantly diminished | `barra.py` size | OK |
| Sentiment (PSY, VR) | **LOW-MED** — noisy | Behavioral constants exist but measurement noisy | `sentiment.py` | OK |

---

### 1.7 The Core Methodology: Measure Deviations from Invariant Relationships

**The principle**: For each invariant relationship, compute the expected value and measure the deviation. The deviation is where alpha lives.

```
invariant:      CFO ≈ Net Profit (long-run expected)
                ↓
measure:        ACCA = CFO/A - ROA
                ↓
interpret:      Large positive = earnings quality concern (Sloan 1996)
                Large negative = conservative accounting
```

**Concrete implementations for this system:**

| Invariant Base | Expected Relationship | Deviation Measure | Status |
|---|---|---|---|
| Accounting identity | `A = L + E` | Balance sheet bloat → asset growth anomaly | `style_quality.py` has components |
| DuPont | `ROE = NPM × AT × EM` | ROE driver decomposition | **To build** |
| Accrual reversal | `CFO + Accruals = NP` | Accruals as % of NP | ACCA exists |
| Volume-price | `Volume ↑ → |ΔP| ↑` | Volume surge without price move | **To build: VolumeConfirmation** |
| Vol clustering | `σ_t = f(σ_{t-1})` | Vol regime change (structural break) | **To build: VolRegimeChange** |
| Trend continuation | `Trend continues (momentum)` | Trend exhaustion → reversal | `momentum.py` has some |

---

## PART 2: Factor Mining Methodology

### 2.1 Approach A: Expression-Based Mining (Current GA)

**Current state** (`mining/genetic.py`):
- DEAP-based genetic programming
- Terminal set includes safe transforms (rank, zscore, log, scale, negate, sign, sqrt, inverse, delta, ROC, RSI, MACD, EMA, SMA, Bollinger, max, min, momentum, skew, kurt, std)
- Fills missing with NaN propagation
- IC-based fitness with optional rank transformation

**Known problems from system champions**:
- `market_cap / amount_ma_5` winner suggests GA discovers trivial (market cap) / (volume MA) = pseudo-flow ratio. Linearly composable from 2 existing factors.
- Unconstrained search finds hard-to-interpret combinations.
- Overfits without economic constraints.

**Improvement: Constrain to economically plausible subspaces**

Instead of allowing arbitrary combinations of ALL operators and ALL terminals, define **expression templates**:

```python
# Proposed economic constraint decorator
ECONOMIC_TEMPLATES = {
    "GARP": {
        "structure": "value + quality",          # e.g., rank(BP) + rank(ROE)
        "terminals": [PE, PB, PS, ROE, ROA, NPM],
        "allowed_ops": ["add", "subtract", "rank", "scale", "negate"],
        "forbidden_ops": ["divide", "log", "sqrt"],  # prevents market_cap / amount nonsense
    },
    "VOLUME_CONFIRMED_MOMENTUM": {
        "structure": "momentum × volume_filter",
        "terminals": [ret_20d, ret_60d, ret_120d, vol_ratio_20, vol_ratio_60],
        "allowed_ops": ["multiply", "rank", "sign"],
        "forbidden_ops": ["divide", "negate"],  # momentum direction must be preserved
    },
    "DEFENSIVE_VALUE": {
        "structure": "value + low_vol",
        "terminals": [BP, EP, CP, vol_60d, vol_120d, beta],
        "allowed_ops": ["add", "rank", "scale"],
        "forbidden_ops": ["divide", "multiply"],
    },
    "FUNDAMENTAL_REVERSAL": {
        "structure": "reversal + earnings_surprise",
        "terminals": [ret_1m, ret_3m, earnings_surprise, analyst_revision],
        "allowed_ops": ["add", "subtract", "rank", "sign"],
        "forbidden_ops": ["multiply", "divide"],
    },
}
```

**Implementation path**:
1. Add `allowed_ops` / `forbidden_ops` filter to `mining/genetic.py` mutation/crossover
2. Add economic template registry in `mining/controllib.py` (already exists — extend it)
3. GA starts with templated population; only after N generations with low fitness does it relax constraints

---

### 2.2 Approach B: Residual / Orthogonal Mining

**The idea**: The most "undiscovered" alpha is in the residual of known factors.

**For each candidate factor**:
```
Factor_raw → regress out Barra risk exposures → Factor_residual
              ↑                          ↑
        barra.py (beta, momentum,   evaluation/orthogonality.py
        size, value, vol, leverage,  (correlation matrix, ENB)
        growth, profitability)
```

**Current system readiness**:
- `barra.py` has complete CNE5/CNE6 factors (beta, momentum, residual_volatility, liquidity_barra, earnings_yield, book_to_price, size, non_linear_size, profitability, growth, leverage)
- `evaluation/orthogonality.py` computes correlation matrix and effective number of bets
- `evaluation/neutralized_ic.py` computes IC after neutralization

**What's missing**: A systematic **residual mining pipeline**:

```python
# Proposed module: mining/residual_miner.py
def residual_mine(
    candidate_factors: list[str],
    risk_factors: list[str] = ["beta", "size", "book_to_price", "momentum", "residual_volatility"],
    lookback_years: int = 5,
) -> list[MiningResult]:
    # 1. Load risk factor exposures (from barra.py)
    # 2. Regress candidate factor onto risk factors
    #    factor_ij = α_i + β_1 × risk1_ij + β_2 × risk2_ij + ... + ε_ij
    # 3. ε_ij is the "pure alpha" component
    # 4. Evaluate IC of ε_ij against forward returns
    # 5. If ε_ij IC > factor_raw IC → the alpha is orthogonal → HIGH VALUE
    # 6. If ε_ij IC ≈ 0 → the alpha is purely risk exposure → REDUNDANT
```

**Key insight**: The **residual IC ratio** (`IC_residual / IC_raw`) is a filter:
- Ratio > 0.8 → mostly orthogonal alpha (good)
- Ratio < 0.3 → mostly risk exposure (bad)
- Negative → factor is a risk-mirror (anti-alpha)

---

### 2.3 Approach C: Cross-Asset Mining

**Principle**: Signals from one asset class predict returns in another.

| Cross-Asset Signal | Target | Mechanism | System State |
|---|---|---|---|
| Bond yield change | Equity sector returns | FED model, duration rotation | `macro.py` has macro factors |
| CN10Y / CN2Y spread | Financial sector | Steepener/flattener | `factors/macro.py` |
| USD/CNY | Export vs. import sectors | FX exposure | `factors/macro.py` |
| VIX/HSI vol | Factor timing | Risk-on/risk-off | Vol factors exist, **no factor-timing model** |
| Commodity prices | Sector rotation (energy, metals) | Input cost sensitivity | **MISSING** |

**Actionable gap**: **Factor-timing model** using cross-asset signals:

```python
# Proposed: signals/regime/factor_timing.py
class FactorTimingModel:
    """
    When to overweight each factor cluster:
    - Value: rising bond yields, steepening curve, expansion
    - Momentum: low VIX, trending market, high turnover
    - Low vol: inverted curve, falling rates, recession
    - Quality: credit spread widening, earnings recession
    """
```

System already has `evaluation/regime/classifier.py` (BULL/BEAR/SIDEWAYS/HIGH_VOL). Extend to factor-specific regime mapping.

---

### 2.4 Approach D: Regime-Conditional Mining

**Current state**: `evaluation/regime/classifier.py` classifies into 4 regimes (BULL, BEAR, SIDEWAYS, HIGH_VOL). The `signals/regime.py` and `factors/macro.py` provide additional regime context.

**The gap**: Factors are evaluated unconditionally. The same factor flips sign in different regimes:

| Factor | Bull Market | Bear Market | Sideways | High Vol |
|---|---|---|---|---|
| Momentum (ret_6m) | + + + | - - - | neutral | - - |
| Value (BP) | + | + + | + | neutral |
| Low volatility | - - | + + + | + | + + |
| Quality (ROE) | + | + + | + | + + |
| Reversal (1m) | - - | + + | + | + + |
| Accruals (ACCA) | + | + | + | + (defensive) |

**Implementation**: Add regime-aware IC computation in `evaluation/ic_stability.py`:

```python
# Enhancement to ic_stability.py
def regime_conditional_ic(
    factor_returns: pd.DataFrame,
    forward_returns: pd.DataFrame,
    regime_labels: pd.Series,  # from regime/classifier.py
) -> dict[str, float]:
    """Compute IC conditional on market regime."""
    regimes = regime_labels.unique()
    result = {}
    for r in regimes:
        mask = regime_labels == r
        ic = cross_sectional_ic(
            factor_returns.loc[mask.index],  # alignment
            forward_returns.loc[mask.index],
        )
        result[r.value] = ic
    return result
```

Then in `mining/genetic.py`, support **conditional fitness**:
```python
fitness = regime_conditional_ic(factor, returns, regime)
# Only accept factor if IC > threshold in at least 2 regimes
# and IC not significantly negative in any regime
```

---

### 2.5 Approach E: Event-Study Mining

**Current state**: `signals/events.py` has basic event detection. `factors/events.py` has some event-based factors.

**Gaps — specific event types to add**:

| Event Type | Alpha Window | Data Source | Implementation |
|---|---|---|---|
| Earnings surprise (PEAD) | T+1 to T+60 | SUE from financial data | New factor: `events/sue.py` |
| Analyst revision | T+1 to T+30 | Analyst consensus changes | `factors/analyst.py` exists, needs signal |
| Insider transaction | T+1 to T+90 | Insider trading filings | **MISSING** |
| Share buyback announcement | T+1 to T+120 | Corporate actions | **MISSING** |
| Limit-up/down reopen | T+0 to T+5 | Price limits | `candlestick.py` has patterns |
| Large block trade | T+0 to T+20 | Block trade data | `northbound.py` exists for northbound |

**Priority**: **Earnings surprise (SUE)** is the most robust event-study alpha (PEAD anomaly, Ball & Brown 1968). Components exist (`net_profit_parent_ttm`, `adjusted_profit`), just need the expected vs. actual calculation.

---

### 2.6 Approach F: Cross-Sectional vs. Time-Series Divergence

**Principle**: When TS momentum and CS rank disagree, there's information.

```
TS goes up (positive return) BUT CS rank is low → stock is in a weak RS group, trend may fade
TS goes down BUT CS rank is high → stock is strong despite pullback, buy the dip
```

**Current state**: `signals/cross_sectional.py` exists. `signals/divergence.py` exists. But there's no **systematic divergence factor** that explicitly measures `TS_signal - CS_signal`.

**Implementation**:
```python
# New factor: factors/signal_divergence.py
def ts_cs_divergence(
    ts_momentum: pd.Series,    # e.g., ret_60d (time-series)
    cs_momentum: pd.Series,    # e.g., cross-sectional rank of ret_60d
) -> pd.Series:
    """
    Positive = TS momentum stronger than peer rank → stock has independent momentum
    Negative = TS momentum weaker than peer rank → stock is lagging despite trend
    """
    ts_z = zscore(ts_momentum, across_stocks=False)  # within each stock over time
    cs_z = zscore(cs_momentum, across_stocks=True)    # across stocks at each time
    return ts_z - cs_z
```

---

### 2.7 Approach G: Higher-Order Factors

**Principle**: The behavior of factors themselves contains alpha.

| Higher-Order Signal | Definition | System State |
|---|---|---|
| **Factor momentum** | IC autocorrelation = factor's own momentum predicts future IC | **MISSING** |
| **Factor crowding** | Cross-sectional concentration of factor exposures | `evaluation/crowding/` has strategy crowding, but **not factor crowding** |
| **Factor volatility** | TS volatility of factor returns | Volatility exists, factor vol specific **MISSING** |
| **Factor reversal** | After extreme IC, factor mean-reverts | **MISSING** |

**Implementation for factor momentum**:
```python
# Proposed: evaluation/factor_quality/factor_momentum.py
def factor_momentum(
    ic_series: pd.Series,  # daily/weekly IC of a factor
    lookback: int = 60,
) -> float:
    """
    When a factor's own recent IC is positive, continue overweighting it.
    When a factor's IC has been negative, underweight it.
    """
    recent_ic = ic_series.tail(lookback).mean()
    return recent_ic  # simple: use as factor-timing signal
```

---

## PART 3: Concrete Recommendations for THIS System

### Priority 1: Data-Invariant Core (Build These First)

| # | Factor | Why Invariant | Implementation | Expected IC |
|---|---|---|---|---|
| 1 | **Beneish M-Score composite** | All 6 components are accounting ratios | `style_quality.py` — `BeneishMScore` = weighted sum(DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA). All 8 already exist independently. | ~0.03-0.05 for fraud risk |
| 2 | **Volume-confirmed momentum** | Volume-return correlation is universal | New composite in `momentum.py`: `rank(ret_60d) × (1 if vol_ratio_20 > 1 else -1)` | ~0.05-0.08 |
| 3 | **Amihud illiquidity (daily)** | Price impact is universal | New factor in `volume.py`: `(|return| / (amount × turnover_ratio)).rolling(20).mean()` | ~0.03-0.06 (small cap) |
| 4 | **DuPont ROE decomposition** | Identity always holds | New factors in `style_quality.py`: `NPM`, `AT`, `EM` + `ROE_driver` (which component drives ROE) | 0.02-0.04 |
| 5 | **Piotroski F-Score** | 9 binary fundamental signals, all accounting | New composite in `style_quality.py`: profitability(4) + leverage/liquidity(3) + operating efficiency(2) | ~0.04-0.06 |
| 6 | **CAPE / cyclically-adjusted PE** | Mean reversion of earnings cycle | New factor in `style_value.py`: `price / avg(eps_ttm, 10y)` for A-share (use 5y if 10y not available) | ~0.02-0.04 |
| 7 | **SUE (Standardized Unexpected Earnings)** | Earnings surprise is universal | New factor in `events.py`: `(actual_eps - expected_eps) / std(forecast_error)` | ~0.04-0.07 |

### Priority 2: Regime-Conditional Mining Pipeline

| Component | What to Build | Leverages |
|---|---|---|
| **Factor-timing model** | Map regime → optimal factor weights | `regime/classifier.py` regimes + factor IC history |
| **Vol-conditioned position sizing** | Position size = target_size × (1 - vol_percentile) | `volatility_extended.py` |
| **Trending vs. range-bound filter** | Market state → select momentum vs. mean-reversion | `signals/market_breadth.py` |

### Priority 3: Mining Infrastructure Improvements

| Improvement | Module | Change |
|---|---|---|
| Economic constraint templates | `mining/genetic.py`, `mining/controllib.py` | Add allowed_ops/forbidden_ops + economic template registry |
| Residual IC filter | `mining/robust_miner.py` | Add orthogonal IC computation as pre-filter |
| Regime-conditional fitness | `mining/genetic.py` | Add `regime_conditional_ic()` to GA fitness |
| Walk-forward validation | `mining/walk_forward.py` | Already exists — ensure it's used for all champion factors |
| Factor interpretation score | `mining/champion_registry.py` | Add interpretability metric (expression depth, terms count) |

### Priority 4: Higher-Order Infrastructure

| Metric | Implementation | Existing Module |
|---|---|---|
| Factor momentum (IC autocorrelation) | `evaluation/ic_stability.py` — add `ic_momentum(factor_name)` | Already loads factor returns |
| Factor crowding | New module in `evaluation/crowding/` — `factor_crowding.py` | `evaluation/crowding/` exists for strategies |
| Factor volatility | `evaluation/ic_stability.py` — add `ic_volatility(factor_name)` | Uses existing factor return data |

### Priority 5: Alternative Data Readiness

| Data Source | Alpha Mechanism | Integration |
|---|---|---|
| Baidu search volume | Retail attention proxy → short-term reversal | New factor module: `factors/attention.py` |
| Supply chain links | Customer-supplier → cascading revenue shocks | New module: `factors/supply_chain.py` |
| Patent data | Innovation quality → long-term growth | New module: `factors/innovation.py` |
| Government procurement | Policy beneficiary detection | Extend `factors/events.py` |

---

## Summary: Decision Tree for Factor Development

```
Is the factor based on an INVARIANT relationship?
├── YES (accounting identity, economic law, behavioral constant)
│   └── Build it now. Low decay risk.
│       └── Does it have clear economic interpretation?
│           ├── YES → Register as standalone factor
│           └── NO → Use as diagnostic/risk overlay, not selection factor
│
└── NO (purely statistical, ML-generated, or data-mined)
    └── Apply stronger validation:
        ├── Regime-conditional IC check (must work in >1 regime)
        ├── Residual orthogonalization (must not be pure risk proxy)
        ├── Walk-forward test (must not decay out of sample)
        └── Interpretability constraint (expression must map to economic concept)
```

### Existing Factor Inventory (for gap analysis)

| Module | Factors | Status |
|---|---|---|
| `barra.py` | beta, momentum_barra, residual_vol, liquidity, earnings_yield, BP, size, nonlinear_size, profitability, growth, leverage | COMPLETE |
| `style_value.py` | PE, PB, PS, PCF, market_cap, circulating_market_cap, turnover | COMPLETE |
| `style_quality.py` | ACCA, DEGM, DSRI, GMI, LVGI, MLEV, operating cycle, ROAEBIT, SGAI, SGI, ROCE, CFM, gross_margin, net_profit_margin, ROA, ROE, leverage_ratio | EXTENSIVE |
| `style_growth.py` | Revenue growth, profit growth, earnings growth | EXISTS |
| `momentum.py` | Aroon, CCI, CR, BBI, bear/bull power, price_1m/3m/1y, plrc, VPT, TRIX | EXTENSIVE |
| `volume.py` | VOL_5/10/20/60/120/240, DAVOL, VSTD, VROC, VEMA, VOSC, TVMA, TVSTD, money_flow | EXTENSIVE |
| `volatility_extended.py` | ATR, std, HV, range, etc. | EXISTS |
| `sentiment.py` | AR, BR, PSY, VR, WVAD, VMACD | EXISTS |
| `technical.py` | RSI, MACD, KDJ, Bollinger, Williams | EXISTS |
| `financials.py` | PEG, turnover ratios, per-share metrics, TTM calculations | EXISTS |
| `mining/genetic.py` | GA expression engine | EXISTS |
| `evaluation/regime/` | Regime classifier (BULL/BEAR/SIDEWAYS/HIGH_VOL) | EXISTS |
| `evaluation/orthogonality.py` | Factor correlation, ENB | EXISTS |
| `evaluation/crowding/` | Strategy crowding | EXISTS |

**Key gaps** (invariant relationships not yet exploited):
1. **Beneish M-Score composite** (all 8 components exist independently)
2. **Piotroski F-Score** (all 9 components exist independently)
3. **Volume-confirmed momentum composite** (components exist)
4. **Amihud daily illiquidity** (intraday version exists, no daily)
5. **DuPont decomposition** (all components exist)
6. **SUE / earnings surprise** (components exist)
7. **CAPE** (PE exists, need multi-year smoothing)
8. **Factor timing model** (regime classifier exists)
9. **Factor momentum / crowding / volatility** (higher-order signals)
