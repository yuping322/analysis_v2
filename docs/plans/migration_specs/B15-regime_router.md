# Regime Router Multi-Pool — Technical Specification

> **Migration Item**: B1-5 (from `docs/tasks/migration_checklist.md`)
> **Source**: fusion_v4_winners (53.73% annualized, multi-agent confirmed)
> **Priority**: P1 (Phase 3: 4-6 weeks)
> **Status**: Draft v1 — 2026-07-07

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│              RegimeRouter (top-level orchestrator)        │
├─────────────────────────────────────────────────────────┤
│                                                          │
│   MarketState (analysis_v2.evaluation.statistics.regime) │
│   ┌──────────────────────────────────────────┐           │
│   │  classify_market_state()                  │           │
│   │  → CLUSTER_UPSIDE / ROTATION_SPECULATIVE  │           │
│   │  → RISK_OFF_DEFENSIVE / CALM              │           │
│   └────────────┬─────────────────────────────┘           │
│                │ regime_label                             │
│                ▼                                          │
│   ┌──────────────────────────────────────────┐           │
│   │  WeightLookupTable                        │           │
│   │  (regime → {pool_A: w1, pool_B: w2,      │           │
│   │              pool_C: w3})                  │           │
│   └────────────┬─────────────────────────────┘           │
│                │ weight_vector                            │
│                ▼                                          │
│   ┌──────────────────────────────────────────┐           │
│   │  PoolRouter                       │           │
│   │  routes each cache to sub-strategies     │           │
│   └────────────┬─────────────────────────────┘           │
│                │                                          │
│   ┌────────────┴──────────┬──────────┬──────────┐       │
│   ▼                       ▼          ▼          ▼       │
│ Pool A (HS300)        Pool B      Pool C     Cash       │
│ P5/P6 factors         (CSI500)    (CSI1000)             │
│                       P3/P4       prod_amt_std          │
│                       factors     etc.                  │
│                                                          │
│   DrawdownGuard (wraps all pools)                       │
│   ┌──────────────────────────────────────────┐           │
│   │  monitor_drawdown() per pool              │           │
│   │  DD > 10% → half allocation               │           │
│   │  DD > 20% → zero allocation               │           │
│   │  total DD > 15% → proportional reduce     │           │
│   └──────────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────┘
```

### File Layout

```
analysis_v2/
  timing_engine/
    __init__.py
    regime_router.py     ← NEW: top-level orchestrator
    weight_table.py      ← NEW: regime→weight lookup + blend
    drawdown_guard.py    ← NEW: cross-pool drawdown protection
    pool_definitions.py  ← NEW: pool A/B/C factor lists
  strategies/
    production/
      __init__.py         ← register new R1_RegimeRouter strategy
```

### Dependencies

| Module | Input | Direction |
|---|---|---|
| `market_state.py` (evaluation/statistics/regime/) | StateConfig + market panel | → regime label |
| `risk_drawdown.py` (backtesting/) | NAV series per pool | → DD% per pool |
| `backtesting/strategy_compose.py` | Strategy dataclass + factor panels | → backtest runner |
| `c7.py` (strategies/production/) | `ALPHA_FAMILIES`, `REGIME_WEIGHT_PRIORS` | → reference weight logic |

### Non-Goals (out of scope)

- **Factor computation**: All prod_* factors assumed pre-cached via `factor_batch.run()`
- **Real-time inference**: First version is purely historical backtesting
- **Cash/bond instruments**: Cash allocation returns 0% (no money-fund proxy)
- **Transaction cost model**: Uses backtesting engine's standard `commission_bps` + `slippage`
- **Multi-asset routing**: Only equities (HS300/CSI500/CSI1000 pools), no ETF/bond routing

---

## 2. MarketState Interface

### Consumer Contract

The `RegimeRouter` imports `classify_market_state` from `market_state.py`:

```python
from analysis_v2.evaluation.statistics.regime.market_state import (
    classify_market_state,
    MarketState,
    StateConfig,
)
```

### Input

```python
panel: pd.DataFrame  # Columns: [date, industry_dispersion_z, SMB_20d, ...]
                     # Loaded from data_cache/temp/evaluation/market_analysis/state_panel.parquet
cfg: StateConfig     # Frozen thresholds from Phase 3 OOS validation
```

### Output

```python
states_df: pd.DataFrame  # Columns: [date, state, reason]
                         # state ∈ {cluster_upside, rotation_speculative,
                         #           risk_off_defensive, calm}
```

### Router's Mapping to Strategy-Facing Regimes

MarketState's 4 states map to our 5 strategy-relevant regimes:

| MarketState | Router Regime | Strategy intent |
|---|---|---|
| `CLUSTER_UPSIDE` | `BULL` | Momentum-heavy, overweight CSI500 |
| `ROTATION_SPECULATIVE` | `RANGE_BOUND` | Equal-weight CSI500+CSI1000 |
| `RISK_OFF_DEFENSIVE` | `BEAR` | Defensive: HS300 60%, CSI500 40% |
| `CALM` (with high vol) | `HIGH_VOL` | Equal 33%, enable DD guard |
| `CALM` (with low vol) | `LOW_VOL` | Equal-weight all 3 pools |

### Detection of High/Low Vol within CALM

Since MarketState doesn't classify vol internally (it uses dispersion+SMB),
the router adds a thin wrapper:

```python
def _resolve_regime(market_state: str, vol_pctile: float) -> str:
    if market_state != "calm":
        return _MAPPING[market_state]   # BULL / RANGE_BOUND / BEAR
    if vol_pctile > 0.8:
        return "HIGH_VOL"
    return "LOW_VOL"
```

Where `vol_pctile` comes from the CSI800 60d realized vol vs 5-yr
percentile (reusing `detect_regime` from `c7.py:detect_regime()`).

---

## 3. Pool Definitions

### Pool A — HS300 (large-cap: value, quality, dividend)

```
Target universe: HS300 constituents
Factor focus:   Stability, quality, low-vol (not short-vol)
```

**Factors** (from P5_CleanV1 + P6_SecondSalaryV1):

| Factor | Source Strategy | Rationale |
|---|---|---|
| `prod_amt_std` | P5 (w=0.10) | 成交额Std — cross-cap consistent |
| `prod_low_close_var` | P6 (w=0.30) | Low close variance — quality proxy |
| `prod_low_volume_var` | P6 (w=0.25) | Low volume variance — stability |
| `prod_low_turnover_20d` | P6 (w=0.25) | Low turnover — institutional quality |
| `prod_close_rank_std` | P5/P6 (w=0.10) | Close rank stability |
| `corr_c10_amt20` | C6 (value) | Price-volume stability |
| `val_pb_amt_corr` | C6 (value) | Value + volume stability |
| `dim_quality` | C6 (quality) | Quality composite |

**Composition**: Equal-weight within pool (unlike P6's predetermined weights).
Pool A gets its own composite score z-scored cross-sectionally.

**Implementation reference**: `_compose_equal_weight()` in `strategy_compose.py`.

### Pool B — CSI500 (mid-cap: momentum, growth)

```
Target universe: CSI500 constituents
Factor focus:   Momentum, growth, cross-asset signals
```

**Factors** (from P3_ConcentratedV3 + P4_BestV5):

| Factor | Source Strategy | Rationale |
|---|---|---|
| `prod_reversal_5d` | P3 (non-vol) | Short-term reversal — mid-cap signal |
| `prod_indneut_ret_amt_std` | P4 (w=0.04) | Industry-neutral return std |
| `prod_ret_vol_combo` | P5 (w=0.10) | Return-volume combo |
| `prod_pv_neg_corr_10d` | P5 (w=0.10) | Price-volume negative correlation |
| `prod_indneut_price_momentum` | P5 (w=0.10) | Industry-neutral momentum |
| `prod_fund_flow_corr` | P5 (w=0.10) | Fund flow correlation |
| `xa_qvix500_mom10_amt_corr` | C6 (momentum) | Cross-asset momentum |
| `yoy_eps_q` | C6 (growth) | Earnings growth |

**Composition**: Equal-weight within pool.

### Pool C — CSI1000 (small-cap: reversal, volume)

```
Target universe: CSI1000 constituents
Factor focus:   Short-vol, volume anomaly, rapid reversal
```

**Factors** (from P1_ConcentratedV1 + hybrid discovery):

| Factor | Source Strategy | Rationale |
|---|---|---|
| `prod_amt_std` | P1 (w=1/6) ** | 成交额Std — IC=+0.111 (top) |
| `prod_volume_amplitude` | P4 (w=0.04) | Volume amplitude — IC=+0.099 |
| `prod_amp_vol_std` | P1 (w=1/6) | Amplitude-volume std — IC=+0.089 |
| `prod_ret_amt_std` | P4 (w=0.04) | Return-amount std — IC=+0.105 |
| `prod_indneut_ret_amt_std` | P1 (w=1/6) | Industry-neutral ret*amt std |
| `prod_pv_anomaly_std` | P1 (w=1/6) | Price-volume anomaly std |

**Note on `prod_amt_std` appearing in both Pool A and Pool C**: These
are computed on different universes (HS300 vs CSI1000), so the factor
panel values differ. The factor cache computes once per stock, and the
router slices by universe after loading.

### Pool definitions registry

```python
# timing_engine/pool_definitions.py

POOL_DEFINITIONS = {
    "pool_a_hs300": {
        "display": "HS300 — 大盘价值/质量",
        "benchmark": "000300.SH",
        "factors": [
            "prod_amt_std", "prod_low_close_var", "prod_low_volume_var",
            "prod_low_turnover_20d", "prod_close_rank_std",
            "corr_c10_amt20", "val_pb_amt_corr", "dim_quality",
        ],
        "composition": "equal_weight",
    },
    "pool_b_csi500": {
        "display": "CSI500 — 中盘动量/成长",
        "benchmark": "000905.SH",
        "factors": [
            "prod_reversal_5d", "prod_indneut_ret_amt_std",
            "prod_ret_vol_combo", "prod_pv_neg_corr_10d",
            "prod_indneut_price_momentum", "prod_fund_flow_corr",
            "xa_qvix500_mom10_amt_corr", "yoy_eps_q",
        ],
        "composition": "equal_weight",
    },
    "pool_c_csi1000": {
        "display": "CSI1000 — 小盘短波/反转",
        "benchmark": "000852.SH",
        "factors": [
            "prod_amt_std", "prod_volume_amplitude", "prod_amp_vol_std",
            "prod_ret_amt_std", "prod_indneut_ret_amt_std",
            "prod_pv_anomaly_std",
        ],
        "composition": "equal_weight",
    },
}

def get_pool_names() -> list[str]:
    return sorted(POOL_DEFINITIONS.keys())

def get_pool_factors(pool: str) -> list[str]:
    return list(POOL_DEFINITIONS[pool]["factors"])

def get_all_factors() -> list[str]:
    seen: set[str] = set()
    for p in POOL_DEFINITIONS.values():
        seen.update(p["factors"])
    return sorted(seen)

def resolve_pool_universe(pool: str) -> str:
    """Return the benchmark index whose constituents define the universe."""
    return POOL_DEFINITIONS[pool]["benchmark"]
```

---

## 4. Weight Rules by Regime

### Weight Table

```python
# timing_engine/weight_table.py

REGIME_POOL_WEIGHTS: dict[str, dict[str, float]] = {
    "BULL": {
        "pool_a_hs300":  1 / 3,   # 33.3%
        "pool_b_csi500": 1 / 3,   # 33.3%
        "pool_c_csi1000": 1 / 3,  # 33.3%
        "cash":          0.0,
    },
    "BEAR": {
        "pool_a_hs300":  0.60,    # 60% — large-cap defense
        "pool_b_csi500": 0.40,    # 40% — mid-cap
        "pool_c_csi1000": 0.0,    # 0% — no small-cap exposure
        "cash":          0.0,
    },
    "RANGE_BOUND": {
        "pool_a_hs300":  0.0,     # 0% — large-cap stalls in range
        "pool_b_csi500": 0.50,    # 50%
        "pool_c_csi1000": 0.50,   # 50%
        "cash":          0.0,
    },
    "HIGH_VOL": {
        "pool_a_hs300":  1 / 3,   # 33.3% — equal, but DD guard active
        "pool_b_csi500": 1 / 3,   # 33.3%
        "pool_c_csi1000": 1 / 3,  # 33.3%
        "cash":          0.0,
    },
    "LOW_VOL": {
        "pool_a_hs300":  1 / 3,   # 33.3%
        "pool_b_csi500": 1 / 3,   # 33.3%
        "pool_c_csi1000": 1 / 3,  # 33.3%
        "cash":          0.0,
    },
}
```

### Rationale Per Regime

| Regime | Rationale | Source Evidence |
|---|---|---|
| **BULL** | All 3 pools contribute; momentum/growth (CSI500 Pool B) and short-vol (CSI1000 Pool C) both fire in trends. Equal-weight avoids overfitting any pool's recent outperformance. | C7_QUIET_UP regime prior gives momentum 0.30 + value 0.25 |
| **BEAR** | Drop CSI1000 (high beta to market downturns), overweight HS300 quality/value (Pool A) which historically holds better in drawdowns. | C7_BEAR regime prior: quality 0.35 + low_vol 0.35 |
| **RANGE_BOUND** | HS300 stalls in ranges (low volatility spreads). CSI500/CSI1000 have higher dispersion → more alpha opportunity. | MarketState ROTATION_SPECULATIVE validated SMB spread > 10bp |
| **HIGH_VOL** | All equal but DD guard is most aggressive here (5% trailing stop triggers). | C7_HIGH_VOL: quality 0.30 + low_vol 0.30, defensive tilt |
| **LOW_VOL** | Equal-weight; low vol is ideal for all factors to work. | C7_QUIET_NORMAL: equal-weight |

### Blending with Trailing IC (Optional Enhancement, v1.1)

In v1.0, weights are static per regime (from `REGIME_POOL_WEIGHTS`).

In v1.1, follow the AlphaForge pattern from `c7.py::compute_alphaforge_weights()`:

```python
def blend_with_trailing_ic(
    regime: str,
    pool_ic: dict[str, float],    # {pool_name: trailing_ic}
    regime_weights: dict[str, float],
    ic_blend: float = 0.30,
) -> dict[str, float]:
    """Blend regime-prior weights with trailing IC for each pool."""
    # IC → softmax weights
    ic_arr = np.array([pool_ic[p] for p in ["pool_a_hs300", "pool_b_csi500", "pool_c_csi1000"]])
    ic_soft = np.exp(ic_arr - ic_arr.max())
    ic_weights = ic_soft / ic_soft.sum()
    # Blend
    prior_arr = np.array([regime_weights[p] for p in ["pool_a_hs300", "pool_b_csi500", "pool_c_csi1000"]])
    blended = (1 - ic_blend) * prior_arr + ic_blend * ic_weights
    blended = blended / blended.sum()
    return {
        "pool_a_hs300": blended[0],
        "pool_b_csi500": blended[1],
        "pool_c_csi1000": blended[2],
        "cash": 0.0,
    }
```

**v1.0 ships without this** — static weights only. IC-blending is a
validated enhancement path (c7.py shows it nearly doubles IC), but adds
complexity that should be verified after v1.0 baseline is established.

---

## 5. Sub-Strategy Integration Contract

### Required Interface

Every pool's sub-strategy MUST expose:

```python
class PoolStrategy(Protocol):
    """Contract each pool sub-strategy must satisfy."""

    name: str                       # e.g. "pool_a_hs300"
    factors: list[str]              # factor names needed

    def get_weights(self, date: str) -> dict[str, float]:
        """Return {factor_name: weight} for this rebalance date.
        
        The router calls this per rebalance date to get the factor weights
        within the pool. For equal-weight pools, all factors have the same
        weight. For IC-weighted pools, weights vary.
        """
        ...

    def compose(
        self,
        factor_panels: dict[str, pd.DataFrame],
        date: str,
    ) -> pd.Series:
        """Return cross-sectional stock scores for this pool on this date.
        
        score[stock] = sum(factor_weight[f] * zscore(factor_panel[f].loc[date]))
        Higher score → better rank.
        """
        ...
```

### Implementation

```python
# timing_engine/pool_definitions.py

class EqualWeightPoolStrategy:
    """Default pool strategy: equal-weight all factors in the pool."""
    
    def __init__(self, name: str, factors: list[str]):
        self.name = name
        self.factors = factors
        self._weight = 1.0 / len(factors) if factors else 0.0
    
    def get_weights(self, date: str) -> dict[str, float]:
        return {f: self._weight for f in self.factors}
    
    def compose(
        self,
        factor_panels: dict[str, pd.DataFrame],
        date: str,
    ) -> pd.Series:
        scores = pd.Series(dtype=float)
        for f in self.factors:
            fp = factor_panels.get(f)
            if fp is None or date not in fp.index:
                continue
            row = fp.loc[date].dropna()
            # z-score cross-sectionally
            mu, std = row.mean(), row.std()
            if std > 0:
                z = (row - mu) / std
            else:
                z = pd.Series(0.5, index=row.index)
            if scores.empty:
                scores = z * self._weight
            else:
                scores = scores.add(z * self._weight, fill_value=0)
        return scores
```

### How P3/P4/P5/P6 Plug In

Existing `StrategyMeta` entries in `strategies/production/__init__.py`
serve as **weight definitions** — they define which factors and what
weights. The router extracts from them:

```python
from analysis_v2.strategies.registry import ALL_STRATEGIES

def build_pool_from_strategy_meta(
    pool_name: str,
    strategy_names: list[str],
) -> EqualWeightPoolStrategy:
    """Extract factor list from registered StrategyMeta entries."""
    factors: set[str] = set()
    for sn in strategy_names:
        meta = ALL_STRATEGIES.get(sn)
        if meta:
            factors.update(meta.factors_needed)
    return EqualWeightPoolStrategy(pool_name, sorted(factors))
```

| Pool | Source StrategyMetas | Rationale |
|---|---|---|
| Pool A (HS300) | `P5_CleanV1`, `P6_SecondSalaryV1` | Value + quality + stability factors from these two validated strategies |
| Pool B (CSI500) | `P3_ConcentratedV3`, `P4_BestV5` | Mid-cap momentum + growth + reversal |
| Pool C (CSI1000) | `P1_ConcentratedV1` | Short-vol factors from the original concentrated strategy |

### Strategy Registration

```python
# In strategies/production/__init__.py, after existing registrations:

_register(
    StrategyMeta(
        name="R1_RegimeRouter",
        display="Regime Router 多池组合 (B1-5)",
        group="production",
        weights={
            # Sentinel: actual routing is dynamic, not static.
            # This entry is for backtest discovery only.
            # The router passes its own weight vector at runtime.
            "__regime_router__": 1.0,
        },
        description=(
            "REGIME ROUTER MULTI-POOL: MarketState-based regime detection\n"
            "routes to HS300/CSI500/CSI1000 sub-strategies with weighted\n"
            "ensemble and drawdown protection.\n\n"
            "Engine: analysis_v2/timing_engine/regime_router.py\n"
            "Pool A (HS300): P5+P6 factors (value, quality)\n"
            "Pool B (CSI500): P3+P4 factors (momentum, growth)\n"
            "Pool C (CSI1000): P1 factors (short-vol)\n"
            "Regime weights: BULL=33/33/33, BEAR=60/40/0,\n"
            "  RANGE=0/50/50, HIGH_VOL=33/33/33+DD guard,\n"
            "  LOW_VOL=33/33/33\n"
            "Drawdown guard: >10%→half, >20%→zero, total>15%→proportional"
        ),
        factors_needed=get_all_factors(),
        holding_periods=["20d"],
    )
)
```

---

## 6. Drawdown Protection

### Architecture

```python
# timing_engine/drawdown_guard.py

@dataclass
class PoolDrawdownState:
    pool_name: str
    current_dd: float              # 0.0 to 1.0
    peak_nav: float
    current_nav: float
    is_frozen: bool = False        # True if DD > 20%, needs recovery
    frozen_since: str | None = None
    halved: bool = False           # True if DD > 10%, allocation halved

@dataclass
class DrawdownGuardResult:
    pool_multipliers: dict[str, float]  # {pool_name: allocation_multiplier}
    total_exposure: float                # sum of (weight * multiplier)
    any_frozen: bool
    total_dd: float                      # portfolio-level drawdown
    alerts: list[str]
```

### Three-Layer Protection

#### Layer 1: Per-Pool DD Monitor

Called every rebalance date before computing allocation:

```python
def _per_pool_drawdown(
    pool_nav: pd.Series,
    pool_name: str,
    state: PoolDrawdownState,
) -> tuple[float, PoolDrawdownState]:
    """Return allocation multiplier and updated state."""
    dd = compute_drawdown(pool_nav).iloc[-1]  # from risk_drawdown.py
    
    if dd > 0.20:
        return 0.0, PoolDrawdownState(
            pool_name=pool_name, current_dd=dd,
            peak_nav=pool_nav.max(), current_nav=pool_nav.iloc[-1],
            is_frozen=True, frozen_since=str(pool_nav.index[-1].date()),
        )
    if dd > 0.10:
        return 0.5, PoolDrawdownState(
            pool_name=pool_name, current_dd=dd,
            peak_nav=pool_nav.max(), current_nav=pool_nav.iloc[-1],
            halved=True,
        )
    return 1.0, PoolDrawdownState(
        pool_name=pool_name, current_dd=dd,
        peak_nav=pool_nav.max(), current_nav=pool_nav.iloc[-1],
    )
```

#### Layer 2: Recovery Logic

Once frozen (DD > 20%), a pool stays frozen until **both** conditions met:
- Current DD < 10% (recovered significantly)
- At least 20 trading days passed since freeze

```python
def _check_recovery(
    state: PoolDrawdownState,
    pool_nav: pd.Series,
    min_recovery_days: int = 20,
) -> bool:
    if not state.is_frozen:
        return True
    dd = compute_drawdown(pool_nav).iloc[-1]
    days_since_freeze = (pool_nav.index[-1] - pd.Timestamp(state.frozen_since)).days
    return dd < 0.10 and days_since_freeze >= min_recovery_days
```

#### Layer 3: Portfolio-Level DD

After computing per-pool multipliers, check total portfolio:

```python
def _portfolio_drawdown_reduce(
    allocated_weights: dict[str, float],    # after per-pool multipliers
    total_nav: pd.Series,
    threshold: float = 0.15,
    max_reduction: float = 0.5,
) -> dict[str, float]:
    """If portfolio DD > threshold, proportionally reduce all pools."""
    dd = compute_drawdown(total_nav).iloc[-1]
    if dd <= threshold:
        return allocated_weights
    
    # Linear reduction from threshold to max_reduction at DD=0.30
    reduction = min(max_reduction, (dd - threshold) / 0.15 * max_reduction)
    factor = 1.0 - reduction
    
    return {k: v * factor for k, v in allocated_weights.items()}
```

### HIGH_VOL Special Rule

In HIGH_VOL regime, Layer 1 is tightened:
- DD threshold for halving: **5%** (not 10%)
- DD threshold for freezing: **15%** (not 20%)

```python
_HIGH_VOL_THRESHOLDS = {"half": 0.05, "freeze": 0.15}
_DEFAULT_THRESHOLDS = {"half": 0.10, "freeze": 0.20}
```

### Full Pipeline

```python
class DrawdownGuard:
    def apply(
        self,
        regime_weights: dict[str, float],  # from weight_table
        pool_navs: dict[str, pd.Series],
        total_nav: pd.Series,
        regime: str,
    ) -> DrawdownGuardResult:
        thresholds = _HIGH_VOL_THRESHOLDS if regime == "HIGH_VOL" else _DEFAULT_THRESHOLDS
        
        multipliers = {}
        alerts = []
        for pool_name, nav in pool_navs.items():
            if pool_name == "cash":
                multipliers[pool_name] = 1.0
                continue
            state = self._states.get(pool_name, PoolDrawdownState(...))
            mult, new_state = _per_pool_drawdown(nav, pool_name, state, thresholds)
            self._states[pool_name] = new_state
            multipliers[pool_name] = mult
            if mult < 1.0:
                alerts.append(f"{pool_name}: DD={new_state.current_dd:.1%} → mult={mult:.0%}")
        
        # Apply multipliers to regime weights
        adjusted = {}
        for pool_name, w in regime_weights.items():
            adjusted[pool_name] = w * multipliers.get(pool_name, 1.0)
        
        # Portfolio-level
        total_dd = compute_drawdown(total_nav).iloc[-1]
        adjusted = _portfolio_drawdown_reduce(adjusted, total_nav)
        
        return DrawdownGuardResult(
            pool_multipliers=multipliers,
            total_exposure=sum(adjusted.values()),
            any_frozen=any(s.is_frozen for s in self._states.values()),
            total_dd=total_dd,
            alerts=alerts,
        )
```

---

## 7. OOS Validation Protocol

### Test Harness

```
tests/
  timing_engine/
    test_regime_router.py
    test_weight_table.py
    test_drawdown_guard.py
    test_pool_definitions.py
```

Validation script:

```bash
uv run python3 scripts/validate_regime_router.py
```

### Comparison Matrix

Run backtest for 5 configurations × 3 periods:

| Config ID | Description | Single/Multi |
|---|---|---|
| `C1_VolumeFilter` | Regime-adaptive volume filter (baseline) | Single |
| `P6_SecondSalaryV1` | Current champion (4 stable factors) | Single |
| `PoolA_only` | HS300 factors only | Single-pool |
| `PoolB_only` | CSI500 factors only | Single-pool |
| `PoolC_only` | CSI1000 factors only | Single-pool |
| `R1_static` | Regime Router, static weights (v1.0) | Multi-pool |
| `R1_icblend` | Regime Router, trailing IC blend (v1.1) | Multi-pool |

### Three OOS Periods

| Period | Label | Market Characteristics |
|---|---|---|
| 2018-01 to 2020-12 | OOS1 | Trade war, COVID crash, recovery |
| 2021-01 to 2023-12 | OOS2 | Post-COVID rotation, rate hikes |
| 2024-01 to 2026-07 | OOS3 | Recent (training period used in orig. fusion_v4) |

### Metrics

```python
OOS_METRICS = {
    "sharpe_ratio": "float ≥ 1.0",
    "annual_return": "float %",
    "max_drawdown": "float ≤ -25%",
    "calmar_ratio": "float ≥ 0.5",
    "win_rate": "float ≥ 55%",
    "monthly_hit_rate": "float ≥ 60%",
    "turnover": "float (cost proxy)",
}
```

### Pass Criteria

```yaml
acceptance:
  - "R1 beats each single-pool on at least 2 of 3 OOS periods on Sharpe"
  - "R1 max DD ≤ -25% (strict) or ≤ -30% (relaxed if DD < P6 baseline)"
  - "R1 Sharpe ≥ 1.30 (P6 baseline) on OOS3"
  - "R1 correlation with P6 ≤ 0.6 (independence)"
  - "Pool A/B/C pairwise correlation ≤ 0.5"
  - "DD protection triggers at least once in OOS1 (2018 crash or 2020 COVID)"
  - "No pool is frozen for > 60 consecutive calendar days"
```

### Correlation Analysis

```python
def compute_pool_correlation(backtest_results: dict[str, pd.Series]) -> pd.DataFrame:
    """Compute daily return correlation between all pools and the router."""
    returns = {}
    for name, nav in backtest_results.items():
        returns[name] = nav.pct_change().dropna()
    return pd.DataFrame(returns).corr()
```

### Sensitivity Tests

| Test | Parameter | Range |
|---|---|---|
| DD threshold sensitivity | half_dd | 0.08, 0.10, 0.12, 0.15 |
| DD threshold sensitivity | freeze_dd | 0.15, 0.20, 0.25, 0.30 |
| Rebalance frequency | rebalance_days | 5, 10, 20, 40 |
| Transaction cost | commission_bps | 3, 5, 10, 15 |
| Regime lag | t_plus | 0, 1, 3, 5 (days delay in regime signal) |

### Expected Outcome

| Metric | Single-pool best | Router (expected) | Improvement |
|---|---|---|---|
| Sharpe | ~1.30 (P6) | 1.40-1.55 | +8-19% |
| Max DD | -38.57% (P6) | -22% to -28% | -27% to -43% |
| Calmar | ~0.73 | 1.0-1.3 | +37-78% |

---

## 8. Code Skeleton

### `timing_engine/regime_router.py`

```python
"""RegimeRouter — MarketState-driven multi-pool allocation.

Three-layer architecture:
  1. MarketState → regime label (via classify_market_state + vol wrapper)
  2. WeightTable → regime → {pool: weight}
  3. DrawdownGuard → per-pool + portfolio DD protection

Usage:
    from analysis_v2.timing_engine.regime_router import RegimeRouter
    router = RegimeRouter()
    result = router.run(date="2026-07-01", factor_panels={...})
    # result.allocations = {pool_a: 0.30, pool_b: 0.25, pool_c: 0.25, cash: 0.20}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics.regime.market_state import (
    MarketState,
    StateConfig,
    classify_market_state,
)
from analysis_v2.strategies.production.c7 import detect_regime

from .drawdown_guard import DrawdownGuard, DrawdownGuardResult
from .pool_definitions import (
    EqualWeightPoolStrategy,
    POOL_DEFINITIONS,
    get_all_factors,
    get_pool_factors,
)
from .weight_table import REGIME_POOL_WEIGHTS, blend_with_trailing_ic

logger = logging.getLogger(__name__)


# MarketState label → router regime mapping
_MARKETSTATE_TO_ROUTER = {
    MarketState.CLUSTER_UPSIDE.value: "BULL",
    MarketState.ROTATION_SPECULATIVE.value: "RANGE_BOUND",
    MarketState.RISK_OFF_DEFENSIVE.value: "BEAR",
    MarketState.CALM.value: None,  # resolved by vol wrapper
}

# Vol percentile threshold for distinguishing HIGH_VOL from LOW_VOL
HIGH_VOL_PCTILE = 0.80


@dataclass
class RouterResult:
    regime: str
    regime_detail: dict[str, Any]
    pool_weights: dict[str, float]          # before DD adjustment
    adjusted_weights: dict[str, float]      # after DD adjustment
    pool_scores: dict[str, pd.Series]       # cross-sectional score per pool
    dd_result: DrawdownGuardResult | None
    allocations: dict[str, float]            # final {pool_a: w, pool_b: w, pool_c: w, cash: w}


class RegimeRouter:
    """Multi-pool regime routing orchestrator."""

    def __init__(
        self,
        state_config: StateConfig | None = None,
        static_weights: bool = True,
        ic_blend_ratio: float = 0.30,
    ):
        self._state_config = state_config or StateConfig(min_state_days=5)
        self._static_weights = static_weights
        self._ic_blend_ratio = ic_blend_ratio
        self._dd_guard = DrawdownGuard()
        self._pools = {
            name: EqualWeightPoolStrategy(name, get_pool_factors(name))
            for name in POOL_DEFINITIONS
        }

    @property
    def required_factors(self) -> list[str]:
        return get_all_factors()

    def detect_regime(
        self,
        date: str,
        index_close: pd.Series | None = None,
        state_panel: pd.DataFrame | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Detect market regime for a given date.

        Uses MarketState (dispersion + SMB) as primary signal,
        then wraps CALM with vol percentile from c7's detect_regime.

        Args:
            date: Target date string (YYYY-MM-DD).
            index_close: CSI800 close series for vol percentile.
            state_panel: Market state panel (date, dispersion_z, SMB_20d, ...).

        Returns:
            (regime_label, detail_dict)
        """
        if state_panel is None or state_panel.empty:
            logger.warning("No state_panel provided, falling back to c7 detect_regime")
            if index_close is not None:
                regime, detail = detect_regime(index_close)
                regime = _c7_to_router_regime(regime)
                return regime, detail
            return "LOW_VOL", {"state": "LOW_VOL", "reason": "no_data"}

        # Classify via MarketState
        states = classify_market_state(state_panel, self._state_config)
        target = states[states["date"] == date]
        if target.empty:
            # Find nearest historical date
            target = states.iloc[[-1]]
        ms_state = target.iloc[0]["state"]

        # Map to router regime
        router_regime = _MARKETSTATE_TO_ROUTER.get(ms_state)
        if router_regime is None:
            # CALM → check vol percentile
            if index_close is not None and len(index_close) >= 60:
                _, detail = detect_regime(index_close)
                vol_pct = detail.get("vol_pct", 50.0)
                router_regime = "HIGH_VOL" if vol_pct > HIGH_VOL_PCTILE else "LOW_VOL"
            else:
                router_regime = "LOW_VOL"

        detail = {
            "state": router_regime,
            "market_state": ms_state,
            "date": date,
        }
        return router_regime, detail

    def compute_pool_weights(
        self,
        regime: str,
        factor_panels: dict[str, pd.DataFrame],
        date: str | None = None,
    ) -> dict[str, float]:
        """Compute pool weights for the given regime.

        Args:
            regime: Router regime label.
            factor_panels: {factor_name: date×symbol panel}.
            date: Current rebalance date (for IC estimation in v1.1).

        Returns:
            {pool_a_hs300: w, pool_b_csi500: w, pool_c_csi1000: w, cash: w}
        """
        base_weights = dict(REGIME_POOL_WEIGHTS.get(regime, REGIME_POOL_WEIGHTS["LOW_VOL"]))
        if self._static_weights:
            return base_weights

        # v1.1: IC-blended weights
        pool_ic: dict[str, float] = {}
        for pool_name in POOL_DEFINITIONS:
            factors = get_pool_factors(pool_name)
            ic_vals = []
            for f in factors:
                fp = factor_panels.get(f)
                if fp is not None and date in fp.index:
                    row = fp.loc[date].dropna()
                    if len(row) > 20:
                        ic_vals.append(0.0)  # placeholder: implement trailing IC
            pool_ic[pool_name] = float(np.mean(ic_vals)) if ic_vals else 0.0
        return blend_with_trailing_ic(regime, pool_ic, base_weights, self._ic_blend_ratio)

    def run(
        self,
        date: str,
        factor_panels: dict[str, pd.DataFrame],
        index_close: pd.Series | None = None,
        state_panel: pd.DataFrame | None = None,
        pool_nav_series: dict[str, pd.Series] | None = None,
        total_nav: pd.Series | None = None,
    ) -> RouterResult:
        """Run the regime router for a single rebalance date.

        Args:
            date: Target rebalance date.
            factor_panels: {factor_name: date×symbol panel}.
            index_close: CSI800 close series (for vol percentile).
            state_panel: MarketState panel (for regime detection).
            pool_nav_series: {pool_name: nav_series} for DD tracking.
            total_nav: Combined portfolio nav series for portfolio-level DD.

        Returns:
            RouterResult with final allocations.
        """
        # 1. Detect regime
        regime, regime_detail = self.detect_regime(date, index_close, state_panel)
        logger.info("RegimeRouter[%s]: regime=%s", date, regime)

        # 2. Compute pool weights
        pool_weights = self.compute_pool_weights(regime, factor_panels, date)
        logger.info("RegimeRouter[%s]: raw weights=%s", date, pool_weights)

        # 3. Compute pool scores (composite per pool)
        pool_scores: dict[str, pd.Series] = {}
        for pool_name, strategy in self._pools.items():
            scores = strategy.compose(factor_panels, date)
            pool_scores[pool_name] = scores

        # 4. Apply drawdown protection
        dd_result = None
        if pool_nav_series is not None and total_nav is not None:
            dd_result = self._dd_guard.apply(
                regime_weights=pool_weights,
                pool_navs=pool_nav_series,
                total_nav=total_nav,
                regime=regime,
            )
            if dd_result.alerts:
                for alert in dd_result.alerts:
                    logger.warning("RegimeRouter[%s]: %s", date, alert)

        adjusted_weights = dd_result.adjusted_weights if dd_result else dict(pool_weights)

        return RouterResult(
            regime=regime,
            regime_detail=regime_detail,
            pool_weights=pool_weights,
            adjusted_weights=adjusted_weights,
            pool_scores=pool_scores,
            dd_result=dd_result,
            allocations=adjusted_weights,
        )


def _c7_to_router_regime(c7_regime: str) -> str:
    mapping = {
        "QUIET_UP": "BULL",
        "QUIET_NORMAL": "LOW_VOL",
        "HIGH_VOL": "HIGH_VOL",
        "BEAR": "BEAR",
    }
    return mapping.get(c7_regime, "LOW_VOL")
```

### `timing_engine/weight_table.py`

```python
"""Regime → pool weight lookup table.

Static weights only in v1.0. v1.1 adds trailing IC blending.
"""

REGIME_POOL_WEIGHTS: dict[str, dict[str, float]] = {
    "BULL":        {"pool_a_hs300": 1/3, "pool_b_csi500": 1/3, "pool_c_csi1000": 1/3, "cash": 0.0},
    "BEAR":        {"pool_a_hs300": 0.60, "pool_b_csi500": 0.40, "pool_c_csi1000": 0.0, "cash": 0.0},
    "RANGE_BOUND": {"pool_a_hs300": 0.0, "pool_b_csi500": 0.50, "pool_c_csi1000": 0.50, "cash": 0.0},
    "HIGH_VOL":    {"pool_a_hs300": 1/3, "pool_b_csi500": 1/3, "pool_c_csi1000": 1/3, "cash": 0.0},
    "LOW_VOL":     {"pool_a_hs300": 1/3, "pool_b_csi500": 1/3, "pool_c_csi1000": 1/3, "cash": 0.0},
}


def blend_with_trailing_ic(
    regime: str,
    pool_ic: dict[str, float],
    regime_weights: dict[str, float],
    ic_blend: float = 0.30,
) -> dict[str, float]:
    """Blend regime-prior weights with trailing IC, then renormalize on pools only."""
    pool_names = ["pool_a_hs300", "pool_b_csi500", "pool_c_csi1000"]
    ic_arr = np.array([pool_ic.get(p, 0.0) for p in pool_names])
    ic_shifted = ic_arr - ic_arr.max() + 10.0
    ic_soft = np.exp(ic_shifted)
    ic_weights = ic_soft / ic_soft.sum() if ic_soft.sum() > 0 else np.ones(3) / 3

    prior_arr = np.array([regime_weights.get(p, 0.0) for p in pool_names])
    blended = (1 - ic_blend) * prior_arr + ic_blend * ic_weights
    blended = blended / blended.sum() if blended.sum() > 0 else prior_arr

    result = dict(regime_weights)
    for i, p in enumerate(pool_names):
        result[p] = float(blended[i])
    return result
```

### `timing_engine/drawdown_guard.py`

(Full skeleton as shown in Section 6 above)

### `timing_engine/pool_definitions.py`

(Full skeleton as shown in Section 3 above)

---

## 9. Implementation Timeline

### Phase 1: Foundation (Week 1-2)

| Day | Task | Output | Verification |
|---|---|---|---|
| D1-2 | Write `pool_definitions.py` | Factor lists, `EqualWeightPoolStrategy`, universe benchmarks | `pytest tests/timing_engine/test_pool_definitions.py` |
| D3-5 | Write `weight_table.py` | `REGIME_POOL_WEIGHTS`, `blend_with_trailing_ic` | Unit test: all regimes return valid weights |
| D6-7 | Write `drawdown_guard.py` | `DrawdownGuard`, three-layer protection | Unit test: DD thresholds trigger correctly |

### Phase 2: Integration (Week 3-4)

| Day | Task | Output | Verification |
|---|---|---|---|
| D8-10 | Write `regime_router.py` | Full `RegimeRouter` class | Unit test: end-to-end on 5 regime scenarios |
| D11-12 | Register `R1_RegimeRouter` strategy | Entry in `strategies/production/__init__.py` | `analysis-v2 factor list \| grep R1` |
| D13-14 | Backtest single-pool via existing runner | Pool A/B/C standalone results | Compare vs P6 baseline |

### Phase 3: Validation (Week 5-6)

| Day | Task | Output | Verification |
|---|---|---|---|
| D15-17 | Write validation script | `scripts/validate_regime_router.py` | Runs all 7 configs × 3 periods |
| D18-19 | Run OOS comparison | OOS results table | Pass/fail against acceptance criteria |
| D20-21 | Run sensitivity tests | Sensitivity tables for DD thresholds, rebalance freq, cost | Document degradation boundaries |
| D22-23 | Write test suite | 4 test files, ≥ 20 tests | `pytest tests/timing_engine/ -v` |
| D24-25 | Fix bugs, iterate thresholds | Final parameter freeze | All acceptance criteria met |
| D26-28 | Documentation + PR | `B15-regime_router.md` → implementation notes | Covers design decisions, sensitivity results |

### Risk Mitigation

| Risk | Mitigation | Contingency |
|---|---|---|
| MarketState panel unavailable (data gap) | Fall back to `c7.detect_regime()` | Use vol-only regime (HIGH_VOL/LOW_VOL) |
| DD guard never fires (too lenient) | Lower thresholds to 8%/15% in v1.1 | Add trailing stop layer (B0-3) |
| Pool correlations too high (> 0.5) | Drop highest-correlation factor from duplicate pools | Reduce to 2 pools instead of 3 |
| Regime transitions too frequent | Increase `min_state_days` in StateConfig | Add smoothing window |
| prod_* factors not cached | Blocking dependency on `factor_batch.run()` | Pre-compute before validation |

---

## Appendix A: File Inventory

### New Files

| File | Lines (est) | Purpose |
|---|---|---|
| `timing_engine/regime_router.py` | ~250 | Top-level orchestrator |
| `timing_engine/weight_table.py` | ~60 | Regime→weight lookup |
| `timing_engine/drawdown_guard.py` | ~150 | DD protection |
| `timing_engine/pool_definitions.py` | ~120 | Pool factor lists + strategy wrappers |
| `scripts/validate_regime_router.py` | ~300 | OOS validation harness |
| `tests/timing_engine/test_regime_router.py` | ~100 | Unit + integration tests |
| `tests/timing_engine/test_weight_table.py` | ~50 | Weight correctness tests |
| `tests/timing_engine/test_drawdown_guard.py` | ~80 | DD trigger tests |
| `tests/timing_engine/test_pool_definitions.py` | ~50 | Factor list completeness tests |

### Modified Files

| File | Change |
|---|---|
| `strategies/production/__init__.py` | Register `R1_RegimeRouter` StrategyMeta |

## Appendix B: Data Dependencies

Before validation can run, verify:

```bash
# 1. MarketState panel exists
ls -la data_cache/temp/evaluation/market_analysis/state_panel.parquet

# 2. All required factors are cached
analysis-v2 factor list --json | jq -r '.[].name' | sort > /tmp/available_factors.txt
python3 -c "
from analysis_v2.timing_engine.pool_definitions import get_all_factors
for f in get_all_factors():
    print(f)
" | sort > /tmp/required_factors.txt
diff /tmp/required_factors.txt /tmp/available_factors.txt

# 3. Index close data exists (for vol percentile)
ls -la data_cache/market_data/daily/index_daily/ | head -5
```

## Appendix C: Architecture Decision Records

### ADR-001: Pool Composition via EqualWeight vs P3/P4/P5/P6 Exact Weights

**Decision**: Use equal-weight within each pool, not the exact weights from
the original StrategyMeta definitions.

**Rationale**: The original P5_CleanV1 weights (0.10 each) and P6_SecondSalaryV1
weights (0.30/0.25/0.25/0.20) were optimized for a CSI1000 universe. Reusing
them on HS300 (Pool A) or CSI500 (Pool B) would transfer weights that were
calibrated for a different factor IC structure. Equal-weight avoids this
transfer bias and is more robust to universe changes.

**Trade-off**: Loses the validated weight optimization from P6. If this turns
out to be significant, we can add pool-specific weights in v1.1.

### ADR-002: MarketState as Primary Regime Source

**Decision**: MarketState (dispersion + SMB) rather than c7.detect_regime
(vol + efficiency ratio).

**Rationale**: MarketState was validated in Phase 3 with OOS testing (2024-2026),
meeting all acceptance criteria (annual switches ≤ 6, avg duration ≥ 20d,
SMB spread ≥ 10bp). c7's regime detection was validated on CSI800 index
data only, not against factor portfolio performance.

**Trade-off**: MarketState requires `state_panel.parquet` (pre-computed).
If unavailable, fall back to c7.detect_regime.

### ADR-003: Static Weights in v1.0, IC-Blending in v1.1

**Decision**: Ship v1.0 with purely static `REGIME_POOL_WEIGHTS`. IC-blending
is documented but not implemented in the first release.

**Rationale**: The static weights already capture the core regime-adaptive
insight (different pools for different market conditions). IC-blending adds
parameter complexity (lookback window, blend ratio, softmax temperature)
that should be validated on top of a working baseline. Without the baseline,
it's impossible to attribute improvement to regime routing vs IC blending.

**Trade-off**: Misses the AlphaForge 2.43%→4.40% IC lift shown in c7.py.
This is acceptable because the lift was measured at the factor level, not
pool level; pool-level IC blending may have different dynamics.
