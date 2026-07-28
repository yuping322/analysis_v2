# B1-7 Market Breadth Filter + B1-8 Volatility Target Sizing — Technical Specification

> **Migration Item**: B1-7 (Market Breadth Filter), B1-8 (Volatility Target Sizing)
> **Source**: `testlixingren` breadth-gated position sizing + institutional vol-target frameworks
> **Priority**: P1 (Phase 3: 2-3 weeks)
> **Status**: Draft v1 — 2026-07-07

---

## 1. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                   Pipeline: BreadthGate → VolTargetSizer        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  FactorSignal (from P6 strategy or any factor panel)            │
│       │                                                          │
│       ▼                                                          │
│  ┌─────────────────────────────────────────┐                    │
│  │   BreadthGateFilter                     │  ← B1-7            │
│  │   ┌─────────────────────────────────┐   │                    │
│  │   │  Full-market AD Ratio           │   │                    │
│  │   │  Full-market NH/NL Ratio        │   │                    │
│  │   │  Full-market Volume Ratio       │   │                    │
│  │   │  → Composite z-score            │   │                    │
│  │   │  → Gating multiplier [0, 1]     │   │                    │
│  │   └─────────────────────────────────┘   │                    │
│  └────────────────┬────────────────────────┘                    │
│                   │ breadth_multiplier                           │
│                   ▼                                              │
│  ┌─────────────────────────────────────────┐                    │
│  │   VolTargetSizer                         │  ← B1-8            │
│  │   ┌─────────────────────────────────┐   │                    │
│  │   │  Target annual vol η (e.g. 15%) │   │                    │
│  │   │  Rolling realized vol σ         │   │                    │
│  │   │  → size_multiplier = η / σ      │   │                    │
│  │   │  → clamped to [0.2, 2.0]        │   │                    │
│  │   └─────────────────────────────────┘   │                    │
│  └────────────────┬────────────────────────┘                    │
│                   │ size_multiplier                              │
│                   ▼                                              │
│  composite_multiplier = breadth_mult × size_mult                 │
│       │                                                          │
│       ▼                                                          │
│  Adjusted position size = base_size × composite_multiplier       │
│                                                                  │
│  Then passed to backtesting engine as position size override     │
│  (replacing the fixed equal-weight allocation).                  │
└─────────────────────────────────────────────────────────────────┘
```

### File Layout

```
analysis_v2/
  signals/
    market_breadth.py             ← EXTEND: add full-market breadth components
    breadth_gate.py               ← NEW: BreadthGateFilter (composite z-score → multiplier)
  backtesting/
    position_sizer.py             ← NEW: PositionSizer protocol + VolTargetSizer
    types.py                      ← MODIFY: add PositionSizer protocol ref
    sparse_signal.py              ← MODIFY: add position_sizer hook to daily_hold_backtest
    engine.py                     ← MODIFY: add position_sizer parameter
    strategy_compose.py           ← MODIFY: Strategy dataclass add position_sizer field
  timing_engine/
    breadth_vol_pipeline.py       ← NEW: Pipeline orchestration (BreadthGate → VolTargetSizer → composite)
```

### Dependencies

| Module | Input | Direction |
|---|---|---|
| `signals/market_breadth.py` | `stock_daily/*.parquet` (close, volume, high_limit) | → AD ratio, NH/NL, volume ratio |
| `signals/breadth_gate.py` | Breadth components from market_breadth.py | → gating multiplier [0, 1] |
| `backtesting/position_sizer.py` | Portfolio NAV, position returns | → size multiplier [0.2, 2.0] |
| `backtesting/sparse_signal.py` | PositionSizer protocol impl | → adjusted trade sizes |
| `backtesting/strategy_compose.py` | Strategy.position_sizer | → metadata for backtest runner |
| `timing_engine/breadth_vol_pipeline.py` | All of the above | → composite multiplier |

### Non-Goals

- **Real-time breadth**: First version uses EOD close data only; intra-day breadth is out of scope
- **ETF/derivatives**: Cash allocation = 0% return; no bond/commodity routing
- **Transaction cost model**: Uses existing engine `commission_bps` + `slippage`
- **Factor computation**: All prod_* factors assumed pre-cached via `factor_batch.run()`

---

## 2. B1-7: Market Breadth Filter

### 2.1 Current State

`signals/market_breadth.py` (791 lines) contains 6 `SignalBase` subclasses:

| Class | Measure | Universe | Problem |
|---|---|---|---|
| `AdvanceDeclineSignal` | ADL divergence | HS300 (full spot scan) | Only HS300 (~300 stocks), not full market |
| `McClellanOscSignal` | McClellan oscillator | HS300 | Only HS300 |
| `StocksAboveMASignal` | % above MA | HS300 (30% sample) | Sampled, not full market |
| `NewHighLowRatioSignal` | NH/NL ratio | HS300 (100 stocks) | Sampled, 100 stocks only |
| `MarketBreadthThrust` | Breadth thrust | HS300 (30% sample) | Sampled |
| `TRINSignal` | TRIN (Arms) | Full market spot | Only `get_market_spot()` |
| `IndustryNewHighLowSignal` | Industry NH/NL | NewHighLowStat | Uses external stat API |

**Key limitation**: All breadth measures sample HS300 constituents (30% of market). The full `stock_daily/` parquet has 3274 trading days with 2400-5000 stocks/day.

### 2.2 Full-Market Breadth Components (New Functions)

```python
# analysis_v2/signals/market_breadth.py — append new functions
```

#### Component 1: AD Ratio (Advance-Decline Ratio)

```python
def calc_ad_ratio(
    close_panel: pd.DataFrame,
) -> pd.Series:
    """Full-market Advance/Decline ratio.

    For each date, count stocks where close > prev_close and close < prev_close.
    AD Ratio = advances / (declines + 1e-6).

    Returns: Series(date) of AD ratio values.
    """
```

#### Component 2: New-High / New-Low Ratio

```python
def calc_nhl_ratio(
    close_panel: pd.DataFrame,
    window: int = 50,
) -> pd.Series:
    """Full-market New-High / New-Low ratio.

    For each date and each stock, check if close is the highest (new high)
    or lowest (new low) over the trailing `window` days.
    NH/NL Ratio = (nh_count + 1) / (nl_count + 1).

    Returns: Series(date) of NH/NL ratio.
    """
```

#### Component 3: Volume Ratio

```python
def calc_volume_ratio(
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """Full-market volume ratio.

    Volume ratio = (advancing_volume / declining_volume) / (avg_adv_vol / avg_dec_vol)
    Normalized by rolling median volume per group.

    Returns: Series(date) of volume ratio.
    """
```

#### Component 4: Composite z-Score (BreadthGateFilter)

```python
# analysis_v2/signals/breadth_gate.py — NEW

class BreadthGateFilter:
    """Composite market breadth gate.

    Combines AD ratio, NH/NL ratio, volume ratio, and optionally the
    existing HS300 breadth into a single z-score, then maps to a
    gating multiplier via threshold or logistic function.

    The gate multiplier [0, 1] is applied upstream of position sizing:
        - multiplier = 1.0  → full allocation (healthy market)
        - multiplier = 0.0  → zero allocation (extreme bearish)
        - multiplier in (0, 1) → proportional reduction
    """

    def __init__(
        self,
        z_score_lookback: int = 60,
        gate_method: str = "logistic",  # "logistic" | "threshold"
        z_buy_threshold: float = -0.5,
        z_sell_threshold: float = -2.0,
        logistic_steepness: float = 1.0,
        logistic_midpoint: float = -1.0,
    ):
        ...

    def compute_components(
        self,
        close_panel: pd.DataFrame,
        volume_panel: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Return DataFrame with columns [ad_ratio, nhl_ratio, vol_ratio, z_composite]."""

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        close_panel: pd.DataFrame,
        volume_panel: pd.DataFrame | None = None,
    ) -> float:
        """Return gating multiplier for a single date.

        1. Compute all breadth components
        2. z-score normalize each component (rolling z-score over z_score_lookback)
        3. Average z-scores → composite z
        4. Map composite z → multiplier via logistic or threshold method

        Logistic: multiplier = 1 / (1 + exp(-steepness * (z - midpoint)))
        Threshold: multiplier = clamp((z - z_sell) / (z_buy - z_sell), 0, 1)
        """
```

### 2.3 Efficient Computation Strategy

Full-market breadth on 3274 × 5000 panel is expensive. Strategy:

```python
# Use vectorized rolling + broadcasting, NOT per-stock loops
def _vectorized_breadth_components(
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame | None = None,
    nhl_window: int = 50,
) -> pd.DataFrame:
    """Vectorized full-market breadth computation.

    Complexity:
        AD Ratio:       O(dates × stocks) — diff + sign, fully vectorized
        NH/NL Ratio:    O(dates × stocks × log(window)) — expanding max/min
        Volume Ratio:   O(dates × stocks) — grouped sum, fully vectorized

    Memory: ~2 GB for 3274 × 5000 float64 panel → use chunked processing
    with chunk_size=500 dates by default.
    """
    chunk_size = 500  # process 500 dates at a time
    results = []

    for start in range(0, len(close_panel), chunk_size):
        end = min(start + chunk_size, len(close_panel))
        chunk = close_panel.iloc[start:end]

        # AD ratio
        prev = close_panel.shift(1).iloc[start:end]
        ad_ratio = (chunk > prev).sum(axis=1) / ((chunk < prev).sum(axis=1) + 1e-6)

        # NH/NL
        nh_nl = _chunked_nhl(chunk, close_panel.iloc[:end], nhl_window)

        # Volume ratio (if volume provided)
        if volume_panel is not None:
            vol_chunk = volume_panel.iloc[start:end]
            adv_vol = vol_chunk.where(chunk > prev, 0).sum(axis=1)
            dec_vol = vol_chunk.where(chunk < prev, 0).sum(axis=1)
            vol_ratio = (adv_vol + 1) / (dec_vol + 1)
        else:
            vol_ratio = pd.Series(1.0, index=chunk.index)

        results.append(pd.DataFrame({
            "ad_ratio": ad_ratio,
            "nhl_ratio": nh_nl,
            "vol_ratio": vol_ratio,
        }, index=chunk.index))

    return pd.concat(results)
```

### 2.4 Integration with Existing Signals

The new `BreadthGateFilter` is a **complement** to existing `SignalBase` subclasses, not a replacement. The existing HS300-limited signals remain for backward compatibility.

New mode in `SignalDetector`:
```python
# signal_detector.register(BreadthGateFilter())
# breadth_gate.compute_multiplier(date, close_panel, volume_panel)
```

### 2.5 Implementation Plan

| Day | Task | Output | Verification |
|:---:|------|--------|-------------|
| 1-2 | Add `calc_ad_ratio()`, `calc_nhl_ratio()`, `calc_volume_ratio()` to `signals/market_breadth.py` | 3 vectorized functions | `pytest tests/signals/test_market_breadth_full.py` — verify vs sampled HS300 baseline |
| 3-4 | Write `signals/breadth_gate.py` with `BreadthGateFilter` | Composite z-score → multiplier class | Unit test: logistic & threshold mapping produce [0, 1] |
| 5 | Write `_vectorized_breadth_components()` with chunking | Efficient batch computation | Profile: 3274 × 5000 panel in < 30s |
| 6 | Unit tests + edge cases | Empty panel, single stock, all-limit-up day | `pytest -v tests/signals/test_breadth_gate.py` |

---

## 3. B1-8: Volatility Target Sizing

### 3.1 PositionSizer Protocol

New protocol in `backtesting/types.py`:

```python
@runtime_checkable
class PositionSizer(Protocol):
    """Contract for dynamic position sizing.

    Called per rebalance date by the backtesting engine to determine
    the size multiplier for the next holding period.

    The size_multiplier is applied to the base position size:
        adjusted_size = base_size × size_multiplier
    """

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float:
        """Return size multiplier for current period.

        Args:
            date: Current rebalance date.
            portfolio_value: Current total portfolio value.
            recent_returns: Daily portfolio returns (trailing window),
                            used for realized vol estimation.
            kwargs: Extensible for future sizer parameters.

        Returns:
            Float multiplier in [0.2, 2.0].
        """
        ...
```

### 3.2 VolTargetSizer

New class in `backtesting/position_sizer.py`:

```python
class VolTargetSizer:
    """Volatility target position sizing.

    Core formula:
        target_vol = η (annualized, e.g. 0.15)
        realized_vol = std(recent_daily_returns) × sqrt(252)
        size_multiplier = min(max(η / realized_vol, min_mult), max_mult)

    The multiplier is applied after the breadth gate, so:
        final_size = base_size × breadth_mult × vol_mult

    Parameters
    ----------
    target_vol : float
        Target annualized volatility (decimal). Default 0.15.
    lookback_days : int
        Rolling window for realized volatility estimation. Default 60.
    min_multiplier : float
        Floor for size_multiplier. Default 0.2.
    max_multiplier : float
        Ceiling for size_multiplier. Default 2.0.
    vol_estimator : str
        "std" (simple), "ewm" (exponentially weighted). Default "std".
    scale_to_cash : bool
        If True, also scale cash reserve proportionally. Default False.
    """

    def __init__(
        self,
        target_vol: float = 0.15,
        lookback_days: int = 60,
        min_multiplier: float = 0.2,
        max_multiplier: float = 2.0,
        vol_estimator: str = "std",
        scale_to_cash: bool = False,
    ):
        ...

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float:
        """Compute vol-targeted size multiplier.

        If recent_returns is None or too short, returns 1.0 (no adjustment).
        """
        if recent_returns is None or len(recent_returns) < self.lookback_days // 2:
            return 1.0

        trailing = recent_returns.iloc[-self.lookback_days:]
        if self.vol_estimator == "ewm":
            # Exponentially weighted: more weight on recent observations
            weights = np.exp(-np.arange(len(trailing)) * 0.05)
            weights /= weights.sum()
            daily_vol = float(np.sqrt(np.cov(trailing, aweights=weights)))
        else:
            daily_vol = float(trailing.std())

        ann_vol = daily_vol * np.sqrt(252)
        if ann_vol < 1e-6:
            return self.max_multiplier

        raw = self.target_vol / ann_vol
        return float(np.clip(raw, self.min_multiplier, self.max_multiplier))

    def __repr__(self) -> str:
        return (
            f"VolTargetSizer(η={self.target_vol:.0%}, lookback={self.lookback_days}d, "
            f"range=[{self.min_multiplier:.1f}, {self.max_multiplier:.1f}], "
            f"estimator={self.vol_estimator})"
        )
```

### 3.3 EWMA Vol Estimator Variant (v1.1)

```python
class EWMAVolSizer(VolTargetSizer):
    """EWMA volatility target sizer.

    Uses RiskMetrics-style exponential weighting:
        σ²_t = λ × σ²_{t-1} + (1 - λ) × r²_t
    where λ = 0.94 (daily) per RiskMetrics.

    More responsive to vol regime changes than equal-weight std.
    """

    def __init__(
        self,
        target_vol: float = 0.15,
        lambda_decay: float = 0.94,
        min_multiplier: float = 0.2,
        max_multiplier: float = 2.0,
    ):
        super().__init__(
            target_vol=target_vol,
            lookback_days=0,  # not used for EWMA
            min_multiplier=min_multiplier,
            max_multiplier=max_multiplier,
            vol_estimator="ewma",
        )
        self.lambda_decay = lambda_decay

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float:
        if recent_returns is None or len(recent_returns) < 20:
            return 1.0

        # RiskMetrics EWMA variance
        var = float(recent_returns.iloc[0] ** 2)
        for r in recent_returns.iloc[1:]:
            var = self.lambda_decay * var + (1 - self.lambda_decay) * r ** 2

        ann_vol = np.sqrt(var) * np.sqrt(252)
        if ann_vol < 1e-6:
            return self.max_multiplier

        raw = self.target_vol / ann_vol
        return float(np.clip(raw, self.min_multiplier, self.max_multiplier))
```

### 3.4 NullSizer (Identity / No-Op)

```python
class NullSizer:
    """No-op position sizer: always returns 1.0.

    Used as default when no position sizing is configured.
    """

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float:
        return 1.0
```

---

## 4. Backtesting Engine Integration

### 4.1 `Strategy` Dataclass Modification (`strategy_compose.py`)

```python
@dataclass
class Strategy:
    # ... existing fields ...
    position_sizer: PositionSizer | None = None  # NEW
    breadth_gate: BreadthGateFilter | None = None  # NEW
```

### 4.2 `daily_hold_backtest` Hook (`sparse_signal.py`)

In the main loop (around line 598-771), after computing `new_positions` but before allocating:

```python
# --- position size adjustment via breadth gate + vol target ---
if position_sizer is not None:
    # Build recent returns from equity curve
    if len(equity) >= position_sizer.lookback_days:
        recent = pd.Series(
            np.diff(np.log(np.maximum(equity[-position_sizer.lookback_days:], 1e-6)))
        )
    else:
        recent = None

    size_mult = position_sizer.compute_multiplier(
        date=dt,
        portfolio_value=total_value,
        recent_returns=recent,
    )
else:
    size_mult = 1.0

# Apply breadth gate (before vol target, as per pipeline order)
if breadth_gate is not None:
    breadth_mult = breadth_gate.compute_multiplier(
        date=dt, close_panel=close, volume_panel=volume_data,
    )
else:
    breadth_mult = 1.0

composite_mult = breadth_mult * size_mult

# Adjust allocation
if composite_mult < 1.0 and valid_stocks:
    proportional_cash = portfolio.cash * composite_mult
    # ... adjust allocate() call with scaled cash ...
    new_positions = allocator.allocate(
        portfolio=portfolio,
        stocks=valid_stocks,
        prices=prices,
        entry_date=dt,
        exit_date=exit_dt,
        scaling_factor=composite_mult,  # NEW parameter
        ...
    )
```

### 4.3 `HoldingRecord` Modification

```python
@dataclass
class HoldingRecord:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    stock: str
    shares: float
    entry_price: float
    breadth_mult: float = 1.0     # NEW: record the breadth multiplier at entry
    vol_mult: float = 1.0         # NEW: record the vol target multiplier at entry
```

### 4.4 `engine.py` Single-Factor Path

```python
def single_factor_backtest(
    ...existing params...,
    position_sizer: PositionSizer | None = None,  # NEW
    breadth_gate: BreadthGateFilter | None = None,  # NEW
) -> BacktestResult:
    # ... existing logic ...
    # After generating entries/exits, apply composite multiplier to size
    if position_sizer is not None:
        # Compute trailing portfolio vol and adjust size parameter
        trailing_rets = compute_trailing_returns(equity_curve)
        size_mult = position_sizer.compute_multiplier(
            date=close.index[-1],
            portfolio_value=equity_curve.iloc[-1],
            recent_returns=trailing_rets,
        )
        # Override `size` parameter in _build_portfolio
    # ...
```

### 4.5 Integration Points Summary

| File | Change | Risk |
|------|--------|------|
| `backtesting/types.py` | Add `PositionSizer` protocol | Low — additive protocol |
| `backtesting/position_sizer.py` | NEW: `VolTargetSizer`, `NullSizer`, `EWMAVolSizer` | Low — isolated |
| `backtesting/sparse_signal.py` | `HoldingRecord` +2 fields; `daily_hold_backtest()` +position_sizer/breadth_gate params | Medium — main loop change |
| `backtesting/engine.py` | `single_factor_backtest()` +2 optional params | Low — existing hook pattern |
| `backtesting/strategy_compose.py` | `Strategy` +2 fields | Low — additive |

---

## 5. Pipeline Orchestration

### 5.1 `timing_engine/breadth_vol_pipeline.py`

```python
"""BreadthGate → VolTargetSizer → composite multiplier pipeline.

Orchestrates the two risk layers and produces a single composite
multiplier that any backtest runner or strategy can consume.

Flow:
    BreadthGateFilter.compute_multiplier() → breadth_mult [0, 1]
    VolTargetSizer.compute_multiplier()     → size_mult   [0.2, 2.0]
    composite = breadth_mult × size_mult
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.position_sizer import VolTargetSizer, PositionSizer
from analysis_v2.signals.breadth_gate import BreadthGateFilter

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    date: str | pd.Timestamp
    breadth_multiplier: float
    size_multiplier: float
    composite_multiplier: float
    breadth_components: dict[str, float] = field(default_factory=dict)
    vol_estimate: float | None = None
    alarms: list[str] = field(default_factory=list)


class BreadthVolPipeline:
    """Composite risk pipeline: breadth gate × vol target.

    Usage:
        pipeline = BreadthVolPipeline(
            breadth_gate=BreadthGateFilter(),
            vol_sizer=VolTargetSizer(target_vol=0.15),
        )
        result = pipeline.run(
            date="2026-07-01",
            close_panel=ohlcv["close"],
            volume_panel=ohlcv.get("volume"),
            portfolio_value=1_000_000,
            recent_returns=trailing_rets,
        )
        # result.composite_multiplier = breadth_mult * size_mult
    """

    def __init__(
        self,
        breadth_gate: BreadthGateFilter | None = None,
        vol_sizer: PositionSizer | None = None,
        alarm_thresholds: dict[str, float] | None = None,
    ):
        self.breadth_gate = breadth_gate or BreadthGateFilter()
        self.vol_sizer = vol_sizer or VolTargetSizer()
        self.alarm_thresholds = alarm_thresholds or {
            "breadth_min": 0.1,
            "vol_mult_min": 0.3,
            "composite_min": 0.05,
        }

    def run(
        self,
        date: str | pd.Timestamp,
        close_panel: pd.DataFrame,
        volume_panel: pd.DataFrame | None = None,
        portfolio_value: float = 1_000_000,
        recent_returns: pd.Series | None = None,
    ) -> PipelineResult:
        alarms: list[str] = []

        # 1. Breadth gate
        breadth_mult = self.breadth_gate.compute_multiplier(
            date=date, close_panel=close_panel, volume_panel=volume_panel,
        )
        components = self.breadth_gate.last_components  # stored internally

        if breadth_mult < self.alarm_thresholds["breadth_min"]:
            alarms.append(f"breadth_collapse: mult={breadth_mult:.3f}")

        # 2. Vol target sizing
        vol_mult = self.vol_sizer.compute_multiplier(
            date=date, portfolio_value=portfolio_value,
            recent_returns=recent_returns,
        )

        if vol_mult < self.alarm_thresholds["vol_mult_min"]:
            alarms.append(f"vol_spike: mult={vol_mult:.3f}")

        # 3. Composite
        composite = breadth_mult * vol_mult

        if composite < self.alarm_thresholds["composite_min"]:
            alarms.append(f"near_zero_exposure: composite={composite:.4f}")

        return PipelineResult(
            date=date,
            breadth_multiplier=breadth_mult,
            size_multiplier=vol_mult,
            composite_multiplier=float(np.clip(composite, 0.0, 2.0)),
            breadth_components=components,
            vol_estimate=self.vol_sizer.last_vol_estimate
            if hasattr(self.vol_sizer, "last_vol_estimate")
            else None,
            alarms=alarms,
        )

    def run_series(
        self,
        dates: list[str | pd.Timestamp],
        close_panel: pd.DataFrame,
        volume_panel: pd.DataFrame | None = None,
        portfolio_values: pd.Series | None = None,
        recent_returns: pd.Series | None = None,
    ) -> list[PipelineResult]:
        """Run pipeline over a date sequence, accumulating vol state.

        For vol target, the recent_returns window grows iteratively.
        """
        results: list[PipelineResult] = []
        all_rets: list[float] = []

        for i, date in enumerate(dates):
            # Build rolling returns
            if portfolio_values is not None and i > 0:
                daily_ret = (portfolio_values.iloc[i] / portfolio_values.iloc[i - 1]) - 1
                all_rets.append(daily_ret)
            rolling = pd.Series(all_rets) if all_rets else recent_returns

            result = self.run(
                date=date,
                close_panel=close_panel,
                volume_panel=volume_panel,
                portfolio_value=portfolio_values.iloc[i]
                if portfolio_values is not None else 1_000_000,
                recent_returns=rolling,
            )
            results.append(result)

        return results
```

---

## 6. A/B Test Design — 4 Arms

### 6.1 Arms

| Arm ID | Breadth Gate | Vol Target Sizer | Description |
|--------|:---:|:---:|---|
| **A** (Baseline) | Off | Off | P6 strategy with fixed equal-weight allocation (current champion) |
| **B** (Breadth Only) | On | Off | P6 + BreadthGateFilter only (tests breadth value in isolation) |
| **C** (Vol Only) | Off | On | P6 + VolTargetSizer only (tests vol-target value in isolation) |
| **D** (Both) | On | On | P6 + BreadthGate × VolTargetSizer composite |

### 6.2 Validation Script

```python
# scripts/validate_breadth_vol.py

from analysis_v2.backtesting.strategy_compose import Strategy, backtest_strategy
from analysis_v2.signals.breadth_gate import BreadthGateFilter
from analysis_v2.backtesting.position_sizer import VolTargetSizer
from analysis_v2.timing_engine.breadth_vol_pipeline import BreadthVolPipeline

ARMS = {
    "A_baseline": Strategy(
        name="P6_Baseline",
        factors=["prod_low_close_var", "prod_low_volume_var",
                 "prod_low_turnover_20d", "prod_close_rank_std"],
        composite_method="equal_weight",
    ),
    "B_breadth_only": Strategy(
        name="P6_BreadthGate",
        factors=[...same...],
        composite_method="equal_weight",
        breadth_gate=BreadthGateFilter(),
    ),
    "C_vol_only": Strategy(
        name="P6_VolTarget",
        factors=[...same...],
        composite_method="equal_weight",
        position_sizer=VolTargetSizer(target_vol=0.15),
    ),
    "D_both": Strategy(
        name="P6_BreadthVol",
        factors=[...same...],
        composite_method="equal_weight",
        breadth_gate=BreadthGateFilter(),
        position_sizer=VolTargetSizer(target_vol=0.15),
    ),
}

def validate():
    """Run 4 arms × 3 OOS periods. Compare metrics."""
```

### 6.3 Comparison Matrix

| Metric | Baseline (A) | Breadth Only (B) | Vol Only (C) | Both (D) |
|--------|:---:|:---:|:---:|:---:|
| Annual Return | ~+28% | ? | ? | ? |
| Sharpe | ~1.30 | ? | ? | ? |
| Max DD | -38.57% | ? | ? | ? |
| Calmar | ~0.73 | ? | ? | ? |
| Avg Position Count | 4-10 | ? | ? | ? |
| Turnover | ? | ? | ? | ? |

### 6.4 Expected Outcomes

| Arm | Expected Delta from Baseline | Rationale |
|-----|:---:|---|
| **B** | DD -38% → ~-30%, Sharpe ~1.35 | Breadth gate removes positions in extreme bear markets (2018, 2022), cutting tail losses |
| **C** | DD -38% → ~-25%, Sharpe ~1.50 | Vol target scales down in high-vol regimes (2020 COVID spike, 2022 rate hikes), avoids oversized bets |
| **D** | DD -38% → ~-20%, Sharpe ~1.60 | Composite multiplicative effect: breadth removes worst periods, vol smooths remaining volatility |

### 6.5 Three OOS Periods

| Period | Label | Market Characteristics |
|--------|-------|----------------------|
| 2018-01 to 2020-12 | OOS1 | Trade war, COVID crash, recovery |
| 2021-01 to 2023-12 | OOS2 | Post-COVID rotation, rate hikes |
| 2024-01 to 2026-07 | OOS3 | Recent structural market |

### 6.6 Pass Criteria

```yaml
acceptance:
  - "Arm D (both) beats Arm A (baseline) on Sharpe in ≥ 2 of 3 OOS periods"
  - "Arm D max DD ≤ -25% (strict goal) or ≤ -30% (relaxed)"
  - "Arm C (vol only) shows ≤ 5% annual return degradation from Arm A"
  - "Arm B (breadth only) reduces DD ≥ 5pp from Arm A"
  - "Breadth multiplier < 0.5 at least once per OOS period (gate actually triggers)"
  - "Vol multiplier mean ≈ 1.0 over full period (vol target hovers near η)"
  - "Turnover increase from A→D ≤ 50% (not overtrading)"
```

### 6.7 Sensitivity Tests

| Test | Parameter | Range |
|------|-----------|-------|
| Vol target η | target_vol | 0.10, 0.15, 0.20, 0.25 |
| Vol lookback | lookback_days | 20, 40, 60, 120 |
| Breadth gate method | gate_method | "logistic", "threshold" |
| Breadth logistic steepness | logistic_steepness | 0.5, 1.0, 2.0 |
| Breadth z-score lookback | z_score_lookback | 20, 60, 120, 252 |
| Composite clamp max | max_multiplier | 1.5, 2.0, 3.0 |

---

## 7. Code Skeleton (~320 lines)

### 7.1 `signals/market_breadth.py` — Additions (~80 lines)

```python
# === NEW: Full-market breadth components ==========================

def calc_ad_ratio(close_panel: pd.DataFrame) -> pd.Series:
    """Full-market Advance/Decline ratio."""
    prev = close_panel.shift(1)
    advances = (close_panel > prev).sum(axis=1)
    declines = (close_panel < prev).sum(axis=1)
    return advances / (declines + 1e-6)


def calc_nhl_ratio(close_panel: pd.DataFrame, window: int = 50) -> pd.Series:
    """Full-market New-High / New-Low ratio."""
    rolling_max = close_panel.rolling(window, min_periods=window // 2).max()
    rolling_min = close_panel.rolling(window, min_periods=window // 2).min()
    new_high = (close_panel >= rolling_max).sum(axis=1)
    new_low = (close_panel <= rolling_min).sum(axis=1)
    return (new_high + 1) / (new_low + 1)


def calc_volume_ratio(
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame,
    window: int = 20,
) -> pd.Series:
    """Full-market advancing/declining volume ratio normalized by rolling median."""
    prev = close_panel.shift(1)
    adv_vol = volume_panel.where(close_panel > prev, 0).sum(axis=1)
    dec_vol = volume_panel.where(close_panel < prev, 0).sum(axis=1)
    raw = (adv_vol + 1) / (dec_vol + 1)
    med = raw.rolling(window, min_periods=window // 2).median()
    return raw / med.clip(lower=1e-6)


def compute_breadth_panel(
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame | None = None,
    nhl_window: int = 50,
) -> pd.DataFrame:
    """Compute all breadth components in one vectorized pass."""
    ad = calc_ad_ratio(close_panel)
    nhl = calc_nhl_ratio(close_panel, nhl_window)
    vr = calc_volume_ratio(close_panel, volume_panel) if volume_panel is not None else pd.Series(1.0, index=close_panel.index)
    return pd.DataFrame({"ad_ratio": ad, "nhl_ratio": nhl, "vol_ratio": vr}, index=close_panel.index)
```

### 7.2 `signals/breadth_gate.py` — NEW (~100 lines)

```python
"""BreadthGateFilter — composite market breadth gating.

Combines AD ratio, NH/NL ratio, volume ratio into z-score → [0, 1] multiplier.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .market_breadth import compute_breadth_panel

logger = logging.getLogger(__name__)


class BreadthGateFilter:
    """Composite market breadth gate producing a [0, 1] multiplier."""

    def __init__(
        self,
        z_score_lookback: int = 60,
        gate_method: str = "logistic",
        z_buy_threshold: float = -0.5,
        z_sell_threshold: float = -2.0,
        logistic_steepness: float = 1.0,
        logistic_midpoint: float = -1.0,
    ):
        self.z_score_lookback = z_score_lookback
        self.gate_method = gate_method
        self.z_buy = z_buy_threshold
        self.z_sell = z_sell_threshold
        self.steepness = logistic_steepness
        self.midpoint = logistic_midpoint
        self.last_components: dict[str, float] = {}

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        close_panel: pd.DataFrame,
        volume_panel: pd.DataFrame | None = None,
    ) -> float:
        panel = compute_breadth_panel(close_panel, volume_panel)
        if panel.empty or date not in panel.index:
            return 1.0
        z = self._composite_z(panel, date)
        mult = self._z_to_multiplier(z)
        self.last_components = {
            "z_composite": float(z),
            "ad_ratio": float(panel.loc[date, "ad_ratio"]),
            "nhl_ratio": float(panel.loc[date, "nhl_ratio"]),
            "vol_ratio": float(panel.loc[date, "vol_ratio"]),
        }
        return mult

    def _composite_z(self, panel: pd.DataFrame, date: str | pd.Timestamp) -> float:
        if date not in panel.index:
            return 0.0
        idx = panel.index.get_loc(date)
        start = max(0, idx - self.z_score_lookback)
        lookback = panel.iloc[start: idx + 1]
        if len(lookback) < 10:
            return 0.0
        z_scores = []
        for col in panel.columns:
            vals = lookback[col].dropna()
            if len(vals) < 10:
                continue
            mu, sigma = vals.mean(), vals.std()
            if sigma < 1e-6:
                continue
            z = (panel.loc[date, col] - mu) / sigma
            z_scores.append(z)
        return float(np.mean(z_scores)) if z_scores else 0.0

    def _z_to_multiplier(self, z: float) -> float:
        if self.gate_method == "logistic":
            return float(1.0 / (1.0 + np.exp(-self.steepness * (z - self.midpoint))))
        clipped = (z - self.z_sell) / (self.z_buy - self.z_sell) if self.z_buy != self.z_sell else 0.5
        return float(np.clip(clipped, 0.0, 1.0))
```

### 7.3 `backtesting/position_sizer.py` — NEW (~90 lines)

```python
"""Position sizing protocols and implementations.

Provides:
    - PositionSizer protocol (in types.py, see below)
    - VolTargetSizer: target annual vol → daily size multiplier
    - EWMAVolSizer: RiskMetrics-style EWMA vol estimation
    - NullSizer: no-op (always 1.0)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class VolTargetSizer:
    """Target annualized volatility → position size multiplier."""

    def __init__(
        self,
        target_vol: float = 0.15,
        lookback_days: int = 60,
        min_multiplier: float = 0.2,
        max_multiplier: float = 2.0,
        vol_estimator: str = "std",
    ):
        self.target_vol = target_vol
        self.lookback_days = lookback_days
        self.min_mult = min_multiplier
        self.max_mult = max_multiplier
        self.vol_estimator = vol_estimator
        self.last_vol_estimate: float | None = None

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float:
        _ = date, portfolio_value
        if recent_returns is None or len(recent_returns) < 10:
            return 1.0
        trailing = recent_returns.iloc[-self.lookback_days:] if self.lookback_days > 0 else recent_returns
        if self.vol_estimator == "ewm":
            decay = 1.0 - 2.0 / (len(trailing) + 1)
            weights = pd.Series((1 - decay) * decay ** np.arange(len(trailing)), index=trailing.index)
            weights /= weights.sum()
            daily_vol = float(np.sqrt(np.cov(trailing, aweights=weights.values)))
        else:
            daily_vol = float(trailing.std())
        ann_vol = daily_vol * np.sqrt(252)
        self.last_vol_estimate = ann_vol
        if ann_vol < 1e-6:
            return self.max_mult
        raw = self.target_vol / ann_vol
        return float(np.clip(raw, self.min_mult, self.max_mult))


class EWMAVolSizer(VolTargetSizer):
    def __init__(self, target_vol: float = 0.15, lambda_decay: float = 0.94, min_mult: float = 0.2, max_mult: float = 2.0):
        super().__init__(target_vol=target_vol, lookback_days=0, min_multiplier=min_mult, max_multiplier=max_mult, vol_estimator="ewma")
        self.lambda_decay = lambda_decay

    def compute_multiplier(self, date, portfolio_value, recent_returns=None, **kwargs):
        if recent_returns is None or len(recent_returns) < 20:
            return 1.0
        var = float(recent_returns.iloc[0] ** 2)
        for r in recent_returns.iloc[1:]:
            var = self.lambda_decay * var + (1 - self.lambda_decay) * r ** 2
        ann_vol = np.sqrt(var) * np.sqrt(252)
        self.last_vol_estimate = float(ann_vol)
        if ann_vol < 1e-6:
            return self.max_mult
        raw = self.target_vol / ann_vol
        return float(np.clip(raw, self.min_mult, self.max_mult))


class NullSizer:
    def compute_multiplier(self, date, portfolio_value, recent_returns=None, **kwargs):
        return 1.0
```

### 7.4 `backtesting/types.py` — Protocol addition (~10 lines)

```python
@runtime_checkable
class PositionSizer(Protocol):
    """Per-rebalance position size adjustment."""

    def compute_multiplier(
        self,
        date: str | pd.Timestamp,
        portfolio_value: float,
        recent_returns: pd.Series | None = None,
        **kwargs,
    ) -> float: ...
```

### 7.5 `timing_engine/breadth_vol_pipeline.py` — Pipeline (~50 lines)

(Skeleton identical to Section 5.1 above)

---

## 8. Implementation Timeline

### Week 1: Breadth Gate (B1-7)

| Day | Task | Output | Verification |
|:---:|------|--------|-------------|
| D1 | Add `calc_ad_ratio()`, `calc_nhl_ratio()`, `calc_volume_ratio()` to `market_breadth.py` | 3 vectorized functions | `pytest tests/signals/test_market_breadth_full.py` |
| D2 | Write `BreadthGateFilter` class + composite z-score | Gating multiplier [0, 1] | Unit test all gate methods |
| D3 | Write `_vectorized_breadth_panel()` with chunking | Efficient computation | Profile < 30s on full panel |
| D4 | Unit tests + edge cases | Coverage ≥ 90% | `pytest -v --cov=signals.breadth_gate` |
| D5 | Integration smoke test | Breadth gate returns reasonable values on 2020 COVID data | Visual check: multiplier dips below 0.3 in March 2020 |

### Week 2: Vol Target Sizer (B1-8)

| Day | Task | Output | Verification |
|:---:|------|--------|-------------|
| D6 | Add `PositionSizer` protocol to `types.py` + `NullSizer` | Protocol importable | `mypy --strict` passes |
| D7 | Write `VolTargetSizer` | Size multiplier [0.2, 2.0] | Unit test: high vol → small multiplier |
| D8 | Write `EWMAVolSizer` | EWMA variant | Unit test: vs std variant |
| D9 | Write `BreadthVolPipeline` | Pipeline orchestration | Integration test: composite multipler |
| D10 | Unit tests + edge cases | Coverage ≥ 90% | `pytest -v --cov=backtesting.position_sizer` |

### Week 3: Integration + A/B Test

| Day | Task | Output | Verification |
|:---:|------|--------|-------------|
| D11 | Modify `Strategy` dataclass | `position_sizer` + `breadth_gate` fields | Importable without breaking existing usage |
| D12 | Modify `sparse_signal.py` + `engine.py` | Sizing hooks in both backtest paths | Backtest runs with NullSizer (no behavior change) |
| D13 | Write validation script `validate_breadth_vol.py` | 4-arm A/B test harness | Runs all 3 OOS periods |
| D14 | Run baseline vs breadth-only | Arm A vs B results | Document DD improvement |
| D15 | Run vol-only vs both | Arm C vs D results | Document composite effect |
| D16 | Sensitivity tests | Parameter sweep table | Identify robust defaults |
| D17 | Fix bugs, finalize defaults | Parameter freeze | All acceptance criteria met |
| D18-19 | Documentation + PR + code review | `B17-B18-breadth_voltarget.md` → final | Ruff + mypy zero errors |

### Risk Mitigation

| Risk | Mitigation | Contingency |
|------|-----------|-------------|
| Full-market breadth on 5000×3274 panel is too slow (> 60s) | Use chunked processing (500 dates/chunk) | Cache breadth panel daily and reuse |
| Breadth gate never triggers (too lenient) | Calibrate z-score thresholds on 2018 + 2022 bear markets | Use logistic with steeper slope; fallback NH/NL-only |
| Vol target causes excessive turnover | Add smoothing (EWMA vol, longer lookback) | Cap multiplier change per rebalance to ±20% |
| P6 strategy already uses breadth gating (Strat12) | Strat12 uses tiered holding count, not multiplier | Use breadth gate as override on top of Strat12 |
| Breadth and vol have overlapping effect (mult × mult over-penalizes) | Monitor correlation of the two multipliers | If correlated > 0.5, use max(breadth_mult, vol_mult) instead of product |

---

## Appendix A: File Inventory

### New Files

| File | Lines | Purpose |
|------|------:|---------|
| `signals/breadth_gate.py` | ~100 | BreadthGateFilter + composite z-score |
| `backtesting/position_sizer.py` | ~90 | VolTargetSizer, EWMAVolSizer, NullSizer |
| `timing_engine/breadth_vol_pipeline.py` | ~120 | Pipeline orchestration |
| `scripts/validate_breadth_vol.py` | ~250 | 4-arm A/B validation harness |
| `tests/signals/test_market_breadth_full.py` | ~80 | Full-market breadth unit tests |
| `tests/signals/test_breadth_gate.py` | ~60 | BreadthGateFilter unit tests |
| `tests/backtesting/test_position_sizer.py` | ~80 | VolTargetSizer unit tests |
| `tests/timing_engine/test_breadth_vol_pipeline.py` | ~60 | Pipeline integration tests |

### Modified Files

| File | Change |
|------|--------|
| `signals/market_breadth.py` | Add `calc_ad_ratio()`, `calc_nhl_ratio()`, `calc_volume_ratio()`, `compute_breadth_panel()` |
| `backtesting/types.py` | Add `PositionSizer` protocol |
| `backtesting/sparse_signal.py` | `HoldingRecord` +2 fields; `daily_hold_backtest()` +2 params |
| `backtesting/engine.py` | `single_factor_backtest()` +2 optional params |
| `backtesting/strategy_compose.py` | `Strategy` dataclass +2 optional fields |

---

## Appendix B: Data Dependencies

```bash
# Before validation:
# 1. Market close panel exists
ls -la data_cache/market_data/daily/stock_daily/*.parquet | wc -l
# Expected: ~3274 files (one per trading day)

# 2. Volume data (same parquet files, volume column)
python3 -c "
from analysis_v2.core import FactorCache
cache = FactorCache()
ohlcv = cache.load_market_panel('2025-01-01', '2025-01-31', columns=['close', 'volume', 'high_limit'])
print('close:', ohlcv['close'].shape)
print('volume:', ohlcv['volume'].shape)
"

# 3. P6 strategy factors pre-cached
analysis-v2 factor list --json | jq -r '.[] | select(.name | startswith("prod_")) | .name'
```

---

## Appendix C: Architecture Decision Records

### ADR-001: Separate PositionSizer Protocol vs Method on Strategy

**Decision**: `PositionSizer` as a standalone protocol (not a method on `Strategy`).

**Rationale**: Position sizing is a cross-cutting concern shared across strategies. Making it a standalone protocol allows:
- Reuse the same `VolTargetSizer` across P6, regime router, and breadth-gated strategies
- Swap sizers without changing strategy definitions
- Unit-test sizers independently of strategy composition

### ADR-002: Composite Multiplier as Product vs Max

**Decision**: `composite = breadth_mult × size_mult` (product).

**Rationale**: The two layers target independent risk dimensions:
- Breadth gate: market health (binary-like, can go to 0)
- Vol target: portfolio risk level (continuous, rarely below 0.3)

Both should be able to independently reduce exposure. The product ensures the more conservative of the two always dominates. If both are at 0.5 independently, the combined 0.25 correctly reflects overlapped caution.

**Monitored**: If correlation between breadth_mult and vol_mult exceeds 0.5 (both triggered by same market events), switch to `min()` or `max()`.

### ADR-003: Full-Market vs HS300-Only Breadth

**Decision**: Full-market (all stocks in `stock_daily/`).

**Rationale**: HS300 breadth sampled only 30% of the market, missing small-cap breadth signals. The 2015 crash and 2022 bear market both originated in small-cap breadth deterioration weeks before HS300 showed signs. Full-market vectorized computation with chunking (< 30s for 3274 days) makes this feasible.

### ADR-004: Vol Target Multiplier Clamped, Not Binary

**Decision**: Vol target outputs continuous multiplier [0.2, 2.0] rather than binary on/off.

**Rationale**: A binary switch (vol > threshold → halve positions) creates sharp equity curve transitions that degrade risk-adjusted returns. Continuous scaling proportional to η/σ preserves the factor selection mechanics while adjusting for regime. The 0.2 floor prevents complete position elimination from vol alone (breadth gate handles that).

### ADR-005: NullSizer Default, Not Optional

**Decision**: Use `NullSizer` as the default position_sizer rather than `None` with `if` checks.

**Rationale**: Simplifies engine code (always calls `.compute_multiplier()`, no conditional branches). The NullSizer is a zero-overhead identity function.

---

## Appendix D: Glossary

| Term | Definition |
|------|-----------|
| AD Ratio | (Advances) / (Declines). Values > 1: more stocks up than down. |
| NH/NL Ratio | (New Highs + 1) / (New Lows + 1). Values >> 1: broad upward momentum. |
| Volume Ratio | Advancing volume / Declining volume, normalized by rolling median. |
| Composite z-Score | Average z-score of AD ratio, NH/NL, volume ratio. z < -1: bearish breadth. |
| Breadth Multiplier | [0, 1] mapping of composite z-score to position scaling. 0 = zero exposure. |
| Vol Target η | Target annualized volatility (e.g., 15%). The core parameter of vol targeting. |
| Size Multiplier | [0.2, 2.0] scaling from vol target: η / realized_vol, clamped. |
| Composite Multiplier | breadth_mult × size_mult, clamped to [0, 2]. |
