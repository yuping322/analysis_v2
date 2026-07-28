# B1-12 EPO Risk Parity — Technical Specification

**Source**: JQ558_0107 multi-asset ETF momentum rotation, EPO optimization (106.43% ann.)
**Target**: Replace P6 `_build_target_weights` equal-weight with risk-budgeted/mean-variance optimization
**Baseline**: P6 Sharpe 1.302 / DD -38.57% (equal-weight top-30, 20d rebalance)
**Target**: Sharpe 1.40-1.50 / DD <= 35% / turnover <= 40% (20d)

---

## 1. Framework Architecture

```
backtesting/
├── optimization.py              # EXISTS: MVO / RP / BL (input=returns DF)
├── portfolio/
│   ├── __init__.py              # NEW — exports
│   ├── epo.py                   # NEW — EPO optimizer (score→weights)
│   ├── covariance.py            # NEW — covariance estimators
│   └── constraints.py           # NEW — position/budget constraints
├── weights.py                   # EXISTS: equal, inv-vol, inv-cov
├── factor_strategy.py           # EXISTS: run_factor_strategy_backtest
└── rebalancing.py               # EXISTS: cost-aware rebalance calc
```

### Data Flow

```
FactorCache.get(factor_name)     → factor_panel (date×symbol)        [现有]
FactorCache.load_market_panel()  → OHLCV panel                      [现有]
   ↓
OptimalWeightStrategy            ← NEW strategy
   ├── factor_panel → rank → top-K selected
   ├── selected returns → CovarianceEstimator → Σ
   ├── Σ + signal + risk_budget → EPOOptimizer → w*
   └── w* → run_factor_strategy_backtest(weights=w*)
```

### Position in Backtest Pipeline

The existing `run_factor_strategy_backtest()` in `factor_strategy.py` calls `_build_target_weights()` which assigns `1/K` equal-weight. The EPO insertion point is a **drop-in replacement** for this function — same signature, same integration contract with the backtest loop:

```
run_factor_strategy_backtest(close, factor)
  → _build_target_weights(factor, cfg)            # OLD: equal-weight
  → _build_optimal_weights(factor, close, cfg)    # NEW: EPO
  → _apply_rebalance(weights, freq)
  → compute returns, equity, metrics
```

---

## 2. Optimization Methods

### 2.1 `backtesting/portfolio/epo.py` — New Module

#### Data Structures

```python
@dataclass
class EPOConfig:
    """Configuration for EPO optimizer."""
    method: Literal["min_var", "risk_parity", "mean_variance", "black_litterman"] = "risk_parity"
    lambda_: float = 1.0           # risk aversion (MVO / BL)
    cov_estimator: Literal["ledoit_wolf", "sample", "factor_model"] = "ledoit_wolf"
    cov_window: int = 252          # rolling window for covariance
    risk_budget: list[float] | None = None  # per-asset risk budget
    max_weight: float = 0.10       # single-name cap
    min_weight: float = 0.005      # single-name floor
    leverage: float = 1.0          # gross leverage limit
    turnover_penalty: float = 0.0  # TC penalty multiplier in objective
    tc_cost_rate: float = 0.001    # assumed transaction cost

@dataclass
class EPOAllocation:
    weights: dict[str, float]       # symbol → weight
    expected_return: float
    expected_vol: float
    sharpe: float
    risk_contribution: dict[str, float]  # symbol → risk contribution %
    converged: bool
    n_iterations: int
```

#### Optimization Objective (Unified)

All methods minimize a risk-adjusted objective:

```
min_w  f_risk(w, Σ) - λ * g_signal(w, s) + γ * turnover_penalty(w, w_prev)

subject to:
  Σ w_i = 1.0          (fully invested)
  w_i >= min_weight    (diversification floor)
  w_i <= max_weight    (concentration limit)
  Σ |w_i| <= leverage  (gross exposure)
```

The `f_risk` and `g_signal` terms differ per method (see §2.2).

#### Solver

Use `scipy.optimize.minimize` (SLSQP) — matches the existing `optimization.py` convention. No cvxpy dependency (not in `pyproject.toml`). Fallback: equal-weight if solver fails.

For `mean_variance` with convex objective + linear constraints, try `method="SLSQP"` then fallback to `"trust-constr"`.

### 2.2 Method Details

#### Method A: Minimum Variance

```
f_risk = w^T Σ w
g_signal = 0             (no return forecast)
```

Unconstrained optimal: `w* = Σ^{-1} 1 / (1^T Σ^{-1} 1)` → equals existing `inverse_covariance_weights()` in `weights.py`. With constraints, solve numerically.

Pseudo-code:
```python
def min_variance(returns: pd.DataFrame, prev: np.ndarray | None, cfg) -> EPOAllocation:
    Sigma = estimate_cov(returns, cfg.cov_estimator)
    n = returns.shape[1]
    # objective: min w^T Σ w
    # constraints: sum(w)=1, w_i in [min_weight, max_weight]
    result = minimize(
        lambda w: w @ Sigma @ w,
        x0=prev or inv_vol_init(returns),
        bounds=[(cfg.min_weight, cfg.max_weight)] * n,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
        method="SLSQP",
    )
    ...
```

#### Method B: Risk Parity

```
f_risk = Σ_i (RC_i - target_rc_i)^2
  where RC_i = w_i * (Σ w)_i / sqrt(w^T Σ w)
  target_rc_i = 1/n  (equal risk contribution)
g_signal = 0
```

Pseudo-code (reimplements `optimization.py:risk_parity_optimization` but integrated with signals):
```python
def risk_parity(returns: pd.DataFrame, prev: np.ndarray | None, cfg) -> EPOAllocation:
    Sigma = estimate_cov(returns, cfg.cov_estimator)
    n = returns.shape[1]
    budget = cfg.risk_budget or [1/n] * n

    def objective(w):
        port_vol = sqrt(w @ Sigma @ w)
        rc = w * (Sigma @ w) / port_vol
        return sum((rc_i - b)**2 for rc_i, b in zip(rc, budget))

    x0 = prev or inv_vol_init(returns)
    ...
```

#### Method C: Mean-Variance (MVO)

```
f_risk = 0.5 * λ * w^T Σ w
g_signal = w^T s
  where s = signal (z-scored factor scores for selected stocks)
```

Wrapper around existing `mean_variance_optimization()` in `optimization.py` but:
- `mu` = signal vector (not historical returns mean)
- `Sigma` = shrinkage estimator from selected-stock returns
- returns = selected-stock pct_change over rolling window

Pseudo-code:
```python
def mean_variance(signal: pd.Series, selected_returns: pd.DataFrame, prev, cfg) -> EPOAllocation:
    mu = signal.reindex(selected_returns.columns).fillna(0).values
    Sigma = estimate_cov(selected_returns, cfg.cov_estimator)
    # objective: max mu^T w - 0.5 * λ * w^T Σ w
    ...
```

#### Method D: Black-Litterman

```
s_bl = blend(s_prior, s_signal, τ, Ω)
  where s_prior = δ * Σ * w_mkt     (implied from market weights)
        s_signal = view vector       (z-scored factor scores)
        τ = 0.05                     (uncertainty scalar)
        Ω: diagonal — (1-c)/c * Σ_ii for asset with confidence c
```

Then feed `s_bl` into MVO objective (same as Method C).

Pseudo-code:
```python
def black_litterman(signal, selected_returns, view_conf, prev, cfg) -> EPOAllocation:
    Sigma = estimate_cov(selected_returns, cfg.cov_estimator)
    n = len(signal)
    # market prior: equal-weight
    w_mkt = ones(n) / n
    δ = (mu_mean @ w_mkt) / (w_mkt @ Sigma @ w_mkt)
    s_prior = δ * Sigma @ w_mkt
    # view = signal, conf = view_conf
    τΣ = τ * Sigma
    s_posterior = BL_formula(s_prior, signal, τΣ, Ω)
    return mean_variance(s_posterior, selected_returns, prev, cfg)
```

### 2.3 Method Selection Logic

| Regime | Recommended Method | Rationale |
|--------|-------------------|-----------|
| Factor IC > 0.05 | `mean_variance` | Trust signal, optimize for alpha |
| Factor IC 0.02–0.05 | `risk_parity` | Moderate signal, focus on risk |
| Factor IC < 0.02 | `min_var` | Weak signal, minimize volatility |
| Many factors + views | `black_litterman` | Blend market equilibrium with signals |

For P6 specifically, start with `risk_parity` (the 4 stable factors have IC 0.02-0.06).

---

## 3. Covariance Estimation

### 3.1 `backtesting/portfolio/covariance.py` — New Module

```python
def estimate_cov(returns: pd.DataFrame, method: str, **kw) -> np.ndarray:
    """Dispatch to estimator. Returns n×n covariance matrix."""
    if method == "sample":
        return returns.cov().values
    if method == "ledoit_wolf":
        return _ledoit_wolf(returns)
    if method == "factor_model":
        return _factor_model_cov(returns, n_factors=5)
    raise ValueError(f"Unknown cov method: {method}")
```

#### 3.2 Ledoit-Wolf Shrinkage (existing in `optimization.py:16-64`)

Reuse existing `ledoit_wolf_shrinkage()` — proven numerically stable. Expose through `covariance.py` for clean import:

```python
# covariance.py
from analysis_v2.backtesting.optimization import ledoit_wolf_shrinkage

def _ledoit_wolf(returns: pd.DataFrame) -> np.ndarray:
    cov, _ = ledoit_wolf_shrinkage(returns)
    return cov
```

#### 3.3 Rolling Window

All estimators use a rolling window of `cfg.cov_window` (default 252 trading days) — 1 year of daily returns. For the backtest:

```python
# at each rebalance date t:
window_start = t - timedelta(days=365)  # ~252 trading days
window_returns = all_returns.loc[window_start:t, selected_stocks]
Sigma = estimate_cov(window_returns, cfg.cov_estimator)
```

#### 3.4 Factor Model Covariance (for large universes)

When the selected universe > 50 stocks, sample covariance is noisy. Use a 1-factor or 5-factor model:

```python
def _factor_model_cov(returns: pd.DataFrame, n_factors: int = 5) -> np.ndarray:
    # PCA-based factor model
    T, N = returns.shape
    demeaned = returns.values - returns.values.mean(axis=0)
    U, S, Vt = np.linalg.svd(demeaned, full_matrices=False)
    F = U[:, :n_factors] * S[:n_factors]        # T×k factor returns
    B = Vt[:n_factors, :].T                      # N×k loadings
    specific = demeaned - F @ B.T                # idiosyncratic
    psi = np.diag(specific.var(axis=0))          # diagonal specific variance
    cov = B @ np.eye(n_factors) @ B.T + psi
    return cov
```

---

## 4. Integration with Factor Signals

### 4.1 Signal → Weight Pipeline

```
Factor panel (date×symbol) for selected stocks
    ↓ [rank transform + z-score]
Signal vector s (n,)
    ↓ [combined with risk budget]
EPOOptimizer.optimize(s, Σ, budget, prev)
    ↓ [clip + normalize]
Final weights w* (sum=1, each in [0.005, 0.10])
```

### 4.2 Rank Transform

```python
def rank_to_signal(series: pd.Series) -> np.ndarray:
    """Convert cross-sectional factor scores to signal vector."""
    ranks = series.rank(pct=True)
    z = (ranks - ranks.mean()) / ranks.std()
    return np.clip(z, -3, 3).values
```

### 4.3 Signal Weighting vs Risk Budgeting

The `EPOConfig.risk_budget` acts as a **prior** that the optimizer blends with the signal:

| Config | Behavior |
|--------|----------|
| `risk_budget=None` | Equal risk contribution (1/n per asset) |
| `risk_budget=signal_score` | Signal-weighted risk budget (higher score = higher risk allocation) |
| `risk_budget=inv_vol` | Inverse-volatility risk budget |

For P6: start with `risk_budget=None` (equal risk), then experiment with `risk_budget=softmax(signal_score * 2)`.

### 4.4 Turnover Penalty

Incorporated into the objective as a regularization term:

```python
def turnover_penalty(w, w_prev, tc_cost: float = 0.001) -> float:
    """Expected transaction cost from rebalancing."""
    return tc_cost * 0.5 * np.sum(np.abs(w - w_prev))
```

For MVO/BL: subtract from the utility: `max mu^T w - 0.5*λ*w^TΣw - γ*turnover_penalty(w, w_prev)`.
For MinVar/RP: add to objective: `min f_risk + γ*turnover_penalty(w, w_prev)`.

Default `γ = 0` (no penalty) for the initial implementation.

---

## 5. Backtest Integration

### 5.1 New Strategy: `OptimalWeightStrategy`

```python
class OptimalWeightStrategy(BaseStrategy):
    """Strategy that uses EPO optimization for weight allocation."""

    name = "OptimalWeightStrategy"
    version = "1.0.0"

    def __init__(
        self,
        top_k: int = 30,
        rebalance: str = "monthly",
        direction: str = "long",
        epo_config: EPOConfig | None = None,
    ):
        self.top_k = top_k
        self.rebalance = rebalance
        self.direction = direction
        self.epo_config = epo_config or EPOConfig()
        self._prev_weights: pd.Series | None = None

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select top-K stocks. Same as existing factor_strategy logic."""
        selected = factor.dropna().nlargest(self.top_k)
        return pd.Series(1.0, index=selected.index)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """EPO optimization on selected assets."""
        close = kwargs.get("close")
        ...
```

### 5.2 Integration with `run_factor_strategy_backtest`

The existing function calls `_build_target_weights(factor, cfg)`. Instead of replacing that function, add a new entry point:

```python
def run_optimized_factor_backtest(
    close_panel: pd.DataFrame,
    factor_panel: pd.DataFrame,
    *,
    config: FactorStrategyConfig | None = None,
    epo_config: EPOConfig | None = None,
    benchmark: pd.Series | None = None,
) -> FactorStrategyBacktest:
    """Same as run_factor_strategy_backtest but with EPO weights."""
    # ... same pipeline, but _build_optimal_weights instead of _build_target_weights
```

### 5.3 Config via dict (JSON/YAML-compatible)

```python
# Configuration dict for serialization
config = {
    "optimizer": {
        "method": "risk_parity",
        "lambda_": 1.0,
        "cov_estimator": "ledoit_wolf",
        "cov_window": 252,
        "max_weight": 0.10,
        "min_weight": 0.005,
        "risk_budget": [0.25, 0.25, 0.25, 0.25],  # per selected asset
    },
    "strategy": {
        "top_k": 30,
        "rebalance": "monthly",
        "direction": "long",
    }
}
```

### 5.4 CLI Integration

Extend `analysis-v2 backtest` with an `--optimizer` option:

```bash
# Default: equal-weight (current behavior)
analysis-v2 backtest run --factor P6_SecondSalaryV1 --start 2018-01 --end 2026-07

# EPO risk parity
analysis-v2 backtest run --factor P6_SecondSalaryV1 --start 2018-01 --end 2026-07 \
    --optimizer risk_parity

# EPO mean-variance with custom config
analysis-v2 backtest run --factor P6_SecondSalaryV1 --start 2018-01 --end 2026-07 \
    --optimizer mean_variance \
    --optimizer-config '{"lambda_": 2.0, "max_weight": 0.08}'
```

Implementation: add `--optimizer` and `--optimizer-config` arguments to the backtest subcommand in `cli_commands/backtest.py`.

---

## 6. A/B Test Protocol

### 6.1 Comparison: Equal-Weight vs EPO on P6

| Dimension | Equal-Weight (Baseline) | EPO Risk Parity | EPO Mean-Variance |
|-----------|----------------------|-----------------|-------------------|
| Weight scheme | 1/K for top-K | Equal risk contribution | Signal × risk |
| Concentration | Uniform | Low (capped at 10%) | Signal-driven |
| Turnover | High (all roll) | Lower (drift tolerance) | Medium |
| Signal utilization | None (all equal) | Only through selection | Full (signal → weight) |

### 6.2 Metrics

| Metric | Target (EPO) | Current (EW) |
|--------|-------------|-------------|
| Sharpe ratio | > 1.40 | 1.302 |
| Max drawdown | < 35% | 38.57% |
| Avg turnover (20d) | < 40% | ~60-80% |
| Herfindahl index | < 0.10 | 0.033 (1/30) |
| Effective N | ≥ 10 | 30 |
| Calmar ratio | > 1.0 | 0.73 |

### 6.3 Implementation Plan

```
Phase 1: Risk Parity (shallow → backtest runner)
  ├── EPOConfig + EPOAllocation dataclasses
  ├── risk_parity() implementation (SLSQP)
  ├── covariance: ledoit_wolf wrapper
  ├── run_optimized_factor_backtest() entry point
  └── test: P6 on 2023-2026, single run

Phase 2: Mean-Variance (with signal → mu)
  ├── mean_variance() implementation
  ├── rank_to_signal() transform
  └── test: P6 on 2023-2026 vs baseline

Phase 3: Full EPO suite
  ├── black_litterman()
  ├── min_variance()
  ├── factor_model_cov()
  ├── turnover_penalty in objective
  └── CLI integration

Phase 4: A/B validation
  ├── 3-period OOS (see §7)
  ├── report generator
  └── integration into eval pipeline
```

---

## 7. OOS Validation

### 7.1 Three Periods

| Period | Purpose | Market Regime |
|--------|---------|---------------|
| 2018-01 to 2020-12 | Training / burn-in | Bear → recovery |
| 2021-01 to 2023-12 | Validation 1 | Bull → correction |
| 2024-01 to 2026-07 | Validation 2 (OOS) | Range-bound / uncertain |

### 7.2 Protocol

```bash
# Equal-weight baseline
analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2018-01 --end 2020-12 --label "EW_2018-2020"

analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2021-01 --end 2023-12 --label "EW_2021-2023"

analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2024-01 --end 2026-07 --label "EW_2024-2026"

# EPO risk parity
analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2018-01 --end 2020-12 --optimizer risk_parity --label "RP_2018-2020"

analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2021-01 --end 2023-12 --optimizer risk_parity --label "RP_2021-2023"

analysis-v2 backtest run --factor P6_SecondSalaryV1 \
    --start 2024-01 --end 2026-07 --optimizer risk_parity --label "RP_2024-2026"
```

### 7.3 Acceptance Criteria

| Criterion | Pass | Fail |
|-----------|------|------|
| Sharpe (any period) | > 1.20 | < 0.80 |
| MDD improvement vs EW | >= 3% better | >= 3% worse |
| Turnover (20d avg) | < 40% | > 60% |
| Effective N avg | >= 8 | < 5 |
| Convergence rate | >= 95% of rebalance dates | < 80% |

---

## 8. Code Skeleton

### 8.1 `backtesting/portfolio/__init__.py`

```python
from analysis_v2.backtesting.portfolio.epo import EPOConfig, EPOAllocation, EPOOptimizer
from analysis_v2.backtesting.portfolio.covariance import estimate_cov

__all__ = ["EPOConfig", "EPOAllocation", "EPOOptimizer", "estimate_cov"]
```

### 8.2 `backtesting/portfolio/covariance.py`

```python
from analysis_v2.backtesting.optimization import ledoit_wolf_shrinkage

def estimate_cov(returns: pd.DataFrame, method: str = "ledoit_wolf", **kw) -> np.ndarray:
    if method == "sample":
        return returns.cov().values
    if method == "ledoit_wolf":
        cov, _ = ledoit_wolf_shrinkage(returns)
        return cov
    if method == "factor_model":
        return _factor_model_cov(returns, n_factors=kw.get("n_factors", 5))
    raise ValueError(f"Unknown covariance estimator: {method}")

def _factor_model_cov(returns: pd.DataFrame, n_factors: int = 5) -> np.ndarray:
    T, N = returns.values.shape
    demeaned = returns.values - returns.values.mean(axis=0)
    U, S, Vt = np.linalg.svd(demeaned, full_matrices=False)
    F = U[:, :n_factors] * S[:n_factors]
    B = Vt[:n_factors, :].T
    specific = demeaned - F @ B.T
    psi = np.diag(specific.var(axis=0))
    return B @ np.eye(n_factors) @ B.T + psi
```

### 8.3 `backtesting/portfolio/constraints.py`

```python
from dataclasses import dataclass, field

@dataclass
class PortfolioConstraints:
    weight_bounds: tuple[float, float] = (0.005, 0.10)
    leverage: float = 1.0
    industry_bounds: dict[str, tuple[float, float]] | None = None
    sector_map: dict[str, str] | None = None
    turnover_limit: float | None = None
```

### 8.4 `backtesting/portfolio/epo.py` — Core

```python
from dataclasses import dataclass, field
from typing import Literal
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from analysis_v2.backtesting.portfolio.covariance import estimate_cov

@dataclass
class EPOConfig:
    method: Literal["min_var", "risk_parity", "mean_variance", "black_litterman"] = "risk_parity"
    lambda_: float = 1.0
    cov_estimator: str = "ledoit_wolf"
    cov_window: int = 252
    risk_budget: list[float] | None = None
    max_weight: float = 0.10
    min_weight: float = 0.005
    turnover_penalty: float = 0.0
    tc_cost: float = 0.001

@dataclass
class EPOAllocation:
    weights: dict[str, float]
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float
    risk_contribution: dict[str, float]
    converged: bool
    n_iterations: int


class EPOOptimizer:
    def __init__(self, config: EPOConfig):
        self.config = config

    def optimize(
        self,
        signal: pd.Series | None,        # factor scores for selected assets
        returns: pd.DataFrame,             # historical returns for selected
        prev_weights: np.ndarray | None = None,
        view_confidences: dict[str, float] | None = None,
    ) -> EPOAllocation:
        dispatch = {
            "min_var": self._min_variance,
            "risk_parity": self._risk_parity,
            "mean_variance": self._mean_variance,
            "black_litterman": self._black_litterman,
        }
        return dispatch[self.config.method](signal, returns, prev_weights, view_confidences)

    def _risk_parity(self, signal, returns, prev, view_conf) -> EPOAllocation:
        cfg = self.config
        Sigma = estimate_cov(returns, cfg.cov_estimator)
        assets = list(returns.columns)
        n = len(assets)

        budget = cfg.risk_budget
        if budget is None:
            budget = [1.0 / n] * n

        def objective(w):
            port_var = float(w @ Sigma @ w)
            if port_var < 1e-12:
                return 0.0
            port_vol = np.sqrt(port_var)
            rc = w * (Sigma @ w) / port_vol
            risk_obj = float(np.sum((rc - budget) ** 2))
            tc = 0.0
            if cfg.turnover_penalty > 0 and prev is not None:
                tc = cfg.turnover_penalty * cfg.tc_cost * 0.5 * float(np.sum(np.abs(w - prev)))
            return risk_obj + tc

        x0 = prev.copy() if prev is not None else np.ones(n) / n
        bounds = [(cfg.min_weight, cfg.max_weight)] * n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        result = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons,
                          options={"maxiter": 1000, "ftol": 1e-9})

        w = result.x / result.x.sum()
        port_vol = float(np.sqrt(w @ Sigma @ w))
        rc = w * (Sigma @ w) / port_vol if port_vol > 0 else np.ones(n) / n

        return EPOAllocation(
            weights={assets[i]: float(w[i]) for i in range(n)},
            expected_return=float(w @ returns.mean().values),
            expected_volatility=port_vol,
            sharpe_ratio=float(w @ returns.mean().values / port_vol) if port_vol > 0 else 0.0,
            risk_contribution={assets[i]: float(rc[i]) for i in range(n)},
            converged=result.success,
            n_iterations=result.nit,
        )

    def _mean_variance(self, signal, returns, prev, view_conf) -> EPOAllocation:
        cfg = self.config
        Sigma = estimate_cov(returns, cfg.cov_estimator)
        assets = list(returns.columns)
        n = len(assets)

        if signal is not None:
            mu = signal.reindex(assets).fillna(0).values
        else:
            mu = returns.mean().values

        def neg_utility(w):
            ret = float(w @ mu)
            risk = 0.5 * cfg.lambda_ * float(w @ Sigma @ w)
            tc = 0.0
            if cfg.turnover_penalty > 0 and prev is not None:
                tc = cfg.turnover_penalty * cfg.tc_cost * 0.5 * float(np.sum(np.abs(w - prev)))
            return -(ret - risk - tc)

        x0 = prev.copy() if prev is not None else np.ones(n) / n
        bounds = [(cfg.min_weight, cfg.max_weight)] * n
        cons = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

        result = minimize(neg_utility, x0, method="SLSQP", bounds=bounds, constraints=cons,
                          options={"maxiter": 1000, "ftol": 1e-9})

        w = result.x / result.x.sum()
        port_ret = float(w @ mu)
        port_vol = float(np.sqrt(w @ Sigma @ w))
        rc = w * (Sigma @ w) / port_vol if port_vol > 0 else np.ones(n) / n

        return EPOAllocation(
            weights={assets[i]: float(w[i]) for i in range(n)},
            expected_return=port_ret,
            expected_volatility=port_vol,
            sharpe_ratio=port_ret / port_vol if port_vol > 0 else 0.0,
            risk_contribution={assets[i]: float(rc[i]) for i in range(n)},
            converged=result.success,
            n_iterations=result.nit,
        )

    _min_variance = _mean_variance  # reused with signal=None
    _black_litterman = _mean_variance  # stub — full BL in Phase 3
```

### 8.5 Integration Hook in `factor_strategy.py`

Add to `factor_strategy.py`:

```python
def run_optimized_factor_backtest(
    close_panel: pd.DataFrame,
    factor_panel: pd.DataFrame,
    *,
    config: FactorStrategyConfig | None = None,
    epo_config: EPOConfig | None = None,
    benchmark: pd.Series | None = None,
) -> FactorStrategyBacktest:
    cfg = config or FactorStrategyConfig()
    factor, close = _align(factor_panel, close_panel)
    if factor.empty or close.empty:
        return _empty_strategy_result(cfg, "empty input")

    raw_weights = _build_optimal_weights(factor, close, cfg, epo_config)
    # ... rest identical to run_factor_strategy_backtest
    return FactorStrategyBacktest(result=result, weights=weights, turnover=turnover, diagnostics=diagnostics)


def _build_optimal_weights(
    factor: pd.DataFrame, close: pd.DataFrame,
    cfg: FactorStrategyConfig, epo_cfg: EPOConfig | None,
) -> pd.DataFrame:
    """Build target weights using EPO optimizer."""
    from analysis_v2.backtesting.portfolio import EPOOptimizer, EPOConfig
    epo_cfg = epo_cfg or EPOConfig()
    optimizer = EPOOptimizer(epo_cfg)

    returns = close.pct_change(fill_method=None)
    weights = pd.DataFrame(0.0, index=factor.index, columns=factor.columns)
    prev_w: np.ndarray | None = None
    assets: list[str] = []

    for date, row in factor.iterrows():
        valid = row.dropna()
        if len(valid) < cfg.min_names:
            prev_w = None
            continue
        k = min(cfg.top_k, len(valid))
        selected = valid.nlargest(k)
        selected_returns = returns.loc[:date, selected.index].dropna()
        if len(selected_returns) < 20:
            prev_w = None
            continue

        signal = rank_to_signal(selected)
        result = optimizer.optimize(
            signal=signal,
            returns=selected_returns.iloc[-epo_cfg.cov_window:],
            prev_weights=prev_w,
        )
        for sym, w in result.weights.items():
            if sym in weights.columns:
                weights.loc[date, sym] = w
        prev_w = np.array([result.weights.get(s, 0.0) for s in selected.index])

    return weights
```

---

## 9. Key Design Decisions

### Why not reuse `optimization.py` directly?

The existing `optimization.py` takes a `pd.DataFrame` of *raw returns* as input and returns a single-shot OptimizationResult. The EPO optimizer needs to:
1. Accept a **signal vector** (factor scores) as an alternative to historical mean returns
2. Run **sequentially at each rebalance date** with rolling covariance
3. Support **per-asset risk budgets** (not just equal risk contribution)
4. Compute **risk contribution breakdowns** for diagnostics

Hence a new `portfolio/` package that composes with the existing estimators.

### Why SLSQP over cvxpy?

SLSQP has zero additional dependencies (scipy is already in pyproject.toml). cvxpy requires a solver install. For 10-30 assets at ~monthly rebalance, SLSQP solves in <50ms. If performance becomes an issue, a cvxpy backend can be added in Phase 3.

### Why a second entry point vs. modifying `run_factor_strategy_backtest`?

Backward compatibility. The existing 100+ scripts and CLI tests call `run_factor_strategy_backtest()` with `FactorStrategyConfig`. Adding an `epo_config` parameter to the existing function would change its contract — a new function avoids this.
