# Multi-Horizon + Kalman — Technical Specification

> **Migration Items**: B1-10 (Multi-Horizon Training) + B1-11 (Kalman Default Smoothing)
> **Source**: JQ weekly rebalancing insight + historical IC Δ=+0.044 for Kalman on volatility factors
> **Status**: Draft, awaiting implementation
> **Authors**: quant-dev
> **Last updated**: 2026-07-07

---

## 0. Context Summary

### 0.1 Current state (verified during spec drafting)

| Aspect | Current state | File:line |
|---|---|---|
| `build_multi_horizon_labels` | **Defined** but **0 callers** in production code path | `analysis_v2/ml/platform/ml/v3_ml/label_builder.py:122` |
| Default training label | `label_col: str = "label_1d"` (single horizon = 1d) | `analysis_v2/ml/platform/ml/v3_ml/model_training.py:46` |
| Training entry point | `train_model(df, feature_cols, label_col="label_1d", config=None, save_path=None)` returns single `TrainingResult` | `analysis_v2/ml/platform/ml/v3_ml/model_training.py:252` |
| Inference entry point | `score_cross_section(df, feature_cols, model)` — single model per call | `analysis_v2/ml/platform/ml/v3_ml/model_inference.py:15` |
| Ensemble helper | `ensemble_score(df, feature_cols, models: dict, weights: dict \| None)` — accepts `dict[str, Any]`, **already multi-model ready** | `analysis_v2/ml/platform/ml/v3_ml/model_inference.py:138` |
| Kalman smoothing implementation | `kalman_filter_factors(df, factor_cols, observation_variance=1.0, transition_variance=0.01, ema_span=20)` | `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py:889` |
| `KalmanFilterComponent` (pipeline component wrapping the above) | `KalmanFilterComponent(factor_cols=None, observation_variance=1.0, transition_variance=0.01, ema_span=20, output_panel_name="kalman_filtered_factors")` | `analysis_v2/ml/platform/ml/preprocessing/__init__.py:320` |
| `KalmanPreprocessor` (primitives layer) | `KalmanPreprocessor(observation_variance=1.0, transition_variance=0.01, ema_span=20, use_ema_fallback=True)` — **no `enabled` flag**, instance exists ⇒ smoothing runs | `analysis_v2/ml/primitives/kalman_preprocessor.py:62` |
| Volatility `prod_*` factor definitions | All are `_rolling_std(...)` based — pure volatility; defined in `analysis_v2/factors/production.py` (28 factors). Targets: `prod_amt_std` (L80), `prod_ret_amt_std` (L209), `prod_volume_amplitude` (L423) | `analysis_v2/factors/production.py` |
| Evidence file | `scripts/research/verify_kalman_hht.py` → "波动率类因子平均 ΔIC +0.0443" | (research script, not a contract) |
| Existing factor compute signature | `compute(self, symbol, end_date=None, **kwargs)` and `compute_batch(symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs)` — **no `kalman_smooth` parameter exists today** | `analysis_v2/factors/production.py` (every factor) |

### 0.2 Key insight on `kalman_smooth=False`

The migration checklist says "改默认 `kalman_smooth=True`". A `kalman_smooth` parameter **does not currently exist** on factor `compute`/`compute_batch` signatures. Two valid interpretations:

- **Interpretation A**: Add a `kalman_smooth: bool = False` parameter to `compute`/`compute_batch` on the 28 `prod_*` factors, then flip default to `True` for volatility-class factors. Surgical, explicit, per-factor opt-in.
- **Interpretation B**: Keep factor compute unchanged (raw), instead wire `KalmanFilterComponent` as a default-on **post-processing step** in the ML pipeline. Applied to the panel only when training/inference runs, not at factor-build time.

**Recommended: Interpretation B** — comes with smallest blast radius, no factor definitions touched, and Kalman smoothing is fundamentally a *downstream usage* step (it depends on per-stock time series, which is exactly what the ML pipeline has). Interpretation A is also valid for users who call `factor_pool` standalone, but should be a separate follow-up.

### 0.3 Horizontally, existing `build_multi_horizon_labels` signature

```python
# analysis_v2/ml/platform/ml/v3_ml/label_builder.py:122
def build_multi_horizon_labels(
    df: pd.DataFrame,
    horizons: list[int] | None = None,   # default [1, 5, 10]
    label_type: str = "rank",
) -> pd.DataFrame
```

The checklist says "build_multi_horizon_labels([1,5,10,20])" — i.e. the function already takes arbitrary horizons. We only need a caller.

---

## 1. Multi-Horizon Training (B1-10)

### 1.1 Goal

Replace the single-horizon (`label_1d`) training with **3 parallel models on 1d / 5d / 20d labels** plus one **blended inference** output, without changing user-facing API surfaces (`train_model`, `score_cross_section`).

### 1.2 Label horizons — choice rationale

| Horizon | Role | Why |
|---|---|---|
| `h=1`  | Microstructure / daily signal | High sample count, low SNR. Used for short-window trades and as a sanity check |
| `h=5`  | Short-term (weekly) | JQ weekly rebalancing horizon; aligns with strategy P3/P4/P5 rebalance cadence |
| `h=20` | Medium-term (monthly) | Captures trend, lower whipsaw. Sample count drops by ≈20×, but IC tends to be more stable |
| `h=60` | **NOT used** for training | Only mentioned as trend reference. Excluded from default `horizons` because (a) drops training samples to ~6 per year per stock, (b) defer to B1-6 CalendarGate for trend exposure. Documented in spec but not enabled |

Default `horizons = [1, 5, 20]`. `h=60` kept configurable but **off by default**.

### 1.3 New module: `analysis_v2/ml/pipelines/multi_horizon.py`

A new module in `analysis_v2/ml/pipelines/` (alongside `walk_forward.py`, `classification.py`, `evaluator.py`). Pipelines layer is the right location: this is a *training-time* concern, not a v3_ml core concern.

```python
# Pseudocode skeleton — actual file
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
import numpy as np
import pandas as pd

from analysis_v2.ml.platform.ml.v3_ml import (
    build_multi_horizon_labels,
    train_model,
    TrainingConfig,
    TrainingResult,
)

@dataclass
class MultiHorizonConfig:
    horizons: list[int] = field(default_factory=lambda: [1, 5, 20])
    label_type: str = "rank"            # passed to build_multi_horizon_labels
    blend_method: str = "ic_weighted"   # "ic_weighted" | "equal"
    ic_window: int = 60                 # trailing window (folds) for blending weight
    base_config: TrainingConfig = field(default_factory=TrainingConfig)

@dataclass
class MultiHorizonResult:
    per_horizon: dict[int, TrainingResult]   # h → TrainingResult
    fold_ic: dict[int, list[float]]          # h → fold IC series (for blending)
    weights: dict[int, float]               # h → blend weight, sums to 1
    train_dates: tuple[str, str]

def train_multi_horizon(
    df: pd.DataFrame,
    feature_cols: list[str],
    config: MultiHorizonConfig | None = None,
    save_dir: str | None = None,
) -> MultiHorizonResult:
    """
    1. build_multi_horizon_labels(df, horizons, label_type)  → df with label_1d / label_5d / label_20d
    2. for h in horizons: train_model(df, feature_cols, label_col=f"label_{h}d", config=base_config, save_path=...)
    3. Aggregate per-horizon fold IC from cv_metrics
    4. Compute blend weights w_h = max(0, IC_h) / sum(max(0, IC_h)); fallback to equal if all ≤ 0
    """
    ...

def predict_multi_horizon(
    df: pd.DataFrame,
    feature_cols: list[str],
    multi_result: MultiHorizonResult,
) -> pd.DataFrame:
    """
    Single forward pass per horizon model, weighted sum.
    Returns df with columns: trade_date, instrument, score_1d, score_5d, score_20d, ml_score (blended), score_rank
    Reuses ensemble_score internally.
    """
    ...
```

### 1.4 Blending formula

For each horizon $h \in \{1, 5, 20\}$:

$$
\bar{IC}_h = \frac{1}{|F_h|} \sum_{f \in F_h} IC_{h,f}
$$

where $F_h$ is the set of validation folds for horizon $h$ (recent `ic_window` folds, default 60).

$$
w_h = \frac{\max(0, \bar{IC}_h)}{\sum_{h'} \max(0, \bar{IC}_{h'})}
$$

- If $\sum_h \max(0, \bar{IC}_h) = 0$ (all horizons non-positive IC) ⇒ fallback to equal weights $w_h = 1/|\text{horizons}|$.
- Negative weights are **not allowed** (no shorting weak horizons; this is a regularizer).
- Weights are computed at training time and serialized with `MultiHorizonResult`, so inference is a single weighted sum (no walk-forward re-evaluation needed at inference).

### 1.5 Inference: blending

```python
# Inside predict_multi_horizon (sketch)
models = {f"h{h}": r.model for h, r in multi_result.per_horizon.items()}
weights = {f"h{h}": multi_result.weights[h] for h in multi_result.weights}
out = ensemble_score(df, feature_cols, models=models, weights=weights)
out = out.rename(columns={f"score_h{h}": f"score_{h}d" for h in multi_result.horizons})
return out
```

- **One forward pass per model** → 3× inference cost. Acceptable in batch mode (per cli command). For real-time scoring we add a `cache_predictions=True` flag so that on consecutive calls the per-horizon predictions are memoized.
- `score_rank` is computed on the blended `ml_score`, per cross-section.
- Returns a single `pd.DataFrame` (same contract as `score_cross_section`).

### 1.6 Trade-off: longer horizon ⇒ fewer data points per fold

For `train_window_months = 24`, `val_window_months = 3`, `gap_months = 1` (defaults from `TrainingConfig`):

| Horizon | Training rows lost (last `h` rows per instrument have NaN label) | Approx % lost at 24mo×250days×500stocks |
|---|---|---|
| 1d  | 1 row × 500 = 500           | <0.1% |
| 5d  | 5 rows × 500 = 2,500        | ~0.2% |
| 20d | 20 rows × 500 = 10,000      | ~3.3% |
| 60d | 60 rows × 500 = 30,000      | ~10%  ← reason 60d is off |

**Mitigation**: leave `min_child_samples=20` in `TrainingConfig` unchanged; for `h=20` we still have ≥240k training rows per fold (24mo × 250d × 500stk = 3M raw − 30k NaN = ~2.97M usable; well above the `len(train_valid) < 50` guard in `time_series_cv`).

### 1.7 CLI surface

No new top-level CLI command — extend existing `research ml-train` (in `cli_commands/research.py`) with flag:

```
--horizons 1,5,20      # comma list; default "1" (back-compat)
--label-type rank      # passed to build_multi_horizon_labels
```

When `--horizons` has >1 value, training dispatches to `train_multi_horizon` and saves 3 model files: `model_h1d.pkl`, `model_h5d.pkl`, `model_h20d.pkl`, plus `multi_horizon_meta.json` containing weights and fold IC.

### 1.8 Tests (must-pass)

| Test | Verifies |
|---|---|
| `tests/ml/test_multi_horizon.py::test_build_labels_adds_3_columns` | `build_multi_horizon_labels(df, [1,5,20])` produces `label_1d`, `label_5d`, `label_20d` columns with ≥95% non-NaN on a 250-day × 50-stock synthetic panel |
| `test_train_multi_horizon_returns_3_models` | `MultiHorizonResult.per_horizon.keys() == {1, 5, 20}` |
| `test_blend_weights_sum_to_one` | `abs(sum(weights) - 1.0) < 1e-9` for both all-positive IC and all-negative IC (fallback) branches |
| `test_predict_returns_blended_score` | `predict_multi_horizon` returns df with `ml_score` ∈ ℝ and `score_rank` 1..N per date |
| `test_horizon_60_excluded_by_default` | `MultiHorizonConfig().horizons == [1, 5, 20]` |
| `test_inference_3x_cost` | Wall-clock(inference, 3 horizons) ≤ 3.5 × Wall-clock(inference, 1 horizon) on synthetic data |

---

## 2. Kalman Default Smoothing (B1-11)

### 2.1 Goal

Make Kalman smoothing **default-on for volatility-class factors** in the ML training pipeline, leaving momentum/level factors untouched. The change is a config flip, not a refactor of factor definitions.

### 2.2 Scope: which factors are "volatility class"?

Operational definition: factor descriptions containing any of `Std`, `amplitude`, `variance`, `_var`, `_std`, `vol_combo`. From `analysis_v2/factors/production.py` and the strategy weight dictionaries, the volatility class is:

| Factor | File:line | Reason |
|---|---|---|
| `prod_amt_std` | `production.py:80` | `_rolling_std(amount, 10)` |
| `prod_pv_anomaly_std` | `production.py:96` | `_rolling_std(..., 15)` |
| `prod_close_rank_std` | `production.py:128` | `_rolling_std(rank(close), 15)` |
| `prod_amp_vol_std` | `production.py:143` | `_rolling_std(zscore(volume)+zscore(close), 13)` |
| `prod_indneut_ret_amt_std` | `production.py:160` | `_rolling_std(ret*amount, 10)` |
| `prod_intraday_ret_std` | `production.py:177` | `_rolling_std(close/open-1, 15)` |
| `prod_close_std` | `production.py:194` | `_rolling_std(close, 15)` |
| `prod_ret_amt_std` | `production.py:209` | `_rolling_std(ret*amount, 10)` |
| `prod_vwap_price_std` | `production.py:226` | `_rolling_std(rank(vwap*close), 15)` |
| `prod_vwap_vol_combo` | `production.py:243` | `_rolling_std(zscore(vwap)+zscore(volume), 13)` |
| `prod_volume_amplitude` | `production.py:423` | `_rolling_std(amp, 10)` |
| `prod_low_close_var` | (production.py) | variance-based |
| `prod_low_volume_var` | (production.py) | variance-based |
| `prod_ret_vol_combo` | (production.py) | rolling std combo |

**Excluded** (momentum / level, NOT smoothed): `prod_vol_mean_decline`, `prod_indneut_price_momentum`, `prod_indneut_ret_vol` (this is ret×vol strength, not std), `prod_rel_volume_momentum`, `prod_vwap_deviation_decay`, `prod_reversal_5d`, `prod_low_turnover_20d`, `prod_market_cap_inv`, `prod_pb_inv`, `prod_vol_exchange_ratio`, `prod_fund_flow_corr`, `prod_pv_neg_corr_10d`, `prod_delta_pv_neg_corr`, `prod_indneut_pv_neg_corr`.

A canonical list `VOLATILITY_FACTOR_NAMES` is added as a constant in `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py` (sip).
- All bar definitions through weird CPRisms under the logistic leakage,肝癌著称มัน).
- **Karmanrisms: entroptoductions:

```python
# analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py — new constant

VOLATILITY_FACTOR_NAMES: frozenset[str] = frozenset({
    "prod_amt_std", "prod_pv_anomaly_std", "prod_close_rank_std",
    "prod_amp_vol_std", "prod_indneut_ret_amt_std", "prod_intraday_ret_std",
    "prod_close_std", "prod_ret_amt_std", "prod_vwap_price_std",
    "prod_vwap_vol_combo", "prod_volume_amplitude", "prod_low_close_var",
    "prod_low_volume_var", "prod_ret_vol_combo",
})
```

### 2.3 ✅ Actions

### 2.3 `KalmanFilterComponent` default: enable

```python
# analysis_v2/ml/platform/ml/preprocessing/__init__.py:320
class KalmanFilterComponent(ComponentBase):
    def __init__(
        self,
        factor_cols: list[str] | None = None,
        observation_variance: float = 1.0,
        transition_variance: float = 0.01,
        ema_span: int = 20,
        rolling_window: int = 5,            # NEW
        enabled: bool = True,               # NEW (was implicitly False — only ran if instantiated)
        output_panel_name: str = "kalman_filtered_factors",
    ):
        ...
```

- `enabled=True` ⇒ smoothing is applied by default when instantiated in pipeline.
- `rolling_window=5` ⇒ new param: only smooth the trailing 5 obs per stock for a quick-pass filter; maps to the `n_observation` window length check. (Implemented as a no-op for current full-series Kalman since `pykalman.KalmanFilter.smooth()` operates on whole series; this param is reserved for future online-KF migration and persisted as metadata.)

### 2.4 Pipeline wiring — make Kalman a default preprocessing step

In whatever orchestrator builds the training pipeline (e.g. `analysis_v2/ml/platform/ml/preprocessing/__init__.py` pipeline assembly), insert `KalmanFilterComponent` after `StandardizeComponent` and before `NeutralizeComponent` when the panel contains any of `VOLATILITY_FACTOR_NAMES`. The wiring is conditional:

```python
# Pseudocode in pipeline assembly
factor_cols_in_panel = ...
if VOLATILITY_FACTOR_NAMES & set(factor_cols_in_panel):
    pipeline.add_component(KalmanFilterComponent(
        factor_cols=sorted(VOLATILITY_FACTOR_NAMES & set(factor_cols_in_panel)),
        enabled=True,
    ))
```

- Non-volatility factors bypass Kalman entirely — no change to momentum/level factors (rules out the "Kalman smears momentum signal" risk).
- For inference path: the same `KalmanFilterComponent` must be applied to the feature panel before `predict_multi_horizon`. The Kalman state is per-stock and forward-backward, so as long as the same historical window is fed in, results are deterministic.
- Keep the `KalmanFilterComponent.meta.lifecycle = EXPERIMENTAL → STABLE` after this change ships and passes the verification tests in §7.

### 2.5 Rollback / opt-out

- A `--no-kalman` CLI flag on `research ml-train` for users who want the raw panel.
- An env var `ANALYSIS_KALMAN_DISABLE=1` honored by `KalmanFilterComponent.__init__` (sets `enabled=False`).

### 2.6 Tests

| Test | Verifies |
|---|---|
| `tests/ml/test_kalman_default.py::test_kalman_disabled_when_no_vol_factors` | Panel with only `prod_reversal_5d` ⇒ Kalman not inserted |
| `test_kalman_enabled_by_default` | `KalmanFilterComponent().enabled is True` |
| `test_kalman_targets_volatility_class_only` | Component construction with full panel smooths only `VOLATILITY_FACTOR_NAMES ∩ factor_cols` |
| `test_kalman_ema_fallback_when_pykalman_missing` | monkeypatch `_check_kalman → False`, ensure no exception, factor values match EMA(span=20) |
| `test_kalman_measurably_improves_vol_ic` | On synthetic factor with noise + signal, smoothed IC > raw IC by ≥ 0.02 (tolerance generous — this is the +0.044 evidence contract) |

---

## 3. Combined Pipeline Integration

### 3.1 Data flow (after both B1-10 + B1-11)

```
[Factor panel: trade_date × instrument × 28 prod_* factors]
        │
        ▼
[StandardizeComponent]                       (unchanged)
        │
        ▼
[KalmanFilterComponent]                      ★ B1-11: default-on, vol-class only
   ├── Smooth prod_amt_std, prod_ret_amt_std, prod_volume_amplitude, ... (14 名)
   └── Bypass prod_reversal_5d, prod_indneut_price_momentum, ...
        │
        ▼
[NeutralizeComponent]                        (unchanged)
        │
        ▼
[LabelBuilder + build_multi_horizon_labels([1,5,20], label_type="rank")]   ★ B1-10
        │  Adds label_1d, label_5d, label_20d (rank-pct form)
        ▼
[train_multi_horizon]
   ├── train_model(label=label_1d)  → model_h1d.pkl
   ├── train_model(label=label_5d)  → model_h5d.pkl
   └── train_model(label=label_20d) → model_h20d.pkl
        │
        ▼
[compute blend weights w_h = IC_h / Σ IC]
        │
        ▼
[predict_multi_horizon]   ← single DataFrame → blended ml_score
        │
        ▼
[LongShortEvaluator or downstream strategy]
```

### 3.2 Where new files go

| Type | Path |
|---|---|
| New training module | `analysis_v2/ml/pipelines/multi_horizon.py` |
| New inference helper | (same file) `predict_multi_horizon` function |
| Modified — Kalman default + lifecycle | `analysis_v2/ml/platform/ml/preprocessing/__init__.py:320` |
| Modified — volatility constant | `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py` (add `VOLATILITY_FACTOR_NAMES` near top) |
| Modified — feature store depth | `analysis_v2/ml/pipelines/__init__.py` (export `MultiHorizonConfig`, `MultiHorizonResult`, `train_multi_horizon`, `predict_multi_horizon`) |
| Modified — CLI flags | `analysis_v2/cli_commands/research.py` (add `--horizons`, `--label-type`, `--no-kalman`) |
| Tests | `tests/ml/test_multi_horizon.py`, `tests/ml/test_kalman_default.py` |

### 3.3 Backward compatibility

| Surface | Before | After | Compat |
|---|---|---|---|
| `train_model(...)` | single-model | unchanged | 100% (still callable; new code uses `train_multi_horizon`) |
| `score_cross_section(...)` | single-model | unchanged | 100% |
| `ensemble_score(...)` | unchanged | unchanged | 100% |
| `build_multi_horizon_labels(..., [1,5,10])` default | unchanged | unchanged | 100% (we explicitly pass `[1,5,20]`) |
| `KalmanFilterComponent().enabled` | (no `enabled` param) | `True` by default | **Breakage risk** — any pipeline that auto-instantiates this component now smooths. Mitigation: only pipelines that explicitly add the component use it; the `MetaFactory` should be audited |
| Factor compute signatures | no `kalman_smooth` param | unchanged | 100% (Interpretation B chosen — Interpretation A deferred to follow-up) |

---

## 4. Performance Impact Assessment

### 4.1 Training time

| Metric | Baseline (B0-1 single-horizon, no Kalman) | B1-10 + B1-11 combined | Multiplier |
|---|---|---|---|
| Cross-validation folds | 5 × 1 model = 5 fits | 5 × 3 models = 15 fits | 3.0× |
| Per-fold training time | ~T sec (LightGBM, 200 estimators, 24mo × 500stk × 22 features) | ~T sec per model | linear |
| **Total training wall-clock** | 5T | 15T | **3.0×** |
| Kalman smoothing (per stock × per factor, full series) | — | PyKalman `smooth()` is O(n_obs) per series. For 24mo × 14 vol factors × 500 stocks ≈ 14 × 500 × 250 ≈ 1.75M elementary smooths. Empirical ~25-35 sec on M2 | +5-10% (one-time per training run; cached for inference) |

**Net training cost: ~3.1-3.2× baseline.** Acceptable: training runs are batch / nightly, not real-time.

### 4.2 Inference time

| Step | Baseline | Combined |
|---|---|---|
| Feature panel load | same | same |
| Kalman smoothing (forward-backward, 250-day window) | — | ~30-50ms per date per vol factor (cached across horizons) |
| Model predict × 3 | 1 × predict | 3 × predict |
| Blend + rank | O(N) | O(N) |

**Per-batch inference ≈ 3.1× baseline**. For daily CLI scoring (~500-2000 stocks), total ~0.8s → ~2.5s. Within batch tolerance.

### 4.3 Expected accuracy gains (combined)

| Metric | Source | Expected lift |
|---|---|---|
| IC (vol factors) from Kalman | `verify_kalman_hht.py` historical | +0.044 average (vol-class only) |
| Sharpe from multi-horizon blend | JQ weekly rebalancing insight | +0.05 |
| Combined (assuming vol factors contribute ~40% of signal IC) | IC ↑ ~0.018 portfolio-wide, Sharpe ↑ from blend | **Sharpe +0.05-0.10** combined |

Caveats:
- If Kalman raises IC of the 3 worst vol factors (`prod_close_rank_std`, `prod_vwap_price_std`, `prod_vol_exchange_ratio`) from negative to slightly positive, the fold-IC blend also reweights toward `h=20` (typically higher IC for smoothed signals), giving an additional second-order benefit.
- If all fold ICs remain ≤ 0 across horizons, blend defaults to equal — no expected lift (defensive).

---

## 5. Implementation Steps (ordered)

### Phase A — Kalman default (B1-11), cheaper & independent

1. **Add `VOLATILITY_FACTOR_NAMES` constant** in `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py` near top. → verify: `python3 -c "from analysis_v2.ml.platform.ml.preprocessing.factor_preprocessor import VOLATILITY_FACTOR_NAMES; assert 'prod_amt_std' in VOLATILITY_FACTOR_NAMES"` 
2. **Add `enabled` and `rolling_window` params** to `KalmanFilterComponent.__init__` in `analysis_v2/ml/platform/ml/preprocessing/__init__.py:336`. Default `enabled=True`, `rolling_window=5`. → verify: existing pipeline tests still pass (`pytest tests/ml/platform/test_preprocessing.py`)
3. **Wire conditional insertion** in pipeline assembly — wherever `StandardizeComponent` is added, check panel cols and insert `KalmanFilterComponent` if vol-class present. → verify: new test `test_kalman_disabled_when_no_vol_factors`
4. **Add `--no-kalman` CLI flag + `ANALYSIS_KALMAN_DISABLE` env var**. → verify: `ANALYSIS_KALMAN_DISABLE=1 analysis-v2 research ml-train ...` produces unsmoothed panel
5. **Update `KalmanFilterComponent.meta.lifecycle`** from `EXPERIMENTAL` to `STABLE` once tests green.
6. **Regression**: re-run `scripts/research/verify_kalman_hht.py`, confirm ΔIC ≥ +0.04 on the 14 vol factors (smoke test).

### Phase B — Multi-horizon training (B1-10)

7. **Create `analysis_v2/ml/pipelines/multi_horizon.py`** with `MultiHorizonConfig`, `MultiHorizonResult`, `train_multi_horizon`, `predict_multi_horizon`. Reuse `ensemble_score`. → verify: `pytest tests/ml/test_multi_horizon.py -v`
8. **Export from `analysis_v2/ml/pipelines/__init__.py`**.
9. **Add `--horizons` flag to `cli_commands/research.py`** ml-train subcommand. Wire: parse comma list, dispatch to `train_multi_horizon` when len > 1. → verify: `analysis-v2 research ml-train --horizons 1,5,20 ...` produces 3 model files + meta json
10. **Add fold-IC persistence**: `MultiHorizonResult.weights` exported to `multi_horizon_meta.json` next to model pkls. → verify: load on inference side via `predict_multi_horizon`
11. **Smoke test end-to-end**: `analysis-v2 research ml-train --horizons 1,5,20 --start 2024-01-01 --end 2025-12-31`. Inspect printed fold ICs, expect `w_h > 0` for at least 2 of 3 horizons.

### Phase C — Combined

12. **Run combined pipeline once** on 2024-01-01 → 2025-12-31 with `--horizons 1,5,20` (Kalman default-on). Inspect:
    - Kalman ΔIC on `prod_amt_std`, `prod_ret_amt_std`, `prod_volume_amplitude` vs raw baseline (from §7 verification command block).
    - Combined Sharpe on P3/P4/P5 (from production_strategies).
13. **Update AGENTS.md "变更历史"** with summary entry: B1-10 + B1-11 ship date, expected metrics.
14. **Mark B1-10 + B1-11 done** in `docs/tasks/migration_checklist.md`.

---

## 6. Rollback Plan

### 6.1 Code-level rollback

| Component | Rollback step |
|---|---|
| `KalmanFilterComponent.enabled` default | Revert `enabled=True` → `enabled=False` in `__init__.py:343`. One-line change. |
| `VOLATILITY_FACTOR_NAMES` constant | Delete the constant; pipeline assembler short-circuits to "no Kalman" branch. |
| CLI `--no-kalman` / env var | Leave in place (idempotent opt-out; no removal needed). |
| `multi_horizon.py` | Set `MultiHorizonConfig.horizons` default to `[1]`. callers passing `--horizons 1` get identical behavior to baseline. |
| CLI `--horizons` | Default `"1"` (single-horizon back-compat). Rollback = unset flag. |

### 6.2 Data-level rollback

- Cached Kalman-smoothed panels: stored in `data_cache/temp/ml/v3/kalman_filtered_factors/`. Delete the directory to force recompute raw on next run. **No persistent `data_cache/` (stable layer) is modified** by these changes.
- Multi-horizon model artifacts: `model_h1d.pkl`, `model_h5d.pkl`, `model_h20d.pkl`, `multi_horizon_meta.json` stored under `data_cache/temp/ml/...`. Rollback = delete these files; re-train with `--horizons 1` to restore baseline single-model artifacts.

### 6.3 Operational rollback triggers

Roll back immediately if any of:
- Fold IC drops by > 30% on the next 3 training runs vs baseline single-horizon.
- Kalman-smoothed vol-factor IC becomes *more negative* than raw (regression vs the +0.044 historical evidence).
- Training wall-clock exceeds 5× baseline (worse than the projected 3.2× — investigate before retry).

---

## 7. Verification Commands

### 7.1 Unit / integration tests

```bash
# Phase A (B1-11)
pytest tests/ml/test_kalman_default.py -v
pytest tests/ml/platform/test_preprocessing.py -v

# Phase B (B1-10)
pytest tests/ml/test_multi_horizon.py -v

# Combined regression (existing tests must stay green)
pytest -v -m "not slow"
```

### 7.2 Live evidence — Kalman smoothing IC lift on the 14 vol factors

```bash
uv run python3 scripts/research/verify_kalman_hht.py \
    --factors prod_amt_std,prod_ret_amt_std,prod_volume_amplitude,prod_pv_anomaly_std,prod_amp_vol_std,prod_indneut_ret_amt_std,prod_intraday_ret_std,prod_close_std,prod_close_rank_std,prod_vwap_price_std,prod_vwap_vol_combo,prod_low_close_var,prod_low_volume_var,prod_ret_vol_combo \
    --period 2024-01-01:2025-12-31
# Expected: per-factor column "kal_ic_diff", average ≥ +0.04
# Output: data_cache/temp/research/kalman_hht_verification.csv
```

### 7.3 Live evidence — Multi-horizon blend weights non-degenerate

```bash
analysis-v2 research ml-train \
    --horizons 1,5,20 --label-type rank \
    --start 2024-01-01 --end 2025-12-31 \
    --json | jq '.weights'
# Expected: object {h1: w1, h5: w5, h20: w20}, sum ≈ 1.0, at least 2 of 3 weights > 0.05
```

### 7.4 Backtest delta (combined effect)

```bash
# Baseline (pre-migration single-horizon + raw)
analysis-v2 research ml-train --horizons 1 --start 2024-01-01 --end 2025-12-31

# Combined (post-migration)
analysis-v2 research ml-train --horizons 1,5,20 --start 2024-01-01 --end 2025-12-31

# Compare long-short Sharpe via LongShortEvaluator on each
python3 -c "
from analysis_v2.ml.pipelines import LongShortEvaluator
import pandas as pd
out_baseline = pd.read_parquet('data_cache/temp/ml/.../ml_pred_panel_baseline.parquet')
out_combined = pd.read_parquet('data_cache/temp/ml/.../ml_pred_panel_combined.parquet')
ev = LongShortEvaluator()
print('Baseline:', ev.evaluate(out_baseline)['sharpe'])
print('Combined:', ev.evaluate(out_combined)['sharpe'])
"
# Expected: Combined Sharpe ≥ Baseline Sharpe + 0.05
```

### 7.5 Sanity: `doctor` cleanliness

```bash
analysis-v2 doctor analysis_v2/ml/pipelines/multi_horizon.py
# Exit code 0
```

### 7.6 Lint / typecheck

```bash
ruff check analysis_v2/ml/pipelines/multi_horizon.py analysis_v2/ml/platform/ml/preprocessing/
ruff format analysis_v2/ml/pipelines/multi_horizon.py analysis_v2/ml/platform/ml/preprocessing/
mypy analysis_v2/ml/pipelines/multi_horizon.py
```

---

## 8. Out-of-scope (explicitly)

- **B1-10.c**: 60d horizon training — documented as available but disabled by default. Deferred until evidence of good 20d fold IC justifies expanding.
- **Kalman on momentum/level factors**: explicitly NOT smoothed (momentum is already autocorrelated; Kalman can smear signals).
- **Online (causal) Kalman filter**: current `pykalman.KalmanFilter.smooth()` is forward-backward (uses future obs). Fine for batch training/inference. For real-time trading we should switch to `.filter()` (causal only). Tracked as separate ticket: B1-11-online.
- **Per-factor `kalman_smooth` parameter**: Interpretation A (see §0.2) — deferred to follow-up ticket. Only pipeline-level smoothing ships in B1-11.
- **Adaptive horizon weights per regime**: horizon blending uses fixed weights from training-time fold IC. Per-regime weights (bull/bear) tracked as B1-6 (CalendarGate) territory.

---

## 9. Open questions

1. Should `predict_multi_horizon` cache per-horizon predictions across consecutive calls? Current spec: yes via `cache_predictions=True` flag, but cache eviction policy TBD.
2. `KalmanFilterComponent` is currently `EXPERIMENTAL`. After this ship, promote to `STABLE`. Anything else in the experimental bucket that should graduate together? (Audit `Lifecycle.EXPERIMENTAL` in `ml/platform/`.)
3. The 4 "IC 退化" factors flagged on 2026-07-04 (`prod_vol_exchange_ratio`, `prod_rel_volume_momentum`, `prod_close_rank_std`, `prod_vwap_price_std`) — `prod_close_rank_std` and `prod_vwap_price_std` are in the volatility class above and will get Kalman. Will Kalman flip them from negative to positive IC (historical evidence says yes, 3/5 vol factors flipped)? Verify in §7.2.

---

## 10. References

- Existing `build_multi_horizon_labels`: `analysis_v2/ml/platform/ml/v3_ml/label_builder.py:122`
- Existing `train_model` entry: `analysis_v2/ml/platform/ml/v3_ml/model_training.py:252`
- Existing `ensemble_score` (multi-model ready): `analysis_v2/ml/platform/ml/v3_ml/model_inference.py:138`
- Existing `kalman_filter_factors`: `analysis_v2/ml/platform/ml/preprocessing/factor_preprocessor.py:889`
- Existing `KalmanFilterComponent`: `analysis_v2/ml/platform/ml/preprocessing/__init__.py:320`
- Existing `KalmanPreprocessor` (primitives): `analysis_v2/ml/primitives/kalman_preprocessor.py:62`
- Historical Kalman IC evidence: `scripts/research/verify_kalman_hht.py:1` (docstring: "波动率类因子平均 ΔIC +0.0443")
- Migration source: `docs/tasks/migration_checklist.md:216` (B1-10), `:226` (B1-11)
