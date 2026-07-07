# Label Horizon + Purged CV — Technical Specification

**Migration Items**: B0-1 (label 1d→5d) + B0-2 (Purged Walk-Forward CV)
**Source Issues**: JQ #47562 / #43083 / #38141 — all use weekly/5d rebalancing
**Baseline**: P6 Sharpe 1.302 / DD -38.57%
**Target**: Sharpe 1.45-1.50 / OOS IC stability +20%

---

## 1. Label Builder Changes (B0-1)

### 1.1 Default Horizon Change

| Location | Current | Changed To |
|---|---|---|
| `ml/platform/ml/label_builder.py:32` | `_build_labels(df, horizon=1, label_type="rank")` | `_build_labels(df, horizon=5, label_type="rank")` |

This is the **ComponentBase entry point** used by the pipeline builder. All downstream pipelines that use `LabelBuilder` without explicit horizon will get 5d labels automatically.

Change (1 line):

```python
# L32 — old
result = _build_labels(df, horizon=1, label_type="rank")
# L32 — new
result = _build_labels(df, horizon=5, label_type="rank")
```

### 1.2 `build_labels()` Standalone Function

| Location | Current | Changed To |
|---|---|---|
| `ml/platform/ml/v3_ml/label_builder.py:15` | `horizon: int = 1` | `horizon: int = 5` |

Signature change:

```python
def build_labels(
    df: pd.DataFrame,
    horizon: int = 5,         # ← 1→5
    label_type: str = "raw",
    ...
```

### 1.3 `build_multi_horizon_labels()` Default Horizons

| Location | Current | Changed To |
|---|---|---|
| `ml/platform/ml/v3_ml/label_builder.py:129` | `horizons = [1, 5, 10]` | `horizons = [1, 5, 20]` |

This aligns with the three holding-period archetypes (P3 short / P6 medium / A5 long).

```python
def build_multi_horizon_labels(
    df: pd.DataFrame,
    horizons: list[int] | None = None,
    ...
):
    if horizons is None:
        horizons = [1, 5, 20]    # ← was [1, 5, 10]
```

### 1.4 `MLDataLoader` Default Horizon

| Location | Current | Changed To |
|---|---|---|
| `ml/data_loader.py:62` | `horizon: int = 5` | **No change needed** (already 5) |
| `ml/data_loader.py:119` | `label_horizon: int = 5` | **No change needed** (already 5) |
| `ml/data_loader.py:152` | `label_horizon: int = 5` | **No change needed** (already 5) |

The `MLDataLoader` was already designed with `horizon=5`. The discrepancy between `label_builder.py horizon=1` and `data_loader.py horizon=5` was the bug.

### 1.5 `OOSValidationConfig` Default Horizon

| Location | Current | Changed To |
|---|---|---|
| `evaluation/reporting/oos_certificate.py:29` | `horizon: int = 1` | `horizon: int = 5` |

This affects `generate_oos_certificate()` — its `purge`/`embargo` params are derived from `horizon`:

```python
# L83-86 — auto-updates when horizon changes
cfg = validation.walk_forward_config or PurgedWalkForwardConfig(
    n_splits=5, n_test=63, n_train=252,
    embargo=max(horizon, 5), purge=horizon,  # ← purge=5 when horizon=5
)
```

### 1.6 CLI Research Commands Default

| Location | Current | Changed To |
|---|---|---|
| `cli_commands/research.py:89` | `horizon: int = 1` | `horizon: int = 5` |
| `cli_commands/research.py:2458` | `horizon: int = 1` | `horizon: int = 5` |
| `cli_commands/research.py:2623` | `horizon: int = 1` | `horizon: int = 5` |

These are the research CLI entry points (`research.py` `ga-explore`, `ga-mine`, etc.).

### 1.7 Mining Config Default

| Location | Current | Changed To |
|---|---|---|
| `mining/explore/config.py:71` | `horizon: int = 1` | `horizon: int = 5` |

### 1.8 Training Config Default Label

| Location | Current | Changed To |
|---|---|---|
| `ml/platform/ml/v3_ml/model_training.py:46` | `label_col: str = "label_1d"` | `label_col: str = "label_5d"` |

Also in `TrainingConfig`:

```python
@dataclass
class TrainingConfig:
    ...
    label_col: str = "label_5d"    # ← was "label_1d"
```

### 1.9 `build_labels()` Return Column Name Impact

`build_labels()` creates column `f"label_{horizon}d"`. With `horizon=5`:

- Old: `label_1d` — returns daily forward return
- New: `label_5d` — returns weekly forward return (5-day cumulative)

**No downstream column-name breakage**: the column is consumed as `config.label_col` (now "label_5d"), not hardcoded.

### 1.10 `time_series_cv()` Label Column

`ml/platform/ml/v3_ml/model_training.py:165-249` — `time_series_cv()` reads `config.label_col`. No code change needed, just config change from §1.8.

### 1.11 Training Data Volume Impact

| Metric | 1d horizon | 5d horizon | Change |
|---|---|---|---|
| Labels per symbol | T | T/5 | -80% |
| Valid (date, symbol) pairs | N | ~N/5 | -80% |
| Train samples (252d window) | ~1260 (5 stocks × 252d) | ~252 (5 stocks × 50d labels) | -80% |
| CV fold test samples | ~315 | ~63 | -80% |

**Risk**: with 5x fewer labels, models have fewer training examples. Mitigated by:
- Cross-sectional expansion: still same number of stocks per date
- More stocks in A-share pool (~5000) compensates for fewer dates
- Data loader stacks cross-section: (date × symbol) pairs are still ~N_stocks × N_dates/5

**Empirical baseline**: JQ #47562/#43083/#38141 all used 5d/20d labels successfully.

---

## 2. Purged CV Connection (B0-2)

### 2.1 Current State

`purged_walk_forward_backtest()` exists at `backtesting/walk_forward.py:195` but **is not connected to the ML training pipeline**.

The ML training uses a simple split-based `time_series_cv()` at `ml/platform/ml/v3_ml/model_training.py:165`:

```python
def time_series_cv(df, config):
    # Simple equal-sized folds — NO purge, NO embargo, NO gap
    fold_size = max(len(dates) // (config.n_splits + 1), 5)
    for fold in range(config.n_splits):
        train_end_idx = fold_size * (fold + 1)
        val_start_idx = train_end_idx + 1         # ← adjacent, no gap!
        ...
```

This is a **pure form of data leakage**: train labels (t+5 return) overlap with test features (same t+5 dates).

### 2.2 Connection Points

#### 2.2a Replace `time_series_cv()` with Purged Splitter

**Target**: `ml/platform/ml/v3_ml/model_training.py` — function `time_series_cv()` + `train_model()`

**Strategy**: Add a `purged_walk_forward_splitter()` function that replaces the inner fold loop, then plug it into `time_series_cv()`.

```python
# NEW function — placed in ml/platform/ml/v3_ml/model_training.py
def purged_walk_forward_splitter(
    dates: list[pd.Timestamp],
    n_splits: int = 5,
    train_days: int = 504,      # ~24 months
    test_days: int = 63,        # ~3 months
    purge_days: int = 5,        # label_horizon (prevents train→test label overlap)
    embargo_days: int = 5,      # gap between train_end and test_start
    expanding: bool = True,
) -> list[tuple[slice, slice]]:
    """Purged walk-forward split indices.

    Train: [0, t-purgatory)    — last purge_days of train excluded
    Gap:   [t, t+embargo)      — discarded (no train, no test)
    Test:  [t+embargo+purge, t+embargo+purge+test)

    purge_days: remove last N train labels that overlap test features
    embargo_days: gap between train/test to prevent feature leakage
    """
    n = len(dates)
    splits = []

    # Ensure min data for meaningful CV
    required = train_days + embargo_days + test_days
    if n < required:
        return splits  # empty = insufficient data

    for i in range(n_splits):
        if expanding:
            # Expanding window: train grows, test slides forward
            test_end = min(train_days + i * test_days + test_days, n)
            test_start = max(test_end - test_days, train_days + i * test_days)
            # Purge: remove last purge_days from train's effective end
            effective_train_end = train_days + i * test_days
            if effective_train_end <= 0:
                continue
            train_start = 0
        else:
            # Sliding window: both shift
            train_start = i * test_days
            effective_train_end = train_start + train_days
            if effective_train_end + embargo_days + test_days > n:
                break
            test_start = effective_train_end + embargo_days
            test_end = min(test_start + test_days, n)

        # Apply purge: remove labels that overlap test features
        purged_train_end = max(effective_train_end - purge_days, train_start + 10)
        if purged_train_end <= train_start + 10:
            continue

        # Apply embargo: gap between train and test
        gap_start = effective_train_end
        gap_end = gap_start + embargo_days
        test_start = gap_end
        test_end = min(test_start + test_days, n)

        if test_end > n or test_start >= n:
            continue

        splits.append((
            slice(train_start, purged_train_end),
            slice(test_start, test_end),
        ))

    return splits
```

**Integration into `time_series_cv()`**:

```python
def time_series_cv(df, config):
    ...
    dates = sorted(df["trade_date"].unique())
    splits = purged_walk_forward_splitter(
        dates,
        n_splits=config.n_splits,
        train_days=config.train_window_months * 21,
        test_days=config.val_window_months * 21,
        purge_days=5,                    # matches label horizon
        embargo_days=config.gap_months * 21,
    )
    for fold, (train_slice, test_slice) in enumerate(splits):
        train_dates = dates[train_slice]
        val_dates = dates[test_slice]
        ...  # rest unchanged
```

#### 2.2b Parameters — `PurgedWalkForwardConfig` Mapping

| Param in `PurgedWalkForwardConfig` | Default | Mapping to `purged_walk_forward_splitter` |
|---|---|---|
| `n_splits` | 5 | `n_splits` |
| `n_train` | 252 | `train_days` — was 1y, bump to **504** (2y for ML stability) |
| `n_test` | 63 | `test_days` |
| `purge` | 0 | `purge_days` → **5** (matches new label_horizon) |
| `embargo` | 5 | `embargo_days` → **5** |
| `expanding` | True | `expanding` |

**Input wiring**: Pass `PurgedWalkForwardConfig` into `TrainingConfig`:

```python
@dataclass
class TrainingConfig:
    ...
    # Purged CV config
    cv_config: PurgedWalkForwardConfig = field(
        default_factory=lambda: PurgedWalkForwardConfig(
            n_splits=5, n_train=504, n_test=63,
            purge=5, embargo=5, expanding=True,
        )
    )
```

**Note**: `n_train=504` (2 years) vs current `train_window_months=24` (also ~504 days). Consistent.

#### 2.2b Alternative: Reuse `purged_walk_forward_backtest()` Directly

A lighter integration: import and wrap the existing function in `time_series_cv()`:

```python
from analysis_v2.backtesting.walk_forward import (
    PurgedWalkForwardConfig,
    purged_walk_forward_backtest,
)
```

However, `purged_walk_forward_backtest()` expects a **backtest function** (OHLCV + factor → result), not an X/y model training loop. So **option 2.2a is preferred** — a clean splitter that the ML loop can consume.

#### 2.2c `OOSValidationConfig` — Already Connected

`evaluation/reporting/oos_certificate.py:35-36` already instantiates `PurgedWalkForwardConfig(purge=5)`. After B0-1 (§1.5), `horizon=5` auto-wires `purge=5`. **No code change needed.**

---

## 3. Multi-Horizon Extension

### 3.1 Training with Multiple Horizons

`build_multi_horizon_labels()` at `ml/platform/ml/v3_ml/label_builder.py:122` creates columns `label_1d`, `label_5d`, `label_20d`. This is unused by the training pipeline.

**Integration**: Add a `multi_horizon` mode to `TrainingConfig`:

```python
@dataclass
class TrainingConfig:
    ...
    multi_horizon: bool = False
    horizons: list[int] = field(default_factory=lambda: [1, 5, 20])
    horizon_weights: list[float] = field(default_factory=lambda: [0.2, 0.5, 0.3])
```

**Training flow with multi-horizon**:

```python
def train_model_multi_horizon(df, feature_cols, config):
    """Train separate models per horizon, then fuse predictions."""
    models = {}
    for h, w in zip(config.horizons, config.horizon_weights):
        label_col = f"label_{h}d"
        df_h = df.dropna(subset=[label_col])
        result = train_model(
            df_h, feature_cols=feature_cols,
            label_col=label_col,
            config=config,  # overrides label_col in __post_init__
        )
        models[h] = (result, w)
    return models
```

### 3.2 Prediction Fusion

At inference time, each horizon's model produces a score. The fused score is a **weighted average**:

```python
def fuse_multi_horizon_predictions(
    df: pd.DataFrame,
    models: dict[int, tuple[Any, float]],  # {horizon: (model, weight)}
    feature_cols: list[str],
    normalize: bool = True,
) -> pd.Series:
    """Weighted-average predictions across horizons."""
    X = df[feature_cols].values
    fused = np.zeros(len(df))
    total_weight = 0.0

    for horizon, (model, weight) in models.items():
        pred = model.predict(X)
        if normalize:
            # Z-score normalize per date for compatibility
            pred = (pred - pred.mean()) / (pred.std() + 1e-8)
        fused += weight * pred
        total_weight += weight

    fused /= total_weight
    return pd.Series(fused, index=df.index)
```

### 3.3 Impact by Holding-Period Strategy

| Strategy | Holdings | 1d weight | 5d weight | 20d weight | Expected Effect |
|---|---|---|---|---|---|
| P3 (short-term) | ~3-5d | 0.4 | 0.4 | 0.2 | Reduces whipsaw from 1d noise |
| P4 (medium) | ~10-20d | 0.2 | 0.5 | 0.3 | Best match — 5d is half the holding |
| P5 (diversified) | ~20d+ | 0.1 | 0.4 | 0.5 | Smoother, less turnover |
| P6 (core) | ~10-20d | 0.2 | 0.5 | 0.3 | Best match — same as P4 |

Default weights: `[0.2, 0.5, 0.3]` for `[1d, 5d, 20d]`.

---

## 4. A/B Test Protocol

### 4.1 B0-1: 1d vs 5d Label Comparison

```
Condition A (baseline):  horizon=1, no purged CV, standard TimeSeriesSplit
Condition B (treatment): horizon=5, no purged CV, standard TimeSeriesSplit
```

**Control variables**:
- Same feature set (22 clustered factors from `cluster_and_composite.py`)
- Same model (LightGBM, `n_estimators=200`, `max_depth=4`)
- Same training window (2018-01 to 2022-12)
- Same test window (2023-01 to 2025-12)
- Same symbols (CSI 500 universe)

**Primary metric**: OOS IC mean (higher is better)
**Secondary**: OOS Sharpe (backtest)
**Gate**: `IC_5d ≥ IC_1d × 1.2` (5d should not be worse than 1d)

### 4.2 B0-2: TimeSeriesSplit vs PurgedCV Comparison

```
Condition A (baseline):  standard TimeSeriesSplit (adjacent train/test)
Condition B (treatment): PurgedWalkForward (purge=5, embargo=5)
```

**Key difference**: In condition A, a label at date T (predicting T+5 return) uses features from T. The test fold starts at T+1, so the test has features at T+1 that are correlated with the train label at T (1-day overlap). Purged CV removes the last `purge` days of training labels.

**Primary metric**: OOS IC stability (std over folds) — lower is better
**Secondary**: Sharpe drop (IS - OOS) — smaller is better
**Gate**: `OOS_IC_std_purged ≤ OOS_IC_std_standard × 0.8` (20% improvement)

### 4.3 3-Period OOS Split

```
Period 1: 2018-01 to 2020-12  (rising)
Period 2: 2021-01 to 2023-12  (choppy + down)
Period 3: 2024-01 to 2025-12  (rising recovery)
```

Each period: train on preceding 3 years, test on that period's 2 years.

### 4.4 Verification Backtest

The full-stack validation: after ML retrain with 5d labels + purged CV, run P6 backtest:

```bash
# Train with new config
analysis-v2 ml train \
  --label-horizon 5 \
  --cv purged \
  --cv-splits 5 \
  --train-months 24 \
  --purge-days 5 \
  --embargo-days 5

# Backtest P6 with new model
analysis-v2 backtest run \
  --strategy P6 \
  --start 2023-01-01 \
  --end 2025-12-31 \
  --output data_cache/temp/backtest/p6_h5_purged/
```

---

## 5. Rollback Plan

### 5.1 Immediate Rollback (1 line)

Revert the default in the pipeline component:

```bash
# File: ml/platform/ml/label_builder.py:32
# Change horizon=5 back to horizon=1
```

Then retrain all models.

### 5.2 Conservative Rollback (runtime config)

Keep the code change but override at call site:

```python
# In pipeline config, override horizon
from analysis_v2.ml.platform.ml.v3_ml.label_builder import build_labels
df = build_labels(df, horizon=1)  # explicit 1d override
```

### 5.3 Feature-Flag Rollback (if implemented)

```bash
analysis-v2 ml train --label-horizon 1  # override to legacy 1d
```

The CLI already accepts `--horizon` in most commands. Add it to `ml train` if missing.

### 5.4 Purged CV Rollback

If purged CV causes training instability (too few samples per fold):

1. Reduce `n_splits` (3 instead of 5)
2. Reduce `purge_days` (0 = no purge, back to standard CV but still embargo=5)
3. Fall back to standard `TimeSeriesSplit`

### 5.5 Detection Thresholds (trigger rollback)

| Signal | Threshold | Action |
|---|---|---|
| OOS IC < baseline × 0.8 | IC_5d < 0.03 | Rollback horizon to 1d |
| OOS Sharpe < baseline | Sharpe < 1.30 | Rollback horizon to 1d |
| Train folds < 3 | Insufficient data | Reduce purge/embargo or fallback to standard CV |
| Algo runtime > 2x baseline | Too slow | Skip retrain, keep horizon=1 |

---

## 6. Verification Commands

### 6.1 Pre-Migration Baseline

```bash
# Record baseline: 1d labels, standard CV
analysis-v2 ml train \
  --label-horizon 1 \
  --cv standard \
  --output data_cache/temp/ml/baseline_1d_stdcv/

analysis-v2 backtest run \
  --strategy P6 \
  --load-model data_cache/temp/ml/baseline_1d_stdcv/model.pkl \
  --start 2023-01-01 --end 2025-12-31 \
  --output data_cache/temp/backtest/baseline_p6_1d/
```

### 6.2 B0-1: 5d Label Verification

```bash
# A/B test: 5d labels only
analysis-v2 ml train \
  --label-horizon 5 \
  --cv standard \
  --output data_cache/temp/ml/ab_5d_stdcv/

analysis-v2 backtest run \
  --strategy P6 \
  --load-model data_cache/temp/ml/ab_5d_stdcv/model.pkl \
  --start 2023-01-01 --end 2025-12-31 \
  --output data_cache/temp/backtest/ab_p6_5d/

# Compare IC
analysis-v2 ml compare \
  --baseline data_cache/temp/ml/baseline_1d_stdcv/ \
  --treatment data_cache/temp/ml/ab_5d_stdcv/
```

### 6.3 B0-2: Purged CV Verification

```bash
# A/B test: 5d labels + purged CV
analysis-v2 ml train \
  --label-horizon 5 \
  --cv purged \
  --purge-days 5 --embargo-days 5 \
  --output data_cache/temp/ml/ab_5d_purgedcv/

analysis-v2 backtest run \
  --strategy P6 \
  --load-model data_cache/temp/ml/ab_5d_purgedcv/model.pkl \
  --start 2023-01-01 --end 2025-12-31 \
  --output data_cache/temp/backtest/ab_p6_5d_purged/

# Compare OOS IC std across folds
analysis-v2 ml cv-report \
  --result data_cache/temp/ml/ab_5d_purgedcv/cv_metrics.json
```

### 6.4 Multi-Horizon Verification

```bash
# Train with multi-horizon fusion
analysis-v2 ml train \
  --multi-horizon \
  --horizons 1,5,20 \
  --horizon-weights 0.2,0.5,0.3 \
  --cv purged \
  --output data_cache/temp/ml/multi_1_5_20_purgedcv/

analysis-v2 backtest run \
  --strategy P6 \
  --load-model data_cache/temp/ml/multi_1_5_20_purgedcv/model.pkl \
  --start 2023-01-01 --end 2025-12-31 \
  --output data_cache/temp/backtest/multi_p6_h1_5_20/
```

### 6.5 Doctor Check (Anti-Pattern Validation)

```bash
analysis-v2 doctor scripts/research/fusion_agents/agent04_extreme_ic.py
analysis-v2 doctor analysis_v2/ml/platform/ml/v3_ml/model_training.py
```

### 6.6 Fast Health Check

```bash
# After migration, verify no horizon=1 default remains in hot paths
rg "horizon.*=.*1" analysis_v2/ml/ --include "*.py" --no-filename | sort -u

# Expected remaining (clos):
#   - horizon: int = 1 in Fold dataclass (rolling_backtest.py:48) — legacy, needs separate deprecation
#   - mining/explore/config.py:71 — only active during GA mining, not ML training
```

---

## Summary: Files Changed

| File | Change Type | Lines Affected | Impact |
|---|---|---|---|
| `ml/platform/ml/label_builder.py:32` | 1-line default | 1 | All pipeline-using strategies |
| `ml/platform/ml/v3_ml/label_builder.py:15` | 1-line default | 1 | Direct callers |
| `ml/platform/ml/v3_ml/label_builder.py:129` | Multi-horizon default | 1 | `build_multi_horizon_labels` callers |
| `ml/platform/ml/v3_ml/model_training.py:46` | Config default | 1 | Training config |
| `ml/platform/ml/v3_ml/model_training.py:165+` | New purged splitter | ~60 | New function + integration |
| `evaluation/reporting/oos_certificate.py:29` | Horizon default | 1 | OOS validation |
| `cli_commands/research.py:89/2458/2623` | CLI default | 3 | Research commands |
| `mining/explore/config.py:71` | Mining config | 1 | Genetic algorithm |

**Total new code**: ~60 lines (purged splitter function)
**Total changed lines**: 9 defaults
**No new files created**
