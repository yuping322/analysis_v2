"""ComposeOp implementations for the strategy shell runtime (improvement I2).

Six operators per the v2 overview table:

    equal          — sum w * standardized factor, no returns required (P0-c1)
    ic_weighted    — full-period mean IC as weight, returns required (P0-c2)
                     IN-SAMPLE: weights use the whole window's ICs (research
                     mode; mirrors ml fusion). Use rolling_ic for live-style
                     no-lookahead weighting.
    ir_weighted    — full-period IC / IC_std as weight, returns required (P0-c3)
                     IN-SAMPLE, same caveat as ic_weighted.
    rolling_ic     — rolling N-day IC as weight, IC lagged 1 bar (no
                     lookahead), returns required (P0-c4)
    risk_parity    — factor-score inverse-vol proxy, full-sample score vol
                     (NOT covariance-based risk parity) (P0-c5)
    inverse_vol    — inverse-vol on the mean factor-score series (P0-c5)

Plus four fusion ops added by T9 (docs/plans/backend_tasks/T9_fusion_ops.md):

    corr_penalized        — greedy correlation-penalized IC weighting
    return_drawdown_ratio — rolling annualized-return / max-drawdown weighting
    cap_weights           — decorator: per-signal weight cap + renormalize
    decay_gated           — decorator: decay-tier weight gating via
                             ``strategies.risk.decay_monitor.DecayMonitor``

The four T9 ops additionally expose a ``factor_weights(...) -> dict[str,
float]`` method (beyond the ``ComposeOp.__call__`` protocol) so
``cap_weights`` / ``decay_gated`` can wrap each other's output.

Per I2 v2 明文承认: this module **fully forks** the fusion combiners in
``analysis_v2.ml.platform.components.fusion``. Drift detection lives in
``_fusion_adapter.py``. We do not import fusion classes into runtime.

Per the contract: ops are stateless, do not mutate inputs, and return
``DataFrame(date x symbol)`` of composite scores (NOT weights).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from analysis_v2.strategies._runtime.registry import (
    ComposeOp,
    register_compose,
)
from analysis_v2.strategies._runtime.weight.standardize import (
    apply_standardize,
)

if TYPE_CHECKING:
    from analysis_v2.strategies.risk.decay_monitor import DecayMonitor, DecayVerdict

# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════


def _align_panels(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Align each factor panel to ``close_panel``'s (date, symbol) index/cols."""
    aligned: dict[str, pd.DataFrame] = {}
    for name, panel in factor_panels.items():
        if panel is None or panel.empty:
            continue
        aligned[name] = panel.reindex(
            index=close_panel.index, columns=close_panel.columns
        )
    return aligned


def _cross_section_ic(
    factor_panel: pd.DataFrame, returns_panel: pd.DataFrame
) -> pd.Series:
    """Per-date Spearman IC between factor and forward returns."""
    from scipy.stats import spearmanr

    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)
    if len(common_dates) < 5 or len(common_symbols) < 10:
        return pd.Series(dtype=float)
    out: dict[Any, float] = {}
    for d in common_dates:
        fv = factor_panel.loc[d, common_symbols].dropna()
        rv = returns_panel.loc[d, common_symbols].dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < 10:
            out[d] = np.nan
            continue
        f_arr = fv.loc[common].to_numpy(dtype=float, na_value=np.nan)
        r_arr = rv.loc[common].to_numpy(dtype=float, na_value=np.nan)
        mask = np.isfinite(f_arr) & np.isfinite(r_arr)
        if mask.sum() < 10:
            out[d] = np.nan
            continue
        rho, _ = spearmanr(f_arr[mask], r_arr[mask])
        out[d] = float(rho) if np.isfinite(rho) else np.nan
    return pd.Series(out).reindex(factor_panel.index)


def _blend(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    weights: dict[str, float],
    std_mode: str,
) -> pd.DataFrame:
    """Standardize + weighted-sum a per-factor weight dict into a composite.

    Shared by the weight-vector-producing ops below (``corr_penalized``,
    ``return_drawdown_ratio``, and the ``cap_weights`` / ``decay_gated``
    wrappers) so they all blend identically to the existing ``ic_weighted``
    / ``ir_weighted`` style. Factors missing from ``factor_panels`` are
    skipped. Returns an all-NaN panel if no weighted factor is present.
    """
    aligned = _align_panels(factor_panels, close_panel)
    composite = pd.DataFrame(0.0, index=close_panel.index, columns=close_panel.columns)
    used = False
    for fname, w in weights.items():
        panel = aligned.get(fname)
        if panel is None:
            continue
        transformed = apply_standardize(panel, std_mode)
        composite = composite.add(transformed.mul(w), fill_value=0.0)
        used = True
    if not used:
        return pd.DataFrame(
            np.nan, index=close_panel.index, columns=close_panel.columns
        )
    return composite


# ═══════════════════════════════════════════════════════════════════════════
# equal
# ═══════════════════════════════════════════════════════════════════════════


@register_compose("equal")
class _EqualCompose:
    """Equal-weight blend across supplied factors.

    Weights come from ``meta.directional_weights`` (signed; negative factors
    are negated). Missing factors contribute 0 (NaN-fill).

    ``dropna_threshold`` (kwarg, float 0..1): fraction of active factors that
    must be non-NaN per (date, symbol) cell for the composite to be non-NaN.
    Default 0.0 (allow any non-NaN factor to contribute). Set to 1.0 for
    FScoreQuality-style "all factors required" semantics.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        weights: dict[str, float] = {}
        if getattr(meta, "directional_weights", None):
            weights = dict(meta.directional_weights)
        elif getattr(meta, "weights", None):
            weights = dict(meta.weights)
        negate = set(getattr(meta, "negate_factors", []) or [])
        std_mode = getattr(meta, "standardize", "raw")

        active: list[tuple[pd.DataFrame, float]] = []
        for fname, panel in aligned.items():
            if fname not in weights:
                continue
            w = float(weights[fname])
            if fname in negate:
                w = -w
            transformed = apply_standardize(panel, std_mode)
            active.append((transformed, w))

        if not active:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        dropna_threshold = float(kwargs.get("dropna_threshold", 0.0))

        # NaN-aware mean: skip NaN per (date, symbol) cell.
        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        weight_totals = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        for panel, w in active:
            contrib = panel.mul(w)
            mask = contrib.notna()
            composite = composite.add(contrib.fillna(0.0))
            weight_totals = weight_totals.add(mask.astype(float).mul(abs(w)))

        if dropna_threshold > 0.0:
            # Count how many factors are active (non-NaN) per cell
            n_active = sum(1 for _ in active)
            required = max(1, int(np.ceil(dropna_threshold * n_active)))
            # weight_totals already counts abs(w) per contributing factor;
            # convert to count of contributing factors
            total_abs_w = sum(abs(w) for _, w in active)
            if total_abs_w > 0:
                factor_counts = weight_totals * (n_active / total_abs_w)
                below_threshold = factor_counts < required
                weight_totals = weight_totals.mask(below_threshold, np.nan)

        # Avoid division by zero: where no factor contributed, result is NaN
        return composite.div(weight_totals.replace(0.0, np.nan))


equal_compose = _EqualCompose()


# ═══════════════════════════════════════════════════════════════════════════
# ic_weighted (P0-c2)
# ═══════════════════════════════════════════════════════════════════════════


@register_compose("ic_weighted")
class _ICWeightedCompose:
    """Full-period mean IC as factor weight.

    Each factor is blended as ``w_f * standardized(f)`` where
    ``w_f = clip(mean(IC_f), -clip_ic, +clip_ic)`` (default clip 0.05).

    Falls back to equal-weight when IC series is too short.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if returns_panel is None:
            msg = (
                "ic_weighted requires returns_panel; "
                "caller must inject (close.pct_change().shift(-1))"
            )
            raise ValueError(msg)
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        clip_ic = getattr(getattr(meta, "weight_compose", None), "clip_ic", 0.05)
        std_mode = getattr(meta, "standardize", "raw")
        weights: dict[str, float] = {}
        for fname, panel in aligned.items():
            ic = _cross_section_ic(panel, returns_panel).dropna()
            if len(ic) < 20:
                continue
            weights[fname] = float(np.clip(ic.mean(), -clip_ic, clip_ic))
        if not weights or all(abs(v) < 1e-10 for v in weights.values()):
            # Fallback to equal
            return equal_compose(factor_panels, returns_panel, close_panel, meta)

        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        for fname, w in weights.items():
            panel = apply_standardize(aligned[fname], std_mode)
            composite = composite.add(panel.mul(w), fill_value=0.0)
        return composite


ic_weighted_compose = _ICWeightedCompose()


# ═══════════════════════════════════════════════════════════════════════════
# ir_weighted (P0-c3)
# ═══════════════════════════════════════════════════════════════════════════


@register_compose("ir_weighted")
class _IRWeightedCompose:
    """Full-period IR (mean IC / std IC) as factor weight.

    Higher IR = more stable predictive power. Clipped to [-clip_ic, +clip_ic].
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if returns_panel is None:
            msg = "ir_weighted requires returns_panel"
            raise ValueError(msg)
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        clip_ic = getattr(getattr(meta, "weight_compose", None), "clip_ic", 0.05)
        std_mode = getattr(meta, "standardize", "raw")
        weights: dict[str, float] = {}
        for fname, panel in aligned.items():
            ic = _cross_section_ic(panel, returns_panel).dropna()
            if len(ic) < 20:
                continue
            std = float(ic.std())
            mean = float(ic.mean())
            if std < 1e-10:
                continue
            ir = mean / std
            weights[fname] = float(np.clip(ir, -clip_ic, clip_ic))
        if not weights or all(abs(v) < 1e-10 for v in weights.values()):
            return equal_compose(factor_panels, returns_panel, close_panel, meta)

        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        for fname, w in weights.items():
            panel = apply_standardize(aligned[fname], std_mode)
            composite = composite.add(panel.mul(w), fill_value=0.0)
        return composite


ir_weighted_compose = _IRWeightedCompose()


# ═══════════════════════════════════════════════════════════════════════════
# rolling_ic[:Nd] (P0-c4)
# ═══════════════════════════════════════════════════════════════════════════


@register_compose("rolling_ic")
class _RollingICCompose:
    """Rolling N-day mean IC, expanding from start (no look-ahead beyond lag).

    For each day t, weight is computed from IC over [t-N, t-1]; applied to
    day t. Falls back to equal-weight on insufficient history.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if returns_panel is None:
            msg = "rolling_ic requires returns_panel"
            raise ValueError(msg)
        spec = getattr(meta, "weight_compose", None)
        window = int(getattr(spec, "window", 60))
        min_periods = int(getattr(spec, "min_periods", 20))
        clip_ic = float(getattr(spec, "clip_ic", 0.05))
        std_mode = getattr(meta, "standardize", "raw")

        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        used_any = False
        for _fname, panel in aligned.items():
            ic = _cross_section_ic(panel, returns_panel)
            # Lag IC by 1 to avoid same-day leakage (information_lag = 1)
            ic_lag = ic.shift(1)
            rolled = ic_lag.rolling(window=window, min_periods=min_periods).mean()
            weight = rolled.clip(-clip_ic, clip_ic)
            if weight.notna().any():
                used_any = True
            transformed = apply_standardize(panel, std_mode)
            composite = composite.add(transformed.mul(weight, axis=0), fill_value=0.0)
        if not used_any:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)
        return composite


rolling_ic_compose = _RollingICCompose()


# ═══════════════════════════════════════════════════════════════════════════
# risk_parity / inverse_vol (P0-c5)
# ═══════════════════════════════════════════════════════════════════════════


def _close_panel_vol(close_panel: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Rolling volatility of close-panel returns (per-column, NaN-safe)."""
    rets = close_panel.pct_change(fill_method=None)
    return rets.rolling(window=window, min_periods=5).std()


@register_compose("risk_parity")
class _RiskParityCompose:
    """Risk-parity weighting — inverse-vol applied to standardized factor scores.

    Note: this is a simplification. True risk parity would compute factor
    covariance and solve an optimization; here we just use inverse-vol as a
    proxy to keep the op deterministic and trivially re-entrant.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )

        spec = getattr(meta, "weight_compose", None)
        window = int(getattr(spec, "window", 20))
        std_mode = getattr(meta, "standardize", "raw")

        weights_dict: dict[str, float] = {}
        if getattr(meta, "directional_weights", None):
            weights_dict = dict(meta.directional_weights)
        elif getattr(meta, "weights", None):
            weights_dict = dict(meta.weights)
        if not weights_dict:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)

        # Per-factor inverse-vol across columns (treating each factor as one
        # time series). The simplification: each factor gets a single weight
        # across time.
        per_factor_vol: dict[str, float] = {}
        for fname, panel in aligned.items():
            if fname not in weights_dict:
                continue
            v = float(panel.stack().std())
            per_factor_vol[fname] = max(v, 1e-6)
        if not per_factor_vol:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)
        total = sum(1.0 / v for v in per_factor_vol.values())
        inv_w = {f: (1.0 / v) / total for f, v in per_factor_vol.items()}

        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        for fname, w in inv_w.items():
            transformed = apply_standardize(aligned[fname], std_mode)
            composite = composite.add(transformed.mul(w), fill_value=0.0)
        return composite


risk_parity_compose = _RiskParityCompose()


@register_compose("inverse_vol")
class _InverseVolCompose:
    """Inverse-vol factor blend (vol computed on the score-level time series)."""

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return pd.DataFrame(
                np.nan, index=close_panel.index, columns=close_panel.columns
            )
        std_mode = getattr(meta, "standardize", "raw")

        weights_dict: dict[str, float] = {}
        if getattr(meta, "directional_weights", None):
            weights_dict = dict(meta.directional_weights)
        elif getattr(meta, "weights", None):
            weights_dict = dict(meta.weights)
        if not weights_dict:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)

        per_factor_vol: dict[str, float] = {}
        for fname, panel in aligned.items():
            if fname not in weights_dict:
                continue
            transformed = apply_standardize(panel, std_mode)
            score = transformed.mean(axis=1)
            v = float(score.std())
            per_factor_vol[fname] = max(v, 1e-6)
        total = sum(1.0 / v for v in per_factor_vol.values())
        inv_w = {f: (1.0 / v) / total for f, v in per_factor_vol.items()}

        composite = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        for fname, w in inv_w.items():
            transformed = apply_standardize(aligned[fname], std_mode)
            composite = composite.add(transformed.mul(w), fill_value=0.0)
        return composite


inverse_vol_compose = _InverseVolCompose()


# ═══════════════════════════════════════════════════════════════════════════
# corr_penalized (T9 §3.1①) — greedy correlation-penalized IC weighting
# 龙旗 / 鸣石 / 诚奇: 低相关性子模型优先
# ═══════════════════════════════════════════════════════════════════════════


def _panel_corr(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """Pooled Pearson correlation between two aligned factor panels.

    Pools every ``(date, symbol)`` observation into one flat sample, rather
    than collapsing each panel to a single per-date time series first (which
    would wash out cross-sectional structure — a row-standardized panel's
    per-date mean is ~0 by construction). Returns 0.0 when fewer than 10
    valid paired observations exist or either side is ~constant.
    """
    common_idx = a.index.intersection(b.index)
    common_cols = a.columns.intersection(b.columns)
    if len(common_idx) == 0 or len(common_cols) == 0:
        return 0.0
    av = a.loc[common_idx, common_cols].to_numpy(dtype=float).ravel()
    bv = b.loc[common_idx, common_cols].to_numpy(dtype=float).ravel()
    mask = np.isfinite(av) & np.isfinite(bv)
    if mask.sum() < 10:
        return 0.0
    av, bv = av[mask], bv[mask]
    if av.std() < 1e-12 or bv.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(av, bv)[0, 1])


def compute_corr_penalized_weights(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    *,
    clip_ic: float = 0.05,
    gamma: float = 2.0,
) -> dict[str, float]:
    """Greedy correlation-penalized IC weights (T9 §3.1①).

    ``w_i ∝ IC_i · exp(-gamma · max_{j already selected} |corr(s_i, s_j)|)``

    Factors are processed in descending ``|IC|`` order (most predictive
    first, so it is never penalized); each subsequent factor is penalized by
    its strongest correlation to any higher-priority factor already
    selected. This is the "greedy + penalty" starter design from T9 §3.1①
    (no QP solver). Final weights keep the sign of their clipped IC
    (direction) and are normalized so ``sum(abs(weight)) == 1``. Returns
    ``{}`` if no factor has at least 20 valid daily IC observations.
    """
    ic_mean: dict[str, float] = {}
    for fname, panel in factor_panels.items():
        ic = _cross_section_ic(panel, returns_panel).dropna()
        if len(ic) < 20:
            continue
        ic_mean[fname] = float(np.clip(ic.mean(), -clip_ic, clip_ic))
    if not ic_mean:
        return {}

    order = sorted(ic_mean, key=lambda n: (-abs(ic_mean[n]), n))
    selected: list[str] = []
    raw: dict[str, float] = {}
    for name in order:
        if selected:
            max_corr = max(
                abs(_panel_corr(factor_panels[name], factor_panels[prev]))
                for prev in selected
            )
        else:
            max_corr = 0.0
        penalty = float(np.exp(-gamma * max_corr))
        raw[name] = ic_mean[name] * penalty
        selected.append(name)

    total_abs = sum(abs(v) for v in raw.values())
    if total_abs < 1e-12:
        n = len(raw)
        return dict.fromkeys(raw, 1.0 / n)
    return {k: v / total_abs for k, v in raw.items()}


@register_compose("corr_penalized")
class _CorrPenalizedCompose:
    """IC-weighted blend with a greedy correlation penalty (T9 §3.1①).

    kwargs: ``gamma`` (penalty strength, default 2.0), ``clip_ic`` (default
    from ``meta.weight_compose.clip_ic`` / 0.05).

    In addition to the ``ComposeOp`` protocol, exposes ``factor_weights``
    (the per-factor weight dict *before* blending) so it can be wrapped by
    :func:`cap_weights` / :func:`decay_gated`.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if returns_panel is None:
            msg = "corr_penalized requires returns_panel"
            raise ValueError(msg)
        weights = self.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not weights:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)
        return _blend(
            factor_panels, close_panel, weights, getattr(meta, "standardize", "raw")
        )

    def factor_weights(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        if returns_panel is None:
            return {}
        aligned = _align_panels(factor_panels, close_panel)
        if not aligned:
            return {}
        clip_ic = float(
            kwargs.get(
                "clip_ic",
                getattr(getattr(meta, "weight_compose", None), "clip_ic", 0.05),
            )
        )
        gamma = float(kwargs.get("gamma", 2.0))
        return compute_corr_penalized_weights(
            aligned, returns_panel, clip_ic=clip_ic, gamma=gamma
        )


corr_penalized_compose = _CorrPenalizedCompose()


# ═══════════════════════════════════════════════════════════════════════════
# return_drawdown_ratio (T9 §3.1②) — 诚奇: 收益回撤比
# ═══════════════════════════════════════════════════════════════════════════


def _annualized_return(equity: pd.Series, periods_per_year: float = 252.0) -> float:
    """CAGR-style annualized return of a net-value curve."""
    equity = equity.dropna()
    if len(equity) < 2 or float(equity.iloc[0]) <= 0:
        return 0.0
    n = len(equity) - 1
    total_return = float(equity.iloc[-1]) / float(equity.iloc[0]) - 1.0
    base = 1.0 + total_return
    if base <= 0:
        return -1.0
    return float(base ** (periods_per_year / n) - 1.0)


def _max_drawdown(equity: pd.Series) -> float:
    """Maximum drawdown (positive fraction) of a net-value curve."""
    equity = equity.dropna()
    if len(equity) < 2:
        return 0.0
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return float(abs(drawdown.min()))


def _ic_series_to_pseudo_equity(ic: pd.Series) -> pd.Series:
    """Turn a per-date IC series into a pseudo net-value curve: cumprod(1+ic).

    Explicit APPROXIMATION (T9 §7 risk row): treats each day's
    cross-sectional IC as if it were that day's return. Only used from the
    ``return_drawdown_ratio`` op when the caller opts in via
    ``use_ic_proxy=True`` — never a silent fallback.
    """
    ic = ic.dropna()
    return (1.0 + ic).cumprod()


def compute_return_drawdown_weights(
    equity_curves: dict[str, pd.Series],
    *,
    window: int = 60,
    periods_per_year: float = 252.0,
) -> dict[str, float]:
    """Weight signals by rolling annualized-return / rolling max-drawdown (T9 §3.1②).

    Uses the trailing ``window`` observations of each curve. A non-positive
    ratio floors at 0 (a losing/whipsawing signal gets no allocation rather
    than a sign flip — unlike ``corr_penalized``, a return/drawdown ratio
    has no natural "inverse direction" meaning). Normalizes to sum to 1;
    falls back to equal-weight if every ratio is non-positive. Returns
    ``{}`` for an empty input.
    """
    ratios: dict[str, float] = {}
    for name, raw_curve in equity_curves.items():
        curve = raw_curve.dropna()
        if len(curve) < 2:
            continue
        windowed = curve.iloc[-window:] if len(curve) > window else curve
        ann_return = _annualized_return(windowed, periods_per_year)
        max_dd = _max_drawdown(windowed)
        if max_dd > 1e-9:
            ratio = ann_return / max_dd
        else:
            ratio = ann_return / 1e-9 if ann_return > 0 else 0.0
        ratios[name] = max(ratio, 0.0)
    if not ratios:
        return {}
    total = sum(ratios.values())
    if total <= 1e-12:
        n = len(ratios)
        return dict.fromkeys(ratios, 1.0 / n)
    return {k: v / total for k, v in ratios.items()}


@register_compose("return_drawdown_ratio")
class _ReturnDrawdownRatioCompose:
    """Return/drawdown-ratio blend (T9 §3.1②).

    Needs a net-value curve per signal, supplied one of two ways via
    kwargs:

      - ``signal_equity_curves={name: pd.Series}`` — real net-value curves
        from the caller (preferred).
      - ``use_ic_proxy=True`` — explicit opt-in to approximate each signal's
        curve from its own IC series (T9 §7: degrade path must be an
        explicit caller choice, never silent).

    Also accepts ``window`` (default from ``meta.weight_compose.window`` /
    60). Exposes ``factor_weights`` like :class:`_CorrPenalizedCompose` for
    composition with :func:`cap_weights` / :func:`decay_gated`.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        weights = self.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not weights:
            return equal_compose(factor_panels, returns_panel, close_panel, meta)
        return _blend(
            factor_panels, close_panel, weights, getattr(meta, "standardize", "raw")
        )

    def factor_weights(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        equity_curves = kwargs.get("signal_equity_curves")
        use_ic_proxy = bool(kwargs.get("use_ic_proxy", False))
        if equity_curves is None:
            if not use_ic_proxy:
                msg = (
                    "return_drawdown_ratio 需要 signal_equity_curves"
                    "（每个信号的净值序列）；若接受用 IC 序列近似"
                    "（降级路径，见 T9 §7），显式传入 use_ic_proxy=True"
                )
                raise ValueError(msg)
            if returns_panel is None:
                msg = "return_drawdown_ratio 的 IC 近似路径需要 returns_panel"
                raise ValueError(msg)
            aligned = _align_panels(factor_panels, close_panel)
            equity_curves = {
                fname: _ic_series_to_pseudo_equity(
                    _cross_section_ic(panel, returns_panel)
                )
                for fname, panel in aligned.items()
            }
        spec = getattr(meta, "weight_compose", None)
        window = int(kwargs.get("window", getattr(spec, "window", 60)))
        return compute_return_drawdown_weights(equity_curves, window=window)


return_drawdown_ratio_compose = _ReturnDrawdownRatioCompose()


# ═══════════════════════════════════════════════════════════════════════════
# cap_weights (T9 §3.1③) — per-signal weight-cap decorator, 鸣石 ≤30%
# ═══════════════════════════════════════════════════════════════════════════


def cap_weight_vector(
    weights: dict[str, float],
    cap: float,
    *,
    tol: float = 1e-9,
    max_iter: int = 1000,
) -> dict[str, float]:
    """Iterative water-filling weight cap (T9 §3.1③).

    Operates on magnitudes (``abs(weight)``) so signed IC-direction weights
    are handled correctly: each entry's sign is preserved, only its
    magnitude is capped. Magnitudes are first normalized to sum to 1; any
    entry exceeding ``cap`` is clamped to ``cap`` and the remainder
    redistributed proportionally among the still-uncapped entries; this
    repeats until nothing exceeds ``cap``. Each round permanently caps at
    least one more entry (capped entries never become uncapped again), so
    this always terminates within ``len(weights)`` rounds — no unbounded
    loop.

    Raises ``ValueError`` if ``cap`` is out of ``(0, 1]`` or is infeasible
    for the given number of signals (``len(weights) * cap < 1``).
    """
    if not weights:
        return {}
    if not (0.0 < cap <= 1.0):
        msg = f"cap must be in (0, 1], got {cap!r}"
        raise ValueError(msg)
    n = len(weights)
    if n * cap < 1.0 - tol:
        msg = f"cap={cap} infeasible for {n} signals (need cap >= {1.0 / n:.4f})"
        raise ValueError(msg)

    names = list(weights)
    sign = {k: (-1.0 if weights[k] < 0 else 1.0) for k in names}
    mag = {k: abs(weights[k]) for k in names}
    total = sum(mag.values())
    if total <= 0:
        mag = dict.fromkeys(names, 1.0 / n)
    else:
        mag = {k: v / total for k, v in mag.items()}

    capped = dict.fromkeys(names, False)
    for _ in range(max_iter):
        over = [k for k in names if not capped[k] and mag[k] > cap + tol]
        if not over:
            break
        for k in over:
            mag[k] = cap
            capped[k] = True
        free = [k for k in names if not capped[k]]
        remaining = 1.0 - sum(mag[k] for k in names if capped[k])
        if not free:
            break
        free_total = sum(mag[k] for k in free)
        if free_total <= tol:
            for k in free:
                mag[k] = 0.0
            break
        scale = remaining / free_total
        for k in free:
            mag[k] = mag[k] * scale
    else:
        msg = f"cap_weight_vector did not converge within {max_iter} iterations"
        raise RuntimeError(msg)

    return {k: sign[k] * mag[k] for k in names}


class _CapWeightsWrapper:
    """``ComposeOp`` returned by :func:`cap_weights`."""

    def __init__(self, op: Any, cap: float) -> None:
        self._op = op
        self._cap = float(cap)

    def factor_weights(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        raw: dict[str, float] = self._op.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not raw:
            return raw
        return cap_weight_vector(raw, self._cap)

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        weights = self.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not weights:
            return self._op(factor_panels, returns_panel, close_panel, meta, **kwargs)
        return _blend(
            factor_panels, close_panel, weights, getattr(meta, "standardize", "raw")
        )


def cap_weights(op: ComposeOp, cap: float) -> ComposeOp:
    """Decorator (T9 §3.1③): cap each signal's blend weight at ``cap`` and
    renormalize (iterative water-filling — see :func:`cap_weight_vector`).

    ``op`` must expose ``factor_weights(factor_panels, returns_panel,
    close_panel, meta, **kwargs) -> dict[str, float]`` in addition to the
    ``ComposeOp`` protocol — both :data:`corr_penalized_compose` and
    :data:`return_drawdown_ratio_compose` provide this, and the wrapper
    returned here provides it too, so it composes:
    ``decay_gated(cap_weights(corr_penalized_compose, 0.3))``.
    """
    if not hasattr(op, "factor_weights"):
        msg = (
            "cap_weights 要求被包装的算子暴露 factor_weights(...)（"
            "corr_penalized / return_drawdown_ratio 已提供）；"
            f"{op!r} 不满足"
        )
        raise TypeError(msg)
    return _CapWeightsWrapper(op, cap)


@register_compose("cap_weights")
class _CapWeightsRegistryEntry:
    """Registry entry so ``resolve_compose_op("cap_weights")`` works standalone.

    Defaults: wraps ``corr_penalized`` with ``cap=0.3`` (鸣石 ≤30% 口径).
    Override via kwargs ``base_op`` / ``cap``. Prefer calling
    :func:`cap_weights` directly when composing programmatically.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        kwargs = dict(kwargs)
        cap = float(kwargs.pop("cap", 0.3))
        base_name = kwargs.pop("base_op", "corr_penalized")
        base_op = _resolve_simple_op(base_name)
        wrapped = cap_weights(base_op, cap)
        return wrapped(factor_panels, returns_panel, close_panel, meta, **kwargs)


cap_weights_compose = _CapWeightsRegistryEntry()


# ═══════════════════════════════════════════════════════════════════════════
# decay_gated (T9 §3.1④) — 鸣石三档降级规则, 复用 DecayMonitor
# ═══════════════════════════════════════════════════════════════════════════

_DECAY_TIER_MULTIPLIERS: dict[str, float] = {
    "healthy": 1.0,
    "warning": 0.5,
    "degraded": 0.2,
    "dead": 0.0,
}


def _decay_tier(verdict: DecayVerdict, decay_retire_ratio: float) -> str:
    """Bucket a ``DecayMonitor`` verdict into one of 4 tiers (T9 §3.1④).

    Pure bucketing of numbers ``DecayMonitor`` already computed
    (``verdict.ratio`` / ``verdict.should_retire``) — no independent decay
    math (T9 §3.1④: "复用...不重写判定逻辑"). A signal with no baseline
    certificate yet (``reason == "missing_baseline_certificate"``) is
    treated as ``healthy`` (fail-open: we have no evidence of decay, so
    don't penalize an unrated signal).
    """
    if verdict.reason == "missing_baseline_certificate":
        return "healthy"
    if verdict.should_retire:
        return "dead"
    if verdict.ratio < decay_retire_ratio:
        return "degraded"
    if verdict.ratio < 1.0:
        return "warning"
    return "healthy"


def compute_decay_multipliers(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    *,
    monitor: DecayMonitor,
) -> dict[str, float]:
    """Per-signal decay-tier weight multiplier via ``DecayMonitor`` (T9 §3.1④).

    Treats each factor as its own "strategy" for ``DecayMonitor`` purposes
    (baseline certificate + streak state keyed by factor name), computes a
    proxy current OOS Sharpe from the factor's own IC series
    (``mean/std``, annualized — an approximation, since a bare signal has no
    execution-level Sharpe of its own), then delegates the retire/streak
    decision **entirely** to
    :meth:`analysis_v2.strategies.risk.decay_monitor.DecayMonitor.evaluate_against_value`
    — the same method and thresholds used for strategy-level decay
    retirement. This function does not recompute streaks or ratios itself;
    it only maps the returned :class:`DecayVerdict` to a multiplier via
    :func:`_decay_tier`. Signals with under 20 valid IC observations get
    multiplier 1.0 (insufficient history to judge).
    """
    from analysis_v2.strategies.config import StrategyMeta

    out: dict[str, float] = {}
    for fname, panel in factor_panels.items():
        ic = _cross_section_ic(panel, returns_panel).dropna()
        if len(ic) < 20:
            out[fname] = 1.0
            continue
        std = float(ic.std())
        current_sharpe = (
            float(ic.mean()) / std * float(np.sqrt(252.0)) if std > 1e-12 else 0.0
        )
        verdict = monitor.evaluate_against_value(
            StrategyMeta(name=fname), current_sharpe
        )
        tier = _decay_tier(verdict, monitor.config.decay_retire_ratio)
        out[fname] = _DECAY_TIER_MULTIPLIERS[tier]
    return out


class _DecayGatedWrapper:
    """``ComposeOp`` returned by :func:`decay_gated`."""

    def __init__(self, op: Any, monitor: DecayMonitor) -> None:
        self._op = op
        self._monitor = monitor

    def factor_weights(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        base: dict[str, float] = self._op.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not base or returns_panel is None:
            return base
        mult = compute_decay_multipliers(
            factor_panels, returns_panel, monitor=self._monitor
        )
        gated = {f: w * mult.get(f, 1.0) for f, w in base.items()}
        total_abs = sum(abs(v) for v in gated.values())
        if total_abs < 1e-12:
            return dict.fromkeys(gated, 0.0)
        return {f: v / total_abs for f, v in gated.items()}

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        weights = self.factor_weights(
            factor_panels, returns_panel, close_panel, meta, **kwargs
        )
        if not weights:
            return self._op(factor_panels, returns_panel, close_panel, meta, **kwargs)
        return _blend(
            factor_panels, close_panel, weights, getattr(meta, "standardize", "raw")
        )


def decay_gated(op: ComposeOp, monitor: DecayMonitor | None = None) -> ComposeOp:
    """Decorator (T9 §3.1④): gate each signal's blend weight by its decay
    tier via :class:`analysis_v2.strategies.risk.decay_monitor.DecayMonitor`
    (see :func:`compute_decay_multipliers` — reuses its retire/streak
    decision rather than reimplementing it).

    ``op`` must expose ``factor_weights(...)`` like :func:`cap_weights`
    requires — both new ops here and the ``cap_weights`` wrapper provide
    it, so it composes: ``decay_gated(cap_weights(corr_penalized_compose, 0.3))``.

    ``monitor`` defaults to a fresh ``DecayMonitor()`` (default
    certificate/state directories under ``data_cache/``); pass an explicit
    instance to point at real certificates or a custom ``DecayConfig``.
    """
    if not hasattr(op, "factor_weights"):
        msg = (
            "decay_gated 要求被包装的算子暴露 factor_weights(...)（"
            "corr_penalized / return_drawdown_ratio / cap_weights(...) 均已提供）；"
            f"{op!r} 不满足"
        )
        raise TypeError(msg)
    from analysis_v2.strategies.risk.decay_monitor import DecayMonitor as _DecayMonitor

    return _DecayGatedWrapper(op, monitor if monitor is not None else _DecayMonitor())


@register_compose("decay_gated")
class _DecayGatedRegistryEntry:
    """Registry entry so ``resolve_compose_op("decay_gated")`` works standalone.

    Defaults: wraps ``corr_penalized`` with a default ``DecayMonitor()``
    (no seeded baseline certificates -> every signal reads as "healthy",
    i.e. a no-op gate until real certificates are seeded). Override the
    wrapped op via kwarg ``base_op``. Prefer calling :func:`decay_gated`
    directly to pass a custom ``DecayMonitor`` pointed at real certificates.
    """

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        kwargs = dict(kwargs)
        base_name = kwargs.pop("base_op", "corr_penalized")
        base_op = _resolve_simple_op(base_name)
        wrapped = decay_gated(base_op)
        return wrapped(factor_panels, returns_panel, close_panel, meta, **kwargs)


decay_gated_compose = _DecayGatedRegistryEntry()


# ═══════════════════════════════════════════════════════════════════════════
# _ParamWrapper — handles "rolling_ic:Nd" string protocol at the registry layer
# ═══════════════════════════════════════════════════════════════════════════


class _ParamWrapper:
    """Wraps a ComposeOp to inject a parameterized ``weight_compose`` spec.

    When ``meta.weight_compose.op == "rolling_ic"`` and ``window`` is set,
    the spec is already passed through ``**kwargs``; this wrapper exists
    so that callers may construct the spec from a colon-separated string
    (``"rolling_ic:60d"``) without first parsing into a dataclass.
    """

    def __init__(self, op: ComposeOp, op_name: str, params: dict[str, Any]) -> None:
        self._op = op
        self._op_name = op_name
        self._params = params

    def __call__(
        self,
        factor_panels: dict[str, pd.DataFrame],
        returns_panel: pd.DataFrame | None,
        close_panel: pd.DataFrame,
        meta: Any,
        **kwargs: Any,
    ) -> pd.DataFrame:
        merged = {**self._params, **kwargs}
        return self._op(factor_panels, returns_panel, close_panel, meta, **merged)


def resolve_compose_op(name: str) -> ComposeOp:
    """Resolve a ComposeOp, parsing ``rolling_ic:Nd`` style names."""
    if ":" in name:
        base, params_str = name.split(":", 1)
        params_str = params_str.strip().rstrip("d").rstrip("D")
        try:
            window = int(params_str)
        except ValueError as e:
            raise ValueError(f"无法解析 compose 形参 {name!r}: {e}") from e
        base_op = _resolve_simple_op(base)
        return _ParamWrapper(base_op, base, {"window": window})
    return _resolve_simple_op(name)


def _resolve_simple_op(name: str) -> ComposeOp:
    """Look up a registered op without colon-separated params."""
    from analysis_v2.strategies._runtime.registry import get_compose_op

    return get_compose_op(name)
