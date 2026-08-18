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

Per I2 v2 明文承认: this module **fully forks** the fusion combiners in
``analysis_v2.ml.platform.components.fusion``. Drift detection lives in
``_fusion_adapter.py``. We do not import fusion classes into runtime.

Per the contract: ops are stateless, do not mutate inputs, and return
``DataFrame(date x symbol)`` of composite scores (NOT weights).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.strategies._runtime.registry import (
    ComposeOp,
    register_compose,
)
from analysis_v2.strategies._runtime.weight.standardize import (
    apply_standardize,
)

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
            raise ValueError(
                msg
            )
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
