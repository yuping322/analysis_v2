"""C7 — re-export from canonical analysis_v2.strategies.production.c7.

This module used to carry its own full copy of the C7 Regime Adaptive
Multi-Family Alpha engine (including an orphaned "v2/v4" variant that no
external caller ever imported — see git history). That fork meant every bug
fix had to be applied twice and inevitably drifted (e.g. the AlphaForge
softmax and reversal-direction fixes were only ever made in one of the two
copies). Maintained only for backward-compatible import paths; new code
should import from ``analysis_v2.strategies.production.c7`` directly.
"""

from __future__ import annotations

from analysis_v2.strategies.production.c7 import (  # noqa: F401
    ALPHA_FACTORS,
    ALPHA_FAMILIES,
    ALPHA_FAMILY_NAMES,
    C7_CONFIGS,
    C7_RegimeAdaptiveAlpha,
    REGIME_WEIGHT_PRIORS,
    build_adaptive_composite,
    build_adaptive_composite_alphaforge,
    build_adaptive_composite_from_panels,
    compute_alphaforge_weights,
    compute_efficiency_ratio,
    compute_index_regime_series,
    compute_regime_series,
    compute_reversal_from_close,
    detect_regime,
    detect_regime_transitions,
    estimate_trailing_ic,
)


def __getattr__(name):
    import importlib

    _mod = importlib.import_module("analysis_v2.strategies.production.c7")
    if hasattr(_mod, name):
        return getattr(_mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ALPHA_FACTORS",
    "ALPHA_FAMILIES",
    "ALPHA_FAMILY_NAMES",
    "C7_CONFIGS",
    "C7_RegimeAdaptiveAlpha",
    "REGIME_WEIGHT_PRIORS",
    "build_adaptive_composite",
    "build_adaptive_composite_alphaforge",
    "build_adaptive_composite_from_panels",
    "compute_alphaforge_weights",
    "compute_efficiency_ratio",
    "compute_index_regime_series",
    "compute_regime_series",
    "compute_reversal_from_close",
    "detect_regime",
    "detect_regime_transitions",
    "estimate_trailing_ic",
]
