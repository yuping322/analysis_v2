"""ETF rotation + RSRS timing strategy.

Rotation across a fixed 8-ETF universe:
    沪深300ETF, 中证500ETF, 中证1000ETF, 创业板ETF, 科创50ETF,
    医药ETF, 消费ETF, 新能源ETF

Pipeline:
    1. Compute 20-day momentum per ETF (close[-1]/close[-21] - 1).
    2. Pick the top-2 by momentum as candidates.
    3. Use an RSRS (Resistance Support Relative Strength) timing signal to
       scale exposure:
           rsrs > 0    -> full position (1.0)
           rsrs < 0    -> half position (0.5)
           rsrs < -1   -> all cash    (0.0)
    4. Equal weight across the selected top-N ETFs.
    5. Re-balance weekly (caller controls cadence; default M-W).

Strategy follows the BaseStrategy ABC contract:
    generate_signals(factor, **kwargs) -> pd.Series (0/1 indexed by symbol)
    get_weights(signals, **kwargs)    -> pd.Series (sums to <= 1.0)

The RSRS computation, when not supplied by the caller via ``kwargs['rsrs']``,
falls back to a deterministic OLS fit of ``high`` against ``low`` over the
last ``rsrs_window`` bars (default 18). The pykalman / statsmodels dependencies
are optional — callers that already have RSRS values should pass them in via
``kwargs['rsrs']`` (per-symbol pd.Series or scalar).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import BaseStrategy
from .etf_common import DEFAULT_ETF_UNIVERSE, top_n_symbols, trailing_momentum
from .registry import StrategyMetadata, strategy_registry

logger = logging.getLogger(__name__)


class ETFRotationRSRSStrategy(BaseStrategy):
    """ETF 动量轮动 + RSRS 择时 — 周频调仓."""

    # ── Metadata ─────────────────────────────────────────────────────
    name = "etf_rotation_rsrs"
    version = "1.0.0"
    author = "analysis_v2"
    description = "ETF 8池动量前2 + RSRS 择时仓位 (周频)"
    tags: list[str] = ["etf", "rotation", "momentum", "rsrs", "timing"]
    required_config_keys: list[str] = []

    # ── Strategy config ───────────────────────────────────────────────
    mom_window: int = 20  # 20-day momentum
    top_n: int = 2  # top-2 ETFs by 20-day momentum
    rebalance_freq: str = "W"  # weekly

    # ── RSRS thresholds (scale = high vs low regression slope z-score) ──
    rsrs_window: int = 18  # rolling OLS window for high vs low
    rsrs_full: float = 0.0  # >= 0  -> full position
    rsrs_half: float = -0.5  # < 0 (but >= -1) -> half position
    rsrs_zero_line: float = -1.0  # < -1 -> cash
    default_universe: dict[str, str] = DEFAULT_ETF_UNIVERSE

    # ── Fallback weighting / position caps ───────────────────────────
    full_position_weight: float = 1.0
    half_position_weight: float = 0.5
    zero_position_weight: float = 0.0

    # ── Lifecycle ─────────────────────────────────────────────────────

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    # ── Helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _untie_index(mom: pd.Series) -> pd.Series:
        """Deterministic tiebreaker: stable sort keeps earlier symbol."""
        return pd.Series(
            np.argsort(-mom.values, kind="stable"),
            index=mom.index,
            dtype=int,
        )

    def _topn_indices(self, mom: pd.Series) -> pd.Index:
        """Return the top-N symbols by momentum (deterministic tie-break)."""
        return top_n_symbols(mom, self.top_n)

    @staticmethod
    def _rsrs_from_panel(
        high: pd.DataFrame,
        low: pd.DataFrame,
        window: int,
    ) -> pd.Series:
        """Compute per-ETF RSRS slope (high vs low) over the last ``window`` bars.

        Delegates to the shared panel primitive in ``signals.rsrs``.
        """
        from analysis_v2.signals.rsrs import compute_rsrs_slopes

        return compute_rsrs_slopes(high, low, window)

    def _resolve_rsrs(
        self,
        rsrs_supplied: object,
        high: pd.DataFrame | None,
        low: pd.DataFrame | None,
    ) -> pd.Series:
        """Use caller-provided RSRS if available; else compute from high/low."""
        if isinstance(rsrs_supplied, pd.Series):
            return rsrs_supplied
        if isinstance(rsrs_supplied, dict):
            return pd.Series(rsrs_supplied, dtype=float)
        if high is not None and low is not None:
            return self._rsrs_from_panel(high, low, self.rsrs_window)
        return pd.Series(dtype=float)

    @staticmethod
    def _scale_factor_for(rsrs_value: float) -> float:
        """Map a scalar RSRS value to a position scale in [0, 1]."""
        if pd.isna(rsrs_value):
            return 0.0
        if rsrs_value >= 0.0:
            return 1.0
        if rsrs_value <= -1.0:
            return 0.0
        # Linear interpolation between 0 (at rsrs=-1) and 1 (at rsrs=0)
        return float(rsrs_value + 1.0)

    # ── Signal generation ──────────────────────────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Per-rebalance-day 0/1 selection of top-N ETFs by 20-day momentum.

        kwargs:
            close  (pd.DataFrame)       : date × ETF close panel
            high   (pd.DataFrame|None)   : date × ETF high panel (RSRS fallback)
            low    (pd.DataFrame|None)   : date × ETF low panel (RSRS fallback)
            rsrs   (pd.Series|float|None): externally computed RSRS timing signal
            universe (pd.Index|None)     : override ETF universe (symbols)
            date   (str|None)            : rebalance day; ``factor`` index used if absent

        Returns:
            pd.Series of 0/1 indexed by ETF symbol.
        """
        close = kwargs.get("close")
        rsrs_input = kwargs.get("rsrs")

        # Resolve universe from kwargs or fall back to default
        universe = kwargs.get("universe")
        if universe is not None and len(universe) > 0:
            symbols = list(universe)
        else:
            symbols = list(self.default_universe.keys())

        # No close panel → return zero-signal aligned to the supplied index
        if close is None or len(close) == 0:
            idx = pd.Index(symbols)
            if factor is not None and not factor.empty:
                idx = factor.index.union(idx)
            return pd.Series(0, index=idx, dtype=int)

        # Compute 20-day momentum over the universe (shared primitive)
        mom = trailing_momentum(close, self.mom_window, symbols)
        if mom.empty:
            mom = pd.Series(np.nan, index=pd.Index(symbols), dtype=float)

        # Drop NaNs (insufficient history) before ranking
        mom_clean = mom.dropna()

        # Compute the scale factor (0..1) from RSRS
        rsrs_series: pd.Series
        if isinstance(rsrs_input, (int, float)) and not isinstance(rsrs_input, bool):
            scalar_w: float = self._scale_factor_for(float(rsrs_input))
            rsrs_series = pd.Series(
                scalar_w, index=mom_clean.index, dtype=float
            )
        else:
            rsrs_series = self._resolve_rsrs(
                rsrs_input,
                kwargs.get("high"),
                kwargs.get("low"),
            )

        # Pick top-N by momentum
        top_idx = self._topn_indices(mom_clean)

        signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
        if len(top_idx) == 0:
            return signals
        # Preserve only symbols that the RSRS gate allows (> 0 position scale).
        # If RSRS series is empty or NaN, treat gate as fully open (1.0).
        for sym in top_idx:
            sv = (
                rsrs_series.get(sym, np.nan)
                if isinstance(rsrs_series, pd.Series)
                else np.nan
            )
            if pd.isna(sv):
                # No timing info — keep selected
                signals.loc[sym] = 1
                continue
            if sv > 0.0:
                signals.loc[sym] = 1
            elif sv > -1.0:
                # Half-position is still "selected" — weight() scales exposure
                signals.loc[sym] = 1
            # sv <= -1.0 -> do not select (cash for that leg)
        return signals

    # ── Weighting ──────────────────────────────────────────────────────

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weight across selected ETFs, scaled by overall RSRS gate.

        The overall portfolio scale is taken from the *minimum* non-NaN RSRS
        value across selected symbols (defensive — weakest signal gates the
        book). When RSRS is not provided via kwargs, scale defaults to 1.0.
        """
        selected = signals[signals > 0]
        weights = pd.Series(0.0, index=signals.index)
        if selected.empty:
            return weights

        rsrs_input = kwargs.get("rsrs")
        rsrs_series: pd.Series
        if isinstance(rsrs_input, pd.Series):
            rsrs_series = rsrs_input
        elif isinstance(rsrs_input, dict):
            rsrs_series = pd.Series(rsrs_input, dtype=float)
        else:
            rsrs_series = pd.Series(dtype=float)

        # Per-symbol scale
        per_sym_scale: pd.Series = pd.Series(
            np.nan, index=selected.index, dtype=float
        )
        for sym in selected.index:
            if isinstance(rsrs_series, pd.Series) and sym in rsrs_series.index:
                per_sym_scale.loc[sym] = self._scale_factor_for(
                    float(rsrs_series.loc[sym])
                )
            else:
                per_sym_scale.loc[sym] = 1.0

        # Defensive aggregate: use min scale across selected positions
        valid_scales = per_sym_scale.dropna()
        aggregate_scale = float(valid_scales.min()) if not valid_scales.empty else 1.0
        aggregate_scale = max(0.0, min(1.0, aggregate_scale))

        n = len(selected)
        if n == 0:
            return weights
        per = aggregate_scale / n
        weights[selected.index] = per
        return weights


# ── Auto-register with the global StrategyRegistry ────────────────────

strategy_registry.register(
    ETFRotationRSRSStrategy,
    name=ETFRotationRSRSStrategy.name,
    metadata=StrategyMetadata(
        name=ETFRotationRSRSStrategy.name,
        version=ETFRotationRSRSStrategy.version,
        strategy_class=(
            f"{ETFRotationRSRSStrategy.__module__}.{ETFRotationRSRSStrategy.__qualname__}"
        ),
        author=ETFRotationRSRSStrategy.author,
        description=ETFRotationRSRSStrategy.description,
        tags=list(ETFRotationRSRSStrategy.tags),
    ),
)


__all__ = ["DEFAULT_ETF_UNIVERSE", "ETFRotationRSRSStrategy"]
