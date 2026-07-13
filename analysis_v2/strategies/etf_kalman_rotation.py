"""ETF rotation + Kalman-filter smoothing strategy.

Reference: QuantsPlaybook ETF Kalman rotation.

Pipeline:
    1. For each ETF in a fixed 8-ETF universe, compute a momentum score:
       ``mom = close[-1] / close[-mom_window-1] - 1``.
    2. Smooth the per-ETF momentum time-series with a Kalman filter
       (pykalman.KalmanFilter) — output is the smoothed posterior mean at
       the last date, used as the "true" momentum signal.
    3. Select the top-N ETFs by smoothed momentum.
    4. Equal weight across the selected ETFs.
    5. Re-balance weekly (caller controls cadence through ``rebalance_freq``).

The Kalman filter is an OPTIONAL dependency. When ``pykalman`` is unavailable
(or the supplied momentum history is too short), the strategy transparently
falls back to the *raw* momentum score; this keeps the strategy usable in
environments without the package while preserving the same signal contract.

Strategy follows the BaseStrategy ABC contract:
    generate_signals(factor, **kwargs) -> pd.Series (0/1 indexed by symbol)
    get_weights(signals, **kwargs)    -> pd.Series (sums to <= 1.0)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from .registry import strategy_registry
from .base import BaseStrategy
from .registry import StrategyMetadata

logger = logging.getLogger(__name__)


# ── Default ETF universe (symbol -> display name) ──────────────────────
DEFAULT_ETF_UNIVERSE: dict[str, str] = {
    "510300.SH": "沪深300ETF",
    "510500.SH": "中证500ETF",
    "512100.SH": "中证1000ETF",
    "159915.SZ": "创业板ETF",
    "588000.SH": "科创50ETF",
    "512010.SH": "医药ETF",
    "510150.SH": "消费ETF",
    "516160.SH": "新能源ETF",
}


class ETFKalmanRotationStrategy(BaseStrategy):
    """ETF 动量 + 卡尔曼滤波平滑 — 周频轮动."""

    # ── Metadata ─────────────────────────────────────────────────────
    name = "etf_kalman_rotation"
    version = "1.0.0"
    author = "analysis_v2"
    description = "ETF 8池动量 + Kalman 平滑 — 取滤波后动量前 N (周频)"
    tags: list[str] = ["etf", "rotation", "momentum", "kalman", "smoothing"]
    required_config_keys: list[str] = []

    # ── Strategy config ───────────────────────────────────────────────
    mom_window: int = 20  # 20-day raw momentum
    top_n: int = 2  # top-N by smoothed momentum
    rebalance_freq: str = "W"

    # ── Kalman config ─────────────────────────────────────────────────
    # Markovian state space model:
    #   x_t = x_{t-1} + N(0, transition_cov)
    #   y_t = x_t     + N(0, observation_cov)
    # where y_t is observed momentum.
    kalman_min_history: int = 60  # need at least this many obs to invoke Kalman
    transition_covariance: float = 1e-4
    observation_covariance: float = 1e-2
    initial_state_mean: float = 0.0
    initial_state_covariance: float = 1.0

    default_universe: dict[str, str] = DEFAULT_ETF_UNIVERSE

    # ── Lifecycle ─────────────────────────────────────────────────────

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        for key, value in config.items():
            if hasattr(self, key):
                setattr(self, key, value)

    # ── Kalman smoothing ──────────────────────────────────────────────

    def _kalman_smooth(self, y_values: np.ndarray) -> float:
        """Apply Kalman smoothing on a 1-D momentum series; return final mean.

        Falls back to the last raw value when pykalman is unavailable or the
        series is too short.
        """
        if y_values is None or len(y_values) == 0:
            return float("nan")
        # Need at least one observation to do anything
        last = float(y_values[-1]) if not np.isnan(y_values[-1]) else float("nan")
        if len(y_values) < self.kalman_min_history:
            return last

        try:
            from pykalman import KalmanFilter  # optional dependency
        except ImportError:
            logger.debug(
                "pykalman not installed — falling back to raw momentum"
            )
            return last

        clean = np.asarray(y_values, dtype=float)
        if np.isnan(clean).any():
            # Replace NaNs with forward / backward fill — Kalman requires dense obs.
            s = pd.Series(clean)
            s = s.ffill().bfill().fillna(0.0)
            clean = s.to_numpy()

        try:
            kf = KalmanFilter(
                initial_state_mean=self.initial_state_mean,
                initial_state_covariance=self.initial_state_covariance,
                transition_matrices=np.array([[1.0]]),
                observation_matrices=np.array([[1.0]]),
                transition_covariance=np.array([[self.transition_covariance]]),
                observation_covariance=np.array([[self.observation_covariance]]),
                n_dim_state=1,
                n_dim_obs=1,
            )
            state_means, _ = kf.filter(clean)
            return float(state_means[-1, 0])
        except Exception:  # pragma: no cover — numerical edge cases
            logger.debug("Kalman filter failed — falling back to raw momentum")
            return last

    def _smooth_panel(self, mom_panel: pd.DataFrame) -> pd.Series:
        """Apply Kalman smoothing per symbol; return final smoothed mom."""
        if mom_panel is None or mom_panel.empty:
            return pd.Series(dtype=float)
        out: dict[str, float] = {}
        for sym in mom_panel.columns:
            s = mom_panel[sym].dropna()
            if s.empty:
                continue
            out[sym] = self._kalman_smooth(s.to_numpy(dtype=float))
        return pd.Series(out, dtype=float)

    # ── Helpers ────────────────────────────────────────────────────────

    def _topn_indices(self, mom_smooth: pd.Series) -> pd.Index:
        """Return the top-N symbols by smoothed momentum (deterministic tie-break)."""
        n = min(int(self.top_n), len(mom_smooth))
        if n <= 0:
            return pd.Index([])
        sorted_idx = mom_smooth.sort_values(ascending=False, kind="stable").index
        return pd.Index(sorted_idx[:n])

    # ── Signal generation ──────────────────────────────────────────────

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Per-rebalance-day 0/1 selection of top-N ETFs by Kalman-smoothed mom.

        kwargs:
            close   (pd.DataFrame)         : date × ETF close panel
            universe (pd.Index|None)       : override ETF universe (symbols)
            date    (str|None)             : rebalance day; default = latest
            mom_raw (pd.Series|None)       : pre-computed raw momentum (skip panel)
            mom_panel (pd.DataFrame|None)  : pre-computed trailing momentum panel
                                              (date × ETF); smoothed if supplied.

        Returns:
            pd.Series of 0/1 indexed by ETF symbol.
        """
        # Resolve universe from kwargs or fall back to default
        universe = kwargs.get("universe")
        symbols: list[str] = (
            list(universe) if universe is not None and len(universe) > 0
            else list(self.default_universe.keys())
        )

        # Path A: caller already supplied a (smoothed) trailing momentum panel
        mom_panel = kwargs.get("mom_panel")
        if isinstance(mom_panel, pd.DataFrame) and not mom_panel.empty:
            # Slice the last row aligned to the requested date
            date = kwargs.get("date")
            if date is not None:
                ts = pd.to_datetime(date, errors="coerce")
                if not pd.isna(ts):
                    sub = mom_panel.loc[mom_panel.index <= ts]
                    last_row = sub.iloc[-1] if not sub.empty else mom_panel.iloc[-1]
                else:
                    last_row = mom_panel.iloc[-1]
            else:
                last_row = mom_panel.iloc[-1]
            ranked = last_row.reindex(pd.Index(symbols)).dropna()
            top_idx = self._topn_indices(ranked)
            signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
            signals.loc[top_idx] = 1
            return signals

        # Path B: caller supplied a pre-computed smoothed mom Series
        mom_raw = kwargs.get("mom_raw")
        if isinstance(mom_raw, pd.Series) and not mom_raw.empty:
            ranked = mom_raw.reindex(pd.Index(symbols)).dropna()
            top_idx = self._topn_indices(ranked)
            signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
            signals.loc[top_idx] = 1
            return signals

        # Path C: compute raw momentum from close panel
        close = kwargs.get("close")
        if close is None or len(close) == 0:
            # No data — return zero-signal aligned to default universe
            if factor is not None and not factor.empty:
                idx = factor.index.union(pd.Index(symbols))
            else:
                idx = pd.Index(symbols)
            return pd.Series(0, index=idx, dtype=int)

        # Build trailing momentum panel restricted to universe
        try:
            sub = close.reindex(columns=pd.Index(symbols)).tail(
                self.mom_window + 1
            )
        except (KeyError, AttributeError):  # pragma: no cover
            sub = pd.DataFrame()
        if sub.empty or len(sub) < 2:
            return pd.Series(0, index=pd.Index(symbols), dtype=int)

        # Per-symbol raw momentum: last / first - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            raw_mom = (sub.iloc[-1] / sub.iloc[0] - 1.0).replace(
                [np.inf, -np.inf], np.nan
            )

        # To smooth with Kalman, we need per-symbol rolling momentum history.
        # Build a trailing momentum time series (date × symbol) for smoothing.
        mom_dates: pd.Index = sub.index
        if len(mom_dates) < self.mom_window:
            # Insufficient history — just rank by raw_mom
            ranked = raw_mom.dropna()
            top_idx = self._topn_indices(ranked)
            signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
            signals.loc[top_idx] = 1
            return signals

        # Build per-symbol rolling momentum series aligned to each rebalance date's
        # trailing window. For runtime efficiency, we compute one momentum value per
        # observed date in the panel using a fixed-window ratio and feed that into
        # Kalman smoothing.
        try:
            window = self.mom_window
            close_arr = sub.to_numpy(dtype=float)  # (T, N) — already tail(window+1)
            sym_cols = list(sub.columns)
            # Compute rolling momentum at each trailing index t (where t >= window)
            # by close[t] / close[t-window] - 1.
            mini_panel_rows: list[np.ndarray] = []
            mini_panel_dates: list[Any] = []
            for t in range(window, len(close_arr)):
                prev = close_arr[t - window]
                curr = close_arr[t]
                with np.errstate(divide="ignore", invalid="ignore"):
                    moms = np.where(prev != 0.0, curr / prev - 1.0, np.nan)
                mini_panel_rows.append(moms)
                mini_panel_dates.append(mom_dates[t])
            if not mini_panel_rows:
                # Not enough history — fall back to raw_mom
                ranked = raw_mom.dropna()
                top_idx = self._topn_indices(ranked)
                signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
                signals.loc[top_idx] = 1
                return signals
            mom_panel_ts = pd.DataFrame(
                mini_panel_rows,
                index=pd.Index(mini_panel_dates),
                columns=pd.Index(sym_cols),
            )
        except Exception:  # pragma: no cover
            ranked = raw_mom.dropna()
            top_idx = self._topn_indices(ranked)
            signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
            signals.loc[top_idx] = 1
            return signals

        # Smooth the per-symbol momentum time-series with Kalman
        smooth_final = self._smooth_panel(mom_panel_ts)

        # For symbols that were silent (no Kalman output), fall back to raw mom
        if raw_mom is not None and isinstance(raw_mom, pd.Series):
            for sym in pd.Index(symbols):
                if sym not in smooth_final.index or pd.isna(smooth_final.get(sym)):
                    smooth_final.loc[sym] = float(raw_mom.get(sym, np.nan))

        # Rank and select
        ranked = smooth_final.reindex(pd.Index(symbols)).dropna()
        top_idx = self._topn_indices(ranked)
        signals = pd.Series(0, index=pd.Index(symbols), dtype=int)
        signals.loc[top_idx] = 1
        return signals

    # ── Weighting ──────────────────────────────────────────────────────

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weight across selected ETFs; cash reserve supported."""
        cash_reserve = float(kwargs.get("cash_reserve", 0.0))
        selected = signals[signals > 0]
        weights = pd.Series(0.0, index=signals.index)
        if selected.empty:
            return weights
        deploy = max(0.0, 1.0 - cash_reserve)
        per = deploy / len(selected)
        weights[selected.index] = per
        return weights


# ── Auto-register with the global StrategyRegistry ────────────────────

strategy_registry.register(
    ETFKalmanRotationStrategy,
    name=ETFKalmanRotationStrategy.name,
    metadata=StrategyMetadata(
        name=ETFKalmanRotationStrategy.name,
        version=ETFKalmanRotationStrategy.version,
        strategy_class=(
            f"{ETFKalmanRotationStrategy.__module__}.{ETFKalmanRotationStrategy.__qualname__}"
        ),
        author=ETFKalmanRotationStrategy.author,
        description=ETFKalmanRotationStrategy.description,
        tags=list(ETFKalmanRotationStrategy.tags),
    ),
)


__all__ = ["DEFAULT_ETF_UNIVERSE", "ETFKalmanRotationStrategy"]
