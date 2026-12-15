"""Pre-built strategy templates."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd

from analysis_v2.core.types import BacktestResult

from .base import BaseStrategy


class EqualWeightStrategy(BaseStrategy):
    """Equal-weight all selected stocks."""

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select all stocks with positive factor value."""
        threshold = kwargs.get("threshold", 0.0)
        return (factor > threshold).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights


class MarketCapWeightStrategy(BaseStrategy):
    """Weight by market capitalization."""

    def __init__(self, market_caps: pd.Series | None = None):
        self.market_caps = market_caps

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select all stocks with positive factor value."""
        threshold = kwargs.get("threshold", 0.0)
        return (factor > threshold).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Market cap weights among selected stocks."""
        caps = kwargs.get("market_caps", self.market_caps)
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        if caps is not None:
            common = selected.index.intersection(caps.index)
            if not common.empty:
                selected_caps = caps[common].abs()
                total = selected_caps.sum()
                if total > 0:
                    weights = pd.Series(0.0, index=signals.index)
                    weights[common] = selected_caps / total
                    return weights
        # Fallback to equal weight
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights


class MomentumStrategy(BaseStrategy):
    """Select top-N stocks by momentum factor."""

    def __init__(self, top_n: int = 5):
        self.top_n = top_n

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select top N stocks by factor value."""
        top_n = kwargs.get("top_n", self.top_n)
        sorted_idx = factor.sort_values(ascending=False).index
        selected = set(sorted_idx[:top_n])
        return pd.Series({idx: 1 if idx in selected else 0 for idx in factor.index})

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        return EqualWeightStrategy().get_weights(signals, **kwargs)


class MeanReversionStrategy(BaseStrategy):
    """Select bottom-N stocks by deviation factor (mean reversion)."""

    def __init__(self, bottom_n: int = 5):
        self.bottom_n = bottom_n

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Select bottom N stocks by factor value."""
        bottom_n = kwargs.get("bottom_n", self.bottom_n)
        sorted_idx = factor.sort_values(ascending=True).index
        selected = set(sorted_idx[:bottom_n])
        return pd.Series({idx: 1 if idx in selected else 0 for idx in factor.index})

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal weights among selected stocks."""
        return EqualWeightStrategy().get_weights(signals, **kwargs)


# ======================================================================
# New template strategies
# ======================================================================


class RegimeAwareStrategy(BaseStrategy):
    """Adapts a base strategy to the current market regime.

    The ``regime_func`` is called each period and is expected to return
    ``"bull"``, ``"bear"``, or ``"range"``.  Per-regime keyword
    dictionaries are merged into **kwargs at signal / weight time so
    that parameters such as lookback windows can be adjusted
    dynamically.
    """

    def __init__(
        self,
        base_strategy: BaseStrategy,
        regime_func: Callable[[pd.DataFrame], str],
        bull_params: dict | None = None,
        bear_params: dict | None = None,
        range_params: dict | None = None,
    ):
        self.base_strategy = base_strategy
        self.regime_func = regime_func
        self.bull_params = bull_params or {}
        self.bear_params = bear_params or {}
        self.range_params = range_params or {}
        self._current_regime: str = "range"

    def on_data(self, data: pd.DataFrame, date: str) -> None:
        regime = self.regime_func(data)
        self._current_regime = regime

    def _get_current_params(self) -> dict:
        if self._current_regime == "bull":
            return self.bull_params
        if self._current_regime == "bear":
            return self.bear_params
        return self.range_params

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        params = {**kwargs, **self._get_current_params()}
        return self.base_strategy.generate_signals(factor, **params)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        params = {**kwargs, **self._get_current_params()}
        return self.base_strategy.get_weights(signals, **params)


class MultiFactorLayeredStrategy(BaseStrategy):
    """Composite signal with risk-factor overlay.

    A weighted average of ``signal_factors`` produces the base long
    signal, which is then multiplied by a risk overlay derived from
    ``risk_factors``.  When the average risk score exceeds
    ``risk_threshold`` the position is reduced or eliminated.
    """

    def __init__(
        self,
        signal_factors: list[str],
        risk_factors: list[str],
        signal_weights: list[float] | None = None,
        risk_threshold: float = 0.5,
    ):
        self.signal_factors = signal_factors
        self.risk_factors = risk_factors
        n = len(signal_factors)
        self.signal_weights = (
            signal_weights if signal_weights is not None else [1.0 / n] * n
        )
        self.risk_threshold = risk_threshold

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        factors_df = kwargs.get("factors_df")
        if factors_df is not None:
            composite = sum(
                factors_df[col] * w
                for col, w in zip(self.signal_factors, self.signal_weights, strict=False)
            )
            risk = factors_df[self.risk_factors].mean(axis=1)
            overlay = (risk <= self.risk_threshold).astype(int)
            return (composite > 0).astype(int) * overlay
        return (factor > 0).astype(int)

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = 1.0 / len(selected)
        return weights


class TopKRankStrategy(BaseStrategy):
    """Select top-K stocks by factor score.

    Supports three weight schemes:

    * ``"equal"`` — all selected stocks get the same weight
    * ``"factor-weighted"`` — weight proportional to factor magnitude
    * ``"volatility-weighted"`` — weight inversely proportional to vol
    """

    def __init__(
        self,
        k: int = 30,
        min_score: float = 0.0,
        weight_scheme: str = "equal",
    ):
        self.k = k
        self.min_score = min_score
        self.weight_scheme = weight_scheme

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        k = kwargs.get("k", self.k)
        min_score = kwargs.get("min_score", self.min_score)
        sorted_idx = factor.sort_values(ascending=False).index
        selected = set(sorted_idx[:k])
        return pd.Series(
            {
                idx: 1 if idx in selected and factor[idx] >= min_score else 0
                for idx in factor.index
            }
        )

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        scheme = kwargs.get("weight_scheme", self.weight_scheme)
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)

        if scheme == "factor-weighted":
            factor = kwargs.get("factor")
            if factor is not None:
                vals = factor[selected.index].abs()
                total = vals.sum()
                if total > 0:
                    weights = pd.Series(0.0, index=signals.index)
                    weights[selected.index] = vals / total
                    return weights

        if scheme == "volatility-weighted":
            vols = kwargs.get("volatilities")
            if vols is not None:
                inv_vol = 1.0 / vols[selected.index].abs().clip(lower=1e-10)
                total = inv_vol.sum()
                if total > 0:
                    weights = pd.Series(0.0, index=signals.index)
                    weights[selected.index] = inv_vol / total
                    return weights

        # Default: equal weight
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = 1.0 / len(selected)
        return weights


class SignalTimingStrategy(BaseStrategy):
    """Only take positions when both the signal factor *and* a timing
    factor are aligned.

    For example, use momentum as the primary signal and volatility as
    the timing gate — avoiding entries during high-volatility regimes.
    """

    def __init__(
        self,
        signal_factor: str,
        timing_factor: str,
        timing_threshold: float = 0.0,
    ):
        self.signal_factor = signal_factor
        self.timing_factor = timing_factor
        self.timing_threshold = timing_threshold

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        signal = (factor > 0).astype(int)
        timing = kwargs.get("timing")
        if timing is not None:
            timing_ok = (timing > self.timing_threshold).astype(int)
            signal = signal * timing_ok
        return signal

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = 1.0 / len(selected)
        return weights


class RegimeTimingStrategy(BaseStrategy):
    """Market timing strategy using premium rate regimes on CSI 500.

    Reads pre-computed premium+regime data cached by a data pipeline
    and runs a regime-based market timing backtest:

    - **High regime** → 100% invested in CSI 500
    - **Mid regime** → 50% invested
    - **Low regime** → 0% invested (cash)

    Trading costs (commission 3bp + stamp tax 10bp on sell) are applied
    on regime transitions.

    Data source
    -----------
    The premium+regime parquet is created by running:
      ``python data_cache/temp/research/.../experiment_final.py``

    It is cached at ``data_cache/market_data/daily/premium/premium_regime.parquet``.
    """

    name = "RegimeTimingStrategy"
    version = "1.0.0"
    description = "Premium rate regime market timing on CSI 500"
    tags = ["market-timing", "regime", "sentiment-cycle"]

    def __init__(self, cache_path: str | None = None):
        self.cache_path = cache_path
        self._config: dict = {}

    def on_init(self, config: dict) -> None:
        self._config = config
        if not self.cache_path:
            base = Path(__file__).resolve().parent.parent.parent.parent
            self.cache_path = str(
                __import__("analysis_v2.core.config", fromlist=["MARKET_DATA_DIR"]).MARKET_DATA_DIR / "daily" / "premium" / "premium_regime.parquet"
            )

    def run(self) -> dict | BacktestResult:
        from analysis_v2.backtesting.regime_timing import run_regime_backtest

        start = self._config.get("start", None)
        end = self._config.get("end", None)
        result = run_regime_backtest(self.cache_path, start_date=start, end_date=end)
        if result is None:
            return {
                "error": "No premium regime data available. "
                "Run experiment_final.py to generate cached data."
            }
        return result
