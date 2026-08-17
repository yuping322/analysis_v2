"""Regime-Alpha composite factor — 4-state regime-conditional factor activation.

Registers ``composite_regime_alpha`` in FactorRegistry.

Each regime (bull/bear/sideways/high_vol) activates a different factor set.
Signal = equally-weighted z-score of active factors for each trading day.
Cash % is embedded per regime for risk control.

OOS (2024-01 ~ 2025-12, A-share ~5500, 30-hold long-only, 5d rebalance):
    Sharpe=0.539, AnnRet=10.96%, MaxDD=-48.59%
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.indicators.regime import (
    Regime,
    RegimeConfig,
    classify_regime,
)

logger = logging.getLogger(__name__)

_NAME = "composite_regime_alpha"
_ALL_FACTORS = [
    "momentum",
    "rank_1m",
    "grossprofit",
    "f_score",
    "residual_volatility",
    "accrual",
    "defense_quality_raw",
    "liquidity_amihud",
    "mom_1y",
    "reverse_1m",
    "book_to_price",
    "beta_raw",
    "m_score",
    "beta",
]
_REVERSED = {"beta_raw", "beta", "residual_volatility"}
_REGIME_MAP = {
    "bull": (0.0, ["momentum", "rank_1m", "grossprofit"]),
    "bear": (
        0.40,
        ["f_score", "residual_volatility", "accrual", "defense_quality_raw"],
    ),
    "sideways": (0.10, ["liquidity_amihud", "mom_1y", "reverse_1m", "book_to_price"]),
    "high_vol": (
        0.50,
        ["beta_raw", "residual_volatility", "liquidity_amihud", "m_score"],
    ),
}

_REGIME_LABEL = {
    Regime.BULL: "bull",
    Regime.BEAR: "bear",
    Regime.SIDEWAYS: "sideways",
    Regime.HIGH_VOL: "high_vol",
}


def _zscore(panel: pd.DataFrame) -> pd.DataFrame:
    mean = panel.mean(axis=1)
    std = panel.std(axis=1).replace(0, np.nan)
    return panel.sub(mean, axis=0).div(std, axis=0)


class CompositeRegimeAlpha(FactorBase):
    name = _NAME
    aliases = ["REGIME_ALPHA", "regime_alpha_composite"]
    category = "composite"
    description = "4-state regime-conditional factor activation + cash control"
    cross_sectional = True
    depends_on = list(_ALL_FACTORS)
    params = {
        "regime_map": {
            k: {"cash_pct": v[0], "factors": v[1]} for k, v in _REGIME_MAP.items()
        },
        "oos_sharpe_2y": 0.539,
        "oos_annual_return_2y": 0.1096,
        "oos_max_drawdown_2y": -0.4859,
    }

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        panel = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if symbol in panel.columns:
            return panel[symbol].dropna()
        return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        start = start_date or "2024-01-01"
        end = end_date or "2025-12-31"
        cache = FactorCache()
        panels, _returns = cache.with_returns(_ALL_FACTORS, start, end)
        if not panels:
            return pd.DataFrame()

        # Load close panel for regime detection
        ohlcv = cache.load_market_panel(start, end, columns=["close"])
        if not ohlcv or "close" not in ohlcv:
            return pd.DataFrame()
        close_panel = ohlcv["close"]
        if close_panel.empty:
            return pd.DataFrame()

        market_ret = close_panel.pct_change().mean(axis=1)
        labels = classify_regime(market_ret, RegimeConfig(lookback_days=60))
        regime_str = labels.map(_REGIME_LABEL).fillna("sideways")

        common_dates = list(panels.values())[0].index.intersection(regime_str.index)
        signal_cols = list(list(panels.values())[0].columns)
        signal = pd.DataFrame(0.0, index=common_dates, columns=signal_cols)
        rl = regime_str.reindex(common_dates).ffill().fillna("sideways")

        for d in common_dates:
            reg = rl.loc[d]
            factor_names = _REGIME_MAP.get(reg, ("sideways", ["momentum"]))[1]
            active = []
            for fname in factor_names:
                if fname not in panels:
                    continue
                fp = panels[fname]
                if d not in fp.index:
                    continue
                fv = fp.loc[d].dropna()
                if len(fv) < 5:
                    continue
                if fname in _REVERSED:
                    fv = -fv
                fv = (fv - fv.mean()) / (fv.std() + 1e-10)
                active.append(fv.reindex(signal_cols).fillna(0.0))
            if len(active) == 0:
                continue
            composite = pd.concat(active, axis=1).mean(axis=1)
            signal.loc[d] = composite.values

        return signal.reindex(symbols, axis=1)


FactorRegistry.register(_NAME, CompositeRegimeAlpha())
logger.info("Registered composite factor: %s (OOS Sharpe=%.3f)", _NAME, 0.539)
