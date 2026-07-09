"""Strategy #6: 多因子模板分位法 (Multi-Factor Quantile Screening).

Source: JoinQuant #42841 (乘风万里)
  Annualized ~65%.

Pipeline:
  Factor 1: net_profit_growth_rate, top 10% (descending — high growth)
  Factor 2: EBIT, top 40% (ascending — small EBIT preferred)
  Factor 3: roe_ttm, 100% pass-through (disabled)
  Final sort: circulating_market_cap ascending (small cap bias)
  Final filter: EPS > 0 (exclude loss-making)
  Weekly rebalance (Monday), equal-weight, hold top 10.

Core reusable piece: ``quantile_filter`` — generic factor quantile selector
that can be chained arbitrarily.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.strategies.base import BaseStrategy

# ═════════════════════════════════════════════════════════════════════════
# Pure Functions
# ═════════════════════════════════════════════════════════════════════════


def quantile_filter(
    factor_values: pd.Series,
    sort_ascending: bool,
    percentile: float,
) -> pd.Index:
    """Select stocks in the top ``percentile`` fraction after sorting.

    Parameters
    ----------
    factor_values : pd.Series
        Factor values indexed by stock identifier. NaN are dropped.
    sort_ascending : bool
        True → keep the smallest values. False → keep the largest values.
    percentile : float
        Fraction to keep, e.g. 0.1 = top 10%. Must be in (0, 1].

    Returns
    -------
    pd.Index
        Selected stock identifiers.

    Notes
    -----
    The kept count is ``int(percentile * len(input))`` — matching the
    JoinQuant convention where ``p * len(stock_list)`` uses the original
    input size (NOT the post-dropna size). This means NaN inputs reduce
    the effective pool proportionally.
    """
    n_input = len(factor_values)
    clean = factor_values.dropna()
    if clean.empty:
        return pd.Index([])

    sorted_vals = clean.sort_values(ascending=sort_ascending)
    n_keep = max(1, int(percentile * n_input))
    return sorted_vals.index[:n_keep]


def quantile_chain(
    data_dict: dict[str, pd.Series],
    filters: list[tuple[str, bool, float]],
) -> pd.Index:
    """Apply a chain of quantile filters sequentially.

    Each filter narrows the candidate pool before the next is evaluated.
    This matches the JoinQuant pattern:
        factor1 → filter → factor2 → filter → factor3 → filter

    Parameters
    ----------
    data_dict : dict[str, pd.Series]
        Mapping from factor name → its Series (indexed by stock identifier).
    filters : list of (factor_name, sort_ascending, percentile)
        Each tuple describes one quantile filter step.

    Returns
    -------
    pd.Index
        Stock identifiers surviving the full chain.
    """
    candidates: pd.Index | None = None

    for factor_name, sort_asc, pct in filters:
        series = data_dict.get(factor_name)
        if series is None:
            return pd.Index([])

        if candidates is not None:
            series = series.reindex(candidates).dropna()

        selected = quantile_filter(series, sort_asc, pct)
        if selected.empty:
            return pd.Index([])
        candidates = selected

    return candidates


def multifactor_quantile_screen(
    net_profit_growth: pd.Series,
    ebit: pd.Series,
    roe_ttm: pd.Series | None = None,
    cir_market_cap: pd.Series | None = None,
    eps: pd.Series | None = None,
    growth_pct: float = 0.10,
    ebit_pct: float = 0.40,
    max_positions: int = 10,
) -> pd.Index:
    """Full multifactor quantile screening pipeline.

    1. net_profit_growth_rate, top ``growth_pct`` (descending)
    2. EBIT, top ``ebit_pct`` (ascending — smaller is better)
    3. roe_ttm (pass-through, no filter — kept for consistency)
    4. Sort by circulating_market_cap ascending (small cap)
    5. EPS > 0

    Returns top ``max_positions`` after sorting.
    """
    factors = {
        "net_profit_growth": net_profit_growth,
        "ebit": ebit,
    }
    filters: list[tuple[str, bool, float]] = [
        ("net_profit_growth", False, growth_pct),
        ("ebit", True, ebit_pct),
    ]

    selected = quantile_chain(factors, filters)
    if selected.empty:
        return pd.Index([])

    # Post-filter: small cap sort + EPS > 0
    df = pd.DataFrame(index=selected)
    if cir_market_cap is not None:
        df["mcap"] = cir_market_cap.reindex(selected)
    else:
        return selected[:max_positions]

    if eps is not None:
        df["eps"] = eps.reindex(selected)
        df = df[df["eps"] > 0]

    df = df.dropna(subset=["mcap"])
    df = df.sort_values("mcap", ascending=True)

    return df.index[:max_positions]


# ═════════════════════════════════════════════════════════════════════════
# BaseStrategy subclass
# ═════════════════════════════════════════════════════════════════════════


class Strat06_MultiFactor_Quantile(BaseStrategy):
    """多因子模板分位法 (Multi-Factor Quantile Screening).

    Strategy #6 migrated from JoinQuant.

    Chained quantile filters:
      1. net_profit_growth_rate top 10% (high growth)
      2. EBIT top 40% (ascending — small EBIT preferred)
      3. roe_ttm pass-through (disabled)
      4. Sort by circulating_market_cap ascending (small cap tilt)
      5. EPS > 0

    Tags: multi-factor, quantile, screening
    """

    name: str = "Strat06_MultiFactor_Quantile"
    version: str = "1.0.0"
    author: str = "JQ/乘风万里 → analysis_v2"
    description: str = (
        "多因子模板分位法: 净利润增长率前10% → EBIT前40% → "
        "小市值排序 → EPS>0 → 等权周频调仓"
    )
    tags: list[str] = ["multi-factor", "quantile", "screening"]

    required_config_keys: list[str] = [
        "growth_pct",
        "ebit_pct",
        "max_positions",
    ]

    def __init__(
        self,
        growth_pct: float = 0.10,
        ebit_pct: float = 0.40,
        max_positions: int = 10,
    ):
        self.growth_pct = growth_pct
        self.ebit_pct = ebit_pct
        self.max_positions = max_positions
        self._config: dict[str, Any] = {}

    def on_init(self, config: dict) -> None:
        self._config = config
        for key in self.required_config_keys:
            if key in config:
                setattr(self, key, config[key])

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate signals from quantile chain.

        Requires kwargs:
          net_profit_growth, ebit: pd.Series — required
          roe_ttm, cir_market_cap, eps: pd.Series — optional but recommended

        Returns pd.Series with 1=selected, 0=not.
        """
        npg = kwargs.get("net_profit_growth")
        ebit = kwargs.get("ebit")

        if npg is None or ebit is None:
            idx = factor.index if hasattr(factor, "index") else pd.Index([])
            return pd.Series(0, index=idx, dtype=int)

        selected = multifactor_quantile_screen(
            net_profit_growth=npg,
            ebit=ebit,
            roe_ttm=kwargs.get("roe_ttm"),
            cir_market_cap=kwargs.get("cir_market_cap"),
            eps=kwargs.get("eps"),
            growth_pct=self.growth_pct,
            ebit_pct=self.ebit_pct,
            max_positions=self.max_positions,
        )

        idx = factor.index if hasattr(factor, "index") else selected
        return pd.Series(
            {ix: 1 if ix in selected else 0 for ix in idx},
        )

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight all selected stocks."""
        selected = signals[signals > 0]
        if selected.empty:
            return pd.Series(0.0, index=signals.index)
        w = 1.0 / len(selected)
        weights = pd.Series(0.0, index=signals.index)
        weights[selected.index] = w
        return weights

    def to_config(self) -> dict:
        cfg = super().to_config()
        cfg.update(
            {
                "growth_pct": self.growth_pct,
                "ebit_pct": self.ebit_pct,
                "max_positions": self.max_positions,
            }
        )
        return cfg


__all__ = [
    "Strat06_MultiFactor_Quantile",
    "multifactor_quantile_screen",
    "quantile_chain",
    "quantile_filter",
]
