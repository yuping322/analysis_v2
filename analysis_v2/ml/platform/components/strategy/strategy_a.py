"""Strategy A family — Defense/Growth multi-factor strategies.

Each strategy is a composite of rank-normalized factors with fixed weights.
Registered automatically via the metaclass so they appear in the strategy registry.

These are concrete *strategy instances* (mined/validated portfolios), not
scaffolding — they live in the ML platform layer and import the BaseStrategy
scaffolding from `analysis_v2.backtesting.strategies.base`.

Strategies:
  - S8_GrowthDefense:  yoy_eps_q (60%) + defense_profitability (40%)
  - S16_QualityGrowth: dim_quality (60%) + yoy_eps_q (40%)
  - S1_YoyOnly:        yoy_eps_q (100%)
  - S2_GrowthFlow:     yoy_eps_q (50%) + flow_net_mom_20 (50%)
  - S3_LiqOnly:        liquidity_amihud (100%)
  - S4_DefOnly:        defense_profitability (100%)
  - S5_DimOnly:        dim_quality (100%)
  - S6_FlowOnly:       flow_net_mom_20 (100%)
  - S12_StrategyA:     defense_profitability (40%) + dim_quality (30%)
                       + liquidity_amihud (15%) + flow_net_mom_20 (15%)
"""

from __future__ import annotations

import pandas as pd
import numpy as np

from analysis_v2.backtesting.factor_strategy import (
    FactorStrategyConfig,
    run_factor_strategy_backtest,
)
from analysis_v2.backtesting.strategies.base import BaseStrategy


def _build_composite(
    factor_panels: dict[str, pd.DataFrame], weights: dict[str, float]
) -> pd.DataFrame:
    """Build composite score from rank-normalized factors.

    Each factor is cross-sectionally ranked (percentile), centred at 0.5,
    then linearly combined with the given weights.
    """
    # Use the first factor's index/columns as reference
    ref = next(iter(factor_panels.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    for name, w in weights.items():
        fp = factor_panels[name]
        rk = fp.rank(axis=1, pct=True).clip(0.01, 0.99)
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    return comp


# ── Strategy definitions ─────────────────────────────────────

STRATEGY_A_CONFIGS: dict[str, dict] = {
    "S8_GrowthDefense": {
        "weights": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
        "description": "Growth + Defense: yoy_eps_q 60% + defense_profitability 40%",
        "tags": ["growth", "defense", "strategy-a"],
    },
    "S16_QualityGrowth": {
        "weights": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
        "description": "Quality + Growth: dim_quality 60% + yoy_eps_q 40%",
        "tags": ["quality", "growth", "strategy-a"],
    },
    "S1_YoyOnly": {
        "weights": {"yoy_eps_q": 1.0},
        "description": "Pure yoy_eps_q (growth)",
        "tags": ["growth", "strategy-a"],
    },
    "S2_GrowthFlow": {
        "weights": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
        "description": "Growth + Fund Flow: yoy_eps_q 50% + flow_net_mom_20 50%",
        "tags": ["growth", "flow", "strategy-a"],
    },
    "S3_LiqOnly": {
        "weights": {"liquidity_amihud": 1.0},
        "description": "Pure liquidity_amihud (illiquidity premium)",
        "tags": ["liquidity", "strategy-a"],
    },
    "S4_DefOnly": {
        "weights": {"defense_profitability": 1.0},
        "description": "Pure defense_profitability (price momentum defense)",
        "tags": ["defense", "strategy-a"],
    },
    "S5_DimOnly": {
        "weights": {"dim_quality": 1.0},
        "description": "Pure dim_quality (quality composite)",
        "tags": ["quality", "strategy-a"],
    },
    "S6_FlowOnly": {
        "weights": {"flow_net_mom_20": 1.0},
        "description": "Pure flow_net_mom_20 (fund flow momentum)",
        "tags": ["flow", "strategy-a"],
    },
    "S12_StrategyA": {
        "weights": {
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        },
        "description": "Strategy A official: defense 40% + quality 30% + liq 15% + flow 15%",
        "tags": ["strategy-a", "composite", "official"],
    },
}


class StrategyA_Base(BaseStrategy):
    """Base class for Strategy A family strategies.

    Subclasses override `weights` and `description`.
    """

    k: int = 30
    rebalance: str = "weekly"
    direction: str = "long"
    weights: dict[str, float] = {}
    required_config_keys: list[str] = ["weights"]

    def __init__(self, k: int = 30, rebalance: str = "weekly", direction: str = "long"):
        self.k = k
        self.rebalance = rebalance
        self.direction = direction
        self._factor_panels: dict[str, pd.DataFrame] = {}
        self._close: pd.DataFrame | None = None
        self._result = None

    def on_init(self, config: dict) -> None:
        super().on_init(config)
        if "symbols" not in config:
            return
        # Build factor panels from config
        self._factor_panels = config.get("factor_panels", {})
        self._close = config.get("close")
        self.k = config.get("k", self.k)
        self.rebalance = config.get("rebalance", self.rebalance)
        self.direction = config.get("direction", self.direction)

    def generate_signals(self, factor: pd.Series, **kwargs) -> pd.Series:
        """Generate signals from factor values (Top-k selection)."""
        top_k = self.k
        valid = factor.dropna()
        if len(valid) < 1:
            return pd.Series(0, index=factor.index)
        k = min(top_k, len(valid))
        selected = valid.nlargest(k).index
        signals = pd.Series(0, index=factor.index, dtype=float)
        signals[selected] = 1.0
        return signals

    def get_weights(self, signals: pd.Series, **kwargs) -> pd.Series:
        """Equal-weight selected signals."""
        selected = signals[signals > 0]
        if len(selected) == 0:
            return signals
        return signals / len(selected)

    def run(self):
        if not self._factor_panels or self._close is None:
            raise ValueError("factor_panels and close required in on_init config")
        comp = _build_composite(self._factor_panels, self.weights)
        cfg = FactorStrategyConfig(
            top_k=self.k,
            rebalance=self.rebalance,
            direction=self.direction,
        )
        start = self._config.get("start")
        end = self._config.get("end")
        c = self._close.loc[start:end] if start and end else self._close
        f = comp.loc[start:end] if start and end else comp
        self._result = run_factor_strategy_backtest(c, f, config=cfg)
        return self._result


def _make_strategy_class(name: str, weights: dict, desc: str, tags: list[str]):
    """Dynamically create a Strategy A subclass."""
    cls = type(
        name,
        (StrategyA_Base,),
        {
            "name": name,
            "weights": weights,
            "description": desc,
            "tags": tags,
            "__module__": __name__,
        },
    )
    return cls


# Dynamically create all strategy classes so they appear in the registry
for _sname, _sconf in STRATEGY_A_CONFIGS.items():
    _cls = _make_strategy_class(
        _sname,
        _sconf["weights"],
        _sconf["description"],
        _sconf["tags"],
    )
    globals()[_sname] = _cls

# Export list for use by other modules
STRATEGY_A_CLASSES: dict[str, type] = {n: globals()[n] for n in STRATEGY_A_CONFIGS}
STRATEGY_A_NAMES: list[str] = sorted(STRATEGY_A_CONFIGS.keys())

__all__ = [
    "STRATEGY_A_CONFIGS",
    "STRATEGY_A_CLASSES",
    "STRATEGY_A_NAMES",
    "StrategyA_Base",
    "_build_composite",
]
