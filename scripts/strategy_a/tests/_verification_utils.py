"""
Verification utility functions — standalone backtest engine and factor helpers.

Self-contained: no analysis_v2 imports, reads only from factors_cache/.
Used by test_comprehensive_verification.py after the original backtest.py
and daily_picks.py were superseded by the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_DIR = Path(__file__).resolve().parent.parent / "factors_cache"


def load_factors():
    """Load factors and close from cache."""
    close = pd.read_parquet(FACTOR_DIR / "close.parquet").sort_index()
    factors = {
        "yoy_eps_q": pd.read_parquet(FACTOR_DIR / "yoy_eps_q.parquet").sort_index(),
        "defense_profitability": pd.read_parquet(
            FACTOR_DIR / "defense_profitability.parquet"
        ).sort_index(),
        "dim_quality": pd.read_parquet(FACTOR_DIR / "dim_quality.parquet").sort_index(),
        "liquidity_amihud": pd.read_parquet(
            FACTOR_DIR / "liquidity_amihud.parquet"
        ).sort_index(),
        "flow_net_mom_20": pd.read_parquet(
            FACTOR_DIR / "flow_net_mom_20.parquet"
        ).sort_index(),
    }
    return close, factors


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank clipped to [0.01, 0.99]."""
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
    "S12_StrategyA": {
        "defense_profitability": 0.4,
        "dim_quality": 0.3,
        "liquidity_amihud": 0.15,
        "flow_net_mom_20": 0.15,
    },
}
STRATEGY_NAMES = sorted(STRATEGIES.keys())


@dataclass
class BTResult:
    """Simplified backtest result dataclass."""

    total_return: float = 0.0
    annual_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    calmar_ratio: float = 0.0
    win_rate: float = 0.0
    total_trades: int = 0
    n_days: int = 0
    total_cost: float = 0.0
    daily_series: list = field(default_factory=list)


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
    cost_bp: float = 0.8,
) -> BTResult:
    """Simplified long-only backtest with T+1 lag and cost."""
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return BTResult()

    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)

    w = w.shift(1).fillna(0.0)
    idx_series = pd.Series(w.index, index=w.index)
    if rebalance == "weekly":
        mask = pd.Series(w.index.weekday == 4, index=w.index)
        if not mask.any():
            week = idx_series.dt.isocalendar().week
            mask = pd.Series(week.ne(week.shift(-1)).to_numpy(), index=w.index)
        w = w.where(mask, np.nan, axis=0)
        w = w.ffill().fillna(0.0)
    elif rebalance == "monthly":
        month = idx_series.dt.to_period("M")
        mask = pd.Series(month.ne(month.shift(-1)).to_numpy(), index=w.index)
        w = w.where(mask, np.nan, axis=0)
        w = w.ffill().fillna(0.0)

    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    to = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    cost = to * cost_bp * 0.0001
    net = gross - cost
    eq = (1.0 + net).cumprod()
    tr = float(eq.iloc[-1]) - 1.0 if len(eq) > 0 else 0.0
    days = len(net)
    ar = (1.0 + tr) ** (252.0 / max(days, 1)) - 1.0 if days > 0 else 0.0
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min()) if len(eq) > 0 else 0.0
    cr = ar / abs(mdd) if mdd < 0 else 0.0
    wr = float((net > 0).mean()) if len(net) > 0 else 0.0
    total_cost = float(cost.sum())
    return BTResult(
        total_return=tr,
        annual_return=ar,
        sharpe_ratio=sr,
        max_drawdown=mdd,
        calmar_ratio=cr,
        win_rate=wr,
        total_trades=len(w.index),
        n_days=days,
        total_cost=total_cost,
        daily_series=net.tolist(),
    )


def build_composite(
    factors: dict[str, pd.DataFrame], weights: dict[str, float], close: pd.DataFrame
) -> pd.DataFrame:
    """Build weighted composite score from factors.

    Ranks within close universe to avoid look-ahead from larger factor panels.
    """
    comp = pd.DataFrame(0.5, index=close.index, columns=close.columns)
    for name, w in weights.items():
        f = factors[name].reindex(index=close.index, columns=close.columns)
        rk = safe_rank(f.fillna(f.mean()))
        comp += (rk - 0.5) * w
    return comp
