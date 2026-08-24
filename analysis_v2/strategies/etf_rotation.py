"""ETF Rotation + Beta+Alpha strategy — strategy definitions for platform integration.

Architecture (research/etf_to_stock_beta_alpha/ v19 conclusion):
  Beta Layer:  ETF rotation (vol=0.50 trnd=0.50, 20d window, top-3, monthly rebalance)
               OOS Sharpe 1.14, MaxDD -10.46%
  Bridge:      ETF → Industry via ETF2IND mapping → Stock selection in HS300 PIT
  Alpha Layer: Pure VPT(20d) factor, top-5 per industry / top-20 from broad ETFs
               OOS Sharpe 1.82, AnnRet 42.79%, MaxDD -18.03%
  Combined:    Beta picks sectors → Alpha picks stocks within chosen sectors

Strategy definitions for backtest/evaluation integration:
  - "ETFRotation_Beta"       — Pure ETF rotation (no stock selection)
  - "ETFRotation_BetaAlpha"  — Full Beta+Alpha strategy
  - "ETFRotation_AlphaOnly"  — Alpha layer only (individual stock VPT20)
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta

ETF_ROTATION_STRATEGIES: dict[str, StrategyMeta] = {}


def _register(meta: StrategyMeta) -> None:
    ETF_ROTATION_STRATEGIES[meta.name] = meta


_register(
    StrategyMeta(
        name="ETFRotation_Beta",
        display="ETF 轮动 (Beta层)",
        group="etf_rotation",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"etf_vol_trnd_score": 1.0},
        description=(
            "Pure ETF rotation using vol(50%) + trend-R²(50%) composite score. "
            "Top-3 ETFs selected monthly from the 27-ETF core pool. "
            "OOS Sharpe 1.14, AnnRet 8.73%, MaxDD -10.46% (2020-09 to 2026-06).\n"
            "Source: research/etf_to_stock_beta_alpha/ v19 conclusion."
        ),
        factors_needed=["etf_vol_trnd_score"],
        holding_periods=["20d"],
    )
)

_register(
    StrategyMeta(
        name="ETFRotation_BetaAlpha",
        display="ETF轮动+个股Alpha",
        group="etf_rotation",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"vpt_windowed_20": 1.0},
        description=(
            "Full two-layer strategy: ETF rotation (vol+trnd) selects sectors, "
            "then VPT(20d) picks stocks within selected sectors from HS300 PIT pool. "
            "ETFs mapped to industries via ETF2IND mapping table. "
            "OOS Sharpe 1.82, AnnRet 42.79%, MaxDD -18.03% (w/ stamp duty, 2020-09 to 2026-06).\n"
            "Source: research/etf_to_stock_beta_alpha/ v19 final conclusion."
        ),
        factors_needed=["vpt_windowed_20"],
        holding_periods=["20d"],
    )
)

_register(
    StrategyMeta(
        name="ETFRotation_AlphaOnly",
        display="个股VPT20 (Alpha层独立)",
        group="etf_rotation",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        directional_weights={"vpt_windowed_20": 1.0},
        description=(
            "Alpha layer only: VPT(20d) stock selection on HS300 universe, "
            "no ETF rotation bridge. For ablation comparison with the full Beta+Alpha strategy. "
            "Full-period Sharpe 1.50-1.70 depending on universe.\n"
            "Source: research/etf_to_stock_beta_alpha/ v19."
        ),
        factors_needed=["vpt_windowed_20"],
        holding_periods=["20d"],
    )
)
