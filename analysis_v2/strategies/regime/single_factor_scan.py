"""Single-factor baseline scan — ad-hoc research diagnostic, not a registered strategy.

Migrated from the repo-root ``strategies/s5_single_factor_baseline.py``
(ADR-0004). Unlike S1-S4 this doesn't produce one weight matrix — it runs
each candidate factor through the same top-K long-only backtest independently
so their Sharpe/IC can be ranked. Individual factors here already overlap
with ``SINGLE_FACTOR_STRATEGIES`` / ``NEW_FACTOR_STRATEGIES`` in
``analysis_v2.strategies.registry``; this function is for one-off factor
triage, not for the strategy comparison pipeline.
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.backtesting import run_strategy_backtest
from analysis_v2.evaluation.statistics import FactorEval
from analysis_v2.factors.cross_section_ops import cross_zscore, negate
from analysis_v2.strategies.regime.common import build_topk_weights, rebalance_mask

BASELINE_FACTORS = [
    "momentum",
    "f_score",
    "residual_volatility",
    "reversal_1y",
    "reversal_2y",
    "eps",
    "sp",
    "beta",
    "mom_1y",
    "grossprofitability",
    "gross_profit_margin",
    "liquidity_amihud",
    "rank_1m",
    "roe",
    "roic",
    "book_to_price",
]

_INVERTED_FACTORS = ("residual_volatility", "beta", "liquidity_amihud")


def run_single_factor_scan(
    factor_panels: dict[str, pd.DataFrame],
    close_panel: pd.DataFrame,
    top_k: int = 30,
    rebalance_days: int = 5,
) -> pd.DataFrame:
    """Backtest each available baseline factor independently; return a ranked summary."""
    usable = [f for f in BASELINE_FACTORS if f in factor_panels]
    rows: list[dict[str, float | str]] = []
    if not usable or close_panel.empty:
        return pd.DataFrame(rows)

    dates = close_panel.index
    is_rebalance = rebalance_mask(dates, rebalance_days)
    forward_returns = close_panel.pct_change(fill_method=None).shift(-1)
    evalu = FactorEval()

    for fname in usable:
        fp = factor_panels[fname].reindex(dates)
        if fp.dropna(how="all").empty:
            continue
        signal = negate(fp) if fname in _INVERTED_FACTORS else fp

        try:
            ic = evalu.ic(signal, forward_returns, method="rank", min_stocks=30)
            ic_summary = evalu.ic_summary(ic)
        except Exception:
            ic_summary = {
                "mean_ic": 0.0,
                "ir": 0.0,
                "t_stat": 0.0,
                "p_value": 1.0,
                "n_days": 0,
            }

        zscored = cross_zscore(signal)
        scores_by_date = {
            d: zscored.loc[d].dropna()
            for d in dates[is_rebalance]
            if d in zscored.index
        }
        weights = build_topk_weights(scores_by_date, close_panel.columns, dates, top_k)
        bt = run_strategy_backtest(weights, close_panel)

        rows.append(
            {
                "factor": fname,
                "sharpe": bt.result.sharpe_ratio,
                "annual_return": bt.result.annual_return,
                "max_dd": bt.result.max_drawdown,
                "win_rate": bt.result.win_rate,
                "ic": ic_summary.get("mean_ic", 0.0),
                "ir": ic_summary.get("ir", 0.0),
                "t_stat": ic_summary.get("t_stat", 0.0),
            }
        )

    return (
        pd.DataFrame(rows).sort_values("sharpe", ascending=False).reset_index(drop=True)
    )


__all__ = ["BASELINE_FACTORS", "run_single_factor_scan"]
