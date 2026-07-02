"""Phase 2b: Factor long-short portfolio returns analysis."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_factor_returns(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    n_quantiles: int = 5,
    min_dates: int = 10,
    min_stocks: int = 30,
) -> pd.DataFrame:
    """Compute long-short portfolio returns for each factor panel.

    For each factor, at each date, sorts stocks by factor value into N quantiles.
    Long = top quantile (Q5), Short = bottom quantile (Q1).
    Equal-weighted within each quantile.

    Args:
        factor_panels: {factor_name: date x symbol DataFrame}
        returns_panel: date x symbol forward returns (per-period)
        n_quantiles: Number of quantile buckets (default: 5)
        min_dates: Minimum common dates for a valid result
        min_stocks: Minimum common stocks per date

    Returns:
        DataFrame sorted by annualized_spread descending.
        Columns: factor, spread_mean, annualized_spread, sharpe_ratio,
        max_drawdown, win_rate, spread_t_stat, n_dates, n_stocks
    """
    results: list[dict[str, Any]] = []

    for name, panel in factor_panels.items():
        common_d = panel.index.intersection(returns_panel.index)
        common_s = panel.columns.intersection(returns_panel.columns)
        if not isinstance(common_s, pd.Index):
            common_s = pd.Index(common_s)
        f = panel.loc[common_d, common_s]
        r = returns_panel.loc[common_d, common_s]

        if len(f) < min_dates or f.shape[1] < min_stocks:
            continue

        try:
            q = f.rank(axis=1, pct=True)
            top_mask = (
                q.apply(lambda x: x >= 1.0 - 1.0 / n_quantiles)
                .astype(float)
                .replace(0, np.nan)
            )
            bot_mask = (
                q.apply(lambda x: x <= 1.0 / n_quantiles)
                .astype(float)
                .replace(0, np.nan)
            )

            top_ret = (r * top_mask).sum(axis=1) / top_mask.sum(axis=1)
            bot_ret = (r * bot_mask).sum(axis=1) / bot_mask.sum(axis=1)
            spread = (top_ret - bot_ret).dropna()

            if len(spread) < min_dates:
                continue

            spr_mean = float(spread.mean())
            spr_std = float(spread.std(ddof=1))
            spr_ann = spr_mean * 252
            spr_sharpe = (
                (spr_mean / spr_std) * np.sqrt(252) if spr_std > 1e-10 else 0.0
            )
            cum_prod = (1 + spread).cumprod()
            cum_max = cum_prod.cummax()
            max_dd = float((cum_prod / cum_max - 1).min())
            win_rate = float((spread > 0).mean())
            spr_t = (
                spr_mean / (spr_std / np.sqrt(len(spread)))
                if spr_std > 1e-10
                else 0.0
            )

            results.append(
                {
                    "factor": name,
                    "spread_mean": round(spr_mean, 8),
                    "annualized_spread": round(spr_ann, 4),
                    "sharpe_ratio": round(spr_sharpe, 4),
                    "max_drawdown": round(max_dd, 4),
                    "win_rate": round(win_rate, 4),
                    "spread_t_stat": round(spr_t, 2),
                    "n_dates": len(spread),
                    "n_stocks": f.shape[1],
                }
            )
        except Exception as e:
            logger.debug("Factor returns failed for %s: %s", name, e)
            continue

    if not results:
        return pd.DataFrame()

    df = pd.DataFrame(results)
    df = df.sort_values("annualized_spread", ascending=False).reset_index(drop=True)
    return df


def print_returns_report(df: pd.DataFrame, top_n: int = 30) -> None:
    """Print factor returns summary to stdout."""
    if df.empty:
        print("  No valid factor returns data.")
        return

    top_positive = df[df["annualized_spread"] > 0]["factor"].count()
    print(
        f"  Factors: {len(df)} total, {top_positive} with positive spread"
    )

    display = df.head(top_n).copy()
    display["annualized_spread"] = display["annualized_spread"].apply(
        lambda x: f"{x:+.2%}"
    )
    display["sharpe_ratio"] = display["sharpe_ratio"].apply(lambda x: f"{x:.2f}")
    display["max_drawdown"] = display["max_drawdown"].apply(lambda x: f"{x:.2%}")
    display["win_rate"] = display["win_rate"].apply(lambda x: f"{x:.1%}")

    cols = [
        "factor",
        "annualized_spread",
        "sharpe_ratio",
        "max_drawdown",
        "win_rate",
        "n_dates",
    ]
    print(display[cols].to_string(index=False))
    if len(df) > top_n:
        print(f"  ... and {len(df) - top_n} more factors")
