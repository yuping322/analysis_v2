"""14_cd_01 — Real Granger causality via statsmodels.

For each (date, stock) the output is the max F-statistic from the
Granger causality test of the hypothesis:

    H0: lagged market returns do NOT Granger-cause this stock's returns
    H1: lagged market returns DO Granger-cause this stock's returns

We test lags 1..max_lead with statsmodels.tsa.stattools.grangercausalitytests
on a trailing market_window sample and keep the maximum F-stat.

A high value means the market leads this stock — useful for trend-following.
The cross-section is ranked so the factor is comparable across time.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "cd_granger_proxy", direction="14_causal_discovery",
    max_lead=3, market_window=60,
    description="Granger F-stat (market return → stock return, lag 1..max_lead)",
)
def produce(panel, max_lead: int = 3, market_window: int = 60):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < market_window + max_lead + 5:
        return None

    rets = close.pct_change().fillna(0.0)
    market_ret = rets.mean(axis=1)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(market_window, close.shape[0]):
        m_seg = market_ret.iloc[i - market_window:i].values
        for col in close.columns:
            s_seg = rets[col].iloc[i - market_window:i].values
            try:
                test = np.column_stack([s_seg, m_seg])
                res = grangercausalitytests(test, maxlag=max_lead, verbose=False)
                f_stats = [res[lag + 1][0]["ssr_ftest"][0] for lag in range(max_lead)]
                out.iat[i, out.columns.get_loc(col)] = max(f_stats)
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
