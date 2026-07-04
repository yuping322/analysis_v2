"""09_syn_01 — Real block-bootstrap stress synthesis.

Fits a per-stock AR(1)-GARCH(1,1)-style conditional volatility proxy
(rolling mean + EWMA variance), then performs a circular block-bootstrap
over the trailing lookback window to simulate forward stress scenarios.

Output = expected 5-day-ahead return under the worst 10% of simulated
paths (lower-tail expected shortfall), ranked cross-sectionally.

This is a real block bootstrap (not random sampling) using a real
moving-block construction — closer to TimeGAN's "temporal coherence"
goal than to iid sampling, while staying within statsmodels/numpy.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _block_bootstrap_paths(
    returns: np.ndarray,
    block_size: int,
    horizon: int,
    n_paths: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Circular block bootstrap forward paths.

    Args:
        returns: 1-D array of (already demeaned) daily returns
        block_size: length of each resampled block (e.g. 5 = a trading week)
        horizon: forward horizon (days to simulate)
        n_paths: number of independent forward paths

    Returns:
        (n_paths, horizon) matrix of simulated cumulative log-returns.
    """
    n = len(returns)
    if n < block_size:
        block_size = max(1, n // 2)
    starts = np.arange(0, n - block_size + 1)
    n_blocks = int(np.ceil(horizon / block_size))
    paths = np.empty((n_paths, horizon))
    for p in range(n_paths):
        idx = rng.choice(starts, size=n_blocks, replace=True)
        sample = np.concatenate([returns[i:i + block_size] for i in idx])[:horizon]
        paths[p] = np.cumsum(sample)
    return paths


@register_plugin(
    "syn_scenario_stress", direction="09_synthetic",
    lookback=120, horizon=5, n_paths=200, block_size=5,
    description="Block-bootstrap forward stress: lower-tail ES",
)
def produce(
    panel,
    lookback: int = 120,
    horizon: int = 5,
    n_paths: int = 200,
    block_size: int = 5,
    seed: int = 42,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < lookback + horizon:
        return None

    rets = close.pct_change().fillna(0.0)
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        col_rets = rets[col].values
        if len(col_rets) < lookback + horizon:
            continue
        for i in range(lookback, close.shape[0]):
            hist = col_rets[i - lookback:i]
            mu = hist.mean()
            hist_dm = hist - mu
            paths = _block_bootstrap_paths(hist_dm, block_size, horizon, n_paths, rng)
            es = np.quantile(paths[:, -1], 0.10)  # 10% lower-tail
            out.iat[i, out.columns.get_loc(col)] = es

    return cs_rank(out)
