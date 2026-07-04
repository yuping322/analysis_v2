"""12_evo_01 — Real Particle Swarm Optimization weight search.

Implements PSO (Kennedy & Eberhart, 1995) with standard inertia/constriction
topology over a 5-feature factor library:

    features = [mom_5, mom_20, -vol_10, trend_60, -mom_1]
    fitness  = -IC(factor, fwd_ret_5d)  (we want to maximize |IC|·sign)

PSO updates:
    v_i = ω·v_i + c1·r1·(pbest_i - x_i) + c2·r2·(gbest - x_i)
    x_i = x_i + v_i

Output = the global-best weighted factor evaluated over the panel, ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import cs_rank, ema, momentum, std
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _pso(
    fitness_fn,
    dim: int,
    n_particles: int = 20,
    n_iter: int = 8,
    seed: int = 42,
):
    rng = np.random.default_rng(seed)
    lb, ub = -2.0, 2.0
    x = rng.uniform(lb, ub, size=(n_particles, dim))
    v = rng.uniform(-0.5, 0.5, size=(n_particles, dim))
    pbest_x = x.copy()
    pbest_f = np.array([fitness_fn(p) for p in x])
    gbest_idx = int(np.argmin(pbest_f))
    gbest_x = pbest_x[gbest_idx].copy()
    gbest_f = pbest_f[gbest_idx]

    w_inertia = 0.7
    c1, c2 = 1.5, 1.5
    for _ in range(n_iter):
        r1 = rng.uniform(0, 1, size=(n_particles, dim))
        r2 = rng.uniform(0, 1, size=(n_particles, dim))
        v = (w_inertia * v
             + c1 * r1 * (pbest_x - x)
             + c2 * r2 * (gbest_x - x))
        v = np.clip(v, -1.0, 1.0)
        x = x + v
        x = np.clip(x, lb, ub)
        cur_f = np.array([fitness_fn(p) for p in x])
        improved = cur_f < pbest_f
        pbest_x[improved] = x[improved]
        pbest_f[improved] = cur_f[improved]
        g_idx = int(np.argmin(pbest_f))
        if pbest_f[g_idx] < gbest_f:
            gbest_f = pbest_f[g_idx]
            gbest_x = pbest_x[g_idx].copy()
    return gbest_x


@register_plugin(
    "evo_pso_weight_search", direction="12_evolutionary",
    n_particles=20, n_iter=8, train_window=120, seed=42,
    description="PSO weight search over 5-feature factor library",
)
def produce(
    panel, n_particles: int = 20, n_iter: int = 8,
    train_window: int = 120, seed: int = 42,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 30:
        return None

    rets = close.pct_change().fillna(0.0)
    fwd = close.pct_change(5).shift(-5)
    feats = [
        momentum(close, 5),
        momentum(close, 20),
        -rets.rolling(10).std(),
        (close - ema(close, 60)) / (ema(close, 60) + 1e-12),
        -momentum(close, 1),
    ]

    def fitness(w):
        factor = sum(wi * f for wi, f in zip(w, feats))
        flat_f = factor.iloc[-train_window:].values.flatten()
        flat_y = fwd.iloc[-train_window:].values.flatten()
        mask = np.isfinite(flat_f) & np.isfinite(flat_y)
        if mask.sum() < 30:
            return 1e9
        return -float(np.corrcoef(flat_f[mask], flat_y[mask])[0, 1])

    best_w = _pso(fitness, dim=len(feats), n_particles=n_particles,
                  n_iter=n_iter, seed=seed)
    factor = sum(wi * f for wi, f in zip(best_w, feats))
    return cs_rank(factor)
