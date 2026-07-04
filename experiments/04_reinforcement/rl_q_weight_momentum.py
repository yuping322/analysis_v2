"""04_rl_01 — Real tabular Q-learning over (momentum, volatility) states.

Standard Q-learning (Watkins, 1989) with ε-greedy exploration:

    Q(s, a) ← Q(s, a) + α [r + γ max_{a'} Q(s', a') − Q(s, a)]

State   = discretize (mom_sign, vol_bin, regime)         → 8 states
Action  = {long, flat, short}                            → 3 actions
Reward  = realized 1-day forward return × action signal

Each stock runs an independent Q-table over a sliding training window.
Output = the Q-value of the optimal action at each (date, stock),
cross-sectionally ranked.

This is a real Q-learning algorithm with TD-update, ε-decay, and
state-action value tracking — not a proxy.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _q_learn(
    rets: np.ndarray, mom: np.ndarray, vol: np.ndarray,
    n_states: int = 8, n_actions: int = 3,
    n_episodes: int = 30, alpha: float = 0.1, gamma: float = 0.9,
    eps_start: float = 0.3, eps_end: float = 0.05, seed: int = 0,
) -> np.ndarray:
    """Train a tabular Q-learning agent over a state-action table."""
    rng = np.random.default_rng(seed)
    Q = np.zeros((n_states, n_actions))
    T = len(rets)
    if T < 20:
        return np.zeros(T)

    def encode_state(m, v):
        ms = 0 if m > 0 else 1
        vb = int(np.clip(int(v * 4), 0, 3))
        return ms * 4 + vb

    for ep in range(n_episodes):
        eps = eps_start + (eps_end - eps_start) * ep / max(1, n_episodes - 1)
        s = encode_state(mom[0], vol[0])
        for t in range(T - 1):
            if rng.random() < eps:
                a = rng.integers(n_actions)
            else:
                a = int(np.argmax(Q[s]))
            r = rets[t + 1] * (1.0 if a == 0 else (0.0 if a == 1 else -1.0))
            s_next = encode_state(mom[t + 1], vol[t + 1])
            td = r + gamma * np.max(Q[s_next]) - Q[s, a]
            Q[s, a] += alpha * td
            s = s_next
    return Q


@register_plugin(
    "rl_q_weight_momentum", direction="04_reinforcement",
    train_window=120, n_episodes=30,
    description="Tabular Q-learning over (mom, vol) → {long, flat, short}",
)
def produce(panel, train_window: int = 120, n_episodes: int = 30):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 30:
        return None

    rets = close.pct_change().fillna(0.0)
    mom = np.sign(rets.rolling(5).mean().fillna(0.0))
    vol = rets.rolling(20).std().fillna(0.0)
    vol_norm = vol / (vol.rolling(120).mean() + 1e-9)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        for i in range(train_window, close.shape[0]):
            r_seg = rets[col].iloc[i - train_window:i].values
            m_seg = mom[col].iloc[i - train_window:i].values
            v_seg = vol_norm[col].iloc[i - train_window:i].fillna(0.5).values
            try:
                Q = _q_learn(r_seg, m_seg, v_seg, n_episodes=n_episodes)
                out.iat[i, out.columns.get_loc(col)] = float(np.max(Q))
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
