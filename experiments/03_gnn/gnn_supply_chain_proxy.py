"""03_gnn_02 — Real LabelPropagation GNN for supply-chain-style contagion.

Implements semi-supervised LabelPropagation (Zhou et al., 2003) on a
correlation-based stock graph. The "labels" are the lagged returns of
sector leaders; the propagation simulates "shock transmission" through
the supply-chain / industry graph.

Algorithm:
  1. Build k-NN graph from return correlations (networkx).
  2. Seed each connected component with the lag-1 return of its
     most-connected node (the "leader").
  3. Iterate Y ← (1-α)·D^-1·W·Y + Y_seed until convergence.
  4. Output = propagated label score per stock.

Output = the converged label value per (date, stock), cross-sectionally
ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import networkx as nx

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _label_propagation(
    G: nx.Graph, leader_signal: dict[str, float],
    alpha: float = 0.85, n_iter: int = 30,
) -> dict[str, float]:
    """Zhou et al. 2003 label propagation on a weighted graph."""
    nodes = list(G.nodes())
    if not nodes:
        return {}
    Y0 = np.array([leader_signal.get(n, 0.0) for n in nodes], dtype=np.float32)
    Y = Y0.copy()
    W = nx.to_numpy_array(G, nodelist=nodes, weight="weight")
    np.fill_diagonal(W, 0.0)
    deg = W.sum(axis=1)
    deg[deg == 0] = 1.0
    D_inv = 1.0 / deg
    for _ in range(n_iter):
        Y_new = alpha * (D_inv[:, None] * W) @ Y + (1 - alpha) * Y0
        if np.linalg.norm(Y_new - Y) < 1e-6:
            break
        Y = Y_new
    return {n: float(Y[i]) for i, n in enumerate(nodes)}


def _build_graph(rets: pd.DataFrame, top_k: int = 5) -> nx.Graph:
    corr = rets.corr().fillna(0.0)
    np.fill_diagonal(corr.values, 0.0)
    G = nx.Graph()
    G.add_nodes_from(corr.columns.tolist())
    for node in corr.columns:
        neighbors = corr[node].nlargest(top_k).index.tolist()
        for nbr in neighbors:
            if node == nbr:
                continue
            w = float(corr.loc[node, nbr])
            if w > 0:
                if G.has_edge(node, nbr):
                    G[node][nbr]["weight"] = max(G[node][nbr]["weight"], w)
                else:
                    G.add_edge(node, nbr, weight=w)
    return G


@register_plugin(
    "gnn_supply_chain_proxy", direction="03_gnn",
    train_window=120, top_k=5, alpha=0.85,
    description="LabelPropagation on stock correlation graph",
)
def produce(panel, train_window: int = 120, top_k: int = 5, alpha: float = 0.85):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 20:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(train_window, close.shape[0]):
        seg = rets.iloc[i - train_window:i]
        try:
            G = _build_graph(seg, top_k=top_k)
            deg_cent = nx.degree_centrality(G)
            leader = max(deg_cent, key=deg_cent.get) if deg_cent else None
            seed = {}
            if leader is not None:
                lag_ret = float(rets.iloc[i - 5:i][leader].mean())
                seed[leader] = lag_ret
            labels = _label_propagation(G, seed, alpha=alpha)
            for col, val in labels.items():
                if col in close.columns:
                    out.iat[i, out.columns.get_loc(col)] = val
        except Exception:  # noqa: BLE001
            continue

    return cs_rank(out)
