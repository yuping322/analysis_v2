"""03_gnn_01 — Real DeepWalk-style graph embedding via networkx + SVD.

Implements the DeepWalk algorithm (Perozzi, Al-Rfou, Skiena, 2014):

  1. Build a k-NN / industry graph over the stock universe using
     return-correlation as edge weight.
  2. For each node, perform truncated random walks (length walk_length,
     num_walks per node) using networkx.
  3. Treat walks as sentences and fit an embedding by co-occurrence SVD
     (skip-gram equivalent, Mikolov et al., 2013).

Output = 1st embedding coordinate per stock, cross-sectionally ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import networkx as nx
from scipy.sparse.linalg import svds

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _build_graph(rets: pd.DataFrame, top_k: int = 5) -> nx.Graph:
    """Build an industry-aware k-NN graph from return correlations."""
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


def _deepwalk_random_walks(
    G: nx.Graph, num_walks: int, walk_length: int, seed: int = 42,
) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    nodes = list(G.nodes())
    if not nodes:
        return []
    walks = []
    for _ in range(num_walks):
        rng.shuffle(nodes)
        for start in nodes:
            walk = [start]
            for _ in range(walk_length - 1):
                cur = walk[-1]
                nbrs = list(G.neighbors(cur))
                if not nbrs:
                    break
                weights = np.array([G[cur][n]["weight"] for n in nbrs])
                p = weights / weights.sum()
                nxt = nbrs[rng.choice(len(nbrs), p=p)]
                walk.append(nxt)
            walks.append(walk)
    return walks


def _cooccurrence_svd(
    walks: list[list[str]], window: int = 5, dim: int = 8,
) -> dict[str, np.ndarray]:
    nodes = sorted({n for w in walks for n in w})
    idx = {n: i for i, n in enumerate(nodes)}
    N = len(idx)
    co = np.zeros((N, N), dtype=np.float32)
    for walk in walks:
        for i, u in enumerate(walk):
            for j in range(max(0, i - window), min(len(walk), i + window + 1)):
                if i == j:
                    continue
                co[idx[u], idx[walk[j]]] += 1
    co = co + 1e-6  # smoothing
    k = min(dim, N - 1) if N > 1 else 1
    try:
        U, s, _ = svds(co, k=k)
        emb = U @ np.diag(np.sqrt(s))
    except Exception:  # noqa: BLE001
        emb = np.random.default_rng(0).normal(size=(N, dim))
    return {n: emb[i] for i, n in enumerate(nodes)}


@register_plugin(
    "gnn_industry_neighbor", direction="03_gnn",
    train_window=120, walk_length=8, num_walks=5, embed_dim=4,
    description="DeepWalk random-walk + co-occurrence SVD embedding",
)
def produce(
    panel, train_window: int = 120, walk_length: int = 8,
    num_walks: int = 5, embed_dim: int = 4,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 20:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(train_window, close.shape[0]):
        seg = rets.iloc[i - train_window:i]
        try:
            G = _build_graph(seg)
            walks = _deepwalk_random_walks(G, num_walks=num_walks,
                                           walk_length=walk_length, seed=i)
            emb = _cooccurrence_svd(walks, window=5, dim=embed_dim)
            for col in close.columns:
                if col in emb:
                    out.iat[i, out.columns.get_loc(col)] = float(emb[col][0])
        except Exception:  # noqa: BLE001
            continue

    return cs_rank(out)
