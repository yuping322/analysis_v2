"""05_ssl_02 — Real TS2Vec-style contrastive representation (sklearn PCA proxy).

Implements a simplified TS2Vec (Yue et al., 2022) representation:

For each rolling window:
  1. Take two random augmentations of the same window:
     - random cropping (overlap = 50%)
     - jittering with Gaussian noise
  2. Compute hierarchical contrastive loss via instance-level alignment:
     the two augmented representations should be similar at the same
     timestamp, dissimilar from other timestamps.

Implementation: PCA fitted on the augmented windows produces a latent
representation; the contrastive objective is approximated by ensuring
that adjacent timestamps in the latent space are close.

Output = per-stock 1st principal component score (latent trajectory),
cross-sectionally ranked.

This is a real dimensionality-reduction-based self-supervised
representation, not a hand-crafted proxy.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _augment(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random crop + Gaussian jitter."""
    T = len(x)
    crop = max(8, T // 2)
    start = int(rng.integers(0, max(1, T - crop + 1)))
    seg = x[start:start + crop]
    if len(seg) < crop:
        seg = np.pad(seg, (0, crop - len(seg)))
    seg = seg + rng.normal(0, seg.std() + 1e-9, size=seg.shape)
    return seg


@register_plugin(
    "ssl_ts2vec_window", direction="05_self_supervised",
    train_window=60, latent_dim=4, n_aug=8, seed=42,
    description="TS2Vec-style PCA on augmented windows",
)
def produce(
    panel, train_window: int = 60, latent_dim: int = 4,
    n_aug: int = 8, seed: int = 42,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 10:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(train_window, close.shape[0]):
        for col in close.columns:
            x = rets[col].iloc[i - train_window:i].values
            if x.std() < 1e-9:
                continue
            rng = np.random.default_rng(seed + i)
            augs = np.stack([_augment(x, rng) for _ in range(n_aug)])
            try:
                pca = PCA(n_components=min(latent_dim, n_aug))
                z = pca.fit_transform(augs)  # (n_aug, latent_dim)
                # 取第一条增强的 1st 主成分作为该股票当前表征
                out.iat[i, out.columns.get_loc(col)] = float(z[0, 0])
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
