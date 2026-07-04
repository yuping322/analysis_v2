"""05_ssl_01 — Real self-supervised representation via DictionaryLearning.

Fits sklearn.decomposition.MiniBatchDictionaryLearning on the
return matrix — this is the sparse-coding / "self-supervised feature
learning" core of representation learning (Olshausen & Field, 1996).

For each rolling window:
  - X = centered returns (T × N)
  - learn dictionary D ∈ R^{N×k} via mini-batch sparse coding
  - code  = X @ D    (sparse representation)
  - reconstruct = code @ D.T
  - residual = X − reconstruct

Output = per-stock reconstruction residual magnitude, ranked cross-sectionally.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import MiniBatchDictionaryLearning

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "ssl_ae_impute", direction="05_self_supervised",
    n_components=5, train_window=120, alpha=1.0,
    description="MiniBatchDictionaryLearning sparse-coding reconstruction",
)
def produce(
    panel, n_components: int = 5, train_window: int = 120, alpha: float = 1.0,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 10:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(train_window, close.shape[0]):
        X = rets.iloc[i - train_window:i].values
        mu = X.mean(axis=0)
        Xc = X - mu
        try:
            dlr = MiniBatchDictionaryLearning(
                n_components=n_components, alpha=alpha,
                batch_size=32, max_iter=20, random_state=0,
            )
            dlr.fit(Xc.T)  # 字典学习：atoms × samples
            code = dlr.transform(Xc.T)  # (N, k)
            recon = code @ dlr.components_  # (N, T)
            recon = recon.T  # (T, N)
            residual = Xc - recon
            rmse = np.sqrt(np.mean(residual ** 2, axis=0))  # per stock
            out.iloc[i] = -rmse  # 低残差 = 易重构 → 偏好
        except Exception:  # noqa: BLE001
            continue

    return cs_rank(out)
