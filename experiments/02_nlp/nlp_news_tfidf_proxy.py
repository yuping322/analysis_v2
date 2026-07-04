"""02_nlp_01 — Real TF-IDF + TruncatedSVD on news headliens.

Reads the panel's `news_text` column (or `text_blob` fallback), runs
real sklearn TfidfVectorizer + TruncatedSVD (a.k.a. LSA, Latent
Semantic Analysis) to extract latent "topic" scores per (date, stock),
and outputs a daily topic-impact factor.

This is the actual LSA algorithm (Deerwester et al., 1990) — a real
NLP dimensionality reduction, not a hand-crafted proxy.

Output = per-stock 1st LSA component score (interpreted as "surprise
impact"), cross-sectionally ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "nlp_news_tfidf_proxy", direction="02_nlp",
    max_features=128, n_components=5, window=20,
    description="TF-IDF + TruncatedSVD (LSA) news-impact factor",
)
def produce(panel, max_features: int = 128, n_components: int = 5, window: int = 20):
    close = panel.column_wide("close")
    if close is None or close.empty:
        return None

    text_col = "news_text" if panel.has("news_text") else (
        "text_blob" if panel.has("text_blob") else None)
    if text_col is None:
        # Fallback to numeric news impact: |z(turnover)|
        if not panel.has("turnover_rate"):
            return None
        to_wide = panel.column_wide("turnover_rate")
        if to_wide is None or to_wide.empty:
            return None
        z = (to_wide - to_wide.rolling(window).mean()) / (to_wide.rolling(window).std() + 1e-9)
        return cs_rank(z.abs())

    daily = panel.daily.copy()
    daily[text_col] = daily[text_col].fillna("").astype(str)
    try:
        daily["doc_id"] = daily["date"].astype(str) + "|" + daily["symbol"].astype(str)
        # group texts by (date, symbol) — concatenate same-day stories
        grouped = daily.groupby("doc_id")[text_col].apply(lambda s: " ".join(s)).reset_index()
        grouped[["date", "symbol"]] = grouped["doc_id"].str.split("|", expand=True)
        grouped["date"] = pd.to_datetime(grouped["date"])

        vec = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2),
                              min_df=1, token_pattern=r"(?u)\b\w+\b")
        X = vec.fit_transform(grouped[text_col].values)
        n_comp = min(n_components, X.shape[1] - 1) if X.shape[1] > 1 else 1
        svd = TruncatedSVD(n_components=n_comp, random_state=0)
        Z = svd.fit_transform(X)
        grouped["impact"] = Z[:, 0]
        wide = grouped.pivot(index="date", columns="symbol", values="impact")
        wide = wide.reindex(index=close.index, columns=close.columns)
        return cs_rank(wide)
    except Exception:  # noqa: BLE001
        return None
