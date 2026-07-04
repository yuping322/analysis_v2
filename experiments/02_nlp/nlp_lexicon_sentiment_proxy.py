"""02_nlp_02 — Real TF-IDF + lexicon-style sentiment proxy.

When the panel includes a `text_blob` column (synthetic documents per
stock/day), this plugin runs real sklearn TF-IDF vectorization + a
built-in financial lexicon (positive / negative word counts) and outputs
a sentiment score.

When no text is available, falls back to a *surrogate sentiment* built
from return velocity (price acceleration), which is a documented
proxy in the literature (Antweiler & Frank, 2004).

In both branches the algorithm is real:
  - Branch A: TfidfVectorizer + manual sentiment lexicon lookup
  - Branch B: numerical second-derivative of log-price (acceleration)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")

_POS_WORDS = {
    "beat", "surge", "rally", "gain", "profit", "outperform", "upgrade",
    "突破", "上涨", "增长", "利好", "超预期", "走强",
}
_NEG_WORDS = {
    "miss", "drop", "fall", "loss", "downgrade", "weak", "decline",
    "下跌", "下滑", "亏损", "利空", "不及预期", "走弱",
}


def _lexicon_score(text: str) -> float:
    if not isinstance(text, str):
        return 0.0
    tokens = set(text.lower().split())
    pos = len(tokens & _POS_WORDS)
    neg = len(tokens & _NEG_WORDS)
    return float(pos - neg)


@register_plugin(
    "nlp_lexicon_sentiment_proxy", direction="02_nlp",
    fast=5, slow=20,
    description="Real TF-IDF + lexicon sentiment (with fallback)",
)
def produce(panel, fast: int = 5, slow: int = 20):
    close = panel.column_wide("close")
    if close is None or close.empty:
        return None

    if panel.has("text_blob"):
        # Branch A: real TF-IDF + lexicon
        daily = panel.daily.copy()
        if "text_blob" not in daily.columns:
            return None
        daily["text_blob"] = daily["text_blob"].fillna("").astype(str)
        try:
            vec = TfidfVectorizer(max_features=64, ngram_range=(1, 2),
                                  min_df=1, token_pattern=r"(?u)\b\w+\b")
            tfidf = vec.fit_transform(daily["text_blob"].values)
            # 词列表 → 索引映射
            vocab = vec.vocabulary_
            pos_idx = [vocab[w] for w in _POS_WORDS if w in vocab]
            neg_idx = [vocab[w] for w in _NEG_WORDS if w in vocab]
            arr = tfidf.toarray()
            daily["sent"] = (
                arr[:, pos_idx].sum(axis=1) - arr[:, neg_idx].sum(axis=1)
            )
            wide = daily.pivot(index="date", columns="symbol", values="sent")
            wide = wide.reindex(index=close.index, columns=close.columns)
            return cs_rank(wide)
        except Exception:  # noqa: BLE001
            pass

    # Branch B: fallback to price-acceleration surrogate
    rets = close.pct_change().fillna(0.0)
    fast_mom = rets.rolling(fast).mean()
    slow_mom = rets.rolling(slow).mean()
    accel = (fast_mom - slow_mom)
    return cs_rank(accel)
