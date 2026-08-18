#!/usr/bin/env python3
"""Focused LLM vs 词典法 对比 — 3 只股票，小样本，IC 评估。"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.context import DataSourceContext
from analysis_v2.data.news.sentiment_scorer import score_sentiment

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = CACHE_DIR / "temp" / "evaluation" / "llm_vs_rule"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_ID = f"focused_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
ds = DataSourceContext.get_data_source()


def score_announcements_batch(symbols: list[str], limit_per: int = 15) -> pd.DataFrame:
    from analysis_v2.data.news.scorers import AnnouncementLLMScorer

    all_rows = []
    for sym in symbols:
        ann_df = ds.get_stock_announcement(sym, limit=limit_per)
        if ann_df.empty:
            continue
        for _, row in ann_df.iterrows():
            title = str(row.get("title", ""))
            if not title or len(title) < 10:
                continue
            all_rows.append(
                {
                    "date": str(row.get("announce_date", ""))[:10],
                    "symbol": sym,
                    "title": title[:120],
                    "category": str(row.get("category", "")),
                }
            )
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    texts = df["title"].tolist()
    df["rule_score"] = [score_sentiment(t) for t in texts]
    scorer = AnnouncementLLMScorer(fallback_to_rule=False)
    llm_results = scorer.score_batch_detailed(texts, batch_size=20)
    df["llm_score"] = [r.emotional_score for r in llm_results]
    df["llm_confidence"] = [r.confidence for r in llm_results]
    df["llm_event_type"] = [r.event_type for r in llm_results]
    return df


def score_forecasts_batch(symbols: list[str]) -> pd.DataFrame:
    from analysis_v2.data.news.scorers import ForecastLLMScorer

    all_rows = []
    for sym in symbols:
        fcast_df = ds.get_performance_forecast(sym)
        if fcast_df.empty:
            continue
        for _, row in fcast_df.iterrows():
            ftype = str(row.get("forecast_type", ""))
            if not ftype:
                continue
            all_rows.append(
                {
                    "date": str(row.get("announce_date", ""))[:10],
                    "symbol": sym,
                    "forecast_type": ftype,
                    "change_ratio_lower": row.get("change_ratio_lower"),
                    "change_ratio_upper": row.get("change_ratio_upper"),
                }
            )
    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["title"] = "业绩预告: " + df["forecast_type"]
    df["rule_score"] = [score_sentiment(t) for t in df["title"]]
    scorer = ForecastLLMScorer(fallback_to_rule=False)
    texts = df["title"].tolist()
    ctxs = [
        {
            "forecast_type": r["forecast_type"],
            "change_ratio_lower": r.get("change_ratio_lower"),
            "change_ratio_upper": r.get("change_ratio_upper"),
        }
        for _, r in df.iterrows()
    ]
    scores = [scorer.score_detailed(t, c).emotional_score for t, c in zip(texts, ctxs, strict=False)]
    df["llm_score"] = scores
    return df


def build_panel(df: pd.DataFrame, score_col: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    return d.pivot_table(
        index="date", columns="symbol", values=score_col, aggfunc="mean"
    ).sort_index()


def compute_ic(factor, returns):
    from scipy.stats import spearmanr

    cd = factor.index.intersection(returns.index)
    icv = []
    for dt in cd:
        f = factor.loc[dt].dropna()
        r = returns.loc[dt].dropna()
        cc = f.index.intersection(r.index)
        if len(cc) < 5:
            continue
        ic, _ = spearmanr(f[cc], r[cc])
        if not np.isnan(ic):
            icv.append(ic)
    if not icv:
        return {"mean_ic": np.nan, "ir": np.nan, "n_obs": 0}
    a = np.array(icv)
    return {
        "mean_ic": round(float(np.mean(a)), 4),
        "std_ic": round(float(np.std(a)), 4),
        "ir": round(float(np.mean(a) / np.std(a)), 4) if np.std(a) > 0 else np.nan,
        "positive_rate": round(float((a > 0).mean()), 4),
        "n_obs": len(a),
    }


def main():
    symbols = ["300417.SZ", "600322.SH", "300449.SZ"]
    logger.info("Symbols: %s", symbols)
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    ohlcv = cache.load_market_panel("2024-01-01", "2026-07-13")
    rets_5d = ohlcv["close"].pct_change(5).shift(-5)
    results = {}

    # Announcements
    logger.info("=== Announcements (batch LLM) ===")
    ann = score_announcements_batch(symbols, limit_per=15)
    logger.info("Announcements scored: %d items", len(ann))
    if len(ann) >= 10:
        rp = build_panel(ann, "rule_score")
        lp = build_panel(ann, "llm_score")
        results["announcement"] = {
            "rule": compute_ic(rp, rets_5d),
            "llm": compute_ic(lp, rets_5d),
            "n_items": len(ann),
            "n_symbols": ann["symbol"].nunique(),
        }

    # Forecasts
    logger.info("=== Forecasts ===")
    fc = score_forecasts_batch(symbols)
    logger.info("Forecasts scored: %d items", len(fc))
    if len(fc) >= 10:
        rp = build_panel(fc, "rule_score")
        lp = build_panel(fc, "llm_score")
        results["forecast"] = {
            "rule": compute_ic(rp, rets_5d),
            "llm": compute_ic(lp, rets_5d),
            "n_items": len(fc),
            "n_symbols": fc["symbol"].nunique(),
        }

    print("\n" + "=" * 60)
    print("LLM vs 词典法 Comparison")
    print("=" * 60)
    for domain, r in results.items():
        print(f"\n--- {domain} (n={r['n_items']}, symbols={r['n_symbols']}) ---")
        for m in ["rule", "llm"]:
            ic = r[m]
            print(
                f"  {m:6s}: IC={ic.get('mean_ic', np.nan):+.4f} IR={ic.get('ir', np.nan):+.4f} +rate={ic.get('positive_rate', np.nan):.2%} n={ic.get('n_obs', 0)}"
            )

    (OUTPUT_DIR / "result.json").write_text(
        json.dumps(
            {"run_id": RUN_ID, "symbols": symbols, "results": results},
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    logger.info("Saved: %s", OUTPUT_DIR / "result.json")


if __name__ == "__main__":
    main()
