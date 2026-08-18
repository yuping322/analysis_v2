#!/usr/bin/env python3
"""验证 LLM 打分 vs 词典法 — 10 只股票对比，IC 评估。"""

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

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = CACHE_DIR / "temp" / "evaluation" / "llm_vs_rule"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RUN_ID = f"llm_vs_rule_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

ds = DataSourceContext.get_data_source()


def pick_stocks(n: int = 10) -> list[str]:
    """选取 n 只数据最丰富的 A 股。"""
    fcast = ds._manager.read("performance_forecast")
    ann = ds._manager.read("stock_announcement")
    scores: dict[str, int] = {}
    for s, c in fcast["symbol"].value_counts().items():
        scores[s] = scores.get(s, 0) + c
    for s, c in ann["symbol"].value_counts().items():
        scores[s] = scores.get(s, 0) + c * 3
    normalized: dict[str, int] = {}
    for k, v in scores.items():
        nk = k.upper()
        if ".SZ" not in nk and ".SH" not in nk and ".BJ" not in nk:
            if nk.startswith("6"):
                nk = f"{nk}.SH"
            elif nk.startswith(("0", "3")):
                nk = f"{nk}.SZ"
            elif nk.startswith(("4", "8", "92")):
                nk = f"{nk}.BJ"
        normalized[nk] = normalized.get(nk, 0) + v
    ranked = sorted(normalized.items(), key=lambda x: x[1], reverse=True)[: n * 2]
    return [s for s, _ in ranked[:n]]


def score_news_both(
    source_id: str = "wallstreetcn-quick", limit: int = 100
) -> pd.DataFrame:
    """拉取新闻，同时用 LLM 和词典法打分。"""
    from analysis_v2.data.news.sentiment_scorer import score_sentiment

    try:
        news_df = ds.get_news_data(source_id, limit=limit)
    except Exception as e:
        logger.warning("News fetch failed: %s", e)
        return pd.DataFrame()
    if news_df.empty:
        return pd.DataFrame()

    from analysis_v2.data.news.entity_linking import stock_name_to_code
    from analysis_v2.data.news.scorers import NewsLLMScorer

    llm_scorer = NewsLLMScorer(fallback_to_rule=False)
    records = []
    for _, row in news_df.iterrows():
        title = str(row.get("title", ""))
        if not title or len(title) < 10:
            continue
        rule_score = score_sentiment(title)
        llm_detail = llm_scorer.score_detailed(title)
        matched = stock_name_to_code(title)
        records.append(
            {
                "date": str(row.get("pub_date", ""))[:10],
                "title": title[:120],
                "rule_score": rule_score,
                "llm_score": llm_detail.emotional_score,
                "llm_confidence": llm_detail.confidence,
                "matched_symbols": ",".join(matched) if matched else "",
            }
        )
    return pd.DataFrame(records)


def score_announcements_both(symbol: str, limit: int = 50) -> pd.DataFrame:
    """对单只股票的公告标题跑 LLM + 词典法。"""
    from analysis_v2.data.news.sentiment_scorer import score_sentiment

    ann_df = ds.get_stock_announcement(symbol, limit=limit)
    if ann_df.empty:
        return pd.DataFrame()

    from analysis_v2.data.news.scorers import AnnouncementLLMScorer

    llm_scorer = AnnouncementLLMScorer(fallback_to_rule=False)
    records = []
    for _, row in ann_df.iterrows():
        title = str(row.get("title", ""))
        if not title or len(title) < 10:
            continue
        rule_score = score_sentiment(title)
        ctx = {"category": str(row.get("category", "")), "symbol": symbol}
        llm_detail = llm_scorer.score_detailed(title, ctx)
        records.append(
            {
                "date": str(row.get("announce_date", ""))[:10],
                "symbol": symbol,
                "title": title[:120],
                "rule_score": rule_score,
                "llm_score": llm_detail.emotional_score,
                "llm_confidence": llm_detail.confidence,
                "category": str(row.get("category", "")),
            }
        )
    return pd.DataFrame(records)


def score_forecasts_both(symbol: str) -> pd.DataFrame:
    """对单只股票的业绩预告跑 LLM + 词典法。"""
    from analysis_v2.data.news.sentiment_scorer import score_sentiment

    fcast_df = ds.get_performance_forecast(symbol)
    if fcast_df.empty:
        return pd.DataFrame()

    from analysis_v2.data.news.scorers import ForecastLLMScorer

    llm_scorer = ForecastLLMScorer(fallback_to_rule=False)
    records = []
    for _, row in fcast_df.iterrows():
        forecast_type = str(row.get("forecast_type", ""))
        title = f"业绩预告: {forecast_type}"
        rule_score = score_sentiment(title)
        ctx = {
            "forecast_type": forecast_type,
            "net_profit_lower": row.get("net_profit_lower"),
            "net_profit_upper": row.get("net_profit_upper"),
            "change_ratio_lower": row.get("change_ratio_lower"),
            "change_ratio_upper": row.get("change_ratio_upper"),
        }
        llm_detail = llm_scorer.score_detailed(title, ctx)
        records.append(
            {
                "date": str(row.get("announce_date", ""))[:10],
                "symbol": symbol,
                "forecast_type": forecast_type,
                "rule_score": rule_score,
                "llm_score": llm_detail.emotional_score,
                "llm_confidence": llm_detail.confidence,
            }
        )
    return pd.DataFrame(records)


def build_daily_factor(
    scored: pd.DataFrame,
    score_col: str,
    date_col: str = "date",
    symbol_col: str | None = "symbol",
) -> pd.DataFrame:
    """聚合评分 DataFrame 为日频因子面板 (date x symbol)。"""
    if scored.empty:
        return pd.DataFrame()
    df = scored.copy()
    df["date"] = pd.to_datetime(df[date_col]).dt.normalize()
    if symbol_col and symbol_col in df.columns:
        daily = df.groupby(["date", symbol_col])[score_col].mean().reset_index()
        panel = daily.pivot(index="date", columns=symbol_col, values=score_col)
    else:
        daily = df.groupby("date")[score_col].mean()
        panel = daily.to_frame(name="score")
    return panel.sort_index()


def compute_ic(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> dict:
    """计算截面 Spearman IC 统计量。"""
    if factor_panel.empty or returns_panel.empty:
        return {"mean_ic": np.nan, "ir": np.nan}
    common_dates = factor_panel.index.intersection(returns_panel.index)
    if len(common_dates) < 10:
        return {"mean_ic": np.nan, "ir": np.nan}
    from scipy.stats import spearmanr

    ic_series = []
    for dt in common_dates:
        f_row = factor_panel.loc[dt].dropna()
        r_row = returns_panel.loc[dt].dropna()
        common_cols = f_row.index.intersection(r_row.index)
        if len(common_cols) < 10:
            continue
        ic, _ = spearmanr(f_row[common_cols], r_row[common_cols])
        if not np.isnan(ic):
            ic_series.append(ic)
    if not ic_series:
        return {"mean_ic": np.nan, "ir": np.nan}
    ic_arr = np.array(ic_series)
    mean_ic = float(np.mean(ic_arr))
    std_ic = float(np.std(ic_arr))
    return {
        "mean_ic": round(mean_ic, 4),
        "std_ic": round(std_ic, 4),
        "ir": round(mean_ic / std_ic, 4) if std_ic > 0 else np.nan,
        "positive_rate": round(float((ic_arr > 0).mean()), 4),
        "n_obs": len(ic_arr),
    }


def main():
    stocks = pick_stocks(10)
    logger.info("Selected stocks: %s", stocks)
    start_date = "2024-01-01"
    end_date = "2026-07-13"
    results: dict[str, dict] = {}

    # Phase 1: News (single-series IC)
    logger.info("=== Phase 1: News ===")
    news_scored = score_news_both("wallstreetcn-quick", limit=200)
    logger.info("News scored: %d items", len(news_scored))
    if not news_scored.empty:
        rule_panel = build_daily_factor(news_scored, "rule_score", symbol_col=None)
        llm_panel = build_daily_factor(news_scored, "llm_score", symbol_col=None)
        try:
            from analysis_v2.core import FactorCache

            cache = FactorCache()
            ohlcv = cache.load_market_panel(start_date, end_date)
            close = ohlcv["close"]
            mkt_ret = close.mean(axis=1).pct_change(5).shift(-5).dropna()
        except Exception:
            mkt_ret = pd.Series(dtype=float)
        if not mkt_ret.empty and not rule_panel.empty and not llm_panel.empty:
            import scipy.stats

            common = rule_panel.index.intersection(llm_panel.index).intersection(
                mkt_ret.index
            )
            if len(common) >= 10:
                r_sc = rule_panel.loc[common].iloc[:, 0]
                l_sc = llm_panel.loc[common].iloc[:, 0]
                m = mkt_ret.loc[common]
                r_ic, _ = scipy.stats.spearmanr(r_sc, m)
                l_ic, _ = scipy.stats.spearmanr(l_sc, m)
                results["news"] = {
                    "rule_ic5d": round(float(r_ic), 4),
                    "llm_ic5d": round(float(l_ic), 4),
                    "n_dates": len(common),
                    "n_items": len(news_scored),
                }
                logger.info("News: rule_IC5d=%.4f, llm_IC5d=%.4f", r_ic, l_ic)

    # Phase 2: Announcements (cross-sectional IC)
    logger.info("=== Phase 2: Announcements ===")
    all_ann = []
    for sym in stocks:
        try:
            df = score_announcements_both(sym, limit=50)
            if not df.empty:
                all_ann.append(df)
        except Exception as e:
            logger.warning("  %s: error: %s", sym, e)
    if all_ann:
        ann_combined = pd.concat(all_ann, ignore_index=True)
        ann_rule = build_daily_factor(ann_combined, "rule_score", symbol_col="symbol")
        ann_llm = build_daily_factor(ann_combined, "llm_score", symbol_col="symbol")
        try:
            from analysis_v2.core import FactorCache

            cache = FactorCache()
            ohlcv = cache.load_market_panel(start_date, end_date)
            close = ohlcv["close"]
            rets = close.pct_change(5).shift(-5)
        except Exception:
            rets = pd.DataFrame()
        if not rets.empty:
            results["announcement"] = {
                "rule": compute_ic(ann_rule, rets),
                "llm": compute_ic(ann_llm, rets),
                "n_symbols": len(ann_combined["symbol"].unique()),
                "n_items": len(ann_combined),
            }

    # Phase 3: Forecasts (cross-sectional IC)
    logger.info("=== Phase 3: Forecasts ===")
    all_fc = []
    for sym in stocks:
        try:
            df = score_forecasts_both(sym)
            if not df.empty:
                all_fc.append(df)
        except Exception as e:
            logger.warning("  %s: error: %s", sym, e)
    if all_fc:
        fc_combined = pd.concat(all_fc, ignore_index=True)
        fc_rule = build_daily_factor(fc_combined, "rule_score", symbol_col="symbol")
        fc_llm = build_daily_factor(fc_combined, "llm_score", symbol_col="symbol")
        try:
            from analysis_v2.core import FactorCache

            cache = FactorCache()
            ohlcv = cache.load_market_panel(start_date, end_date)
            close = ohlcv["close"]
            rets = close.pct_change(5).shift(-5)
        except Exception:
            rets = pd.DataFrame()
        if not rets.empty:
            results["forecast"] = {
                "rule": compute_ic(fc_rule, rets),
                "llm": compute_ic(fc_llm, rets),
                "n_symbols": len(fc_combined["symbol"].unique()),
                "n_items": len(fc_combined),
            }

    # Output
    report = {"run_id": RUN_ID, "stocks": stocks, "results": results}
    report_path = OUTPUT_DIR / "result.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str)
    )
    logger.info("Result: %s", report_path)

    print("\n" + "=" * 60)
    print("LLM vs Rule Scoring Comparison")
    print("=" * 60)
    for domain, r in results.items():
        print(f"\n--- {domain} ---")
        for k, v in r.items():
            if isinstance(v, dict):
                print(
                    f"  {k}: mean_IC={v.get('mean_ic', np.nan):.4f}, IR={v.get('ir', np.nan):.4f}, n={v.get('n_obs', '?')}"
                )
            else:
                print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
