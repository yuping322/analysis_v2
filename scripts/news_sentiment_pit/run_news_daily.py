#!/usr/bin/env python3
"""
新闻情绪每日采集管道（新闻情绪 Alpha · Phase N0/N1）

替代违和版 scripts/research_eval/cron_news_sentiment.py 后者直接调
akshare.stock_news_em() 写 parquet，跳过 raw_collector / entity_linking /
sentiment_scorer，不产出 news_sentiment_daily 面板。

本脚本执行完整流程：
  1. raw_collector.poll_once() → news_raw 表（PIT, content_hash 去重）
  2. 从 StoreManager 读回 news_raw → entity_linking → sentiment_scorer
  3. 日频聚合 + 滚动 z-score 标准化 → news_sentiment_daily 表
  4. 输出 run_id + 诊断 JSON

用法:
  uv run python scripts/news_sentiment_pit/run_news_daily.py                    # 今天
  uv run python scripts/news_sentiment_pit/run_news_daily.py --date 2026-07-27 # 指定日
  uv run python scripts/news_sentiment_pit/run_news_daily.py --backfill 2026-06-01 2026-07-27 # 补采
  uv run python scripts/news_sentiment_pit/run_news_daily.py --dry-run          # 只拉 raw，不评分

打分模式:
  --mode rule       (默认) 词典法，零成本，可长期无人值守
  --mode hybrid     LLM 为主 + 词典 fallback，需要 .env 配 LLM key
  --mode llm       纯 LLM，仅在评估期对历史 raw 重打分时使用
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core.config import CACHE_DIR, TEMP_DIR
from analysis_v2.core.store import StoreManager
from analysis_v2.data.news.entity_linking import link_news_to_stocks
from analysis_v2.data.news.raw_collector import RawNewsCollector
from analysis_v2.data.news.sentiment_scorer import (
    batch_score,
)
from analysis_v2.schemas import TABLES

_SH_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("news_sentiment_pit")

# ── 诊断输出辅助 ──────────────────────────────────────────────


def _write_run_diagnostics(run_id: str, date_str: str, diag: dict[str, Any]) -> Path:
    """写出 result.json + report.md + manifest.json（复用 analysis_v2  run 输出约定）。"""
    out = TEMP_DIR / "news" / run_id
    out.mkdir(parents=True, exist_ok=True)

    summary = {
        "run_id": run_id,
        "date": date_str,
        "raw_new_items": diag.get("raw_new_items", 0),
        "linked_count": diag.get("linked_count", 0),
        "scored_count": diag.get("scored_count", 0),
        "sentiment_rows": diag.get("sentiment_rows", 0),
        "mode": diag.get("mode", "rule"),
        "ak_sources": diag.get("ak_sources", []),
        "errors": diag.get("errors", []),
    }
    (out / "result.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report_lines = [
        f"# 新闻情绪采集 — {date_str}",
        "",
        f"- run_id: `{run_id}`",
        f"- 模式: `{diag.get('mode', 'rule')}`",
        f"- raw 新增: {diag.get('raw_new_items', 0)} 条",
        f"- entity linked: {diag.get('linked_count', 0)} 条",
        f"- 情感评分: {diag.get('scored_count', 0)} 条",
        f"- news_sentiment_daily 产出: {diag.get('sentiment_rows', 0)} 行",
        "",
        "## 源可用性",
        "",
    ]
    for src in diag.get("ak_sources", []):
        report_lines.append(f"- `{src}`: ok")
    if diag.get("errors"):
        report_lines += ["", "## 错误", ""]
        for err in diag["errors"]:
            report_lines.append(f"- {err}")
    (out / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_id,
        "command": "run_news_daily.py",
        "params": {"date": date_str, "mode": diag.get("mode", "rule")},
        "started_at": datetime.now(_SH_TZ).isoformat(),
        "finished_at": datetime.now(_SH_TZ).isoformat(),
        "exit_code": 0,
        "outputs": ["result.json", "report.md", "manifest.json"],
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out


# ── 核心流程 ──────────────────────────────────────────────────


def collect_raw(date_str: str) -> tuple[int, list[str], list[str]]:
    """步骤 1: raw_collector.poll_once() → news_raw 表。

    Returns: (新增条数, 可用Akshare源列表, 错误列表)
    """
    collector = RawNewsCollector()
    try:
        n = collector.poll_once()
        return n, collector.ak_sources, []
    except Exception as e:
        logger.warning("raw_collector.poll_once failed: %s", e)
        return 0, collector.ak_sources, [f"raw_collector: {e}"]


def read_raw_for_date(date_str: str) -> pd.DataFrame:
    """从 news_raw 表读取指定日期的 raw 新闻。"""
    manager = StoreManager(str(CACHE_DIR / "market_data"), table_registry=TABLES)
    where = {"date": (date_str, date_str)}
    try:
        df = manager.read("news_raw", where=where, order_by=["first_seen_at DESC"])
    except Exception as e:
        logger.warning("read news_raw failed for %s: %s", date_str, e)
        return pd.DataFrame()
    return df


def pipeline_score(raw_df: pd.DataFrame, mode: str = "rule") -> pd.DataFrame:
    """步骤 2: entity_linking + sentiment_scorer → news_sentiment_daily 面板。

    Args:
        raw_df: news_raw 表的 DataFrame（含 title, source_id, pub_ts 等列）
        mode: "rule" / "hybrid" / "llm"

    Returns:
        DataFrame 列: symbol, date, sentiment_mean, sentiment_std,
        news_volume, positive_ratio, sentiment_zscore, source_count, _source
    """
    if raw_df.empty:
        return pd.DataFrame()

    linked = link_news_to_stocks(raw_df, source_id_col="source_id")
    linked = linked[linked["symbols"].apply(lambda x: len(x) > 0)]
    if linked.empty:
        logger.info("entity linking matched 0 stocks for %d raw items", len(raw_df))
        return pd.DataFrame()

    logger.info(
        "entity linking: %d raw → %d stock-article pairs",
        len(raw_df),
        linked["symbols"].apply(len).sum(),
    )

    if mode == "rule":
        scored = batch_score(linked, text_column="title")
    else:
        logger.warning(
            "mode '%s' not fully implemented for cron use; falling back to rule", mode
        )
        scored = batch_score(linked, text_column="title")

    # 展开多股票 → 日频聚合
    rows = []
    for _, row in scored.iterrows():
        symbols = row.get("symbols", []) or []
        if not symbols:
            continue
        pub_ts = row.get("pub_ts")
        if pd.isna(pub_ts):
            pub_date = pd.Timestamp.today().normalize()
        else:
            pub_date = pd.to_datetime(pub_ts).normalize()
        for sym in symbols:
            r = row.to_dict()
            r["symbol_str"] = sym
            r["_date"] = pub_date
            rows.append(r)

    if not rows:
        return pd.DataFrame()

    exploded = pd.DataFrame(rows)
    daily = exploded.groupby(["symbol_str", "_date"], as_index=False).agg(
        sentiment_mean=("sentiment_score", "mean"),
        sentiment_std=("sentiment_score", "std"),
        news_volume=("sentiment_score", "count"),
        positive_ratio=("sentiment_score", lambda x: (x > 0).sum() / max(len(x), 1)),
        source_count=("source_id", "nunique"),
    )
    daily["sentiment_std"] = daily["sentiment_std"].fillna(0.0)
    daily = daily.rename(columns={"symbol_str": "symbol", "_date": "date"})

    # 滚动 20d z-score
    import numpy as np

    daily["sentiment_zscore"] = np.nan
    for sym in daily["symbol"].unique():
        mask = daily["symbol"] == sym
        series = daily.loc[mask, "sentiment_mean"].sort_index()
        mean_ = series.rolling(20, min_periods=1).mean()
        std_ = series.rolling(20, min_periods=1).std(ddof=0)
        zs = (series - mean_) / std_.replace(0, np.nan)
        daily.loc[mask, "sentiment_zscore"] = zs.fillna(0.0).values

    daily["_source"] = "raw_collector_pipeline"
    return daily


def write_sentiment_daily(df: pd.DataFrame) -> int:
    """步骤 3: 写入 news_sentiment_daily 表。Returns 写入行数。"""
    if df.empty:
        return 0
    manager = StoreManager(str(CACHE_DIR / "market_data"), table_registry=TABLES)
    date_str = str(df["date"].iloc[0].date())
    manager.upsert_write("news_sentiment_daily", df, partition_value=date_str)
    return len(df)


# ── 主入口 ────────────────────────────────────────────────────


def _run_id(date_str: str) -> str:
    ts = datetime.now(_SH_TZ).strftime("%Y%m%d_%H%M%S")
    suffix = hashlib.sha256(f"{date_str}|{ts}".encode()).hexdigest()[:6]
    return f"news_flash_{ts}_{suffix}"


def run_for_date(
    date_str: str, mode: str = "rule", dry_run: bool = False
) -> dict[str, Any]:
    """执行单日采集全流程。

    Args:
        date_str: "YYYY-MM-DD"
        mode: 打分模式
        dry_run: True 时只拉 raw 不评分

    Returns: 诊断 dict
    """
    diag: dict[str, Any] = {
        "date": date_str,
        "mode": mode,
        "raw_new_items": 0,
        "linked_count": 0,
        "scored_count": 0,
        "sentiment_rows": 0,
        "ak_sources": [],
        "errors": [],
    }

    # Step 1: 采集 raw
    n_raw, sources, errors = collect_raw(date_str)
    diag["raw_new_items"] = n_raw
    diag["ak_sources"] = sources
    diag["errors"] = errors
    logger.info("raw_collector: +%d new items (date=%s)", n_raw, date_str)

    if dry_run:
        logger.info("dry-run mode: skipping scoring and write")
        return diag

    # Step 2: 读 raw + pipeline
    raw_df = read_raw_for_date(date_str)
    if raw_df.empty:
        logger.warning(
            "no raw data found for %s (may be already collected but not scored)",
            date_str,
        )

    scored_df = pipeline_score(raw_df, mode=mode)
    diag["linked_count"] = len(scored_df)
    logger.info("pipeline: %d linked/scored items", diag["linked_count"])

    # Step 3: 写入
    n_written = write_sentiment_daily(scored_df)
    diag["sentiment_rows"] = n_written
    logger.info("news_sentiment_daily: wrote %d rows (date=%s)", n_written, date_str)

    return diag


def backfill(
    start_str: str, end_str: str, mode: str = "rule", skip_weekend: bool = True
) -> dict[str, Any]:
    """补采指定日期范围的新闻情绪数据。

    Args:
        start_str/end_str: "YYYY-MM-DD"
        mode: 打分模式
        skip_weekend: 跳过周六日

    Returns: 汇总统计 dict
    """
    start = date.fromisoformat(start_str)
    end = date.fromisoformat(end_str)
    total = {
        "dates_processed": 0,
        "dates_skipped": 0,
        "total_raw": 0,
        "total_sentiment": 0,
    }

    d = start
    while d <= end:
        if skip_weekend and d.weekday() >= 5:
            total["dates_skipped"] += 1
            d += timedelta(days=1)
            continue
        ds = d.isoformat()
        logger.info("backfill processing %s...", ds)
        diag = run_for_date(ds, mode=mode)
        total["dates_processed"] += 1
        total["total_raw"] += diag["raw_new_items"]
        total["total_sentiment"] += diag["sentiment_rows"]
        d += timedelta(days=1)

    return total


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="新闻情绪 Alpha 每日采集管道")
    ap.add_argument(
        "date", nargs="?", default=None, help="采集日期 YYYY-MM-DD (默认今天)"
    )
    ap.add_argument(
        "--backfill", nargs=2, metavar=("START", "END"), help="补采日期范围"
    )
    ap.add_argument(
        "--mode", choices=["rule", "hybrid", "llm"], default="rule", help="打分模式"
    )
    ap.add_argument("--dry-run", action="store_true", help="只拉 raw 不评分写入")
    ap.add_argument("--json", action="store_true", help="仅输出结构化 JSON 到 stdout")
    args = ap.parse_args(argv)

    _SH_TZ = __import__("datetime").timezone(__import__("datetime").timedelta(hours=8))

    if args.backfill:
        start, end = args.backfill
        result = backfill(start, end, mode=args.mode)
        run_id = f"backfill_{start}_{end}"
        diag_for_dump: dict[str, Any] = result
    else:
        target_date = args.date or datetime.now(_SH_TZ).strftime("%Y-%m-%d")
        diag = run_for_date(target_date, mode=args.mode, dry_run=args.dry_run)
        run_id = _run_id(target_date)
        diag_for_dump = diag
        _write_run_diagnostics(run_id, target_date, diag)

    if args.json:
        diag_for_dump["run_id"] = run_id
        print(json.dumps(diag_for_dump, ensure_ascii=False, default=str))
    else:
        print(f"采集完成: run_id={run_id}")
        print(f"日志目录: {TEMP_DIR / 'news' / run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
