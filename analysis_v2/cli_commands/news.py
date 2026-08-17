"""News domain — 新闻概念发现、板块聚合、板块排名、原始事件采集、盘后扫描

子命令:
  discover-concepts  LLM 发现热点概念
  sector-rank       查看板块新闻排名
  concept-heat      查看概念热度排名
  collect-raw       采集快讯/政策新闻原始流(akshare+tushare)落盘 news_raw
  afterhours-scan   盘后公告 LLM 打分 → 次日观察单 + 信号账本
"""

from __future__ import annotations

import argparse
import json
import logging
import time

logger = logging.getLogger(__name__)


def _cmd_discover_concepts(args: argparse.Namespace) -> int:
    from ..data.news.concept_extractor import discover_concepts

    logger.info("discovering concepts via LLM...")
    concepts = discover_concepts()
    if not concepts:
        print("No concepts discovered.")
        return 1
    print(f"\nDiscovered {len(concepts)} concepts:")
    for i, c in enumerate(concepts, 1):
        print(f"  {i:2d}. {c}")
    return 0


def _cmd_sector_rank(args: argparse.Namespace) -> int:
    from ..data.news.sector_aggregator import aggregate_industry_sentiment

    date = args.date
    level = args.level
    df = aggregate_industry_sentiment(date, level=level)
    if df.empty:
        print(f"No data for {date}")
        return 1

    df = df.sort_values("sentiment_mean", ascending=False)
    if args.json:
        out = df.head(args.top).to_dict(orient="records")
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"\n{'=' * 80}")
        print(f"  板块新闻排名 ({level}) — {date}")
        print(f"{'=' * 80}")
        print(
            f"{'排名':>4} {'板块':<16} {'情感均值':>8} {'覆盖率':>8} {'积极比':>8} {'新闻量':>8}"
        )
        print("-" * 80)
        for i, (_, row) in enumerate(df.head(args.top).iterrows(), 1):
            print(
                f"{i:4d} {row['industry']:<16} "
                f"{row['sentiment_mean']:>8.4f} "
                f"{row['coverage_ratio']:>8.2%} "
                f"{row['positive_ratio']:>8.2%} "
                f"{row['news_volume_total']:>8d}"
            )
        print("-" * 80)
    return 0


def _cmd_concept_heat(args: argparse.Namespace) -> int:
    from ..data.news.concept_extractor import compute_concept_heat, load_concepts

    concepts = load_concepts()
    if args.concepts:
        concepts = [c.strip() for c in args.concepts.split(",")]

    if not concepts:
        print("No concepts available. Run 'analysis-v2 news discover-concepts' first.")
        return 1

    df = compute_concept_heat(args.date, concepts=concepts)
    if df.empty:
        print(f"No data for {args.date}")
        return 1

    if args.json:
        out = df.head(args.top).to_dict(orient="records")
        print(json.dumps(out, indent=2, ensure_ascii=False, default=str))
    else:
        print(f"\n{'=' * 70}")
        print(f"  概念热度排名 — {args.date}")
        print(f"{'=' * 70}")
        print(
            f"{'排名':>4} {'概念':<16} {'提及量':>6} {'热度比':>8} {'情感':>8} {'涉及股票':>6}"
        )
        print("-" * 70)
        for i, (_, row) in enumerate(df.head(args.top).iterrows(), 1):
            stocks = row.get("related_stocks", []) or []
            print(
                f"{i:4d} {row['concept']:<16} "
                f"{row['mention_count']:>6d} "
                f"{row['heat_ratio']:>8.2%} "
                f"{row['sentiment_mean']:>8.4f} "
                f"{len(stocks):>6d}"
            )
        print("-" * 70)
    return 0


def _cmd_collect_raw(args: argparse.Namespace) -> int:
    from ..data.news.raw_collector import RawNewsCollector

    sources = [s.strip() for s in args.sources.split(",")] if args.sources else None
    collector = RawNewsCollector(ak_sources=sources, use_tushare=not args.no_tushare)

    if not args.loop:
        n = collector.poll_once(with_policy=args.with_policy)
        print(f"news collect-raw: +{n} new items")
        return 0

    print(f"news collect-raw: 常驻轮询开始 (interval={args.interval}s, Ctrl-C 退出)")
    try:
        while True:
            try:
                n = collector.poll_once(with_policy=args.with_policy)
                if n:
                    logger.info("news_raw poll: +%d", n)
            except Exception as e:
                logger.warning("collect-raw poll failed: %s", e)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nnews collect-raw: 已停止")
        return 0


def _cmd_afterhours_scan(args: argparse.Namespace) -> int:
    from datetime import datetime, timedelta, timezone
    from pathlib import Path

    import pandas as pd

    from ..attribution.signal_ledger import SignalLedger
    from ..core.config import TEMP_REPORTS_DIR
    from ..data.news.scorers import AnnouncementLLMScorer

    _sh_tz = timezone(timedelta(hours=8), name="Asia/Shanghai")
    scan_date = args.date or datetime.now(_sh_tz).strftime("%Y-%m-%d")

    from ..data import build_production_view

    ds = build_production_view()
    ann = ds.get_stock_announcement(
        end_date=scan_date, start_date=scan_date, limit=2000
    )
    if ann is None or ann.empty:
        print(f"afterhours-scan: no announcements for {scan_date}")
        return 0

    scorer = AnnouncementLLMScorer()
    scored = scorer.score_dataframe(
        ann, text_column="title", context_columns=["category", "symbol"]
    )

    valid = scored[~scored["llm_is_fallback"]]
    watchlist = (
        valid[valid["llm_emotional_score"] >= 0.6]
        .sort_values("llm_emotional_score", ascending=False)
        .head(args.top)
    )
    negative = (
        valid[valid["llm_emotional_score"] <= -0.6]
        .sort_values("llm_emotional_score")
        .head(args.top)
    )
    fallback_ratio = float(scored["llm_is_fallback"].mean()) if len(scored) else 0.0

    ts = pd.Timestamp(f"{scan_date} 19:30:00")
    with SignalLedger() as ledger:
        for _, row in watchlist.iterrows():
            ledger.record(
                ts=ts,
                symbol=str(row.get("symbol", "")),
                signal_name="afterhours_announce_pos",
                direction="buy",
                strength=min(1.0, abs(row["llm_emotional_score"])),
                source="afterhours",
                is_llm=True,
                llm_fallback=False,
                metadata={
                    "title": str(row.get("title", ""))[:120],
                    "llm_score": float(row["llm_emotional_score"]),
                    "prompt_version": scorer.PROMPT_VERSION,
                },
            )
        for _, row in negative.iterrows():
            ledger.record(
                ts=ts,
                symbol=str(row.get("symbol", "")),
                signal_name="afterhours_announce_neg",
                direction="sell",
                strength=min(1.0, abs(row["llm_emotional_score"])),
                source="afterhours",
                is_llm=True,
                llm_fallback=False,
                metadata={
                    "title": str(row.get("title", ""))[:120],
                    "llm_score": float(row["llm_emotional_score"]),
                    "prompt_version": scorer.PROMPT_VERSION,
                },
            )

    print(f"\n{'=' * 70}")
    print(f"  盘后公告扫描 — {scan_date}")
    print(f"{'=' * 70}")
    print(f"  公告总数: {len(scored)}   LLM fallback 占比: {fallback_ratio:.1%}")
    print(
        f"  Watchlist (score>=0.6): {len(watchlist)}   负面警报 (score<=-0.6): {len(negative)}"
    )
    print("-" * 70)

    out_dir = Path(TEMP_REPORTS_DIR) / "afterhours"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{scan_date}.md"
    lines = [
        f"# 盘后公告扫描 — {scan_date}\n",
        f"公告总数: {len(scored)}  LLM fallback 占比: {fallback_ratio:.1%}\n",
        "\n## Watchlist（正面, score>=0.6）\n",
        "| symbol | name | score | title |\n|---|---|---:|---|\n",
    ]
    for _, row in watchlist.iterrows():
        lines.append(
            f"| {row.get('symbol', '')} | {row.get('name', '')} | "
            f"{row['llm_emotional_score']:+.2f} | {str(row.get('title', ''))[:60]} |\n"
        )
    lines.append("\n## 负面警报（score<=-0.6）\n")
    lines.append("| symbol | name | score | title |\n|---|---|---:|---|\n")
    for _, row in negative.iterrows():
        lines.append(
            f"| {row.get('symbol', '')} | {row.get('name', '')} | "
            f"{row['llm_emotional_score']:+.2f} | {str(row.get('title', ''))[:60]} |\n"
        )
    from analysis_v2.core.md2html import write_md_and_html

    write_md_and_html(out_path, "".join(lines))
    print(f"  报告已写入: {out_path}")
    print(
        "  已记入信号账本 (source=afterhours)，次日可用 attribution ledger-backfill 回填"
    )
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("news", help="新闻分析: 概念发现、板块排名、概念热度")
    sub = p.add_subparsers(dest="news_command", required=True)

    # discover-concepts
    d = sub.add_parser("discover-concepts", help="LLM 从近期新闻发现热点概念")
    d.set_defaults(handler=_cmd_discover_concepts)

    # sector-rank
    r = sub.add_parser("sector-rank", help="查看板块新闻排名")
    r.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD (默认今天)")
    r.add_argument(
        "--level",
        type=str,
        default="sw_l1",
        choices=["sw_l1", "sw_l2"],
        help="行业级别",
    )
    r.add_argument("--top", type=int, default=10, help="显示前 N 个板块")
    r.add_argument("--json", action="store_true", help="JSON 格式输出")
    r.set_defaults(handler=_cmd_sector_rank)

    # collect-raw
    cr = sub.add_parser(
        "collect-raw", help="采集快讯/政策新闻原始流(akshare+tushare)落盘 news_raw"
    )
    cr.add_argument("--loop", action="store_true", help="常驻轮询")
    cr.add_argument("--interval", type=int, default=300, help="轮询间隔秒 (默认 300)")
    cr.add_argument("--with-policy", action="store_true", help="含 tushare 政策新闻")
    cr.add_argument(
        "--no-tushare", action="store_true", help="禁用 tushare 源，仅用 akshare"
    )
    cr.add_argument(
        "--sources",
        type=str,
        default=None,
        help="akshare 快讯源，逗号分隔 (默认 cls,em,sina,futu,ths)",
    )
    cr.set_defaults(handler=_cmd_collect_raw)

    # afterhours-scan
    ah = sub.add_parser(
        "afterhours-scan", help="盘后公告 LLM 打分 → 次日观察单 + 信号账本"
    )
    ah.add_argument(
        "--date", type=str, default=None, help="扫描日期 YYYY-MM-DD (默认今天)"
    )
    ah.add_argument("--top", type=int, default=30, help="watchlist/负面警报各取前 N 条")
    ah.set_defaults(handler=_cmd_afterhours_scan)

    # concept-heat
    c = sub.add_parser("concept-heat", help="查看概念热度排名")
    c.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD (默认今天)")
    c.add_argument(
        "--concepts",
        type=str,
        default=None,
        help="逗号分隔的概念列表 (默认使用已存储的)",
    )
    c.add_argument("--top", type=int, default=15, help="显示前 N 个概念")
    c.add_argument("--json", action="store_true", help="JSON 格式输出")
    c.set_defaults(handler=_cmd_concept_heat)
