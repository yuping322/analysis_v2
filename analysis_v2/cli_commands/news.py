"""News domain — 新闻概念发现、板块聚合、板块排名

子命令:
  discover-concepts  LLM 发现热点概念
  sector-rank       查看板块新闻排名
  concept-heat      查看概念热度排名
"""

from __future__ import annotations

import argparse
import json
import logging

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
        print(f"\n{'='*80}")
        print(f"  板块新闻排名 ({level}) — {date}")
        print(f"{'='*80}")
        print(f"{'排名':>4} {'板块':<16} {'情感均值':>8} {'覆盖率':>8} {'积极比':>8} {'新闻量':>8}")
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
        print(f"\n{'='*70}")
        print(f"  概念热度排名 — {args.date}")
        print(f"{'='*70}")
        print(f"{'排名':>4} {'概念':<16} {'提及量':>6} {'热度比':>8} {'情感':>8} {'涉及股票':>6}")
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


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("news", help="新闻分析: 概念发现、板块排名、概念热度")
    sub = p.add_subparsers(dest="news_command", required=True)

    # discover-concepts
    d = sub.add_parser("discover-concepts", help="LLM 从近期新闻发现热点概念")
    d.set_defaults(handler=_cmd_discover_concepts)

    # sector-rank
    r = sub.add_parser("sector-rank", help="查看板块新闻排名")
    r.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD (默认今天)")
    r.add_argument("--level", type=str, default="sw_l1", choices=["sw_l1", "sw_l2"], help="行业级别")
    r.add_argument("--top", type=int, default=10, help="显示前 N 个板块")
    r.add_argument("--json", action="store_true", help="JSON 格式输出")
    r.set_defaults(handler=_cmd_sector_rank)

    # concept-heat
    c = sub.add_parser("concept-heat", help="查看概念热度排名")
    c.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD (默认今天)")
    c.add_argument("--concepts", type=str, default=None, help="逗号分隔的概念列表 (默认使用已存储的)")
    c.add_argument("--top", type=int, default=15, help="显示前 N 个概念")
    c.add_argument("--json", action="store_true", help="JSON 格式输出")
    c.set_defaults(handler=_cmd_concept_heat)
