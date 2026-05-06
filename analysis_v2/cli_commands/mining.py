"""Mining domain — genetic mining, champion registry, dedup."""

import argparse
import json
import logging

from ._utils import _print_table

logger = logging.getLogger(__name__)


def _cmd_run(args: argparse.Namespace) -> int:
    from analysis_v2.mining import GeneticMiner
    from analysis_v2.mining.pipeline import mine_and_evaluate, run_mining_pipeline

    if args.pipeline:
        result = run_mining_pipeline(
            population_size=args.population,
            generations=args.generations,
            top_n=args.top,
            start_date=args.start,
            end_date=args.end,
        )
    else:
        miner = GeneticMiner(
            population_size=args.population,
            generations=args.generations,
        )
        result = miner.run()

    if args.json:
        print(json.dumps(result.to_dict() if hasattr(result, "to_dict") else result, indent=2))
    else:
        print(f"\n=== Mining Result ===")
        if hasattr(result, "factors"):
            print(f"  Factors found: {len(result.factors)}")
            for f in result.factors[:10]:
                print(f"    - {f}")
        elif hasattr(result, "champions"):
            print(f"  Champions: {len(result.champions)}")
            for c in result.champions[:10]:
                print(f"    - {c}")
        else:
            print(result)
    return 0


def _cmd_champions(args: argparse.Namespace) -> int:
    from analysis_v2.mining import ChampionRegistry

    registry = ChampionRegistry()
    champions = registry.list_top(args.top or 20)

    if args.json:
        out = [c.to_dict() if hasattr(c, "to_dict") else {"name": c} for c in champions]
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(f"\nChampion Factors (top {args.top or 20}):")
        for i, c in enumerate(champions, 1):
            name = c.name if hasattr(c, "name") else str(c)
            score = getattr(c, "score", "")
            print(f"  {i:3d}. {name}  (score: {score})")
    return 0


def _cmd_dedup(args: argparse.Namespace) -> int:
    from analysis_v2.mining import dedup_by_correlation

    result = dedup_by_correlation(threshold=args.threshold, date=args.date)

    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        removed = len(result.get("removed", []))
        kept = len(result.get("kept", []))
        print(f"\nDedup (threshold={args.threshold}):")
        print(f"  Kept:   {kept}")
        print(f"  Removed: {removed}")
        if "kept" in result:
            print(f"\nKept factors:")
            for f in result["kept"]:
                print(f"  - {f}")
    return 0


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("mining", help="因子挖掘：遗传挖掘/冠军因子/去重")
    p.add_argument("--json", action="store_true", help="输出 JSON 格式")
    sub = p.add_subparsers(dest="action", required=True)

    pr = sub.add_parser("run", help="运行因子挖掘")
    pr.add_argument("--population", type=int, default=200, help="种群大小")
    pr.add_argument("--generations", type=int, default=50, help="迭代代数")
    pr.add_argument("--top", type=int, default=10, help="保留前N个因子")
    pr.add_argument("--pipeline", action="store_true", help="使用完整 pipeline 模式")
    pr.add_argument("--start", type=str, help="起始日期")
    pr.add_argument("--end", type=str, help="截止日期")
    pr.set_defaults(handler=_cmd_run)

    pc = sub.add_parser("champions", help="列出冠军因子")
    pc.add_argument("--top", type=int, default=20, help="展示数量")
    pc.set_defaults(handler=_cmd_champions)

    pd = sub.add_parser("dedup", help="因子去重")
    pd.add_argument("--threshold", type=float, default=0.7, help="相关性阈值")
    pd.add_argument("--date", type=str, help="日期")
    pd.set_defaults(handler=_cmd_dedup)
