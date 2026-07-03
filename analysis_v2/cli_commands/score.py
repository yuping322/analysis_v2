"""Score domain — ETF/fund/portfolio/crowding scoring.

New glue code that wraps analysis_v2.scoring public API.
Only file in the CLI restructuring with new logic.
"""

from __future__ import annotations

import argparse
import logging
import sys

logger = logging.getLogger(__name__)


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("score", help="评分：ETF / 主动基金 / 组合评估 / 拥挤度")
    score_sub = p.add_subparsers(dest="score_action", required=True)

    etf_p = score_sub.add_parser("etf", help="ETF 综合评价")
    etf_p.add_argument("--category", type=str, default=None, help="ETF 品类过滤")
    etf_p.add_argument("--top", type=int, default=10, help="显示前 N 只")
    etf_p.add_argument("--json", action="store_true")
    etf_p.set_defaults(handler=_cmd_score_etf)

    fund_p = score_sub.add_parser("fund", help="主动基金综合评价")
    fund_p.add_argument("--category", type=str, default=None, help="基金品类过滤")
    fund_p.add_argument("--top", type=int, default=10)
    fund_p.add_argument("--json", action="store_true")
    fund_p.set_defaults(handler=_cmd_score_fund)

    port_p = score_sub.add_parser("portfolio", help="四维度组合评估")
    port_p.add_argument("--start", type=str, default=None, help="起始日期")
    port_p.add_argument("--end", type=str, default=None, help="结束日期")
    port_p.add_argument("--pool", type=str, default=None, help="股票池")
    port_p.add_argument("--json", action="store_true")
    port_p.set_defaults(handler=_cmd_score_portfolio)

    crowd_p = score_sub.add_parser("crowding", help="策略拥挤度分析")
    crowd_p.add_argument("--start", type=str, default=None, help="起始日期")
    crowd_p.add_argument("--end", type=str, default=None, help="结束日期")
    crowd_p.add_argument("--json", action="store_true")
    crowd_p.set_defaults(handler=_cmd_score_crowding)


def _cmd_score_etf(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring.etf.scorer import ETFEvaluator
        evaluator = ETFEvaluator()
        etf_list = evaluator.load_all_etfs()
        category = getattr(args, "category", None)
        if category:
            etf_list = etf_list[etf_list["category"] == category]
        top = getattr(args, "top", 10)
        print(f"ETF scoring: {len(etf_list)} ETFs, showing top {top}")
        print(f"Categories: {etf_list['category'].value_counts().to_dict()}")
        return 0
    except Exception as e:
        logger.error("ETF scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_fund(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring.fund_scorer import FundScorer
        scorer = FundScorer()
        results = scorer.run_all()
        category = getattr(args, "category", None)
        if category:
            results = [r for r in results if r.get("category") == category]
        top = getattr(args, "top", 10)
        report = scorer.generate_report(results[:top])
        print(report)
        return 0
    except Exception as e:
        logger.error("Fund scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_portfolio(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring.portfolio import evaluate_all, render_report
        results = evaluate_all(
            start=getattr(args, "start", None),
            end=getattr(args, "end", None),
            pool=getattr(args, "pool", None),
        )
        md = render_report(results)
        print(md)
        return 0
    except Exception as e:
        logger.error("Portfolio scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_crowding(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring.crowding import (
            CrowdingConfig,
            compute_crowding_score,
            render_dashboard_ascii,
        )
        cfg = CrowdingConfig()
        score = compute_crowding_score(cfg)
        dashboard = render_dashboard_ascii(score)
        print(dashboard)
        return 0
    except Exception as e:
        logger.error("Crowding analysis failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1
