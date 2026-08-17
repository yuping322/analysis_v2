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
        import pandas as pd

        from analysis_v2.scoring import ETFEvaluator

        evaluator = ETFEvaluator(use_cached=True)
        category = getattr(args, "category", None)
        top = getattr(args, "top", 10)
        as_json = bool(getattr(args, "json", False))

        print("Loading ETF panel (~260 trading days)...", file=sys.stderr)
        etfs = evaluator.load_all_etfs()
        if category:
            etfs = etfs[etfs["category"] == category]
        panel = evaluator.load_etf_panel(lookback_days=260)
        if panel is None or panel.empty or etfs.empty:
            print(
                "Error: ETF history panel not available "
                "(run `analysis-v2 data sync daily` first)",
                file=sys.stderr,
            )
            return 1

        n_cat = etfs["category"].nunique() if not etfs.empty else 0
        print(
            f"Scoring {len(etfs)} ETFs across {n_cat} categories...",
            file=sys.stderr,
        )
        results = list(
            evaluator.run_quick_panel(
                etfs=etfs,
                panel=panel,
                category=category,
                top=top,
            )
        )

        if as_json:
            payload = [
                {
                    "code": r.get("code"),
                    "name": r.get("name"),
                    "category": r.get("category"),
                    "total_score": r.get("total_score"),
                    "star": r.get("star"),
                    "dimension_scores": r.get("dimension_scores", {}),
                    "adv_20d": r.get("adv_20d"),
                    "volatility": r.get("volatility"),
                    "max_drawdown": r.get("max_drawdown"),
                    "total_fee": r.get("total_fee"),
                    "filter_passed": r.get("filter_passed"),
                    "tags": r.get("tags", []),
                    "category_rank": r.get("category_rank"),
                }
                for r in results
            ]
            import json

            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        # Markdown 表格输出
        from analysis_v2.core.cli_output import header, print_table

        scope = f"category={category}" if category else "all categories"
        header(f"ETF 综合评价 ({scope}, top {top})")
        rows = []
        for r in results:
            dims = r.get("dimension_scores", {})
            rows.append(
                {
                    "rank": r.get("category_rank", ""),
                    "code": r.get("code", ""),
                    "name": str(r.get("name", ""))[:24],
                    "category": str(r.get("category", ""))[:16],
                    "score": r.get("total_score", 0),
                    "star": r.get("star", ""),
                    "return": round(dims.get("return", 0), 1),
                    "risk": round(dims.get("risk", 0), 1),
                    "liq": round(dims.get("liquidity", 0), 1),
                    "cost": round(dims.get("cost", 0), 1),
                    "vol": r.get("volatility", ""),
                    "adv_20d": r.get("adv_20d", ""),
                    "tags": ",".join(r.get("tags", []))[:24],
                }
            )
        print_table(pd.DataFrame(rows))
        print(
            f"\n  共 {len(results)} 只 ETF; 数据源: data_cache/market_data/daily/etf_hist/"
        )
        return 0
    except Exception as e:
        logger.error("ETF scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_fund(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring import FundScorer

        scorer = FundScorer()
        scorer.load_achievement_data()
        category = getattr(args, "category", None)
        top = getattr(args, "top", 10)
        if category:
            results = scorer.batch_evaluate(category)
            FundScorer.print_results(results, category, top_n=top)
        else:
            all_results = scorer.run_all()
            for cat, results in all_results.items():
                FundScorer.print_results(results, cat, top_n=top)
        return 0
    except Exception as e:
        logger.error("Fund scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_portfolio(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring import evaluate_portfolio, render_portfolio_report

        results = evaluate_portfolio(
            start=getattr(args, "start", None),
            end=getattr(args, "end", None),
            pool=getattr(args, "pool", None),
        )
        md = render_portfolio_report(results)
        print(md)
        return 0
    except Exception as e:
        logger.error("Portfolio scoring failed: %s", e)
        print(f"Error: {e}", file=sys.stderr)
        return 1


def _cmd_score_crowding(args: argparse.Namespace) -> int:
    try:
        from analysis_v2.scoring import (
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
