"""Visualization domain — tear sheets, charts, reports."""

import argparse
import json
import logging

logger = logging.getLogger(__name__)


def _cmd_tear_sheet(args: argparse.Namespace) -> int:
    from analysis_v2.visualization import FactorTearSheet

    try:
        sheet = FactorTearSheet(
            factor_name=args.factor,
            start=args.start or "2024-01-01",
            end=args.end or "2025-12-31",
        )
        output_path = args.output or f"{args.factor}_tear_sheet.html"
        sheet.generate(output_path)
        logger.info("Tear sheet saved to %s", output_path)
        print(f"Tear sheet generated: {output_path}")
        return 0
    except Exception as e:
        logger.error("Tear sheet generation failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_chart(args: argparse.Namespace) -> int:
    from analysis_v2.visualization.charts import (
        plot_equity_curve,
        plot_ic_timeseries,
        plot_ic_distribution,
        plot_factor_radar,
        plot_correlation_heatmap,
        plot_group_returns,
        plot_rolling_metrics,
    )

    chart_map = {
        "equity-curve": plot_equity_curve,
        "ic": plot_ic_timeseries,
        "ic-distribution": plot_ic_distribution,
        "radar": plot_factor_radar,
        "correlation": plot_correlation_heatmap,
        "group-returns": plot_group_returns,
        "rolling": plot_rolling_metrics,
    }

    plot_func = chart_map.get(args.type)
    if plot_func is None:
        print(f"Unknown chart type: {args.type}. Choices: {', '.join(chart_map.keys())}")
        return 1

    try:
        import pandas as pd

        data = None
        if args.input:
            data = pd.read_csv(args.input) if args.input.endswith(".csv") else pd.read_parquet(args.input)

        output = args.output or f"chart_{args.type}.html"
        if data is not None:
            plot_func(data, output_path=output, title=args.title)
        else:
            if args.type == "ic":
                plot_func(factor_name=args.factor, output_path=output)
            elif args.type == "radar":
                plot_func(factors=[args.factor], output_path=output)
            else:
                print(f"No data provided and {args.type} requires data")
                return 1

        logger.info("Chart saved to %s", output)
        print(f"Chart generated: {output}")
        return 0

    except Exception as e:
        logger.error("Chart generation failed: %s", e)
        print(f"Error: {e}")
        return 1


def _cmd_report(args: argparse.Namespace) -> int:
    from analysis_v2.visualization import MarkdownReportGenerator

    try:
        import json

        with open(args.input) as f:
            data = json.load(f)

        report = MarkdownReportGenerator(data)
        output = args.output or "report.md"

        if args.all:
            report.add_overview()
            report.add_benchmark_comparison()
            report.add_period_breakdown()
            report.add_risk_metrics()
            if "trades" in data:
                report.add_trade_analysis()
        else:
            if args.overview:
                report.add_overview()
            if args.benchmark:
                report.add_benchmark_comparison()
            if args.period:
                report.add_period_breakdown()
            if args.risk:
                report.add_risk_metrics()

        report.save(output)
        logger.info("Report saved to %s", output)
        print(f"Report generated: {output}")
        return 0

    except Exception as e:
        logger.error("Report generation failed: %s", e)
        print(f"Error: {e}")
        return 1


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("viz", help="可视化相关：tear sheet/图表/报告")
    sub = p.add_subparsers(dest="action", required=True)

    # tear-sheet
    pt = sub.add_parser("tear-sheet", help="生成因子 Tear Sheet")
    pt.add_argument("--factor", type=str, required=True, help="因子名称")
    pt.add_argument("--start", type=str, help="起始日期")
    pt.add_argument("--end", type=str, help="截止日期")
    pt.add_argument("--output", type=str, help="输出文件路径")
    pt.set_defaults(handler=_cmd_tear_sheet)

    # chart
    pc = sub.add_parser("chart", help="生成图表")
    pc.add_argument("type", type=str,
                    choices=["equity-curve", "ic", "ic-distribution", "radar",
                             "correlation", "group-returns", "rolling"],
                    help="图表类型")
    pc.add_argument("--factor", type=str, help="因子名称")
    pc.add_argument("--input", type=str, help="输入数据文件 (CSV/Parquet)")
    pc.add_argument("--output", type=str, help="输出文件路径")
    pc.add_argument("--title", type=str, help="图表标题")
    pc.set_defaults(handler=_cmd_chart)

    # report
    pr = sub.add_parser("report", help="生成回测报告")
    pr.add_argument("--input", type=str, required=True, help="回测结果 JSON 文件")
    pr.add_argument("--output", type=str, default="report.md", help="输出文件路径")
    pr.add_argument("--all", action="store_true", help="包含所有章节")
    pr.add_argument("--overview", action="store_true", help="包含概览")
    pr.add_argument("--benchmark", action="store_true", help="包含基准对比")
    pr.add_argument("--period", action="store_true", help="包含周期分析")
    pr.add_argument("--risk", action="store_true", help="包含风险指标")
    pr.set_defaults(handler=_cmd_report)
