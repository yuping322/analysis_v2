"""Viz domain — charts only. Report/tear-sheet moved to research domain."""

import argparse
import logging

logger = logging.getLogger(__name__)


def _cmd_chart(args: argparse.Namespace) -> int:
    from analysis_v2.visualization.charts import (
        plot_equity_curve, plot_ic_timeseries, plot_ic_distribution,
        plot_factor_radar, plot_correlation_heatmap, plot_group_returns, plot_rolling_metrics,
    )

    chart_map = {
        "equity-curve": plot_equity_curve, "ic": plot_ic_timeseries,
        "ic-distribution": plot_ic_distribution, "radar": plot_factor_radar,
        "correlation": plot_correlation_heatmap, "group-returns": plot_group_returns,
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
        elif args.type == "ic":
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


def register(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("viz", help="可视化：图表生成")
    sub = p.add_subparsers(dest="action", required=True)

    pc = sub.add_parser("chart", help="生成图表")
    pc.add_argument("type", choices=["equity-curve", "ic", "ic-distribution", "radar",
                                      "correlation", "group-returns", "rolling"])
    pc.add_argument("--factor", type=str)
    pc.add_argument("--input", type=str)
    pc.add_argument("--output", type=str)
    pc.add_argument("--title", type=str)
    pc.set_defaults(handler=_cmd_chart)
