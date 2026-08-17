"""Viz domain — charts only. Report/tear-sheet moved to research domain."""

from __future__ import annotations

import argparse
import logging

from analysis_v2.core.config import TEMP_REPORTS_DIR

logger = logging.getLogger(__name__)


def _cmd_chart(args: argparse.Namespace) -> int:
    from analysis_v2.visualization.charts import (
        plot_correlation_heatmap,
        plot_equity_curve,
        plot_factor_radar,
        plot_group_returns,
        plot_ic_distribution,
        plot_ic_timeseries,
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
        print(
            f"Unknown chart type: {args.type}. Choices: {', '.join(chart_map.keys())}"
        )
        return 1

    try:
        import json as _json

        import matplotlib
        import pandas as pd

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        if not args.input:
            print(f"Error: --input required for chart type '{args.type}'")
            return 1

        if args.input.endswith(".csv"):
            data = pd.read_csv(args.input, index_col=0, parse_dates=True)
            # 如果是 returns CSV（有 return 列），计算累计收益
            if "return" in data.columns or "returns" in data.columns:
                ret_col = "return" if "return" in data.columns else "returns"
                equity = (1 + data[ret_col]).cumprod()
                benchmark = None
                data = (equity, benchmark)
            # 如果是 ic 数据，检查是否有多列
            elif len(data.columns) == 1 and args.type in (
                "ic",
                "ic-distribution",
                "rolling",
            ):
                pass  # 单列数据直接使用
        elif args.input.endswith(".json"):
            if args.type == "equity-curve":
                with open(args.input) as f:
                    raw = _json.load(f)
                equity_curve = raw.get("equity_curve", [])
                equity_dates = raw.get("equity_dates", [])
                benchmark_returns = raw.get("benchmark_returns", [])
                if not equity_curve or not equity_dates:
                    print(
                        "Error: equity_curve or equity_dates is empty in the input file"
                    )
                    return 1
                equity = pd.Series(equity_curve, index=pd.to_datetime(equity_dates))
                benchmark = None
                if benchmark_returns:
                    benchmark = pd.Series(
                        benchmark_returns,
                        index=pd.to_datetime(equity_dates[: len(benchmark_returns)]),
                    )
                data = (equity, benchmark)
            else:
                data = pd.read_json(args.input)
        elif args.input.endswith(".parquet"):
            data = pd.read_parquet(args.input)
        else:
            print(
                f"Error: unsupported file format for --input (expected .csv, .json, or .parquet): {args.input}"
            )
            return 1
        if args.output:
            output = args.output
        else:
            import os
            from pathlib import Path

            proj_root = Path(__file__).parent.parent.parent
            cache_dir = TEMP_REPORTS_DIR
            os.makedirs(cache_dir, exist_ok=True)
            output = str(cache_dir / f"chart_{args.type}.html")
        if args.type == "equity-curve":
            equity, benchmark = data
            fig = plot_func(
                equity, benchmark=benchmark, title=args.title or "Equity Curve"
            )
        elif args.type in ("ic", "ic-distribution", "rolling") and isinstance(
            data, tuple
        ):
            # 防止 tuple 传给非 equity-curve 的图表
            equity, _ = data
            fig = plot_func(equity, title=args.title or f"{args.type} Chart")
        else:
            fig = plot_func(data, title=args.title or f"{args.type} Chart")
        fig.savefig(output, bbox_inches="tight")
        plt.close(fig)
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
    pc.add_argument(
        "type",
        choices=[
            "equity-curve",
            "ic",
            "ic-distribution",
            "radar",
            "correlation",
            "group-returns",
            "rolling",
        ],
    )
    pc.add_argument("--factor", type=str)
    pc.add_argument("--input", type=str, required=True)
    pc.add_argument("--output", type=str)
    pc.add_argument("--title", type=str)
    pc.set_defaults(handler=_cmd_chart)
