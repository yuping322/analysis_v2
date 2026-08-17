#!/usr/bin/env python3
"""
Event factor comprehensive evaluation.

Evaluates block_premium_rate, dt_net_amount, dt_strength, limit_up_20d_count, mt_buy_ratio
using the same evaluation logic as `analysis-v2 eval comprehensive`.

These factors use real-time event_live.fetch_event() API, not the FactorCache,
so they need a purpose-built eval script.

Usage:
  uv run python3 scripts/eval_event_factors.py --start 2025-01-01 --end 2026-07-15
"""

from __future__ import annotations

import json
import logging
import pathlib
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(name)s] %(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)


def build_event_panels(
    end_date: str,
    count: int = 250,
) -> dict[str, pd.DataFrame]:
    """Build date x symbol panels for each event data source."""
    from analysis_v2.factors.defense_event import _build_event_panel

    panels: dict[str, pd.DataFrame] = {}

    # Block trade panels
    logger.info("Building block_trade panels...")
    bt = _build_event_panel("block_trade", end_date=end_date, count=count, agg_col=None)
    if bt is not None:
        panels["block_count"] = bt

    bt_pr = _build_event_panel(
        "block_trade",
        end_date=end_date,
        count=count,
        agg_col="premium_rate",
        agg_func="mean",
    )
    if bt_pr is not None:
        panels["block_premium_rate"] = bt_pr

    # Dragon tiger panels
    logger.info("Building dragon_tiger panels...")
    dt_net = _build_event_panel(
        "dragon_tiger",
        end_date=end_date,
        count=count,
        agg_col="net_amount",
        agg_func="sum",
    )
    if dt_net is not None:
        panels["dt_net_amount"] = dt_net

    dt_buy = _build_event_panel(
        "dragon_tiger",
        end_date=end_date,
        count=count,
        agg_col="buy_amount",
        agg_func="sum",
    )
    if dt_buy is not None and dt_net is not None:
        strength = dt_net / dt_buy.replace(0, np.nan)
        panels["dt_strength"] = strength

    # Limit up panels
    logger.info("Building limit_up panels...")
    lu = _build_event_panel(
        "limit_up_pool", end_date=end_date, count=count, agg_col=None
    )
    if lu is not None:
        panels["limit_up_flag"] = lu.clip(0, 1)
        panels["limit_up_20d_count"] = lu.clip(0, 1).rolling(20, min_periods=5).sum()

    # Margin trading panels
    logger.info("Building margin_trading panel...")
    mt = _build_margin_panel(end_date, count)
    if mt is not None:
        mt_chg = mt.pct_change().replace([np.inf, -np.inf], np.nan)
        panels["mt_buy_ratio"] = mt_chg

    return panels


def _build_margin_panel(end_date: str, count: int = 250) -> pd.DataFrame | None:
    """Build date x symbol panel for margin trading data from local parquet cache."""
    import pyarrow.parquet as pq

    end_dt = pd.Timestamp(end_date)
    start_dt = end_dt - pd.Timedelta(days=int(count * 2) + 60)
    start_date = start_dt.strftime("%Y-%m-%d")
    end_date_str = end_dt.strftime("%Y-%m-%d")

    base_dir = pathlib.Path("data_cache/market_data/daily/margin_trading")
    if not base_dir.exists():
        logger.warning("margin_trading cache dir not found: %s", base_dir)
        return None

    rows: list[pd.DataFrame] = []
    for date_dir in sorted(base_dir.iterdir()):
        if not date_dir.name.startswith("date="):
            continue
        date_str = date_dir.name[5:]
        if date_str < start_date or date_str > end_date_str:
            continue
        pq_file = date_dir / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            df = pq.read_table(pq_file).to_pandas()
        except Exception:
            continue
        if df.empty or "symbol" not in df.columns:
            continue
        sub = df[["symbol", "margin_balance"]].copy()
        sub["date"] = date_str
        rows.append(sub)

    if not rows:
        return None
    all_df = pd.concat(rows, ignore_index=True)
    all_df["symbol"] = all_df["symbol"].str.lower().str.strip()
    panel = all_df.pivot_table(
        index="date", columns="symbol", values="margin_balance", aggfunc="mean"
    ).sort_index()
    panel.index = pd.to_datetime(panel.index)
    return panel.astype(float)


def evaluate_factors(
    factor_panels: dict[str, pd.DataFrame],
    start: str,
    end: str,
) -> dict[str, dict[str, Any]]:
    """Run IC / group returns / IC decay evaluation for each factor panel."""
    from analysis_v2.core import FactorCache
    from analysis_v2.evaluation.statistics.facade import FactorEval

    cache = FactorCache()
    ohlcv = cache.load_market_panel(start, end)
    close = ohlcv["close"]
    returns = close.pct_change().iloc[1:]

    evaluator = FactorEval()
    results: dict[str, dict[str, Any]] = {}

    for factor_name, factor_panel in factor_panels.items():
        logger.info("Evaluating %s...", factor_name)
        if factor_panel is None or factor_panel.empty:
            results[factor_name] = {"error": "empty panel"}
            continue

        common_dates = factor_panel.index.intersection(returns.index)
        common_symbols = factor_panel.columns.intersection(returns.columns)
        if len(common_dates) < 10 or len(common_symbols) < 10:
            results[factor_name] = {
                "error": f"insufficient data: {len(common_dates)} dates x {len(common_symbols)} symbols"
            }
            continue

        fp = factor_panel.loc[common_dates, common_symbols]
        rp = returns.loc[common_dates, common_symbols]
        cp = close.loc[common_dates, common_symbols]

        factor_result: dict[str, Any] = {}

        # IC evaluation
        try:
            ic_series = evaluator.ic(fp, rp)
            summary = evaluator.ic_summary(ic_series)
            factor_result["ic"] = summary
        except Exception as e:
            factor_result["ic"] = {"error": str(e)}

        # Group returns
        try:
            grp = FactorEval.group_returns(fp, rp, n_groups=5)
            if not grp.empty:
                factor_result["group_returns"] = grp.to_dict(orient="records")
        except Exception as e:
            factor_result["group_returns"] = {"error": str(e)}

        # IC decay
        try:
            decay = evaluator.ic_decay(fp, cp, max_lag=5)
            if not decay.empty:
                factor_result["ic_decay"] = decay.to_dict(orient="index")
        except Exception as e:
            factor_result["ic_decay"] = {"error": str(e)}

        results[factor_name] = factor_result

    return results


def write_outputs(
    output_dir: pathlib.Path,
    results: dict[str, dict[str, Any]],
    start: str,
    end: str,
    factors: list[str],
) -> None:
    """Write result.json, report.md, manifest.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)

    with (output_dir / "result.json").open("w") as f:
        json.dump(results, f, indent=2, default=str)

    lines = [
        "# Event Factor Evaluation",
        "",
        f"- **Interval**: {start} to {end}",
        f"- **Factors**: {', '.join(factors)}",
        f"- **Time**: {now.strftime('%Y-%m-%d %H:%M:%S UTC')}",
        "",
    ]

    for factor_name, result in results.items():
        lines += [f"## {factor_name}", ""]
        if "error" in result:
            lines += [f"**Error**: {result['error']}", ""]
            continue

        ic = result.get("ic", {})
        if ic and "mean_ic" in ic:
            lines += [
                "### IC",
                "",
                "| Metric | Value |",
                "|---|---|",
                f"| Mean IC | {ic['mean_ic']:.6f} |",
                f"| Std IC | {ic['std_ic']:.6f} |",
                f"| IR | {ic['ir']:.4f} |",
                f"| t-stat | {ic['t_stat']:.4f} |",
                f"| p-value | {ic['p_value']:.6f} |",
                f"| IC>0% | {ic['pos_pct']:.2%} |",
                f"| N Days | {ic['n_days']} |",
                "",
            ]

        grp = result.get("group_returns", [])
        if grp and isinstance(grp, list) and len(grp) > 0 and isinstance(grp[0], dict):
            keys = list(grp[0].keys())
            lines += ["### Group Returns (5 groups)", ""]
            lines.append("| " + " | ".join(str(k) for k in keys) + " |")
            lines.append("|" + "|".join("---" for _ in keys) + "|")
            for row in grp:
                vals = "| " + " | ".join(str(row.get(k, "")) for k in keys) + " |"
                lines.append(vals)
            lines.append("")

        decay = result.get("ic_decay", {})
        if decay and isinstance(decay, dict):
            lines += ["### IC Decay", ""]
            lines.append("| Lag | Mean IC | Std IC | IC>0% | N Days |")
            lines.append("|---|---|---|---|---|")
            for lag, vals in sorted(decay.items()):
                if isinstance(vals, dict):
                    lines.append(
                        f"| {lag} | {vals.get('ic_mean', '')} | {vals.get('ic_std', '')} | "
                        f"{vals.get('ic_pos_pct', '')} | {vals.get('n_days', '')} |"
                    )
            lines.append("")

    with (output_dir / "report.md").open("w") as f:
        f.write("\n".join(lines))

    import subprocess as sp

    git_sha = ""
    try:
        git_sha = sp.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=sp.DEVNULL, text=True
        ).strip()
    except Exception:
        git_sha = "unknown"

    manifest = {
        "command": "eval_event_factors",
        "args": {"factors": factors, "start": start, "end": end},
        "exit_code": 0,
        "time": now.isoformat(),
        "git_sha": git_sha,
    }
    with (output_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)

    logger.info("Outputs written to %s", output_dir)


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Event factor comprehensive evaluation"
    )
    parser.add_argument(
        "--start", type=str, required=True, help="Start date YYYY-MM-DD"
    )
    parser.add_argument("--end", type=str, required=True, help="End date YYYY-MM-DD")
    parser.add_argument(
        "--factors",
        type=str,
        default="block_premium_rate,dt_net_amount,dt_strength,limit_up_20d_count,mt_buy_ratio",
    )
    parser.add_argument("--output", type=str, default=None, help="Output directory")
    parser.add_argument(
        "--count", type=int, default=250, help="Lookback days for event data"
    )
    args = parser.parse_args()

    from analysis_v2.core.config import TEMP_EVALUATION_DIR
    from analysis_v2.core.run_context import has_run_context, init_run_context

    if not has_run_context():
        init_run_context(domain="eval", command="event_factors")
    from analysis_v2.core.run_context import get_run_context

    ctx = get_run_context()
    output_dir = (
        pathlib.Path(args.output)
        if args.output
        else ctx.output_dir(TEMP_EVALUATION_DIR)
    )

    factors = [f.strip() for f in args.factors.split(",")]

    logger.info("Building event factor panels...")
    panels = build_event_panels(args.end, count=args.count)

    selected = {f: panels.get(f) for f in factors if f in panels}
    missing = [f for f in factors if f not in panels]
    if missing:
        logger.warning("Factors not built (no event data): %s", missing)

    if not selected:
        logger.error("No factor panels built. Check event data availability.")
        return 1

    logger.info("Running evaluation for: %s", list(selected.keys()))
    results = evaluate_factors(selected, args.start, args.end)

    write_outputs(output_dir, results, args.start, args.end, list(selected.keys()))

    print(json.dumps({"output_dir": str(output_dir), "status": "ok"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
