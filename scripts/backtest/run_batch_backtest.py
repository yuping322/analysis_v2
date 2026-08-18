"""Batch backtest — runs in background via nohup.

Reads /tmp/factor_subset_50.json (or a custom path via --factor-list),
loads factor panels from FactorCache, OHLCV from cache,
converts wide panels to long format (date, code, weight),
runs run_batch_backtest from comparison module.

Output: data_cache/temp/backtest/batch_<timestamp>/ranking.json + result.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.core import FactorCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch backtest runner")
    parser.add_argument(
        "--factor-list",
        default="/tmp/factor_subset_50.json",
        help="JSON file with list of factor names",
    )
    parser.add_argument("--start", default="2025-01-01", help="Start date")
    parser.add_argument("--end", default="2026-07-28", help="End date")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: data_cache/temp/backtest/batch_<ts>)",
    )
    args = parser.parse_args()

    with open(args.factor_list) as f:
        factor_names = json.load(f)
    logger.info("Loaded %d factor names", len(factor_names))

    cache = FactorCache()
    logger.info("Loading OHLCV panel %s ~ %s", args.start, args.end)
    ohlcv_dict = cache.load_market_panel(args.start, args.end)
    close_panel = ohlcv_dict.get("close")
    logger.info(
        "OHLCV loaded, close shape: %s",
        close_panel.shape if close_panel is not None else "N/A",
    )

    pred_files: dict[str, pd.DataFrame] = {}
    for i, fname in enumerate(factor_names):
        try:
            fp = cache.get(fname, args.start, args.end)
            if fp is not None and not fp.empty and len(fp) > 30:
                fp_long = fp.stack().reset_index()
                fp_long.columns = ["date", "code", "weight"]
                pred_files[fname] = fp_long
        except Exception as exc:
            logger.debug("factor %s skipped: %s", fname, exc)
        if (i + 1) % 20 == 0:
            logger.info(
                "Loaded %d/%d factors (%d usable)",
                i + 1,
                len(factor_names),
                len(pred_files),
            )

    logger.info(
        "Final: %d factors with data out of %d", len(pred_files), len(factor_names)
    )

    out_dir = Path(
        args.output_dir
        or f"data_cache/temp/backtest/batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pred_files:
        logger.error("No factors have data — aborting")
        return 1

    # Use single_factor_backtest directly — run_batch_backtest expects ohlcv as DataFrame
    # (not dict) and our cache.load_market_panel returns dict.
    logger.info("Running single_factor_backtest for %d factors", len(pred_files))
    results: dict[str, dict] = {}
    ranking_records: list[dict] = []
    for i, (fname, _pred_df) in enumerate(pred_files.items()):
        try:
            # Use factor panel directly as the factor signal (wide format date × symbol)
            factor_panel = cache.get(fname, args.start, args.end)
            if factor_panel is None or factor_panel.empty:
                continue
            result = single_factor_backtest(
                ohlcv=close_panel,
                factor=factor_panel,
                factor_name=fname,
                initial_capital=1_000_000,
                commission=0.001,
                slippage=0.001,
                n_quantiles=5,
                direction="long",
                size=0.1,
                execution_price="close",
                enable_limit_filter=False,
                enable_market_impact=False,
            )
            results[fname] = {
                "sharpe_ratio": result.sharpe_ratio,
                "total_return": result.total_return,
                "annual_return": result.annual_return,
                "max_drawdown": result.max_drawdown,
                "win_rate": result.win_rate,
                "volatility": result.volatility,
                "calmar_ratio": result.calmar_ratio,
            }
            ranking_records.append({"file_name": fname, **results[fname]})
            logger.info(
                "  %d/%d %s: Sharpe=%.4f AnnRet=%.2f%% MaxDD=%.2f%%",
                i + 1,
                len(pred_files),
                fname,
                result.sharpe_ratio,
                result.annual_return * 100,
                result.max_drawdown * 100,
            )
        except Exception as exc:
            logger.warning("  %s failed: %s", fname, exc)

    ranking = pd.DataFrame(ranking_records)
    if not ranking.empty:
        ranking = ranking.sort_values("sharpe_ratio", ascending=False).reset_index(
            drop=True
        )
        ranking["rank"] = range(1, len(ranking) + 1)

    ranking_records = ranking.to_dict(orient="records") if not ranking.empty else []
    with open(out_dir / "ranking.json", "w") as f:
        json.dump(ranking_records, f, indent=2, default=str)

    summary = {
        "n_factors": len(pred_files),
        "n_results": len(results),
        "timestamp": datetime.now().isoformat(),
        "top5_by_sharpe": ranking_records[:5] if ranking_records else [],
    }
    with open(out_dir / "result.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("Done. Output: %s", out_dir)
    for r in summary["top5_by_sharpe"]:
        logger.info(
            "  #%d %s — Sharpe=%.4f AnnRet=%.2f%% MaxDD=%.2f%%",
            r.get("rank", "?"),
            r.get("file_name", r.get("factor", "?")),
            r.get("sharpe_ratio", 0),
            r.get("total_return", 0) * 100,
            r.get("max_drawdown", 0) * 100,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
