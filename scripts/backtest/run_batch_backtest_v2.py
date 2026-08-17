"""Batch backtest with configurable direction / universe / neutralization / window.

Validates 4 hypotheses from news_sentiment_integration_summary_20260729.md §5.2:
  P0-A: direction=long_low reverses sign for oscillators/volatility factors
  P0-B: HS300 PIT universe filters out small-cap noise
  P1-A: industry-neutralization removes sector bias
  P1-B: 6.5y window (2020-2026) gives stability vs 1.5y

Usage:
  uv run python3 scripts/backtest/run_batch_backtest.py \
      --factor-list /tmp/factor_subset_price.json \
      --direction long_low \
      --universe hs300_pit \
      --neutralize industry \
      --start 2020-01-01 --end 2026-07-28 \
      --output-dir data_cache/temp/backtest/v2_hs300_long_low_neut_6y

Output: ranking.json + result.json + manifest.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from analysis_v2.api import neutralize
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.core import FactorCache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_hs300_pit_universe(start: str, end: str) -> pd.Series:
    """Load HS300 PIT universe from index_components snapshots.

    Returns:
        pd.Series indexed by snapshot_date, values are list of symbols (lowercase).
        For each backtest date, use the most recent snapshot <= date.
    """
    base = Path("data_cache/market_data/snapshot/index_components")
    if not base.exists():
        raise FileNotFoundError(f"snapshot dir not found: {base}")

    start_dt = pd.to_datetime(start)
    end_dt = pd.to_datetime(end)

    snapshots: dict[pd.Timestamp, list[str]] = {}
    for d in sorted(base.iterdir()):
        if not d.is_dir():
            continue
        date_str = d.name.replace("date=", "")
        snapshot_dt = pd.to_datetime(date_str)
        if snapshot_dt < start_dt or snapshot_dt > end_dt:
            continue
        parquet = next(d.glob("*.parquet"), None)
        if parquet is None:
            continue
        df = pd.read_parquet(parquet)
        hs300 = df[df["index_code"] == "000300.SH"]
        if not hs300.empty and "symbol" in hs300.columns:
            # Normalize to lowercase to match FactorCache column convention
            symbols = [s.lower() for s in hs300["symbol"].tolist()]
            snapshots[snapshot_dt] = symbols

    if not snapshots:
        raise RuntimeError(f"no HS300 snapshots in range {start} ~ {end}")

    # Build a step function: for each backtest date, the most recent snapshot
    sorted_dates = sorted(snapshots.keys())
    return pd.Series(snapshots, index=sorted_dates)


def filter_panel_to_universe(
    panel: pd.DataFrame,
    universe_snapshots: pd.Series,
) -> pd.DataFrame:
    """For each date in panel, mask columns not in the most recent HS300 snapshot.

    The union of all snapshot members is filtered via column .isin() check
    first (cheap), then per-row NaN is applied for non-members on each date.
    """
    if panel.empty:
        return panel

    # Step 1: keep only columns that are in the union of all snapshots (cheap)
    all_members = set()
    for members in universe_snapshots.values:
        all_members.update(members)
    # panel columns are lowercase already (FactorCache convention)
    panel_cols = panel.columns
    panel_cols_lower = panel_cols.str.lower()
    col_mask = panel_cols_lower.isin(all_members)
    filtered = panel.loc[:, col_mask].copy()
    if filtered.empty:
        return filtered

    # Step 2: align each row to its PIT universe — set non-members to NaN
    aligned = universe_snapshots.reindex(panel.index, method="ffill")
    for dt, row in filtered.iterrows():
        if dt not in aligned.index:
            continue
        members = aligned.loc[dt]
        if not isinstance(members, list):
            continue
        members_set = set(m.lower() for m in members)
        # Mask columns that are not in this date's PIT universe
        non_members_mask = ~row.index.str.lower().isin(members_set)
        if non_members_mask.any():
            filtered.loc[dt, non_members_mask] = pd.NA

    return filtered


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch backtest runner (v2)")
    parser.add_argument(
        "--factor-list",
        default="/tmp/factor_subset_price.json",
        help="JSON file with list of factor names",
    )
    parser.add_argument("--start", default="2025-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default="2026-07-28", help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--direction",
        default="long",
        choices=["long", "short"],
        help="long = top quantile; short = bottom quantile (reverse direction)",
    )
    parser.add_argument(
        "--universe",
        default="all_a",
        choices=["all_a", "hs300_pit"],
        help="Universe: all A stocks or HS300 PIT (point-in-time)",
    )
    parser.add_argument(
        "--neutralize",
        default=None,
        choices=[None, "industry"],
        help="Apply industry neutralization to factor panels before backtest",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: data_cache/temp/backtest/batch_<ts>)",
    )
    parser.add_argument(
        "--n-quantiles", type=int, default=5, help="Number of quantile groups"
    )
    parser.add_argument(
        "--size", type=float, default=0.1, help="Position size as fraction of capital"
    )
    parser.add_argument(
        "--commission", type=float, default=0.0003, help="Commission rate per trade"
    )
    parser.add_argument(
        "--slippage", type=float, default=0.0005, help="Slippage rate per trade"
    )
    args = parser.parse_args()
    args_neutralize = args.neutralize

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

    universe_snapshots = None
    if args.universe == "hs300_pit":
        universe_snapshots = load_hs300_pit_universe(args.start, args.end)
        logger.info(
            "HS300 PIT universe: %d snapshots (%s ~ %s)",
            len(universe_snapshots),
            universe_snapshots.index.min().date(),
            universe_snapshots.index.max().date(),
        )
        close_panel = filter_panel_to_universe(close_panel, universe_snapshots)
        logger.info("Filtered close panel to HS300 PIT: shape=%s", close_panel.shape)

    pred_files: dict[str, pd.DataFrame] = {}
    for i, fname in enumerate(factor_names):
        try:
            fp = cache.get(fname, args.start, args.end)
            if fp is not None and not fp.empty and len(fp) > 30:
                pred_files[fname] = fp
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

    with open(out_dir / "manifest.json", "w") as f:
        json.dump(
            {
                "factor_list": args.factor_list,
                "start": args.start,
                "end": args.end,
                "direction": args.direction,
                "universe": args.universe,
                "neutralize": args_neutralize,
                "n_quantiles": args.n_quantiles,
                "size": args.size,
                "commission": args.commission,
                "n_factors_loaded": len(pred_files),
                "git_sha": _git_sha(),
                "timestamp": datetime.now().isoformat(),
            },
            f,
            indent=2,
        )

    if not pred_files:
        logger.error("No factors have data — aborting")
        return 1

    logger.info(
        "Running single_factor_backtest for %d factors (direction=%s, universe=%s, neutralize=%s)",
        len(pred_files),
        args.direction,
        args.universe,
        args_neutralize,
    )
    results: dict[str, dict] = {}
    ranking_records: list[dict] = []
    for i, (fname, _) in enumerate(pred_files.items()):
        try:
            factor_panel = cache.get(fname, args.start, args.end)
            if factor_panel is None or factor_panel.empty:
                continue

            if args_neutralize == "industry":
                try:
                    factor_panel = neutralize(
                        factor_panel, by="industry", start=args.start, end=args.end
                    )
                except Exception as exc:
                    logger.debug("neutralize failed for %s: %s", fname, exc)

            if universe_snapshots is not None:
                factor_panel = filter_panel_to_universe(
                    factor_panel, universe_snapshots
                )

            result = single_factor_backtest(
                ohlcv=close_panel,
                factor=factor_panel,
                factor_name=fname,
                initial_capital=1_000_000,
                commission=args.commission,
                slippage=args.slippage,
                n_quantiles=args.n_quantiles,
                direction=args.direction,
                size=args.size,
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

    n_positive = sum(1 for r in ranking_records if r.get("sharpe_ratio", 0) > 0)
    n_valid = sum(1 for r in ranking_records if r.get("sharpe_ratio", 0) != 0)
    summary = {
        "n_factors": len(pred_files),
        "n_results": len(results),
        "n_positive_sharpe": n_positive,
        "n_zero_sharpe": len(ranking_records) - n_valid,
        "config": {
            "direction": args.direction,
            "universe": args.universe,
            "neutralize": args_neutralize,
            "n_quantiles": args.n_quantiles,
            "size": args.size,
            "commission": args.commission,
            "slippage": args.slippage,
        },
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


def _git_sha() -> str:
    try:
        import subprocess

        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "unknown"


if __name__ == "__main__":
    sys.exit(main())
