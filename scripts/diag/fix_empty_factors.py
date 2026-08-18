"""直接写因子 parquet，绕开 _filter_existing_factors 的空文件判定。

用法:
  python3 scripts/diag/fix_empty_factors.py --categories talib portfolio_composite \
      --start 2026-07-06 --end 2026-07-17 --pool SMALL
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

import pandas as pd

from analysis_v2.core.symbols import get_stock_pool
from analysis_v2.factor_batch._phase_write import _write_factors
from analysis_v2.factor_batch.config import get_file_group_for_category
from analysis_v2.factor_batch.types import BatchConfig, BatchResult
from analysis_v2.factors import FactorRegistry

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("fix_empty")


def _file_group_to_factors(file_group: str) -> list[str]:
    """Map a file name stem (e.g. 'alpha', 'valuation', 'financial') to all
    registered factors that should land in that file.

    The write side (`_write_factors`) names files ``factors_<category>.parquet``
    — meaning factors registered with category="valuation" land in
    ``factors_valuation.parquet``. The production pipeline can also pass
    category=financial (whose factors land in ``factors_financial.parquet``).
    We therefore accept *both* an exact category match and a file_group match.
    """
    all_cats = FactorRegistry.list_categories()
    # a) Exact category match (factors_<file_group>.parquet <-- category=file_group)
    direct = [c for c in all_cats if c == file_group]
    # b) File group roll-up (legacy _LEGACY_MAP, e.g. valuation/guosheng/barra -> financial)
    rolled = [
        c
        for c in all_cats
        if get_file_group_for_category(c) == file_group and c not in direct
    ]
    cats = list(dict.fromkeys(direct + rolled))  # de-dup, preserve order
    factors: list[str] = []
    for c in cats:
        factors.extend(FactorRegistry.list_factors(category=c))
    return factors


def fix_empty_for_dates(categories, dates, symbol_pool="SMALL"):
    symbols = get_stock_pool(symbol_pool, date=dates[-1])
    cfg = BatchConfig(
        start_date=dates[0],
        end_date=dates[-1],
        symbols=symbols,
        categories=categories,
        workers=1,
    )
    result = BatchResult()
    result.config = cfg

    summary = {"computed": 0, "written": 0, "skipped_empty": 0, "errors": 0}

    for cat in categories:
        registry = _file_group_to_factors(cat)
        if not registry:
            log.warning("category=%s has 0 registered factors, skip", cat)
            continue
        log.info(
            "[%s] computing %d factors over %d dates", cat, len(registry), len(dates)
        )
        t0 = time.time()
        try:
            res = FactorRegistry.compute_factors_batch(
                list(registry),
                symbols,
                start_date=dates[0],
                end_date=dates[-1],
                factor_workers=cfg.factor_workers,
                skip_panel_ctx=False,
            )
        except Exception as exc:
            log.error("[%s] compute_factors_batch failed: %s", cat, exc)
            summary["errors"] += 1
            continue
        non_empty = sum(1 for v in res.values() if v is not None and not v.empty)
        log.info(
            "[%s] compute done: %d/%d non-empty, %.1fs",
            cat,
            non_empty,
            len(res),
            time.time() - t0,
        )
        summary["computed"] += non_empty

        for d in dates:
            ts = pd.Timestamp(d)
            row_data = {}
            for fname, panel in res.items():
                if panel is None or panel.empty:
                    continue
                # Three panel formats:
                #  (a) MultiIndex (date, symbol) long
                #  (b) wide with index.name == "date"
                #  (c) wide with DatetimeIndex but index.name is None
                #      (the registry returns index.name=None for many factors —
                #       without this branch every wide panel falls through and
                #       the script writes nothing)
                try:
                    if (
                        isinstance(panel.index, pd.MultiIndex)
                        and "date" in panel.index.names
                        and "symbol" in panel.index.names
                    ):
                        sub = panel.xs(ts, level="date", drop_level=False)
                        if sub.empty:
                            continue
                        row_data[fname] = sub.droplevel("date")
                    elif "date" in panel.index.names and panel.index.nlevels == 1:
                        if ts not in panel.index:
                            continue
                        row_data[fname] = panel.loc[ts]
                    elif isinstance(panel.index, pd.DatetimeIndex):
                        if ts not in panel.index:
                            continue
                        row_data[fname] = panel.loc[ts]
                    else:
                        continue
                except Exception as exc:
                    log.debug("  [%s] %s index-lookup failed: %s", cat, fname, exc)
                    continue

            if not row_data:
                summary["skipped_empty"] += 1
                continue

            df = pd.DataFrame(row_data)
            df.index.name = "symbol"
            df = df.reset_index()
            df.insert(0, "date", d)
            df["date"] = df["date"].astype(str).str[:10]
            try:
                _write_factors(df, d, cat, result)
                summary["written"] += 1
                log.info(
                    "  [%s %s] wrote %d rows x %d cols",
                    cat,
                    d,
                    len(df),
                    len(df.columns) - 2,
                )
            except Exception as exc:
                log.error("  [%s %s] write failed: %s", cat, d, exc)
                summary["errors"] += 1

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--pool", default="SMALL")
    args = ap.parse_args()

    dates = pd.date_range(args.start, args.end, freq="D").strftime("%Y-%m-%d").tolist()
    summary = fix_empty_for_dates(args.categories, dates, symbol_pool=args.pool)
    print("\n=== Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
