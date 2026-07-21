"""Memory-efficient HTML factor report generator.

Processes factors one at a time with explicit GC cleanup between iterations
to avoid the memory accumulation + GC pause issue seen in v1.
"""

from __future__ import annotations

import gc
import logging
import time

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.config import TEMP_REPORTS_DIR as REPORTS_DIR
from analysis_v2.core.eval_config import ICConfig, QualityGateConfig
from analysis_v2.evaluation.reporting.factor_report import FactorReport
from analysis_v2.evaluation.unified_types import UnifiedConfig

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Quality filter: factors must cover at least this range to be reported.
START = "2024-06-01"
# Loading range: pull factor with wider history so each factor's actual
# data range is preserved (some factors start as early as 2017).
FACTOR_START = "2017-01-01"
END = "2026-07-01"
MIN_SYMBOLS = 10

REPORT_CONFIG = UnifiedConfig(
    enabled_gates=["quality_gate"],
    quality_gate=QualityGateConfig(
        ic=ICConfig(min_periods=5, min_stocks=MIN_SYMBOLS, return_horizons=(1, 5)),
    ),
)

gc.set_threshold(700, 10, 5)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cache = FactorCache()

    logger.info("Listing available factors...")
    avail = cache.list_available(FACTOR_START, END)
    logger.info("Total factors available: %d", len(avail))

    done = set(
        p.name.replace("_report.html", "") for p in REPORTS_DIR.glob("*_report.html")
    )
    pending = [f for f in avail if f not in done]
    logger.info("Already done: %d", len(done))
    logger.info("Pending: %d", len(pending))

    if not pending:
        logger.info("No pending factors. Exiting.")
        return

    logger.info("Loading close panel...")
    ohlcv = cache.load_market_panel(FACTOR_START, END)
    close = ohlcv.get("close")
    if close is None or close.empty:
        logger.error("Close panel is empty.")
        return
    close_symbols = set(close.columns)
    close_shape = close.shape
    logger.info("Close: %d dates x %d symbols", close_shape[0], close_shape[1])

    gen_count = 0
    total_start = time.time()

    for i, fname in enumerate(pending):
        t0 = time.time()
        logger.info("[%d/%d] Processing '%s'...", i + 1, len(pending), fname)

        # --- Load factor ---
        try:
            fp = cache.get(fname, FACTOR_START, END)
        except Exception as exc:
            logger.warning("  Load failed: %s", exc)
            gc.collect(2)
            continue

        if fp is None or fp.empty:
            logger.info("  No data")
            gc.collect(2)
            continue

        # Quality gate: skip factors whose data does not cover [START, END]
        if fp.index[0] > pd.Timestamp(END) or fp.index[-1] < pd.Timestamp(START):
            logger.info(
                "  Out of range (%s -> %s), skip",
                str(fp.index[0])[:10],
                str(fp.index[-1])[:10],
            )
            del fp
            gc.collect(2)
            continue

        # Trim price panel to the factor's actual range so that x-axes
        # in the report match the factor's first/last date. Keep at
        # least the [START, END] window so quality filter still applies.
        f_start = (
            fp.index[0] if fp.index[0] > pd.Timestamp(START) else pd.Timestamp(START)
        )
        price = close.loc[f_start:]

        common = list(set(fp.columns) & close_symbols)
        if len(common) < MIN_SYMBOLS:
            logger.info("  Symbols %d < %d, skip", len(common), MIN_SYMBOLS)
            del fp
            gc.collect(2)
            continue

        fp_subset = fp[common]
        del fp

        # --- Evaluate ---
        try:
            report = FactorReport(
                factor_data=fp_subset,
                price_data=price,
                factor_name=fname,
                config=REPORT_CONFIG,
            )
            result = report.run(run_backtest=False, skip_validation=True)
            if result is None or result.quality_gate is None:
                logger.info("  Quality gate returned None")
                del fp_subset, report
                gc.collect(2)
                continue

            out_path = REPORTS_DIR / f"{fname}_report.html"
            report.to_html(str(out_path))

            grade = result.score.grade if result.score and result.score.grade else "N/A"
            elapsed = time.time() - t0
            logger.info(
                "  Done (%.1fs, grade=%s, symbols=%d, dates=%s → %s)",
                elapsed,
                grade,
                len(common),
                str(fp_subset.index[0])[:10],
                str(fp_subset.index[-1])[:10],
            )
            gen_count += 1
        except Exception as exc:
            logger.warning("  Failed: %s", exc)
            import traceback

            traceback.print_exc()
        finally:
            # Explicitly delete all large objects
            for vname in ["fp_subset", "report", "result"]:
                try:
                    exec(f"del {vname}")
                except Exception:
                    pass
            gc.collect(2)

        # Periodic status
        if (i + 1) % 50 == 0:
            elapsed = time.time() - total_start
            rate = (i + 1) / elapsed * 60
            done_total = len(done) + gen_count
            logger.info(
                "--- Progress: %d/%d, %d gen (%.1f/min, %.0fs) ---",
                i + 1,
                len(pending),
                gen_count,
                rate,
                elapsed,
            )

    total_elapsed = time.time() - total_start
    done_total = len(done) + gen_count
    logger.info("=" * 60)
    logger.info("Batch complete!")
    logger.info("  Total reports: %d (+%d new)", done_total, gen_count)
    logger.info("  Time: %.0fs (%.1f min)", total_elapsed, total_elapsed / 60)


if __name__ == "__main__":
    main()
