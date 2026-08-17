"""Generate HTML factor reports for all processable pending factors.

Processes factors one at a time using FactorCache.get() (reads 1-2 parquet
files per factor instead of all 17 per date), with only the quality_gate
enabled and no backtest. Expected ~3-5s per factor cold, ~1-2s warm.
"""

from __future__ import annotations

import logging
import sys
import time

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

START = "2024-06-01"
END = "2026-07-01"
MIN_SYMBOLS = 10

# Shared config: only run quality_gate, no backtest
REPORT_CONFIG = UnifiedConfig(
    enabled_gates=["quality_gate"],
    quality_gate=QualityGateConfig(
        ic=ICConfig(
            min_periods=5,
            min_stocks=MIN_SYMBOLS,
            return_horizons=(1, 5),
        ),
    ),
)

REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def get_done_factors() -> set[str]:
    """Read factor names with existing reports."""
    done = set()
    for fp in REPORTS_DIR.glob("*_report.html"):
        done.add(fp.name.replace("_report.html", ""))
    return done


def main() -> None:
    cache = FactorCache()

    logger.info("Listing available factors...")
    avail = cache.list_available(START, END)
    logger.info("Total factors available: %d", len(avail))

    done = get_done_factors()
    pending = [f for f in avail if f not in done]
    logger.info("Already done: %d", len(done))
    logger.info("Pending: %d", len(pending))

    if not pending:
        logger.info("No pending factors. Exiting.")
        return

    logger.info("Loading close panel (shared)...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close")
    if close is None or close.empty:
        logger.error("Close panel is empty. Cannot proceed.")
        sys.exit(1)
    close_symbols = set(close.columns)
    logger.info("Close panel: %d dates x %d symbols", close.shape[0], close.shape[1])

    # Track results
    processed_count = 0
    skipped_no_data = 0
    skipped_few_symbols = 0
    error_count = 0
    total_start = time.time()

    for i, fname in enumerate(pending):
        logger.info("[%d/%d] Processing '%s'...", i + 1, len(pending), fname)
        t0 = time.time()

        # 1) Load factor data (efficient: 1-2 parquet files per factor)
        try:
            fp = cache.get(fname, START, END)
        except Exception as exc:
            logger.warning("  Failed to load '%s': %s", fname, exc)
            error_count += 1
            continue

        if fp is None or fp.empty:
            logger.info("  No data available")
            skipped_no_data += 1
            continue

        # 2) Check common symbols with close panel
        common = list(set(fp.columns) & close_symbols)
        if len(common) < MIN_SYMBOLS:
            logger.info(
                "  Insufficient symbols (%d < %d), skipping",
                len(common),
                MIN_SYMBOLS,
            )
            skipped_few_symbols += 1
            continue

        # 3) Subset to common symbols (improves performance, reduces memory)
        fp_subset = fp[common]

        # 4) Run FactorReport with only quality_gate
        try:
            report = FactorReport(
                factor_data=fp_subset,
                price_data=close,
                factor_name=fname,
                config=REPORT_CONFIG,
            )
            result = report.run(run_backtest=False, skip_validation=True)
            if result is None or result.quality_gate is None:
                logger.info("  Quality gate returned None (no meaningful data)")
                skipped_few_symbols += 1
                continue

            # 5) Save HTML
            out_path = REPORTS_DIR / f"{fname}_report.html"
            report.to_html(str(out_path))
            elapsed = time.time() - t0
            grade = result.score.grade if result.score and result.score.grade else "N/A"
            logger.info(
                "  Done (%.1fs, grade=%s, symbols=%d, dates=%s → %s)",
                elapsed,
                grade,
                len(common),
                str(fp_subset.index[0])[:10],
                str(fp_subset.index[-1])[:10],
            )
            processed_count += 1

        except Exception as exc:
            logger.warning("  Report generation failed: %s", exc)
            import traceback

            traceback.print_exc()
            error_count += 1
            continue

        # Periodic status
        if (i + 1) % 50 == 0:
            elapsed = time.time() - total_start
            rate = (i + 1) / elapsed * 60
            done_total = len(done) + processed_count
            logger.info(
                "--- Progress: %d/%d done, %d gen (%.1f/min, elapsed=%.0fs) ---",
                i + 1,
                len(pending),
                processed_count,
                rate,
                elapsed,
            )

    total_elapsed = time.time() - total_start
    done_total = len(done) + processed_count
    logger.info("=" * 60)
    logger.info("Batch complete!")
    logger.info("  Total reports: %d (+%d new)", done_total, processed_count)
    logger.info("  Skipped (no data):   %d", skipped_no_data)
    logger.info("  Skipped (few symbols): %d", skipped_few_symbols)
    logger.info("  Errors: %d", error_count)
    logger.info("  Time: %.0fs (%.1f min)", total_elapsed, total_elapsed / 60)


if __name__ == "__main__":
    main()
