"""
Memory smoke tests — guard the factor-batch pipeline against memory regressions.

USAGE:
    pytest tests/perf/test_memory_smoke.py -v

These tests are marked ``slow`` and are not run by default.
Run ``pytest -m 'not slow'`` to skip them in everyday development.

THRESHOLD MAINTENANCE:
After a structural memory improvement (P1-P2), measure the new baseline and
update ``PEAK_MEMORY_MB_BASELINE``.

MANUAL MEASUREMENT PROCEDURE (P0-4):

    git stash  # clean working tree first
    python3 -c "
    from analysis_v2.factor_batch import BatchConfig
    from analysis_v2.factor_batch.pipeline import run

    config = BatchConfig(
        start_date='2025-01-01',
        end_date='2025-12-31',
        symbols=None,            # all available (or filter to 500)
        categories=['technical'],
        chunk_days=60,
        workers=2,
    )
    result = run(config)
    print(f'PEAK_MEMORY_MB_BASELINE = {result.peak_memory_mb}')
    "

Then copy the printed value into ``PEAK_MEMORY_MB_BASELINE`` below.

NOTE: The CLI does not yet support ``--benchmark``; the snippet above is
the intended manual procedure until that flag is added.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Baseline — replace with measured values after the first P0-4 run
# ---------------------------------------------------------------------------
PEAK_MEMORY_MB_BASELINE = 1200.0
"""Peak process RSS (MB) for the standard 500 x 1y sample (placeholder)."""

_SLACK_FACTOR = 1.2


@pytest.mark.slow
@pytest.mark.skipif(
    True,  # always skip until baseline is measured
    reason="Baseline not yet measured — run the P0-4 procedure first",
)
def test_pipeline_peak_memory() -> None:
    """Assert factor-batch peak memory stays within 1.2x of baseline."""
    from analysis_v2.factor_batch.types import BatchConfig
    from analysis_v2.factor_batch.pipeline import run

    config = BatchConfig(
        symbols=None,
        start_date="2025-01-01",
        end_date="2025-12-31",
        categories=["technical"],
        chunk_days=60,
        workers=2,
    )
    result = run(config)

    peak = result.peak_memory_mb
    threshold = PEAK_MEMORY_MB_BASELINE * _SLACK_FACTOR

    logger.info(
        "Pipeline peak memory: %.0f MB (baseline %.0f MB, threshold %.0f MB)",
        peak, PEAK_MEMORY_MB_BASELINE, threshold,
    )
    assert peak < threshold, (
        f"Peak memory {peak:.0f} MB exceeds threshold {threshold:.0f} MB "
        f"(baseline {PEAK_MEMORY_MB_BASELINE:.0f} MB x {_SLACK_FACTOR})"
    )


@pytest.mark.slow
def test_memory_report_exists() -> None:
    """Check that the memory baseline doc is present and filled."""
    ref = Path("docs/reference/memory_baseline_20260704.md")
    assert ref.exists(), "Baseline doc not found -- run P0-4 measurement"
    content = ref.read_text()
    assert "待填充" not in content, (
        "Baseline doc still in placeholder state -- "
        "run measurement before trusting this test"
    )


@pytest.mark.slow
def test_baseline_threshold_is_reasonable() -> None:
    """Guard against accidentally setting the baseline to 0 or NaN."""
    assert PEAK_MEMORY_MB_BASELINE > 100.0, (
        f"PEAK_MEMORY_MB_BASELINE ({PEAK_MEMORY_MB_BASELINE}) looks wrong"
    )
