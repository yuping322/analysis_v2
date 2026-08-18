"""Builds a small, deterministic factor_cache/ directory tree matching the
schema documented in docs/reference/factor_file_contract.md.

Used by tests/api/test_factor_file_contract.py to verify FactorCache and
analysis_v2.api.factor_manifest() agree with the documented contract. The
qsearch project's AnalysisCacheReader should build an equivalent fixture
(same directory layout, same schema) to validate its own reader against
the same contract — this module can't be imported across repos, but its
construction is intentionally simple enough to reproduce independently.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

# 5 factors, 20 trading days, spanning a single year-partition — deliberately
# tiny so the fixture is fast and its expected values can be reasoned about
# by hand.
FACTOR_NAMES = ["pe_ratio", "pb_ratio", "roe_ttm", "momentum_20d", "volatility_20d"]
SYMBOLS = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH"]
N_DATES = 20
YEAR = 2025
START_DATE = f"{YEAR}-01-02"


def build_sample_factor_cache(root: Path) -> dict:
    """Write the fixture tree under ``root`` (expected to already be
    ``.../data_cache``) and return the expected manifest ``factors`` dict
    for comparison (``{name: {first_date, last_date, n_dates}}``).

    Splits the 5 factors across two parquet files per date directory
    (3 + 2) specifically to exercise the outer-merge-on-(date,symbol) path
    documented in the contract, not just the single-file case.
    """
    dates = pd.bdate_range(START_DATE, periods=N_DATES)
    assert all(d.year == YEAR for d in dates), (
        "fixture must stay within one year partition"
    )

    rng = np.random.default_rng(42)
    factors_dir = root / "factors"

    for d in dates:
        date_dir = factors_dir / str(YEAR) / d.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)

        base = pd.DataFrame({"date": d, "symbol": SYMBOLS})
        batch1 = base.copy()
        for name in FACTOR_NAMES[:3]:
            batch1[name] = rng.standard_normal(len(SYMBOLS))
        batch1.to_parquet(date_dir / "factors_batch1.parquet", index=False)

        batch2 = base.copy()
        for name in FACTOR_NAMES[3:]:
            batch2[name] = rng.standard_normal(len(SYMBOLS))
        batch2.to_parquet(date_dir / "factors_batch2.parquet", index=False)

    first_date = dates[0].strftime("%Y-%m-%d")
    last_date = dates[-1].strftime("%Y-%m-%d")
    return {
        name: {"first_date": first_date, "last_date": last_date, "n_dates": N_DATES}
        for name in FACTOR_NAMES
    }
