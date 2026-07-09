"""Single-factor HTML report runner (adhoc, debug).

Generates a FactorReport HTML for one factor using FactorCache and writes it to
``data_cache/temp/reports/<factor>_report.html``.

Usage:
    uv run --no-sync python scripts/adhoc/run_factor_report.py <factor_name> \
        [--start 2024-01-01 --end 2025-12-31 --syms 300]
"""
from __future__ import annotations

import argparse
import logging
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
logging.getLogger("analysis_v2").setLevel(logging.ERROR)

import numpy as np
import pandas as pd  # noqa: E402

from analysis_v2.core import FactorCache  # noqa: E402
from analysis_v2.evaluation.reporting.factor_report import FactorReport  # noqa: E402


REPORT_DIR = Path(__file__).resolve().parents[2] / "data_cache" / "temp" / "reports"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("factor")
    parser.add_argument("--start", default="2024-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--syms", type=int, default=300)
    args = parser.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    cache = FactorCache()
    fw = cache.get(args.factor, args.start, args.end, ffill_days=0, ohlcv_fallback=False)
    if fw is None or fw.empty:
        print(f"NO_DATA {args.factor}")
        return 2

    fw = fw.sort_index()
    fw.columns = [str(c).lower() for c in fw.columns]
    fw = fw.T.groupby(level=0).first().T
    fw = fw.dropna(how="all")
    if fw.empty:
        print(f"ALL_NA {args.factor}")
        return 3

    if fw.shape[1] > args.syms:
        rng = np.random.default_rng(42)
        keep = rng.choice(fw.columns.to_numpy(), args.syms, replace=False)
        fw = fw.loc[:, keep]

    print(f"PANEL {args.factor} dates={fw.shape[0]} symbols={fw.shape[1]}")

    report = FactorReport(
        factor_data=fw, price_data=None, factor_name=args.factor,
    )
    report.run(run_backtest=False, skip_validation=True)
    out = REPORT_DIR / f"{args.factor}_report.html"
    report.to_html(str(out))
    print(f"OK {args.factor} size={out.stat().st_size}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
