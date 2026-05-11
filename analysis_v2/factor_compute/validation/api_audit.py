"""Factor API audit — test FactorAPI latency and correctness."""

from __future__ import annotations

import logging
import random
import time

import pandas as pd

logger = logging.getLogger(__name__)


def run_api_audit() -> str:
    """Test FactorAPI with sample calls, checking latency and data quality.

    Queries random factors for random symbols and measures response time,
    data completeness, and value sanity.
    """
    from analysis_v2.data import _ensure_initialized
    from analysis_v2.factor_compute.config import get_dynamic_factors
    from analysis_v2.factors import FactorAPI

    _ensure_initialized()

    report_lines = ["=" * 60, "Factor API Audit", "=" * 60, ""]

    # Get available factors and symbols
    dynamic = get_dynamic_factors(
        exclude_categories={"intraday", "industry", "label", "champion"}
    )
    factors = random.sample(dynamic, min(10, len(dynamic))) if dynamic else []

    symbols = ["000001.SZ", "600519.SH", "000858.SZ", "300750.SZ", "601318.SH"]

    if not factors:
        report_lines.append("  No dynamic factors available.")
        return "\n".join(report_lines)

    report_lines.append(f"  Testing {len(factors)} factors x {len(symbols)} symbols")

    api = FactorAPI()
    end_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    start_date = (pd.Timestamp.now() - pd.Timedelta(days=30)).strftime("%Y-%m-%d")

    report_lines.append("")
    report_lines.append(
        f"{'Symbol':<12s} {'Factor':<25s} {'Latency':>8s} {'Rows':>6s} {'NaN%':>6s} {'Status'}"
    )
    report_lines.append("-" * 80)

    total_ok = 0
    total_fail = 0

    for symbol in symbols:
        for factor_name in factors:
            t0 = time.time()
            try:
                result = api.get_factors(
                    securities=[symbol],
                    factors=[factor_name],
                    start_date=start_date,
                    end_date=end_date,
                )
                elapsed = time.time() - t0
                if result is not None and factor_name in result.data:
                    series = result.data[factor_name]
                    if isinstance(series, pd.DataFrame):
                        vals = series.to_numpy().flatten()
                    else:
                        vals = series.values if hasattr(series, "values") else series
                    rows = len(vals) if hasattr(vals, "__len__") else 0
                    nan_pct = float(pd.isna(vals).mean()) if rows > 0 else 1.0
                    if nan_pct < 0.5 and rows > 0:
                        report_lines.append(
                            f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {rows:>6d} {nan_pct:>5.1%}  OK"
                        )
                        total_ok += 1
                    else:
                        report_lines.append(
                            f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {rows:>6d} {nan_pct:>5.1%}  EMPTY"
                        )
                        total_fail += 1
                else:
                    elapsed = time.time() - t0
                    report_lines.append(
                        f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {'-':>6s} {'-':>6s}  MISSING"
                    )
                    total_fail += 1
            except Exception as e:
                elapsed = time.time() - t0
                report_lines.append(
                    f"{symbol:<12s} {factor_name:<25s} {elapsed:>7.2f}s {'-':>6s} {'-':>6s}  ERROR: {e!s:.30}"
                )
                total_fail += 1

    report_lines.append("-" * 80)
    report_lines.append(f"  OK: {total_ok}  FAIL: {total_fail}")
    report_lines.append(
        "  Status: PASS" if total_fail == 0 else f"  Status: {total_fail} FAILURES"
    )

    return "\n".join(report_lines)
