"""Factor stability audit — IC stability across time windows."""

from __future__ import annotations

import logging
import random

import numpy as np

logger = logging.getLogger(__name__)


def run_stability_audit() -> str:
    """Check IC stability of sample factors across multiple time windows.

    Reads cached factor data, computes IC per window, reports stability stats.
    """
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR
    from analysis_v2.factors import FactorRegistry

    report_lines = ["=" * 60, "Factor Stability Audit", "=" * 60, ""]
    store = FactorStore(FACTOR_CACHE_DIR)

    all_dates = sorted(store.list_dates())

    if len(all_dates) < 60:
        report_lines.append(
            f"  Insufficient cache data: {len(all_dates)} dates (need >= 60)"
        )
        report_lines.append(
            "  Run 'factor compute run' or 'factor compute pool' to populate cache first."
        )
        return "\n".join(report_lines)

    report_lines.append(
        f"  Cache dates: {len(all_dates)}, range {all_dates[0]} ~ {all_dates[-1]}"
    )

    # Pick factors that have dependencies (computable technical/fundamental)
    all_factors = FactorRegistry.list_factors()
    computable = [
        f
        for f in all_factors
        if (
            hasattr(FactorRegistry.get(f), "dependencies")
            and FactorRegistry.get(f).dependencies
        )
        or (
            hasattr(FactorRegistry.get(f), "expression")
            and FactorRegistry.get(f).expression
        )
    ]
    if not computable:
        report_lines.append("  No computable factors found.")
        return "\n".join(report_lines)

    sample = random.sample(computable, min(30, len(computable)))

    # Split dates into 3 windows
    n = len(all_dates)
    windows = [
        ("early", all_dates[: n // 3]),
        ("middle", all_dates[n // 3 : 2 * n // 3]),
        ("late", all_dates[2 * n // 3 :]),
    ]

    report_lines.append("")
    report_lines.append(
        f"  Sampling {len(sample)} factors across {len(windows)} windows"
    )
    report_lines.append("")

    stable_count = 0
    unstable_count = 0

    for fname in sample:
        ic_by_window = {}
        for wname, wdates in windows:
            ics = []
            for date_str in wdates:
                try:
                    df = store.read(date_str, category="factors")
                    if df is not None and not df.empty and fname in df.columns:
                        vals = df[fname].dropna()
                        if len(vals) > 10:
                            if "returns" in df.columns:
                                rets = df["returns"].dropna()
                                common = vals.index.intersection(rets.index)
                                if len(common) > 10:
                                    ic = (
                                        vals.loc[common]
                                        .rank()
                                        .corr(rets.loc[common].rank())
                                    )
                                    ics.append(ic)
                except Exception:
                    continue

            if ics:
                ic_by_window[wname] = {
                    "mean": np.mean(ics),
                    "std": np.std(ics),
                    "n": len(ics),
                }

        if not ic_by_window:
            continue

        ic_means = [v["mean"] for v in ic_by_window.values()]
        stability = 1.0 - (np.std(ic_means) / (np.mean(np.abs(ic_means)) + 1e-10))

        if stability > 0.5:
            stable_count += 1
        else:
            unstable_count += 1

        report_lines.append(
            f"  {fname:<30s} "
            + " | ".join(
                f"{wn}: IC={ic_by_window[wn]['mean']:+.3f}"
                for wn in sorted(ic_by_window)
            )
            + f"  stability={stability:.3f}"
        )

    report_lines.append("")
    report_lines.append(
        f"  Stable (>0.5): {stable_count}  Unstable (<=0.5): {unstable_count}"
    )
    report_lines.append(
        "  Status: STABLE" if unstable_count <= stable_count else "  Status: VOLATILE"
    )

    return "\n".join(report_lines)
