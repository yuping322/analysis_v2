#!/usr/bin/env python3
"""B0-1: Validate label horizon impact on factor IC (1d vs 5d vs 10d)"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING)

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

PROD_FACTORS = [
    "prod_amt_std",
    "prod_indneut_ret_amt_std",
    "prod_ret_amt_std",
    "prod_volume_amplitude",
    "prod_amp_vol_std",
]

PERIODS = [
    ("2018-01-01", "2020-12-31", "OOS1"),
    ("2021-01-01", "2023-12-31", "OOS2"),
    ("2024-01-01", "2026-07-01", "OOS3"),
]


def main():
    cache = FactorCache()
    ev = FactorEval()

    rows = []
    for start, end, label in PERIODS:
        print(f"\n{'=' * 60}")
        print(f"  Period: {label} ({start} ~ {end})")
        print(f"{'=' * 60}")

        ohlcv = cache.load_market_panel(start, end)
        if not ohlcv or "close" not in ohlcv:
            print("  No OHLCV data; skip")
            continue
        close = ohlcv["close"]

        for fname in PROD_FACTORS:
            try:
                panel = cache.get(fname, start, end)
                if panel is None or panel.empty:
                    print(f"  {fname}: no data, skip")
                    continue
            except Exception as e:
                print(f"  {fname}: error loading — {e}")
                continue

            for horizon in (1, 5, 10):
                returns = close.pct_change(horizon).shift(-horizon)
                if returns.isna().all().all():
                    continue
                try:
                    ic = ev.ic(panel, returns)
                    if ic.empty:
                        continue
                    summary = ev.ic_summary(ic)
                    mean_ic = summary.get("mean_ic", np.nan)
                    ir_val = summary.get("ir", np.nan)
                    tstat = summary.get("t_stat", np.nan)
                except Exception as e:
                    print(f"  {fname} h={horizon}d: IC error — {e}")
                    continue

                rows.append(
                    {
                        "period": label,
                        "factor": fname,
                        "horizon": f"{horizon}d",
                        "mean_ic": mean_ic,
                        "ir": ir_val,
                        "t_stat": tstat,
                    }
                )
                print(
                    f"  {fname:40s} h={horizon}d: IC={mean_ic:+.4f}  IR={ir_val:+.2f}"
                )

    df = pd.DataFrame(rows)
    if df.empty:
        print("\nNo results collected.")
        return

    print(f"\n{'=' * 60}")
    print("  SUMMARY: Average IC by horizon")
    print(f"{'=' * 60}")
    for h in ["1d", "5d", "10d"]:
        sub = df[df.horizon == h].dropna(subset=["mean_ic"])
        if not sub.empty:
            print(
                f"  {h}: mean IC={sub['mean_ic'].mean():+.4f}  "
                f"mean IR={sub['ir'].mean():+.2f}  "
                f"factors={sub['factor'].nunique()}  "
                f"n={len(sub)}"
            )

    print(f"\n{'=' * 60}")
    print("  PERIOD BREAKDOWN")
    print(f"{'=' * 60}")
    pivot = df.groupby(["period", "horizon"])["mean_ic"].mean().unstack()
    print(pivot.to_string(float_format=lambda x: f"{x:+.4f}"))

    print(f"\n{'=' * 60}")
    print("  VERDICT")
    print(f"{'=' * 60}")
    means = df.groupby("horizon")["mean_ic"].mean()
    best_h = means.idxmax()
    print(f"  Best horizon: {best_h} (mean IC={means[best_h]:+.4f})")
    best_is_5d = best_h == "5d"
    print(
        f"  {'YES - 5d horizon recommended. Implement B0-1.' if best_is_5d else 'NO - 1d horizon remains best.'}"
    )
    print(f"  5d vs 1d: ΔIC={means.get('5d', 0) - means.get('1d', 0):+.4f}")
    print(f"  10d vs 1d: ΔIC={means.get('10d', 0) - means.get('1d', 0):+.4f}")


if __name__ == "__main__":
    main()
