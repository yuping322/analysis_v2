#!/usr/bin/env python3
"""Detailed profiling: init phases, batch compute, and per-FR-factor timing."""

import time
import cProfile
import io
import pstats
import sys

import pandas as pd
import numpy as np

TEST_DATE = "2026-05-13"
SYMBOLS = ["600519.SH", "000858.SZ", "601318.SH", "002415.SZ", "300750.SZ"]


def phase_timing():
    """Phase-by-phase timing of initialization and computation."""
    from analysis_v2.core.config import CACHE_DIR
    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext

    data_dir = str(CACHE_DIR / "market_data")

    times = {}

    # ── Phase 1: StorageDataSource init ──
    t0 = time.perf_counter()
    base_ds = StorageDataSource(data_dir)
    times["StorageDataSource.__init__"] = time.perf_counter() - t0

    # ── Phase 2: SessionDataSource init ──
    t0 = time.perf_counter()
    session = SessionDataSource(base_ds, SYMBOLS, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)
    times["SessionDataSource.__init__"] = time.perf_counter() - t0

    print("Phase timing (init):")
    for name, t in times.items():
        print(f"  {name}: {t:.2f}s")

    # ── Phase 3: FactorComputer init ──
    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.factor_compute.config import get_dynamic_factors

    all_factors = get_dynamic_factors()
    print(f"\nTotal factors: {len(all_factors)}")

    # Group factors
    from analysis_v2.factor_compute.computer import _BATCH_COMPUTABLE_FACTORS, _BATCH_CATEGORIES
    from analysis_v2.factors.base import FactorRegistry

    batch_factors = [f for f in all_factors if f in _BATCH_COMPUTABLE_FACTORS]
    fr_factors = [f for f in all_factors if f not in _BATCH_COMPUTABLE_FACTORS]

    print(f"  Batch factors: {len(batch_factors)}")
    print(f"  FR (individual) factors: {len(fr_factors)}")

    return session, all_factors, batch_factors, fr_factors


def profile_batch_compute(batch_factors):
    """cProfile batch computation."""
    from analysis_v2.factor_compute.computer import FactorComputer

    computer = FactorComputer(factor_names=batch_factors)
    pr = cProfile.Profile()
    pr.enable()
    result = computer.compute(TEST_DATE, SYMBOLS)
    pr.disable()

    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    ps.print_stats(30)
    print("\nTop 30 cumtime (batch compute):")
    print(s.getvalue())

    s2 = io.StringIO()
    ps2 = pstats.Stats(pr, stream=s2).sort_stats("tottime")
    ps2.print_stats(20)
    print("Top 20 tottime (batch compute):")
    print(s2.getvalue())

    return result


def profile_fr_factors(fr_factors):
    """Time every individual FR factor, find slowest."""
    from analysis_v2.factor_compute.computer import FactorComputer

    results = []
    # sample first 100 to keep time reasonable
    sample = fr_factors[:100] if len(fr_factors) > 100 else fr_factors
    for i, name in enumerate(sample):
        t0 = time.perf_counter()
        try:
            comp = FactorComputer(factor_names=[name])
            res = comp.compute(TEST_DATE, SYMBOLS)
            elapsed = time.perf_counter() - t0
            n_cols = (
                len([c for c in res.df.columns if c not in ("date", "symbol")])
                if not res.df.empty
                else 0
            )
            results.append((name, elapsed, n_cols, len(res.errors)))
        except Exception as e:
            elapsed = time.perf_counter() - t0
            results.append((name, elapsed, 0, str(e)))
        if (i + 1) % 10 == 0:
            print(f"  FR factors: {i+1}/{len(sample)} done")

    # sort by elapsed descending
    results.sort(key=lambda x: x[1], reverse=True)
    print(f"\nTop 20 slowest FR factors (sampled {len(sample)}):")
    print(f"{'Factor':35s} {'Time(s)':10s} {'Cols':6s} {'Errors':8s}")
    print("-" * 60)
    for name, elapsed, n_cols, err in results[:20]:
        print(f"{name:35s} {elapsed:<10.3f} {n_cols:<6d} {str(err):<8s}")
    print(f"\n  Avg: {np.mean([r[1] for r in results]):.3f}s  "
          f"Median: {np.median([r[1] for r in results]):.3f}s  "
          f"Total: {np.sum([r[1] for r in results]):.1f}s")
    return results


def profile_with_cprofile_full():
    """Full cProfile of a compute run with moderate factor count."""
    from analysis_v2.factor_compute.computer import FactorComputer
    from analysis_v2.factor_compute.config import get_dynamic_factors

    all_factors = get_dynamic_factors()
    # mix of batch + FR to show the full picture
    test_factors = all_factors[:50]  # 50 factors mix

    computer = FactorComputer(factor_names=test_factors)
    pr = cProfile.Profile()
    pr.enable()
    result = computer.compute(TEST_DATE, SYMBOLS)
    pr.disable()

    # Sort by cumtime and print
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumtime")
    ps.print_stats(40)
    print("\nFull run top 40 cumtime (50 factors):")
    print(s.getvalue())

    s2 = io.StringIO()
    ps2 = pstats.Stats(pr, stream=s2).sort_stats("tottime")
    ps2.print_stats(30)
    print("Full run top 30 tottime:")
    print(s2.getvalue())

    # Also check number of calls
    s3 = io.StringIO()
    ps3 = pstats.Stats(pr, stream=s3).sort_stats("ncalls")
    ps3.print_stats(20)
    print("Full run top 20 ncalls:")
    print(s3.getvalue())

    return result


if __name__ == "__main__":
    print("=" * 60)
    print("Factor Computation Performance Profile")
    print(f"  Date: {TEST_DATE}")
    print(f"  Symbols: {SYMBOLS}")
    print("=" * 60)

    # Phase 1: Init timing
    session, all_factors, batch_factors, fr_factors = phase_timing()

    # Phase 2: Batch compute cProfile
    print("\n" + "=" * 60)
    print("Batch Compute cProfile")
    print("=" * 60)
    batch_result = profile_batch_compute(batch_factors)

    # Phase 3: Individual FR factor timing
    print("\n" + "=" * 60)
    print("FR Factor Timing (per-factor)")
    print("=" * 60)
    fr_results = profile_fr_factors(fr_factors)

    # Phase 4: Full run cProfile (mixed factors)
    print("\n" + "=" * 60)
    print("Full Run cProfile (50 mixed factors)")
    print("=" * 60)
    result = profile_with_cprofile_full()

    print("\nDone.")
