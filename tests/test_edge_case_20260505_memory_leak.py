"""
Edge Case Tests: Memory Leak Detection
Testing for memory leaks in frequent operations like factor computation, caching, etc.
"""

import gc
import pytest
import numpy as np
import pandas as pd
from typing import List

# Import the analysis_v2 modules (we'll use some core factors or utilities)
from analysis_v2.factors import momentum, risk
from analysis_v2.factors import preprocess


def generate_mock_data(n_days: int = 252, n_symbols: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate large mock OHLCV data for stress testing."""
    np.random.seed(seed)
    dates = pd.date_range(start='2020-01-01', periods=n_days, freq='B')
    symbols = [f'STOCK_{i:04d}' for i in range(n_symbols)]

    # Create multi-index
    index = pd.MultiIndex.from_product([dates, symbols], names=['date', 'symbol'])

    # Generate data
    data = pd.DataFrame(index=index)
    data['open'] = np.random.uniform(10, 500, size=len(index))
    data['high'] = data['open'] + np.random.uniform(0, 20, size=len(index))
    data['low'] = data['open'] - np.random.uniform(0, 20, size=len(index))
    data['close'] = (data['open'] + data['high'] + data['low']) / 3 + np.random.uniform(-5, 5, size=len(index))
    data['volume'] = np.random.randint(1_000_000, 100_000_000, size=len(index))

    return data


def measure_memory(iterations: int = 100, warmup: int = 10) -> List[int]:
    """
    Measure memory usage before and after each iteration.
    Returns list of memory usage (in bytes) after each iteration.
    """
    import tracemalloc

    tracemalloc.start()
    memory_usage: List[int] = []

    # Warmup
    mock_data = generate_mock_data(n_days=10, n_symbols=50)
    factor = momentum.Momentum1M()
    factor.compute(mock_data)

    # Cleanup before measurement
    del mock_data, factor
    gc.collect()
    gc.collect()
    gc.collect()

    # Start measuring
    tracemalloc.reset_peak()

    mock_data = generate_mock_data(n_days=252, n_symbols=500)

    for i in range(iterations):
        # Compute factors
        factor1 = momentum.Momentum1M()
        factor2 = risk.RiskVolatility20D()
        factor3 = momentum.Momentum6M()

        res1 = factor1.compute(mock_data)
        res2 = factor2.compute(mock_data)
        res3 = factor3.compute(mock_data)

        # Cleanup
        del factor1, factor2, factor3, res1, res2, res3
        gc.collect()

        # Snapshot
        current, peak = tracemalloc.get_traced_memory()
        memory_usage.append(current)

    del mock_data
    gc.collect()

    tracemalloc.stop()
    return memory_usage


def test_memory_leak_factor_computation():
    """
    Test that repeated factor computation doesn't cause linear memory growth.
    We expect memory usage to stabilize after a few iterations.
    """
    memory_usage = measure_memory(iterations=50, warmup=10)

    # Analyze: check if last 20 iterations' memory usage is not increasing
    first_half_avg = np.mean(memory_usage[:15])
    last_half_avg = np.mean(memory_usage[-15:])
    max_growth = (last_half_avg - first_half_avg) / first_half_avg if first_half_avg > 0 else 0

    # Allow small growth (maybe some caches are populated, but not linear)
    assert max_growth < 0.2, (
        f"Potential memory leak detected: memory grew by {max_growth:.2%} "
        f"from {first_half_avg / 1024 / 1024:.2f} MB to {last_half_avg / 1024 / 1024:.2f} MB"
    )


def test_memory_leak_cache_store():
    """
    Test cache store operations for memory leaks.
    """
    from analysis_v2.core.cache.store import CacheStore
    import tempfile
    import os

    # Create temp dir
    temp_dir = tempfile.TemporaryDirectory()
    cache_dir = os.path.join(temp_dir.name, "test_cache")

    # Create cache store
    store = CacheStore(cache_dir=cache_dir, namespace="test_leak")

    mock_data = generate_mock_data(n_days=100, n_symbols=200)
    gc.collect()

    memory_before = []
    memory_after = []

    # Measure a few runs
    import tracemalloc
    tracemalloc.start()

    for i in range(30):
        gc.collect()
        current_before, _ = tracemalloc.get_traced_memory()
        memory_before.append(current_before)

        # Cache some data
        key = f"test_key_{i}"
        store.put(key, mock_data)
        retrieved = store.get(key)
        assert retrieved is not None
        del key, retrieved

        gc.collect()
        current_after, _ = tracemalloc.get_traced_memory()
        memory_after.append(current_after)

    tracemalloc.stop()
    temp_dir.cleanup()

    # Check for growth
    before_growth = (np.mean(memory_after[-10:]) - np.mean(memory_before[-10:])) / np.mean(memory_before[-10:]) if np.mean(memory_before[-10:]) > 0 else 0
    assert before_growth < 0.25, f"Potential cache memory leak: grew by {before_growth:.2%}"


def test_memory_leak_batch_preprocessing():
    """
    Test batch preprocessing pipeline for memory leaks.
    """
    mock_data = generate_mock_data(n_days=200, n_symbols=400)
    gc.collect()

    import tracemalloc
    tracemalloc.start()

    memory_samples = []

    for i in range(50):
        gc.collect()
        current, _ = tracemalloc.get_traced_memory()
        memory_samples.append(current)

        # Do some preprocessing
        res1 = preprocess.fill_missing(mock_data)
        res2 = preprocess.normalize_price(mock_data)
        res3 = preprocess.compute_log_returns(mock_data)
        del res1, res2, res3

        gc.collect()

    tracemalloc.stop()

    # Check
    start_avg = np.mean(memory_samples[:15])
    end_avg = np.mean(memory_samples[-15:])
    growth = (end_avg - start_avg) / start_avg if start_avg > 0 else 0

    assert growth < 0.2, f"Potential memory leak in preprocessing: grew by {growth:.2%}"

