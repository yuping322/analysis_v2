"""共享 pytest fixtures — plugin pipeline 测试用。"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# 让 test_plugin_pipeline.py 的 helper 可被复用
sys.path.insert(0, str(Path(__file__).parent))


def make_synthetic_daily(
    n_dates: int = 200,
    n_symbols: int = 30,
    seed: int = 42,
    drift: float = 0.0005,
    vol: float = 0.02,
) -> pd.DataFrame:
    """构造长表 DataFrame (date, symbol, close, high, low, ...)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-12-31", periods=n_dates)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    rows = []
    for sym in symbols:
        sym_drift = drift + (hash(sym) % 100) * 1e-5
        sym_vol = vol * (0.8 + (hash(sym + "v") % 50) * 0.01)
        price = 10.0
        sym_rng = np.random.default_rng(rng.integers(0, 2**31))
        for d in dates:
            ret = sym_rng.normal(sym_drift, sym_vol)
            price *= np.exp(ret)
            rows.append({
                "date": d,
                "symbol": sym,
                "open": price * (1 + sym_rng.normal(0, 0.005)),
                "high": price * (1 + abs(sym_rng.normal(0, 0.01))),
                "low": price * (1 - abs(sym_rng.normal(0, 0.01))),
                "close": price,
                "volume": sym_rng.integers(1_000_000, 50_000_000),
                "amount": price * sym_rng.integers(1_000_000, 50_000_000),
                "turnover_rate": abs(sym_rng.normal(0.02, 0.01)),
            })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture
def synthetic_daily():
    return make_synthetic_daily(n_dates=200, n_symbols=30, seed=42)


@pytest.fixture
def synthetic_with_financial():
    df = make_synthetic_daily(n_dates=200, n_symbols=20, seed=42)
    rng = np.random.default_rng(123)
    roe_map = {f"S{i:04d}": rng.normal(0.1, 0.05) for i in range(20)}
    gpm_map = {f"S{i:04d}": rng.normal(0.3, 0.1) for i in range(20)}
    df["roe_ttm"] = df["symbol"].map(roe_map).astype(float)
    df["gross_profit_margin"] = df["symbol"].map(gpm_map).astype(float)
    return df


@pytest.fixture
def temp_champions_dir():
    tmp = Path(tempfile.mkdtemp(prefix="test_champions_"))
    yield str(tmp)
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def examples_dir():
    return Path(__file__).parent.parent / "analysis_v2" / "plugins" / "_examples"
