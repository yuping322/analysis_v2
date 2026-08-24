"""Shared fixtures for scripts tests — synthetic factor data & temp parquet structs."""

from __future__ import annotations
import os
import shutil
import tempfile
from pathlib import Path
from collections.abc import Generator
import numpy as np
import pandas as pd
import pytest


def make_synthetic_factor_data(
    n_dates: int = 20,
    n_symbols: int = 30,
    n_factors: int = 10,
    nan_ratio: float = 0.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Produce a long-format DataFrame simulating factor output.

    Columns: instrument, trade_date, future_return_1d, factor_0 … factor_N.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-12-31", periods=n_dates)
    symbols = [f"{i:06d}.sz" for i in range(1, n_symbols + 1)]

    rows = []
    for d in dates:
        for sym in symbols:
            row = {"instrument": sym, "trade_date": d.strftime("%Y-%m-%d"), "date": d}
            row["future_return_1d"] = rng.normal(0.0005, 0.02)
            for fi in range(n_factors):
                val = rng.normal(0, 1)
                if rng.random() < nan_ratio:
                    val = np.nan
                row[f"factor_{fi}"] = val
            rows.append(row)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["trade_date"] = df["trade_date"].astype(str)
    return df


def make_synthetic_factor_catalog(n_factors_per_dim: int = 2) -> pd.DataFrame:
    """Produce a dimension_factor_catalog.csv-like DataFrame with unique factors per dim.

    Each dimension gets its own block of factor_{start..start+n} names so
    different dimensions return different factor column sets when the df
    contains the corresponding columns.
    """
    dims = [
        "防御底仓(Defense)",
        "进攻Alpha(Alpha)",
        "小盘SMB(SMB)",
        "短线题材(Theme)",
        "成长性(Growth)",
        "杠杆风险(Leverage)",
        "会计质量(Accounting)",
        "交易活跃(Activity)",
        "技术摆动(Oscillator)",
        "流动性偿债(Liquidity)",
        "运营效率(Efficiency)",
        "现金流质量(CashFlow)",
        "分析师预期(Analyst)",
    ]
    records = []
    fi = 0
    for dim in dims:
        for _ in range(n_factors_per_dim):
            records.append(
                {"dimension": dim, "factor": f"factor_{fi}", "category": "synthetic"}
            )
            fi += 1
    return pd.DataFrame(records)


@pytest.fixture
def synthetic_factor_df() -> pd.DataFrame:
    """Standard 20-day x 30-stock x 10-factor synthetic panel."""
    return make_synthetic_factor_data(n_dates=20, n_symbols=30, n_factors=10)


@pytest.fixture
def synthetic_factor_catalog() -> pd.DataFrame:
    return make_synthetic_factor_catalog(n_factors_per_dim=5)


@pytest.fixture
def temp_factor_data_dir() -> Generator[Path, None, None]:
    """Temp dir with synthetic consolidated parquet files.

    Structure: <root>/consolidated_merged/factors_2024.parquet
    (matches load_factors_consolidated expected layout)

    Uses 120 symbols/day (not the shared synthetic_factor_df's 30) —
    historical_dim_alpha_v2.main()'s per-day alpha loop requires
    len(valid) >= 100 rows or it skips the day (see
    temp_file_group_dir's identical 120-symbol comment below).
    """
    tmp = Path(tempfile.mkdtemp())
    merged_dir = tmp / "consolidated_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    df = make_synthetic_factor_data(n_dates=20, n_symbols=120, n_factors=10)
    # Single consolidated file per year as expected by load_factors_consolidated
    out_path = merged_dir / "factors_2024.parquet"
    df.to_parquet(out_path, index=False)
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def temp_file_group_dir() -> Generator[Path, None, None]:
    """Temp dir with synthetic file-group parquet files (120 symbols for alpha calc).

    Structure: <root>/2024/2024-12-01/{alpha,financial,technical}.parquet
    120 symbols ensures the main() min-100-sample check passes.
    """
    tmp = Path(tempfile.mkdtemp())
    df = make_synthetic_factor_data(n_dates=3, n_symbols=120, n_factors=10)
    base_date = pd.Timestamp("2024-12-01")
    for day_offset in range(3):
        date_str = (base_date + pd.Timedelta(days=day_offset)).strftime("%Y-%m-%d")
        date_dir = tmp / "2024" / date_str
        date_dir.mkdir(parents=True, exist_ok=True)
        cols_a = ["instrument", "trade_date", "future_return_1d"] + [
            c
            for c in df.columns
            if c.startswith("factor_") and int(c.split("_")[1]) < 4
        ]
        cols_b = ["instrument", "trade_date"] + [
            c
            for c in df.columns
            if c.startswith("factor_") and 4 <= int(c.split("_")[1]) < 7
        ]
        cols_c = ["instrument", "trade_date"] + [
            c
            for c in df.columns
            if c.startswith("factor_") and int(c.split("_")[1]) >= 7
        ]
        date_rows = df[df["trade_date"] == date_str].copy()
        if date_rows.empty:
            date_rows = df.iloc[: len(df["instrument"].unique())].copy()
            date_rows["trade_date"] = date_str
        for name, cols in [
            ("alpha", cols_a),
            ("financial", cols_b),
            ("technical", cols_c),
        ]:
            valid = [c for c in cols if c in date_rows.columns]
            if valid:
                date_rows[valid].to_parquet(date_dir / f"{name}.parquet", index=False)
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def temp_parquet_file() -> Generator[Path, None, None]:
    """Single temp parquet file."""
    tmp = Path(tempfile.mkdtemp())
    fpath = tmp / "test.parquet"
    pd.DataFrame(
        {
            "instrument": ["000001.sz", "000002.sz", "000003.sz"],
            "trade_date": ["2024-12-01", "2024-12-01", "2024-12-01"],
            "factor_a": [0.1, 0.2, np.nan],
            "factor_b": [0.3, np.nan, 0.6],
        }
    ).to_parquet(fpath, index=False)
    yield fpath
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def temp_output_dir() -> Generator[Path, None, None]:
    """Empty temp dir for test outputs."""
    tmp = Path(tempfile.mkdtemp())
    yield tmp
    shutil.rmtree(tmp, ignore_errors=True)


@pytest.fixture
def zscore_test_data() -> pd.DataFrame:
    """10-row DataFrame with known values for z-score verification."""
    return pd.DataFrame(
        {
            "factor_a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            "factor_b": [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            "factor_c": [np.nan] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0],
            "factor_d_all_nan": [np.nan] * 10,
            "factor_e_const": [5.0] * 10,
        }
    )
