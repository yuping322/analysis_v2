"""Tests for data/panel_loader.py — parquet-based factor panel loading.

Uses tmp_path to create minimal fake cache directories with parquet files.
Focuses on the core logic paths: file discovery, coverage threshold,
market data fallback, and error handling.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.panel_loader import build_factor_panel


def _write_factor_parquet(
    cache_dir: Path,
    year: str,
    date: str,
    n_symbols: int = 10,
    seed: int | None = None,
) -> None:
    """Write a minimal factor parquet file for a single date."""
    if seed is None:
        seed = abs(hash(f"{date}_{n_symbols}")) % (2**32 - 1)
    np.random.seed(seed)
    dir_path = cache_dir / year / date
    dir_path.mkdir(parents=True, exist_ok=True)
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    df = pd.DataFrame(
        {
            "date": date,
            "symbol": symbols,
            "factor_alpha": np.random.randn(n_symbols),
            "factor_beta": np.random.randn(n_symbols),
        }
    )
    df.to_parquet(dir_path / "factors.parquet")


# ══════════════════════════════════════════════════════════════════════
# build_factor_panel
# ══════════════════════════════════════════════════════════════════════


class TestBuildFactorPanel:
    def test_basic_panel_construction(self, tmp_path):
        """Creates a valid MultiIndex panel from parquet cache."""
        for date in ["2024-01-02", "2024-01-03", "2024-01-04"]:
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=5)
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-04",
            cache_dir=str(tmp_path),
            winsorize=False,
            standardize=False,
        )
        assert isinstance(panel, pd.DataFrame)
        assert panel.index.names == ["date", "symbol"]
        assert "factor_alpha" in panel.columns
        assert "factor_beta" in panel.columns
        # 3 dates × 5 symbols
        assert len(panel) == 15

    def test_missing_cache_dir(self):
        """Non-existent cache directory → FileNotFoundError."""
        with pytest.raises(FileNotFoundError, match="Factor cache not found"):
            build_factor_panel(
                "2024-01-01", "2024-01-31", cache_dir="/nonexistent/path"
            )

    def test_empty_cache_raises(self, tmp_path):
        """Empty cache directory (no parquet files) → ValueError."""
        (tmp_path / "2024" / "2024-01-02").mkdir(parents=True)
        with pytest.raises(ValueError, match="No factor data found"):
            build_factor_panel("2024-01-02", "2024-01-02", cache_dir=str(tmp_path))

    def test_coverage_threshold_drops_sparse_columns(self, tmp_path):
        """Factor present in only 1 of 4 dates → dropped as sparse."""
        for i, date in enumerate(
            ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
        ):
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=5)
            if i == 0:
                # Add a sparse column only in first date
                dir_path = tmp_path / "2024" / date
                df = pd.read_parquet(dir_path / "factors.parquet")
                df["sparse_col"] = np.random.randn(5)
                df.to_parquet(dir_path / "factors.parquet")
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-05",
            cache_dir=str(tmp_path),
            winsorize=False,
            standardize=False,
        )
        # sparse_col should be dropped (only 1/4 dates = 25% coverage, threshold is 80%)
        assert "sparse_col" not in panel.columns
        # But factor_alpha and factor_beta should be present
        assert "factor_alpha" in panel.columns
        assert "factor_beta" in panel.columns

    def test_returns_column_added(self, tmp_path):
        """'returns' column is added (NaN when no market data found)."""
        for date in ["2024-01-02", "2024-01-03"]:
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=5)
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-03",
            cache_dir=str(tmp_path),
            winsorize=False,
            standardize=False,
        )
        assert "returns" in panel.columns

    def test_date_filtering(self, tmp_path):
        """Dates outside the range are not included."""
        for date in ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-10"]:
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=3)
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-03",
            cache_dir=str(tmp_path),
            winsorize=False,
            standardize=False,
        )
        dates_in_panel = panel.index.get_level_values("date").unique()
        expected = pd.DatetimeIndex(["2024-01-02", "2024-01-03"])
        assert set(dates_in_panel) == set(expected)

    def test_max_symbols_limits_rows(self, tmp_path):
        """max_symbols parameter limits the number of unique symbols."""
        for date in ["2024-01-02", "2024-01-03"]:
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=20)
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-03",
            cache_dir=str(tmp_path),
            max_symbols=5,
            winsorize=False,
            standardize=False,
        )
        n_symbols = panel.index.get_level_values("symbol").nunique()
        assert n_symbols == 5

    def test_winsorize_and_standardize(self, tmp_path):
        """winsorize=True and standardize=True don't crash — applies preprocessing."""
        for date in ["2024-01-02", "2024-01-03", "2024-01-04"]:
            _write_factor_parquet(tmp_path, "2024", date, n_symbols=10)
        panel = build_factor_panel(
            "2024-01-02",
            "2024-01-04",
            cache_dir=str(tmp_path),
            winsorize=True,
            standardize=True,
        )
        assert "factor_alpha" in panel.columns
        assert "factor_beta" in panel.columns
        assert len(panel) > 0

    def test_multi_year_range(self, tmp_path):
        """Date range spanning multiple years works."""
        for year in ["2023", "2024"]:
            for date in [f"{year}-01-02", f"{year}-01-03"]:
                _write_factor_parquet(tmp_path, year, date, n_symbols=3)
        panel = build_factor_panel(
            "2023-01-02",
            "2024-01-03",
            cache_dir=str(tmp_path),
            winsorize=False,
            standardize=False,
        )
        assert len(panel) == 12  # 2 years × 2 dates × 3 symbols
