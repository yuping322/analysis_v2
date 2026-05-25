"""Tests for DataLoader chunked methods — mock-based, no real data."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis_v2.evaluation.cli.loader import DataLoader


# ── Fixtures ────────────────────────────────────────────────


@pytest.fixture
def symbols() -> list[str]:
    return [f"{i:06d}.sz" for i in range(1, 51)]  # 50 stocks


@pytest.fixture
def dates_300() -> list[str]:
    """300 continuous weekdays."""
    return [d.strftime("%Y-%m-%d") for d in pd.bdate_range("2020-01-01", periods=300)]


def _write_date_parquet(market_dir: Path, date_str: str, symbols: list[str]):
    n = len(symbols)
    df = pd.DataFrame(
        {
            "symbol": symbols,
            "close": np.random.uniform(10, 100, n).astype(np.float32),
            "open": np.random.uniform(10, 100, n).astype(np.float32),
            "high": np.random.uniform(10, 100, n).astype(np.float32),
            "low": np.random.uniform(10, 100, n).astype(np.float32),
            "volume": np.random.randint(10000, 1000000, n).astype(np.int64),
            "amount": np.random.uniform(1e6, 1e8, n).astype(np.float32),
            "turnover_rate": np.random.uniform(0.001, 0.05, n).astype(np.float32),
        }
    )
    out = market_dir / f"date={date_str}" / "data.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)


@pytest.fixture
def populated_market_dir(
    tmp_path: Path, dates_300: list[str], symbols: list[str]
) -> Path:
    """300 dates × 50 stocks of parquet files."""
    market_dir = tmp_path / "market_data" / "daily" / "stock_daily"
    market_dir.mkdir(parents=True)
    for ds in dates_300:
        _write_date_parquet(market_dir, ds, symbols)
    return market_dir


@pytest.fixture
def loader(populated_market_dir: Path, tmp_path: Path) -> DataLoader:
    return DataLoader(factor_dir=tmp_path, market_dir=populated_market_dir)


# ── _get_date_windows ────────────────────────────────────────


class TestGetDateWindows:
    def test_empty_files(self):
        windows = list(DataLoader._get_date_windows([], 100))
        assert len(windows) == 0

    def test_one_big_window(self):
        files = ["date=2020-01-01/data.parquet", "date=2020-01-02/data.parquet"]
        windows = list(DataLoader._get_date_windows(files, 100))
        assert len(windows) == 1
        assert len(windows[0]) == 2

    def test_exact_boundary(self):
        files = [
            f"date=2020-01-0{i}/data.parquet"
            for i in range(1, 11)
        ]
        windows = list(DataLoader._get_date_windows(files, 5))
        assert len(windows) == 2
        assert len(windows[0]) == 5
        assert len(windows[1]) == 5

    def test_partial_last_window(self):
        files = [
            f"date=2020-01-0{i}/data.parquet"
            for i in range(1, 8)
        ]
        windows = list(DataLoader._get_date_windows(files, 3))
        assert len(windows) == 3
        assert len(windows[0]) == 3
        assert len(windows[1]) == 3
        assert len(windows[2]) == 1


# ── load_close_panel_chunked ──────────────────────────────────


class TestClosePanelChunked:
    def test_chunked_matches_full(self, loader, dates_300):
        full = loader.load_close_panel()
        chunks = list(loader.load_close_panel_chunked(chunk_days=100))
        combined = pd.concat(chunks).sort_index().sort_index(axis=1)
        pd.testing.assert_frame_equal(combined, full)

    def test_chunk_count(self, loader):
        chunks = list(loader.load_close_panel_chunked(chunk_days=100))
        assert len(chunks) == 3  # 300 / 100 = 3

    def test_each_chunk_at_most_chunk_days(self, loader):
        for chunk in loader.load_close_panel_chunked(chunk_days=100):
            assert len(chunk) <= 100

    def test_single_chunk_when_large_chunk_days(self, loader):
        chunks = list(loader.load_close_panel_chunked(chunk_days=500))
        assert len(chunks) == 1

    def test_empty_when_no_data(self, tmp_path):
        empty_loader = DataLoader(factor_dir=tmp_path, market_dir=tmp_path)
        chunks = list(empty_loader.load_close_panel_chunked(chunk_days=60))
        assert len(chunks) == 0

    def test_respects_start_end(
        self, populated_market_dir, symbols, dates_300, tmp_path
    ):
        loader = DataLoader(factor_dir=tmp_path, market_dir=populated_market_dir)
        half = len(dates_300) // 2
        start, end = dates_300[0], dates_300[half]
        chunks = list(
            loader.load_close_panel_chunked(
                start_date=start, end_date=end, chunk_days=30
            )
        )
        assert len(chunks) > 0
        total_dates = sum(len(c) for c in chunks)
        assert total_dates <= half + 1

    def test_default_chunk_days_is_100(self, loader):
        chunks = list(loader.load_close_panel_chunked(start_date="2020-01-01"))
        assert len(chunks) == 3

    def test_minimal_chunk_days(self, loader):
        chunks = list(
            loader.load_close_panel_chunked(chunk_days=5, end_date="2020-01-31")
        )
        assert all(len(c) <= 5 for c in chunks)


# ── load_extended_panel_chunked ───────────────────────────────


class TestExtendedPanelChunked:
    def test_chunked_matches_full(self, loader, dates_300):
        full = loader.load_extended_panel()
        full_raw = loader._raw_columns

        close_chunks: list[pd.DataFrame] = []
        raw_chunks: dict[str, list[pd.DataFrame]] = {}
        for close_c, raw_c in loader.load_extended_panel_chunked(chunk_days=100):
            close_chunks.append(close_c)
            for k, v in raw_c.items():
                raw_chunks.setdefault(k, []).append(v)

        combined_close = pd.concat(close_chunks).sort_index().sort_index(axis=1)
        pd.testing.assert_frame_equal(combined_close, full)

        for col in full_raw:
            combined_raw = pd.concat(raw_chunks[col]).sort_index().sort_index(axis=1)
            pd.testing.assert_frame_equal(combined_raw, full_raw[col])

    def test_chunk_count(self, loader):
        chunks = list(loader.load_extended_panel_chunked(chunk_days=100))
        assert len(chunks) == 3

    def test_custom_columns(self, loader):
        for _close_c, raw_c in loader.load_extended_panel_chunked(
            columns=["close", "volume"], chunk_days=100
        ):
            assert "close" in raw_c
            assert "volume" in raw_c
            assert "open" not in raw_c

    def test_empty_when_no_data(self, tmp_path):
        empty_loader = DataLoader(factor_dir=tmp_path, market_dir=tmp_path)
        chunks = list(empty_loader.load_extended_panel_chunked(chunk_days=60))
        assert len(chunks) == 0


# ── load_factor_panels_chunked ────────────────────────────────


class TestFactorPanelsChunked:
    def test_empty_when_no_factor_dir(self, loader):
        chunks = list(loader.load_factor_panels_chunked(["ma_5"], chunk_days=60))
        assert len(chunks) == 0

    def test_empty_factor_names(self, loader):
        chunks = list(loader.load_factor_panels_chunked([], chunk_days=60))
        assert len(chunks) == 0


# ── Memory growth verification ────────────────────────────────


@pytest.mark.skip(reason="需要大数据集，见 scripts/debug/verify_loader_memory.py")
class TestMemoryGrowth:
    """Verify chunked loading uses less peak memory than full loading.

    需要真实的大数据集（2000+ 日期、900+ 股票）才能有效测量 RSS 差异。
    完整验证见 scripts/debug/verify_loader_memory.py。
    """

    def test_chunked_uses_less_peak_memory(self, loader):
        pass
