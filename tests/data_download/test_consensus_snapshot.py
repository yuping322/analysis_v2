"""Tests for data_download/consensus_snapshot.py — ConsensusSnapshotDownloader.

Covers: import, initialization, skip existing, empty data, parquet write, exists check.
"""

from __future__ import annotations
from pathlib import Path
from unittest.mock import MagicMock, patch
import pandas as pd
import pytest


class TestConsensusSnapshotDownloader:
    def test_downloader_import(self):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        assert ConsensusSnapshotDownloader is not None

    def test_downloader_initialization(self, tmp_path):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        d = ConsensusSnapshotDownloader(snapshot_dir=tmp_path)
        assert d.snapshot_dir == tmp_path

    def test_run_skips_existing(self, tmp_path):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        d = ConsensusSnapshotDownloader(snapshot_dir=tmp_path)
        (tmp_path / "date=2024-06-01" / "analyst_forecast.parquet").parent.mkdir(
            parents=True
        )
        (tmp_path / "date=2024-06-01" / "analyst_forecast.parquet").write_text("")
        result = d.run("2024-06-01")
        assert result == 0

    def test_run_returns_zero_on_empty_data(self, tmp_path):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        d = ConsensusSnapshotDownloader(snapshot_dir=tmp_path)
        with patch.object(d, "_load_all_symbols", return_value=["000001.SZ"]):
            with patch(
                "analysis_v2.data_download.consensus_snapshot.DataSourceContext.get_data_source"
            ) as mock_get_ds:
                mock_ds = MagicMock()
                mock_ds.get_analyst_forecast.return_value = pd.DataFrame()
                mock_get_ds.return_value = mock_ds
                result = d.run("2024-06-01")
                assert result == 0

    def test_run_writes_parquet(self, tmp_path):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        d = ConsensusSnapshotDownloader(snapshot_dir=tmp_path)
        forecast_df = pd.DataFrame(
            {
                "year": [2025],
                "eps_mean": [1.5],
                "eps_min": [1.0],
                "eps_max": [2.0],
                "num_analysts": [5],
            }
        )
        with patch.object(d, "_load_all_symbols", return_value=["000001.SZ"]):
            with patch(
                "analysis_v2.data_download.consensus_snapshot.DataSourceContext.get_data_source"
            ) as mock_get_ds:
                mock_ds = MagicMock()
                mock_ds.get_analyst_forecast.return_value = forecast_df
                mock_get_ds.return_value = mock_ds
                result = d.run("2024-06-01")
                assert result == 1
                assert (
                    tmp_path / "date=2024-06-01" / "analyst_forecast.parquet"
                ).exists()

    def test_snapshot_exists(self, tmp_path):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        d = ConsensusSnapshotDownloader(snapshot_dir=tmp_path)
        assert d.snapshot_exists("2024-06-01") is False
        (tmp_path / "date=2024-06-01" / "analyst_forecast.parquet").parent.mkdir(
            parents=True
        )
        (tmp_path / "date=2024-06-01" / "analyst_forecast.parquet").write_text("")
        assert d.snapshot_exists("2024-06-01") is True
