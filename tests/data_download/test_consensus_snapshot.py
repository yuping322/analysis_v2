"""Tests for data_download/consensus_snapshot.py — ConsensusSnapshotDownloader.

Covers: missing dates, partial data, error handling.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.config import CONSENSUS_SNAPSHOT_DIR


class TestConsensusSnapshotDownloader:
    """Tests for ConsensusSnapshotDownloader edge cases."""

    def test_downloader_import(self):
        """ConsensusSnapshotDownloader imports without error."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        assert ConsensusSnapshotDownloader is not None

    def test_downloader_initialization(self):
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()
        assert downloader.output_dir is not None

    def test_downloader_missing_date_returns_empty(self):
        """Download for a date with no data returns gracefully."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        # Mock the data source to return empty
        with patch.object(downloader, "data_source") as mock_ds:
            mock_ds.get_fundamental.return_value = pd.DataFrame()
            result = downloader.download_date("2024-01-01")
            assert result is None or isinstance(result, pd.DataFrame)

    def test_downloader_handles_partial_symbols(self):
        """Download with partial symbols completes without error."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        with patch.object(downloader, "data_source") as mock_ds:
            mock_ds.get_fundamental.return_value = pd.DataFrame({
                "symbol": ["000001.XSHE"],
                "eps_mean": [0.5],
                "eps_min": [0.3],
                "eps_max": [0.7],
                "num_analysts": [5],
            })
            result = downloader.download_date("2024-06-01", symbols=["000001.XSHE"])
            assert isinstance(result, pd.DataFrame)
            assert len(result) == 1

    def test_downloader_empty_symbols_list(self):
        """Download with empty symbols should use all available."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        with patch.object(downloader, "data_source") as mock_ds:
            mock_ds.get_fundamental.return_value = pd.DataFrame()
            result = downloader.download_date("2024-01-01", symbols=[])
            assert result is None or isinstance(result, pd.DataFrame)

    def test_downloader_handles_api_error(self):
        """API failure should not crash the downloader."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        with patch.object(downloader, "data_source") as mock_ds:
            mock_ds.get_fundamental.side_effect = Exception("API error")
            result = downloader.download_date("2024-01-01")
            assert result is None  # Should return None on error

    def test_downloader_batch(self):
        """Batch download of date range should iterate."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        with patch.object(downloader, "data_source") as mock_ds:
            mock_ds.get_fundamental.return_value = pd.DataFrame({
                "symbol": ["000001.XSHE"],
                "eps_mean": [0.5],
                "eps_min": [0.3],
                "eps_max": [0.7],
                "num_analysts": [5],
            })
            results = downloader.run(["2024-06-01", "2024-06-02"])
            assert len(results) == 2
            for r in results:
                assert isinstance(r, pd.DataFrame) or r is None

    def test_downloader_skips_existing(self):
        """Downloading a date that already exists should skip."""
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )
        downloader = ConsensusSnapshotDownloader()

        with (
            patch.object(downloader, "data_source") as mock_ds,
            patch.object(downloader, "_date_exists") as mock_exists,
        ):
            mock_exists.return_value = True
            result = downloader.run(["2024-06-01"])
            mock_ds.get_fundamental.assert_not_called()
            assert len(result) == 1
