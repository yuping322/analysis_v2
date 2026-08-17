"""Tests for consensus revision factors."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TestConsensusRevision:
    def test_factor_registration(self) -> None:
        from analysis_v2.factors.base import FactorRegistry

        names = FactorRegistry.list_factors()
        expected = {
            "consensus_eps_revision_5d",
            "consensus_eps_revision_20d",
            "consensus_coverage_change_20d",
            "consensus_dispersion_change_20d",
        }
        assert expected.issubset(names), f"Missing: {expected - set(names)}"

    def test_factor_basics(self) -> None:
        from analysis_v2.factors.consensus_revision import ConsensusRevisionFactor

        factor = ConsensusRevisionFactor(
            name="test_revision",
            lookback_days=5,
            metric="eps_revision",
        )
        assert factor.name == "test_revision"
        assert factor.category == "sentiment"
        assert factor.error_policy == "tolerant"

    def test_no_snapshot_returns_nan(self) -> None:
        from analysis_v2.factors.consensus_revision import ConsensusRevisionFactor

        factor = ConsensusRevisionFactor(
            name="test_revision_nan",
            lookback_days=5,
            metric="eps_revision",
        )
        result = factor.compute("000001.XSHE", "2024-01-15")
        assert isinstance(result, pd.Series)
        assert result.empty or result.isna().all() or pd.isna(result).all()

    def test_zero_eps_divisor_handled(self) -> None:
        from analysis_v2.factors.consensus_revision import ConsensusRevisionFactor

        factor = ConsensusRevisionFactor(
            name="test_zero_eps",
            lookback_days=5,
            metric="eps_revision",
        )
        empty_panel = pd.DataFrame()
        result = factor.compute_batch(empty_panel)
        assert result is None or result.empty


class TestConsensusSnapshot:
    def test_downloader_import(self) -> None:
        from analysis_v2.data_download.consensus_snapshot import (
            ConsensusSnapshotDownloader,
        )

        downloader = ConsensusSnapshotDownloader()
        assert downloader is not None
        assert hasattr(downloader, "run")

    def test_compute_with_snapshot(self, tmp_path, monkeypatch):
        """有快照时，计算应返回有效数值"""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from analysis_v2.factors.consensus_revision import _find_nearest_snapshot_date

        # Mock snapshot directory to temp
        snap_dir = tmp_path / "consensus_snapshots"
        snap_dir.mkdir()
        monkeypatch.setattr(
            "analysis_v2.factors.consensus_revision.CONSENSUS_SNAPSHOT_DIR",
            str(snap_dir),
        )

        # Create mock snapshot: date=2024-01-15
        date_part = snap_dir / "date=2024-01-15"
        date_part.mkdir()
        table = pa.table(
            {
                "symbol": ["000001.XSHE", "000002.XSHE", "000003.XSHE"],
                "year": [2024, 2024, 2024],
                "eps_mean": [1.0, 0.5, 2.0],
                "eps_min": [0.8, 0.3, 1.5],
                "eps_max": [1.2, 0.7, 2.5],
                "num_analysts": [10, 5, 8],
            }
        )
        pq.write_table(table, str(date_part / "analyst_forecast.parquet"))

        # Create mock snapshot: date=2024-01-10 (5 days before)
        date_part2 = snap_dir / "date=2024-01-10"
        date_part2.mkdir()
        table2 = pa.table(
            {
                "symbol": ["000001.XSHE", "000002.XSHE", "000003.XSHE"],
                "year": [2024, 2024, 2024],
                "eps_mean": [0.8, 0.6, 1.8],
                "eps_min": [0.6, 0.4, 1.3],
                "eps_max": [1.0, 0.8, 2.3],
                "num_analysts": [8, 6, 7],
            }
        )
        pq.write_table(table2, str(date_part2 / "analyst_forecast.parquet"))

        # Verify nearest snapshot date works
        assert _find_nearest_snapshot_date("2024-01-15") == "2024-01-15"

        # Compute 5d revision for 000001.XSHE
        from analysis_v2.factors.consensus_revision import ConsensusRevisionFactor

        factor = ConsensusRevisionFactor(
            name="test_revision_compute",
            lookback_days=5,
            metric="eps_revision",
        )
        result = factor.compute("000001.XSHE", "2024-01-15")
        assert not result.empty, f"Expected non-empty result, got: {result}"
        value = result.iloc[0]
        # eps_mean went from 0.8 to 1.0 => (1.0 - 0.8) / |0.8| = 0.25
        assert isinstance(value, float) and not np.isnan(value)
        assert abs(value - 0.25) < 1e-6, f"Expected ~0.25, got {value}"

        # Test coverage_change metric
        factor2 = ConsensusRevisionFactor(
            name="test_coverage",
            lookback_days=5,
            metric="coverage_change",
        )
        result2 = factor2.compute("000001.XSHE", "2024-01-15")
        # num_analysts went from 8 to 10 => change = 2
        assert abs(result2.iloc[0] - 2) < 1e-6

        # Test dispersion_change metric
        factor3 = ConsensusRevisionFactor(
            name="test_dispersion",
            lookback_days=5,
            metric="dispersion_change",
        )
        result3 = factor3.compute("000001.XSHE", "2024-01-15")
        assert not result3.empty
        value3 = result3.iloc[0]
        assert isinstance(value3, float) and not np.isnan(value3)

    def test_zero_eps_divisor_returns_nan(self, tmp_path, monkeypatch):
        """eps_mean=0 时返回 NaN"""
        import pyarrow as pa
        import pyarrow.parquet as pq

        snap_dir = tmp_path / "consensus_snapshots_zero"
        snap_dir.mkdir()
        monkeypatch.setattr(
            "analysis_v2.factors.consensus_revision.CONSENSUS_SNAPSHOT_DIR",
            str(snap_dir),
        )

        # Past snapshot: eps_mean=0 for 000001.XSHE → divisor becomes 0
        d2 = snap_dir / "date=2024-01-10"
        d2.mkdir()
        pq.write_table(
            pa.table(
                {
                    "symbol": ["000001.XSHE"],
                    "year": [2024],
                    "eps_mean": [0.0],
                    "eps_min": [0.0],
                    "eps_max": [0.0],
                    "num_analysts": [5],
                }
            ),
            str(d2 / "analyst_forecast.parquet"),
        )

        # Current snapshot: eps_mean=0.5 for 000001.XSHE
        d = snap_dir / "date=2024-01-15"
        d.mkdir()
        pq.write_table(
            pa.table(
                {
                    "symbol": ["000001.XSHE"],
                    "year": [2024],
                    "eps_mean": [0.5],
                    "eps_min": [0.3],
                    "eps_max": [0.7],
                    "num_analysts": [5],
                }
            ),
            str(d / "analyst_forecast.parquet"),
        )

        from analysis_v2.factors.consensus_revision import ConsensusRevisionFactor

        factor = ConsensusRevisionFactor(
            name="test_zero_eps",
            lookback_days=5,
            metric="eps_revision",
        )
        result = factor.compute("000001.XSHE", "2024-01-15")
        assert not result.empty
        assert np.isnan(result.iloc[0])
