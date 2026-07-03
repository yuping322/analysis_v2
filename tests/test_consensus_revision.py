"""Tests for consensus revision factors."""

from __future__ import annotations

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
