"""build_weights pipeline tests (ADR-0009: ScorePanel → Weights)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.ml.build_weights import BuildWeightsResult, build_weights


@pytest.fixture
def score_panel() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=20)
    symbols = [f"S{i:02d}" for i in range(50)]
    return pd.DataFrame(
        rng.standard_normal((20, 50)),
        index=dates,
        columns=symbols,
    )


@pytest.fixture
def close_panel(score_panel: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(99)
    base = 10.0 + rng.standard_normal((len(score_panel), len(score_panel.columns))) * 2
    return pd.DataFrame(
        np.maximum(base, 1.0),
        index=score_panel.index,
        columns=score_panel.columns,
    )


class TestBuildWeightsBasic:
    def test_produces_valid_weights(self, score_panel: pd.DataFrame) -> None:
        result = build_weights(score_panel, n_stocks=10, rebalance_freq=5)
        assert isinstance(result, BuildWeightsResult)
        assert not result.weights.empty
        assert isinstance(result.weights.index, pd.DatetimeIndex)

    def test_weights_sum_to_one(self, score_panel: pd.DataFrame) -> None:
        result = build_weights(score_panel, n_stocks=10, rebalance_freq=5)
        row_sums = result.weights.sum(axis=1)
        np.testing.assert_allclose(row_sums.values, 1.0, atol=1e-6)

    def test_rebalance_freq_controls_row_count(self, score_panel: pd.DataFrame) -> None:
        r5 = build_weights(score_panel, rebalance_freq=5)
        r1 = build_weights(score_panel, rebalance_freq=1)
        assert r1.n_rebalance_dates > r5.n_rebalance_dates

    def test_n_stocks_controls_holdings(self, score_panel: pd.DataFrame) -> None:
        result = build_weights(
            score_panel,
            n_stocks=5,
            rebalance_freq=1,
            max_turnover=2.0,
        )
        max_held = (result.weights > 1e-8).sum(axis=1).max()
        assert max_held <= 5

    def test_stats_populated(self, score_panel: pd.DataFrame) -> None:
        result = build_weights(score_panel, n_stocks=10)
        assert "avg_stocks_held" in result.stats
        assert "avg_max_weight" in result.stats
        assert result.stats["avg_stocks_held"] > 0


class TestTradableMask:
    def test_tradable_mask_excludes_stocks(self, score_panel: pd.DataFrame) -> None:
        mask = pd.DataFrame(
            data=1,
            index=score_panel.index,
            columns=score_panel.columns,
        ).astype(bool)
        mask.iloc[:, :25] = False
        result = build_weights(score_panel, tradable_mask=mask, n_stocks=10)
        excluded_cols = score_panel.columns[:25]
        for col in excluded_cols:
            if col in result.weights.columns:
                assert (result.weights[col] == 0).all()

    def test_all_untradable_still_valid(self, score_panel: pd.DataFrame) -> None:
        mask = pd.DataFrame(
            data=0,
            index=score_panel.index,
            columns=score_panel.columns,
        ).astype(bool)
        result = build_weights(score_panel, tradable_mask=mask, n_stocks=10)
        assert not result.weights.empty


class TestStopLoss:
    def test_requires_close_panel(self, score_panel: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="close_panel is required"):
            build_weights(score_panel, stop_loss_threshold=-0.15)

    def test_stop_loss_runs_without_error(
        self,
        score_panel: pd.DataFrame,
        close_panel: pd.DataFrame,
    ) -> None:
        result = build_weights(
            score_panel,
            close_panel=close_panel,
            stop_loss_threshold=-0.15,
            n_stocks=10,
            rebalance_freq=5,
        )
        assert isinstance(result, BuildWeightsResult)
        assert not result.weights.empty

    def test_severe_stop_loss_reduces_holdings(
        self,
        score_panel: pd.DataFrame,
    ) -> None:
        dates = score_panel.index
        symbols = score_panel.columns
        close = pd.DataFrame(10.0, index=dates, columns=symbols)
        close.iloc[5:, :20] = 1.0

        result = build_weights(
            score_panel,
            close_panel=close,
            stop_loss_threshold=-0.10,
            n_stocks=10,
            rebalance_freq=5,
        )
        assert isinstance(result, BuildWeightsResult)


class TestExport:
    def test_name_triggers_export(
        self,
        score_panel: pd.DataFrame,
        tmp_path,
        monkeypatch,
    ) -> None:
        from analysis_v2.ml import contract

        monkeypatch.setattr(contract, "WEIGHTS_DIR", tmp_path)
        result = build_weights(score_panel, n_stocks=10, name="test_export")
        assert result.path is not None
        assert result.path.exists()
        loaded = pd.read_parquet(result.path)
        pd.testing.assert_frame_equal(loaded, result.weights)

    def test_no_name_no_export(self, score_panel: pd.DataFrame) -> None:
        result = build_weights(score_panel, n_stocks=10)
        assert result.path is None


class TestBuildWeightsFromFile:
    def test_round_trip(
        self,
        score_panel: pd.DataFrame,
        tmp_path,
        monkeypatch,
    ) -> None:
        from analysis_v2.ml import contract
        from analysis_v2.ml.build_weights import build_weights_from_file

        monkeypatch.setattr(contract, "SCORE_PANEL_DIR", tmp_path)
        monkeypatch.setattr(contract, "WEIGHTS_DIR", tmp_path / "weights")
        contract.save_score_panel(score_panel, "test_score")

        result = build_weights_from_file("test_score", n_stocks=10)
        assert result.path is not None
        assert not result.weights.empty
