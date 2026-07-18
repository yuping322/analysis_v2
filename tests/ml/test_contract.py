"""ml file-contract IO (ADR-0009): ScorePanel / Weights round-trips."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.contracts import ContractError
from analysis_v2.ml import contract


@pytest.fixture
def wide_scores() -> pd.DataFrame:
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])
    return pd.DataFrame(
        np.random.default_rng(0).standard_normal((3, 4)),
        index=idx,
        columns=["A", "B", "C", "D"],
    )


class TestToScorePanel:
    def test_wide_passthrough(self, wide_scores: pd.DataFrame) -> None:
        out = contract.to_score_panel(wide_scores)
        assert isinstance(out.index, pd.DatetimeIndex)
        assert list(out.columns) == ["A", "B", "C", "D"]

    def test_long_pivots_to_wide(self) -> None:
        long = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-01-02"]),
                "instrument": ["A", "B", "A"],
                "ml_score": [0.1, 0.2, 0.3],
            }
        )
        out = contract.to_score_panel(long)
        assert isinstance(out.index, pd.DatetimeIndex)
        assert set(out.columns) == {"A", "B"}
        assert out.loc[pd.Timestamp("2024-01-02"), "A"] == pytest.approx(0.3)

    def test_undated_long_rejected(self) -> None:
        long = pd.DataFrame({"instrument": ["A", "B"], "ml_score": [0.1, 0.2]})
        with pytest.raises(ContractError):
            contract.to_score_panel(long)

    def test_empty_rejected(self) -> None:
        with pytest.raises(ContractError):
            contract.to_score_panel(pd.DataFrame())


class TestScorePanelIO:
    def test_round_trip(self, wide_scores: pd.DataFrame, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(contract, "SCORE_PANEL_DIR", tmp_path)
        path = contract.save_score_panel(wide_scores, "unit")
        assert path.exists()
        back = contract.load_score_panel("unit")
        pd.testing.assert_frame_equal(back, wide_scores)


class TestWeightsIO:
    def test_round_trip(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(contract, "WEIGHTS_DIR", tmp_path)
        idx = pd.to_datetime(["2024-01-01", "2024-01-02"])
        w = pd.DataFrame({"A": [0.5, 0.4], "B": [0.5, 0.6]}, index=idx)
        contract.export_weights(w, "unit")
        back = contract.load_weights("unit")
        pd.testing.assert_frame_equal(back, w)

    def test_non_finite_rejected(self, tmp_path, monkeypatch) -> None:
        monkeypatch.setattr(contract, "WEIGHTS_DIR", tmp_path)
        idx = pd.to_datetime(["2024-01-01"])
        w = pd.DataFrame({"A": [np.inf], "B": [0.5]}, index=idx)
        with pytest.raises(ContractError):
            contract.export_weights(w, "bad")
