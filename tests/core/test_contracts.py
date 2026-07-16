"""Tests for analysis_v2.core.contracts (design doc §8.1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.contracts import (
    ContractError,
    validate_factor_panel,
    validate_market_panel,
    validate_returns_panel,
    validate_score_panel,
    validate_weights,
)


def _panel(values=None) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=3, freq="D")
    return pd.DataFrame(
        values if values is not None else [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]],
        index=idx,
        columns=["000001.SZ", "000002.SZ"],
    )


@pytest.mark.parametrize(
    "validate", [validate_market_panel, validate_factor_panel, validate_score_panel]
)
def test_valid_panel_passes_through_unchanged(validate):
    df = _panel()
    out = validate(df)
    pd.testing.assert_frame_equal(out, df)


@pytest.mark.parametrize(
    "validate", [validate_market_panel, validate_factor_panel, validate_score_panel]
)
def test_empty_panel_rejected(validate):
    with pytest.raises(ContractError, match="empty"):
        validate(pd.DataFrame())


@pytest.mark.parametrize(
    "validate", [validate_market_panel, validate_factor_panel, validate_score_panel]
)
def test_non_datetime_index_rejected(validate):
    df = pd.DataFrame([[1.0], [2.0]], index=["a", "b"], columns=["x"])
    with pytest.raises(ContractError, match="DatetimeIndex"):
        validate(df)


@pytest.mark.parametrize(
    "validate", [validate_market_panel, validate_factor_panel, validate_score_panel]
)
def test_unsorted_datetime_index_rejected(validate):
    idx = pd.to_datetime(["2024-01-02", "2024-01-01"])
    df = pd.DataFrame([[1.0], [2.0]], index=idx, columns=["x"])
    with pytest.raises(ContractError, match="sorted"):
        validate(df)


def test_validate_weights_accepts_long_short():
    df = _panel([[0.5, -0.5], [0.6, -0.4], [1.0, 0.0]])
    out = validate_weights(df)
    pd.testing.assert_frame_equal(out, df)


def test_validate_weights_rejects_inf():
    df = _panel([[np.inf, 0.0], [0.5, 0.5], [0.5, 0.5]])
    with pytest.raises(ContractError, match="inf"):
        validate_weights(df)


def test_validate_returns_panel_accepts_small_daily_returns():
    df = _panel([[0.01, -0.02], [0.005, 0.01], [-0.01, 0.02]])
    out = validate_returns_panel(df)
    pd.testing.assert_frame_equal(out, df)


def test_validate_returns_panel_rejects_prices_passed_as_returns():
    # Prices like 1500.0 look nothing like returns; should be caught.
    df = _panel([[1500.0, 2600.0], [1510.0, 2610.0], [1520.0, 2620.0]])
    with pytest.raises(ContractError, match="prices were passed"):
        validate_returns_panel(df)


def test_validate_returns_panel_rejects_inf():
    df = _panel([[np.inf, 0.01], [0.01, 0.01], [0.01, 0.01]])
    with pytest.raises(ContractError, match="inf"):
        validate_returns_panel(df)
