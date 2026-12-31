"""Tests for enforce_min_holdings + MinHoldingsWrapper."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.risk.min_holdings import (
    MinHoldingsConfig,
    MinHoldingsViolation,
    MinHoldingsWrapper,
    enforce_min_holdings,
)


def _toy_weights(
    top_n: int = 5, n_dates: int = 3, n_universe: int = 30
) -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.bdate_range("2024-01-01", periods=n_dates)
    universe = [f"S{i:03d}" for i in range(n_universe)]
    rng = np.random.default_rng(42)
    close = pd.DataFrame(
        100 + rng.normal(0, 1, (n_dates, n_universe)).cumsum(axis=0),
        index=dates,
        columns=universe,
    )
    weights = pd.DataFrame(0.0, index=dates, columns=universe)
    for d_idx in range(n_dates):
        chosen = universe[:top_n]
        for s in chosen:
            weights.at[dates[d_idx], s] = 1.0 / top_n
    return weights, close


# ─── enforce_min_holdings pure function ─────────────────────────────────


def test_already_satisfies_min_no_op():
    w, close = _toy_weights(top_n=10)
    out = enforce_min_holdings(w, close, MinHoldingsConfig(min_holdings=10))
    pd.testing.assert_frame_equal(out, w)


def test_dilute_pads_to_min_and_row_sum_one():
    w, close = _toy_weights(top_n=5)
    out = enforce_min_holdings(
        w, close, MinHoldingsConfig(min_holdings=10, fill_strategy="dilute")
    )
    for d in out.index:
        held_count = int((out.loc[d] > 0).sum())
        assert held_count == 10
        row_sum = float(out.loc[d].sum())
        assert row_sum == pytest.approx(1.0, abs=1e-9)


def test_dilute_residual_exposure_does_not_become_fully_invested():
    """Dust alone is still an existing allocation, not an uninitialized row."""
    weights = pd.DataFrame([[4e-9, np.nan, 0.0, 0.0]], columns=list("ABCD"))
    result = enforce_min_holdings(
        weights, weights.columns, MinHoldingsConfig(min_holdings=3)
    )
    assert float(result.iloc[0].sum()) == pytest.approx(4e-9, abs=1e-16)
    assert (result.iloc[0] >= 0.0).all()


def test_dilute_ignores_dust_for_count_but_keeps_partial_exposure():
    """A solver residual cannot fill a slot or alter the target invested sum."""
    weights = pd.DataFrame([[0.24, 0.16, 1e-9, 0.0]], columns=list("ABCD"))
    result = enforce_min_holdings(
        weights, weights.columns, MinHoldingsConfig(min_holdings=4)
    )
    row = result.iloc[0]
    assert int((row.abs() > 1e-8).sum()) == 4
    assert float(row.sum()) == pytest.approx(0.400000001, abs=1e-14)
    assert row["A"] / row["B"] == pytest.approx(1.5)


def test_dilute_equal_weights_across_K():
    """Dilute spreads weight equally across K = min_holdings slots."""
    w, close = _toy_weights(top_n=5)
    out = enforce_min_holdings(
        w, close, MinHoldingsConfig(min_holdings=10, fill_strategy="dilute")
    )
    for d in out.index:
        held = out.loc[d][out.loc[d] > 0]
        # Every non-zero cell has weight 1 / min_holdings.
        for val in held.values:
            assert val == pytest.approx(0.1, abs=1e-12)
        # Exactly min_holdings holdings per row.
        assert len(held) == 10
        # Row sum is 1.0.
        assert held.sum() == pytest.approx(1.0, abs=1e-9)


def test_pad_cash_keeps_existing_unchanged():
    """pad_cash is a no-op: original weights preserved verbatim."""
    w, close = _toy_weights(top_n=5)
    out = enforce_min_holdings(
        w, close, MinHoldingsConfig(min_holdings=10, fill_strategy="pad_cash")
    )
    for d in out.index:
        held_count = int((out.loc[d] > 0).sum())
        assert held_count == 5  # unchanged
    pd.testing.assert_frame_equal(out, w)


def test_strict_raises_when_universe_too_small():
    weights = pd.DataFrame(
        [[0.5, 0.5] + [0.0] * 4],
        columns=[f"S{i}" for i in range(6)],
        index=pd.bdate_range("2024-01-01", periods=1),
    )
    universe = pd.Index([f"S{i}" for i in range(6)])
    with pytest.raises(MinHoldingsViolation):
        enforce_min_holdings(
            weights,
            universe,
            MinHoldingsConfig(min_holdings=10, fill_strategy="strict"),
        )


def test_candidate_universe_as_index():
    weights = pd.DataFrame(
        0.0,
        index=pd.bdate_range("2024-01-01", periods=1),
        columns=[f"S{i}" for i in range(20)],
    )
    weights.iloc[0, 0] = 1.0
    universe_idx = pd.Index([f"S{i}" for i in range(20)])
    out = enforce_min_holdings(
        weights,
        universe_idx,
        MinHoldingsConfig(min_holdings=5, fill_strategy="dilute"),
    )
    held = (out.iloc[0] > 0).sum()
    assert held == 5


# ─── MinHoldingsWrapper ────────────────────────────────────────────────


class _ToyStrategy:
    """Implements the duck-typed ``Strategy`` protocol (``.name`` + ``.generate()``)."""

    name = "ToyInner"
    top_n = 4

    def generate(self, factor_panels, close_panel, **kwargs) -> pd.DataFrame:
        weights = pd.DataFrame(
            0.0, index=close_panel.index, columns=close_panel.columns
        )
        chosen = list(close_panel.columns[: self.top_n])
        for d in weights.index:
            for s in chosen:
                weights.at[d, s] = 1.0 / self.top_n
        return weights


def test_wrapper_renames_strategy():
    inner = _ToyStrategy()
    wrapper = MinHoldingsWrapper(inner, MinHoldingsConfig(min_holdings=10))
    assert wrapper.name == "ToyInner_K10"


def test_wrapper_generate_enforces_K():
    inner = _ToyStrategy()
    wrapper = MinHoldingsWrapper(inner, MinHoldingsConfig(min_holdings=10))
    _, close = _toy_weights(top_n=4)
    weights = wrapper.generate({}, close)
    for d in weights.index:
        assert int((weights.loc[d] > 0).sum()) == 10
