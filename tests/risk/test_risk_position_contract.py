"""Contract tests for the real implementations in risk_position.py.

Pins down kelly_criterion / risk_parity_position / inverse_vol_weights /
rolling_risk_parity_weights, which until the backtesting refactor PR#4 were
shadowed by a "Stubs for __init__.py compatibility" block further down the
same module (Python's last-definition-wins). That stub block is now gone.
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.risk_position import (
    inverse_vol_weights,
    kelly_criterion,
    risk_parity_position,
    rolling_risk_parity_weights,
)


class TestKellyCriterion:
    def test_real_signature_has_fraction_kwarg(self):
        # Real impl takes (win_rate, win_loss_ratio, fraction=1.0) — the stub
        # takes only (win_prob, win_loss_ratio) and has no `fraction` kwarg.
        result = kelly_criterion(win_rate=0.6, win_loss_ratio=2.0, fraction=1.0)
        assert result == pytest.approx((0.6 * 2.0 - 0.4) / 2.0)

    def test_fraction_scales_kelly_linearly(self):
        full = kelly_criterion(win_rate=0.6, win_loss_ratio=2.0, fraction=1.0)
        half = kelly_criterion(win_rate=0.6, win_loss_ratio=2.0, fraction=0.5)
        assert half == pytest.approx(full * 0.5)

    def test_invalid_inputs_return_zero(self):
        assert kelly_criterion(win_rate=0.0, win_loss_ratio=2.0, fraction=1.0) == 0.0
        assert kelly_criterion(win_rate=1.0, win_loss_ratio=2.0, fraction=1.0) == 0.0
        assert kelly_criterion(win_rate=0.6, win_loss_ratio=0.0, fraction=1.0) == 0.0


class TestRiskParityPosition:
    def test_real_signature_takes_dict_of_volatilities(self):
        # Real impl: dict[str, float] -> dict[str, float], inverse-vol weighted.
        # The stub takes a vol_matrix + budget and returns an equal-weight array.
        result = risk_parity_position(
            volatilities={"A": 0.1, "B": 0.2}, target_volatility=0.1
        )
        assert isinstance(result, dict)
        assert set(result) == {"A", "B"}
        assert result["A"] > result["B"]  # lower-vol asset gets larger weight
        assert result["A"] + result["B"] == pytest.approx(1.0)

    def test_empty_input_returns_empty_dict(self):
        assert risk_parity_position(volatilities={}) == {}

    def test_zero_or_negative_vols_get_zero_weight(self):
        result = risk_parity_position(volatilities={"A": 0.1, "B": 0.0, "C": -0.1})
        assert result["B"] == 0.0
        assert result["C"] == 0.0
        assert result["A"] == pytest.approx(1.0)


def _make_panels_and_returns(n_symbols: int, n_days: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_days)
    symbols = [f"S{i:03d}" for i in range(n_symbols)]
    factor = pd.DataFrame(
        rng.normal(size=(n_days, n_symbols)), index=dates, columns=symbols
    )
    factor2 = pd.DataFrame(
        rng.normal(size=(n_days, n_symbols)), index=dates, columns=symbols
    )
    returns = pd.DataFrame(
        rng.normal(scale=0.01, size=(n_days, n_symbols)), index=dates, columns=symbols
    )
    return {"f1": factor, "f2": factor2}, returns


class TestInverseVolWeights:
    def test_real_signature_takes_panels_and_returns(self):
        # Real impl: (panels, returns, lookback=252, rebalance="monthly") ->
        # DataFrame. The stub takes a single vol_series positional arg.
        panels, returns = _make_panels_and_returns(n_symbols=60, n_days=40)
        result = inverse_vol_weights(
            panels=panels, returns=returns, lookback=30, rebalance="daily"
        )
        assert isinstance(result, pd.DataFrame)

    def test_too_few_symbols_yields_empty_frame_not_error(self):
        # Below the internal 50-symbol floor in _fn: real impl degrades to an
        # empty DataFrame rather than raising.
        panels, returns = _make_panels_and_returns(n_symbols=5, n_days=40)
        result = inverse_vol_weights(
            panels=panels, returns=returns, lookback=10, rebalance="daily"
        )
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_enough_symbols_yields_normalized_weights(self):
        panels, returns = _make_panels_and_returns(n_symbols=60, n_days=45)
        result = inverse_vol_weights(
            panels=panels, returns=returns, lookback=30, rebalance="daily"
        )
        assert not result.empty
        assert set(result.columns) <= {"f1", "f2"}
        row_sums = result.sum(axis=1)
        assert (row_sums.round(6) == 1.0).all()


class TestRollingRiskParityWeights:
    def test_real_signature_returns_dataframe_not_none(self):
        # The stub always returns None regardless of input; the real impl
        # returns a DataFrame (possibly empty).
        panels, returns = _make_panels_and_returns(n_symbols=5, n_days=20)
        result = rolling_risk_parity_weights(
            panels=panels, returns=returns, lookback=10, rebalance="daily"
        )
        assert result is not None
        assert isinstance(result, pd.DataFrame)

    def test_enough_symbols_yields_weights_summing_to_one(self):
        panels, returns = _make_panels_and_returns(n_symbols=60, n_days=45, seed=1)
        result = rolling_risk_parity_weights(
            panels=panels, returns=returns, lookback=30, rebalance="daily"
        )
        assert isinstance(result, pd.DataFrame)
        # 不要把断言包在 `if not result.empty` 里：那样实现退化成"永远返回空
        # DataFrame"时测试照样绿，正好放过这个契约要挡的那类回归。
        assert not result.empty
        row_sums = result.sum(axis=1)
        assert (row_sums.round(4) == 1.0).all()
