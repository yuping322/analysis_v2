"""VaR-driven position sizing cap is bounded and safe for empty inputs."""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.runner import compute_var_capped_size


def _returns(n=200, seed=42, vol=0.02):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0.0005, vol, (n, 5)))


def test_var_cap_bounded():
    rets = _returns()
    cap = compute_var_capped_size(rets, max_position_pct=0.20, budget_pct=0.02)
    assert cap is not None
    assert cap <= 0.20
    assert cap > 0


def test_var_cap_empty_returns():
    assert compute_var_capped_size(pd.DataFrame()) is None


def test_var_cap_too_short():
    assert compute_var_capped_size(_returns(n=5), var_horizon_days=20) is None


def test_var_cap_high_vol_reduces_size():
    rets_low = _returns(vol=0.005)
    rets_high = _returns(vol=0.05)
    cap_low = compute_var_capped_size(
        rets_low, var_horizon_days=5, max_position_pct=0.20, budget_pct=0.02
    )
    cap_high = compute_var_capped_size(
        rets_high, var_horizon_days=5, max_position_pct=0.20, budget_pct=0.02
    )
    assert cap_low is not None
    assert cap_high is not None
    assert cap_high < cap_low  # higher vol → smaller cap


def test_var_cap_no_negative_va_returns_max():
    # All positive returns → no negative VaR → return max_position_pct
    rets = pd.DataFrame(np.full((100, 3), 0.001))
    cap = compute_var_capped_size(rets, max_position_pct=0.15)
    assert cap == pytest.approx(0.15)
