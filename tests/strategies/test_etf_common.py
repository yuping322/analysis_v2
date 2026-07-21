"""P2a characterization + unit tests for the shared ETF building blocks.

The strategy-level tests pin current selection/weighting behavior of the
ETF rotation family on synthetic panels; they must stay green across the
extraction of ``strategies/etf_common.py`` (behavior-preserving refactor).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.strategies.etf_kalman_rotation import (
    DEFAULT_ETF_UNIVERSE as KALMAN_UNIVERSE,
)
from analysis_v2.strategies.etf_kalman_rotation import ETFKalmanRotationStrategy
from analysis_v2.strategies.etf_momentum_gated import ETFMomentumGatedStrategy
from analysis_v2.strategies.etf_rotation_rsrs_strategy import (
    DEFAULT_ETF_UNIVERSE as RSRS_UNIVERSE,
)
from analysis_v2.strategies.etf_rotation_rsrs_strategy import (
    ETFRotationRSRSStrategy,
)

SYMS = list(RSRS_UNIVERSE.keys())
N_DAYS = 80


@pytest.fixture(scope="module")
def close_panel() -> pd.DataFrame:
    """Deterministic trending panel: symbol i drifts at (i - 3) bp/day.

    Momentum ordering (descending) is therefore the reverse symbol order:
    the last symbol has the strongest trailing momentum.
    """
    dates = pd.bdate_range("2024-01-02", periods=N_DAYS)
    data = {
        sym: 100.0 * np.exp(np.arange(N_DAYS) * (i - 3) * 1e-3)
        for i, sym in enumerate(SYMS)
    }
    return pd.DataFrame(data, index=dates)


def test_universe_constant_is_shared() -> None:
    assert KALMAN_UNIVERSE == RSRS_UNIVERSE
    assert len(KALMAN_UNIVERSE) == 8


def test_rsrs_strategy_picks_top2_by_momentum(close_panel) -> None:
    strat = ETFRotationRSRSStrategy()
    strat.on_init({})
    signals = strat.generate_signals(pd.Series(dtype=float), close=close_panel)
    picked = set(signals[signals > 0].index)
    assert picked == set(SYMS[-2:]), "top-2 by 20d momentum expected"

    weights = strat.get_weights(signals)
    assert weights.sum() == pytest.approx(1.0)
    assert (weights[list(picked)] > 0).all()


def test_rsrs_gate_scales_and_excludes(close_panel) -> None:
    strat = ETFRotationRSRSStrategy()
    strat.on_init({})
    # Weakest selected leg at rsrs=-0.5 -> aggregate scale = 0.5
    rsrs = pd.Series({SYMS[-1]: 0.5, SYMS[-2]: -0.5})
    signals = strat.generate_signals(
        pd.Series(dtype=float), close=close_panel, rsrs=rsrs
    )
    weights = strat.get_weights(signals, rsrs=rsrs)
    assert weights.sum() == pytest.approx(0.5)

    # rsrs <= -1 -> the leg is not selected at all
    rsrs_hard = pd.Series({SYMS[-1]: 0.5, SYMS[-2]: -1.5})
    signals_hard = strat.generate_signals(
        pd.Series(dtype=float), close=close_panel, rsrs=rsrs_hard
    )
    picked = set(signals_hard[signals_hard > 0].index)
    assert SYMS[-2] not in picked
    assert SYMS[-1] in picked


def test_kalman_strategy_short_history_falls_back_to_raw(close_panel) -> None:
    strat = ETFKalmanRotationStrategy()
    strat.on_init({})
    # 25 rows < kalman_min_history=60 -> raw momentum ranking
    signals = strat.generate_signals(pd.Series(dtype=float), close=close_panel.tail(25))
    picked = set(signals[signals > 0].index)
    assert picked == set(SYMS[-2:])

    weights = strat.get_weights(signals)
    assert weights.sum() == pytest.approx(1.0)


def test_kalman_strategy_mom_raw_path(close_panel) -> None:
    strat = ETFKalmanRotationStrategy()
    strat.on_init({})
    mom_raw = pd.Series({sym: float(i) for i, sym in enumerate(SYMS)})
    signals = strat.generate_signals(pd.Series(dtype=float), mom_raw=mom_raw)
    picked = set(signals[signals > 0].index)
    assert picked == set(SYMS[-2:])


def test_momentum_gated_topn_no_gate(close_panel) -> None:
    strat = ETFMomentumGatedStrategy()
    strat.on_init({"gate_type": "none", "top_n": 3})
    signals = strat.generate_signals(
        pd.Series(dtype=float),
        close=close_panel,
        universe=pd.Index(SYMS),
        date=str(close_panel.index[-1].date()),
    )
    picked = set(signals[signals > 0].index)
    assert picked == set(SYMS[-3:])

    weights = strat.get_weights(signals)
    assert weights.sum() == pytest.approx(1.0)
    assert weights[SYMS[-1]] == pytest.approx(1.0 / 3.0)


def test_momentum_gated_short_history_selects_nothing(close_panel) -> None:
    strat = ETFMomentumGatedStrategy()
    strat.on_init({"gate_type": "none", "top_n": 3})
    signals = strat.generate_signals(
        pd.Series(dtype=float),
        close=close_panel.tail(5),  # < mom_window + 1
        universe=pd.Index(SYMS),
        date=str(close_panel.index[-1].date()),
    )
    assert (signals == 0).all()


# ── Shared primitive unit tests ─────────────────────────────────────────


def test_trailing_momentum_matches_manual(close_panel) -> None:
    from analysis_v2.strategies.etf_common import trailing_momentum

    mom = trailing_momentum(close_panel, 20, SYMS)
    expected = close_panel.iloc[-1] / close_panel.iloc[-21] - 1.0
    pd.testing.assert_series_equal(mom, expected, check_names=False)


def test_trailing_momentum_edge_cases(close_panel) -> None:
    from analysis_v2.strategies.etf_common import trailing_momentum

    assert trailing_momentum(pd.DataFrame(), 20).empty
    # strict variant: short history -> empty
    assert trailing_momentum(close_panel.tail(5), 20, require_full_window=True).empty
    # lenient variant: short history -> computed over available bars
    lenient = trailing_momentum(close_panel.tail(5), 20)
    assert not lenient.empty
    # zero base price -> NaN, never +inf
    corrupted = close_panel.copy()
    corrupted.iloc[-21, 0] = 0.0
    mom = trailing_momentum(corrupted, 20)
    assert pd.isna(mom.iloc[0])


def test_top_n_symbols_deterministic_ties() -> None:
    from analysis_v2.strategies.etf_common import top_n_symbols

    scores = pd.Series({"B": 1.0, "A": 1.0, "C": 0.5})
    top = top_n_symbols(scores, 1)
    # stable sort keeps original ordering on ties
    assert list(top) == ["B"]
    assert list(top_n_symbols(scores, 0)) == []
    assert len(top_n_symbols(scores, 10)) == 3


def test_compute_rsrs_slopes_matches_linregress() -> None:
    from scipy import stats

    from analysis_v2.signals.rsrs import compute_rsrs_slopes

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-02", periods=40)
    low = pd.DataFrame(
        10 + rng.normal(0, 1, (40, 3)).cumsum(axis=0) * 0.1,
        index=dates,
        columns=["X", "Y", "Z"],
    )
    high = low * (1 + rng.uniform(0.01, 0.05, (40, 3)))

    window = 18
    slopes = compute_rsrs_slopes(high, low, window)
    for sym in ["X", "Y", "Z"]:
        expected, *_ = stats.linregress(
            low[sym].tail(window).values, high[sym].tail(window).values
        )
        assert slopes[sym] == pytest.approx(expected, abs=1e-12)

    # min_bars guard
    assert pd.isna(compute_rsrs_slopes(high.tail(3), low.tail(3), window)).all()
    assert compute_rsrs_slopes(pd.DataFrame(), low, window).empty


def test_core_metrics_match_inline_formulas() -> None:
    """Pin the P2b metric substitutions: core.metrics == old inline math."""
    from analysis_v2.core.metrics import (
        annualized_return,
        annualized_vol,
        max_drawdown,
        sharpe_ratio,
    )

    rng = np.random.default_rng(11)
    r = pd.Series(rng.normal(0.0005, 0.01, 300))
    arr = r.to_numpy()

    # curated_combo inline formulas
    assert annualized_return(r) == pytest.approx(arr.mean() * 252)
    assert annualized_vol(r) == pytest.approx(arr.std() * np.sqrt(252))
    ann = arr.mean() * 252
    vol = arr.std() * np.sqrt(252)
    assert sharpe_ratio(r, rf=0.03) == pytest.approx((ann - 0.03) / vol)
    cum = np.cumsum(arr)
    dd_inline = float((np.maximum.accumulate(cum) - cum).max())
    assert -max_drawdown(r, method="arithmetic") == pytest.approx(dd_inline)

    # etf_alpha_two_layer nav-based drawdown == returns-based geometric
    nav = (1 + r).cumprod()
    dd_nav = float((nav / nav.cummax() - 1).min())
    assert max_drawdown(r) == pytest.approx(dd_nav)
