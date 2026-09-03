"""Regression test: UnifiedEvaluator._load_close must delegate to
FactorCache.load_market_panel() instead of hand-scanning stock_daily
parquet itself (Bug 34).

The hand-rolled scan only deduplicated with ``keep="last"`` and never read
the ``adjust`` column — partitions carrying multiple adjustment variants
(none/qfq/hfq) for the same (date, symbol) could silently select the wrong
one (reproduced: median close 8.20 vs the correct 13.90 on one sampled
date). FactorCache.load_market_panel() already fixed this exact bug
(deterministic none > qfq > hfq priority) on 2026-07-25; _load_close should
reuse that fix rather than carry a second, independently-broken copy of the
same scanning logic.

This test doesn't re-verify the adjust-priority math itself (covered by
FactorCache's own tests) — it verifies the *delegation*: that
UnifiedEvaluator._load_close asks FactorCache.load_market_panel for the
data and passes its result through (uppercased columns, pool filters)
rather than reading parquet files directly.
"""

from __future__ import annotations

from unittest import mock

import numpy as np
import pandas as pd
import pytest

import analysis_v2.backtesting  # registers backtest_hooks (import for side effect)
from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
from analysis_v2.evaluation.unified_types import UnifiedConfig


@pytest.fixture
def evaluator():
    return UnifiedEvaluator(config=UnifiedConfig(do_backtest=False, enabled_gates=[]))


def test_load_close_delegates_to_factor_cache_load_market_panel(evaluator):
    dates = pd.bdate_range("2022-01-03", periods=5)
    cols = ["s000", "s001"]
    close_panel = pd.DataFrame(
        np.array([[10.0, 20.0]] * 5), index=dates, columns=cols
    )

    with mock.patch(
        "analysis_v2.core.factor_cache.FactorCache.load_market_panel",
        return_value={"close": close_panel},
    ) as mocked, mock.patch.object(
        evaluator, "_apply_pool_filters", side_effect=lambda df: df
    ):
        result = evaluator._load_close("csi500")

    assert mocked.called, "_load_close must call FactorCache.load_market_panel"
    _, kwargs = mocked.call_args
    assert mocked.call_args[0] or kwargs, "expected start/end args to be passed"
    # columns=["close"] must be requested — no reason to pull the full OHLCV set.
    assert kwargs.get("columns") == ["close"] or (
        len(mocked.call_args[0]) >= 3 and mocked.call_args[0][2] == ["close"]
    )

    assert list(result.columns) == ["S000", "S001"], (
        "close columns must be uppercased for alignment with factor panels, "
        "same as the pre-delegation implementation"
    )
    assert result.shape == (5, 2)


def test_load_close_returns_empty_frame_when_no_data(evaluator):
    with mock.patch(
        "analysis_v2.core.factor_cache.FactorCache.load_market_panel",
        return_value={},
    ):
        result = evaluator._load_close("csi500")
    assert result.empty
