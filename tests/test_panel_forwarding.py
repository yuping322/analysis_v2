"""Tests for forwarding layers (evaluation/panel_utils, mining/factor_panel).

Verifies that the old import paths still produce identical results
to the new canonical locations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.core.panel import (
    build_factor_panel as core_build_factor_panel,
    build_returns_panel as core_build_returns_panel,
    align_panels as core_align_panels,
    panel_to_multiindex as core_panel_to_multiindex,
    multiindex_to_panel as core_multiindex_to_panel,
)
from analysis_v2.evaluation.panel_utils import (
    build_factor_panel as eval_build_factor_panel,
    build_returns_panel as eval_build_returns_panel,
    align_panels as eval_align_panels,
    panel_to_multiindex as eval_panel_to_multiindex,
    multiindex_to_panel as eval_multiindex_to_panel,
)
from analysis_v2.mining.factor_panel import (
    build_factor_panel as mining_build_factor_panel,
)
from analysis_v2.data.panel_loader import (
    build_factor_panel as data_build_factor_panel,
)


def _panel(n_dates=20, n_symbols=10, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    return pd.DataFrame(np.random.randn(n_dates, n_symbols), index=dates, columns=symbols)


def _close(n_dates=25, n_symbols=10, seed=42):
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"S{i:04d}" for i in range(n_symbols)]
    log_rets = np.random.randn(n_dates, n_symbols) * 0.02
    log_prices = np.cumsum(log_rets, axis=0)
    return pd.DataFrame(100.0 * np.exp(log_prices), index=dates, columns=symbols)


class TestPanelUtilsForwarding:
    """evaluation/panel_utils → core/panel forwarding."""

    def test_build_factor_panel_dict(self):
        data = {"f1": _panel(seed=1)}
        r1 = core_build_factor_panel(data, factor_name="f1")
        r2 = eval_build_factor_panel(data, factor_name="f1")
        pd.testing.assert_frame_equal(r1, r2)

    def test_build_factor_panel_dataframe(self):
        fp = _panel(seed=1)
        r1 = core_build_factor_panel(fp)
        r2 = eval_build_factor_panel(fp)
        pd.testing.assert_frame_equal(r1, r2)

    def test_build_returns_panel(self):
        close = _close(seed=1)
        r1 = core_build_returns_panel(close, periods=[1, 5])
        r2 = eval_build_returns_panel(close, periods=[1, 5])
        for p in [1, 5]:
            pd.testing.assert_frame_equal(r1[p], r2[p])

    def test_align_panels(self):
        fp = _panel(seed=1)
        rp = _panel(seed=2)
        ff1, rr1 = core_align_panels(fp, rp)
        ff2, rr2 = eval_align_panels(fp, rp)
        if ff1 is None and ff2 is None:
            return  # both None is OK
        pd.testing.assert_frame_equal(ff1, ff2)
        pd.testing.assert_frame_equal(rr1, rr2)

    def test_panel_to_multiindex(self):
        fp = _panel(seed=1)
        r1 = core_panel_to_multiindex(fp, "test")
        r2 = eval_panel_to_multiindex(fp, "test")
        pd.testing.assert_series_equal(r1, r2)

    def test_multiindex_to_panel(self):
        fp = _panel(seed=1)
        s = core_panel_to_multiindex(fp, "test")
        r1 = core_multiindex_to_panel(s)
        r2 = eval_multiindex_to_panel(s)
        pd.testing.assert_frame_equal(r1, r2)


class TestMiningPanelForwarding:
    """mining/factor_panel → data/panel_loader forwarding."""

    def test_forwarding_same_function(self):
        """Both names point to the same function object."""
        # build_factor_panel in mining is a re-export from data/panel_loader
        # They should be the same function
        assert mining_build_factor_panel is data_build_factor_panel
