"""Unit tests for wide-format panel column splitting.

Covers `analysis_v2/factor_batch/_phase_compute.py`:
  - `_split_wide_panel_cols`: pure function, no IO

Background:
    IndicatorFactor._compute_batch_from_panel produces wide-format panels
    with column names like "value_<symbol>" (single output) or
    "dif_<symbol>" / "dea_<symbol>" (multi-output MACD). Old validation
    `c in symbol_set` rejected all such columns and wrote 0 rows.
"""

from __future__ import annotations

import numpy as np
import pytest

from analysis_v2.factor_batch._phase_compute import _split_wide_panel_cols


SYMS = ["000001.SZ", "600000.SH", "000333.SZ"]


class TestSplitWidePanelCols:
    def test_single_output_value_prefix(self):
        cols = np.array(["value_000001.SZ", "value_600000.SH", "value_000333.SZ"])
        vals = np.array([1.0, 2.0, 3.0])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is not None
        assert "value" in out
        v, s = out["value"]
        np.testing.assert_array_equal(v, [1.0, 2.0, 3.0])
        assert list(s) == SYMS

    def test_multi_output_macd_style(self):
        cols = np.array(
            [
                "dif_000001.SZ",
                "dea_000001.SZ",
                "macd_000001.SZ",
                "dif_600000.SH",
                "dea_600000.SH",
                "macd_600000.SH",
            ]
        )
        vals = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is not None
        assert set(out.keys()) == {"dif", "dea", "macd"}
        for k in ("dif", "dea", "macd"):
            assert len(out[k][0]) == 2

    def test_multi_segment_prefix_bbands(self):
        cols = np.array(
            [
                "upper_000001.SZ",
                "middle_000001.SZ",
                "lower_000001.SZ",
                "upper_600000.SH",
            ]
        )
        vals = np.array([1.0, 2.0, 3.0, 4.0])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is not None
        assert "upper" in out and "middle" in out and "lower" in out
        assert len(out["upper"][0]) == 2

    def test_returns_none_for_long_format(self):
        cols = np.array(SYMS)
        vals = np.array([1.0, 2.0, 3.0])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is None

    def test_returns_none_for_partial_match(self):
        cols = np.array(["value_000001.SZ", "value_BADCODE", "value_600000.SH"])
        vals = np.array([1.0, 2.0, 3.0])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is None

    def test_empty_cols_returns_none(self):
        out = _split_wide_panel_cols(
            np.array([], dtype=object), np.array([]), set(SYMS)
        )
        assert out is None

    def test_single_column(self):
        cols = np.array(["value_000001.SZ"])
        vals = np.array([42.0])
        out = _split_wide_panel_cols(cols, vals, set(SYMS))
        assert out is not None
        v, s = out["value"]
        assert v[0] == 42.0
        assert s[0] == "000001.SZ"
