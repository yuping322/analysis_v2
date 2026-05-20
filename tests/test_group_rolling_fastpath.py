"""_group_rolling 单组标签快速路径与标准路径数值一致"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch import _group_rolling as gr


pytest.importorskip("numba")


@pytest.mark.parametrize(
    "fn_name,args",
    [
        ("rolling_mean", (20,)),
        ("rolling_std", (20,)),
        ("rolling_sum", (20,)),
        ("rolling_var", (20,)),
        ("rolling_skew", (20,)),
        ("rolling_kurt", (20,)),
        ("rolling_min", (20,)),
        ("rolling_max", (20,)),
        ("pct_change", (1,)),
        ("shift", (1,)),
        ("rolling_rank", (20,)),
        ("rolling_dot", (np.arange(5, dtype=np.float64), 5)),
    ],
)
def test_fastpath_equals_multigroup(fn_name, args):
    rng = np.random.default_rng(42)
    data = pd.Series(rng.standard_normal(500))
    labels_single = np.full(500, "000001.sz", dtype=object)
    labels_multi = np.array(["000001.sz"] * 250 + ["000002.sz"] * 250, dtype=object)

    fn = getattr(gr, fn_name)
    if fn_name == "rolling_dot":
        coeffs, window = args
        r1 = fn(data, labels_single, coeffs, window)
        r2 = fn(data, labels_multi, coeffs, window)
    else:
        r1 = fn(data, labels_single, *args)
        r2 = fn(data, labels_multi, *args)

    np.testing.assert_allclose(
        r1.values[:250],
        r2.values[:250],
        rtol=1e-12,
        atol=1e-12,
        equal_nan=True,
    )


def test_rolling_ewm_fastpath_matches():
    rng = np.random.default_rng(7)
    data = pd.Series(rng.standard_normal(300))
    labels_single = np.full(300, "A", dtype=object)
    labels_multi = np.array(["A"] * 150 + ["B"] * 150, dtype=object)
    r1 = gr.rolling_ewm(data, labels_single, span=10, min_periods=1)
    r2 = gr.rolling_ewm(data, labels_multi, span=10, min_periods=1)
    np.testing.assert_allclose(r1.values[:150], r2.values[:150], rtol=1e-12, atol=1e-12)


def test_rolling_ewm_alpha_fastpath_matches():
    rng = np.random.default_rng(8)
    data = pd.Series(rng.standard_normal(280))
    labels_single = np.full(280, "A", dtype=object)
    labels_multi = np.array(["A"] * 140 + ["B"] * 140, dtype=object)
    r1 = gr.rolling_ewm_alpha(data, labels_single, alpha=0.2, min_periods=1)
    r2 = gr.rolling_ewm_alpha(data, labels_multi, alpha=0.2, min_periods=1)
    np.testing.assert_allclose(r1.values[:140], r2.values[:140], rtol=1e-12, atol=1e-12)
