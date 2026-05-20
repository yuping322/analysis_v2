"""DataContext 构造与访问"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.factors.context import DataContext


def test_from_df_injects_meta_columns():
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
            "symbol": ["x", "x"],
            "close": [1.0, 2.0],
        }
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    ctx = DataContext.from_df(df, inputs, mode="batch", symbol_col="symbol")
    assert len(ctx["__date__"]) == 2
    assert ctx["__symbol__"][0] == "x"
    assert "__date__" in ctx.keys()


def test_from_df_batch_missing_field_fills_nan():
    df = pd.DataFrame(
        {
            "symbol": ["a", "a", "b"],
            "close": [1.0, 2.0, 3.0],
        }
    )
    inputs = {"close": ("ohlcv", "close", "qfq"), "open": ("ohlcv", "open", "qfq")}
    ctx = DataContext.from_df(df, inputs, mode="batch")
    assert ctx["close"].shape == (3,)
    assert np.isnan(ctx["open"]).all()
    assert ctx.n_groups >= 1


def test_group_labels_single_mode():
    data = {"x": np.array([1.0, 2.0], dtype=np.float32)}
    ctx = DataContext(data, np.array(["s", "s"], dtype=object), mode="single")
    assert ctx.n_groups == 1
