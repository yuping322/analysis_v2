"""Regression tests for decimal-return aggregation in the unified evaluator."""

import numpy as np
import pandas as pd

from analysis_v2.evaluation.statistics import FactorEval


def test_group_return_cumulative_value_compounds_each_date_once() -> None:
    dates = pd.date_range("2024-01-01", periods=3)
    symbols = [f"S{index}" for index in range(10)]
    factor = pd.DataFrame(
        np.tile(np.arange(10, dtype=float), (len(dates), 1)),
        index=dates,
        columns=symbols,
    )
    returns = pd.DataFrame(0.01, index=dates, columns=symbols)

    result = FactorEval.group_returns(factor, returns, n_groups=5)

    assert not result.empty
    assert np.allclose(result["cum_return"], 1.01**3 - 1.0)
