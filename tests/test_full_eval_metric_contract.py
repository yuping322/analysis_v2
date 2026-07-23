"""Regression tests for the full-scan P1/P2 metric contract."""

import numpy as np
import pandas as pd

from analysis_v2.core.fast_ic import fast_ic_eval
from analysis_v2.evaluation.statistics.facade import FactorEval


def _panels() -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    dates = pd.date_range("2026-01-01", periods=8, freq="D")
    symbols = [f"S{i}" for i in range(6)]
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        rng.normal(size=(len(dates), len(symbols))),
        index=dates,
        columns=symbols,
    )
    noise = np.array(
        [
            [0.0, 0.2, -0.1, 0.1, -0.2, 0.3],
            [0.1, -0.2, 0.2, -0.1, 0.3, -0.2],
            [-0.2, 0.1, 0.3, -0.2, 0.1, 0.2],
            [0.2, -0.1, -0.2, 0.3, -0.1, 0.1],
            [-0.1, 0.3, 0.1, -0.2, 0.2, -0.1],
            [0.3, -0.2, 0.1, 0.2, -0.1, -0.2],
            [0.1, 0.2, -0.3, 0.1, -0.2, 0.2],
            [-0.2, 0.1, 0.2, -0.1, 0.3, -0.2],
        ]
    )
    factor = returns + noise
    return {"factor": factor}, returns


def test_p1_ic_ir_is_normalized_without_sqrt_n() -> None:
    panels, returns = _panels()
    result = fast_ic_eval(panels, returns, min_dates=5, min_stocks=3)
    row = result.iloc[0]

    expected = float(row["ic_mean"] / row["ic_std"])
    assert np.isclose(row["ic_ir"], expected)
    assert np.isclose(row["p1_ic_ir"], expected)


def test_p2_ir_is_t_statistic_with_sqrt_n() -> None:
    panels, returns = _panels()
    ic = FactorEval.ic(panels["factor"], returns, min_stocks=3)
    summary = FactorEval.ic_summary(ic)

    clean = ic.dropna()
    expected = float(clean.mean() / clean.std() * np.sqrt(len(clean)))
    assert np.isclose(summary["ir"], expected)
    assert np.isclose(summary["t_stat"], expected)
