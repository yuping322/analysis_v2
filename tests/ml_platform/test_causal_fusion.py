"""Causality checks for legacy factor-fusion compatibility components."""

from __future__ import annotations

import pandas as pd

from analysis_v2.ml.platform.components.fusion.weighted_combiners import (
    _causal_weights,
)


def test_causal_weights_exclude_current_and_future_ic() -> None:
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    baseline = pd.DataFrame(
        {"f1": [0.5, -1.0, -1.0], "f2": [0.0, 1.0, 1.0]},
        index=dates,
    )
    changed_future = baseline.copy()
    changed_future.loc[dates[1] :, ["f1", "f2"]] = [100.0, -100.0]

    expected = _causal_weights(baseline, dates[1])
    actual = _causal_weights(changed_future, dates[1])

    pd.testing.assert_series_equal(actual, expected)
    assert actual.to_dict() == {"f1": 1.0, "f2": 0.0}
