from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factors.defense_value import (
    ValueBookToPriceFactor,
    ValueCompositeFactor,
    ValueEarningsYieldFactor,
    ValuePbRawFactor,
    ValuePcfInvFactor,
    ValuePsInvFactor,
)


class _FakePanelContext:
    def __init__(self) -> None:
        self.daily = pd.DataFrame(
            {
                "date": pd.to_datetime(
                    ["2026-07-21", "2026-07-22", "2026-07-21", "2026-07-22"]
                ),
                "symbol": ["000001.SZ", "000001.SZ", "000002.SZ", "000002.SZ"],
            }
        )
        self.start_date = None
        self.count = None
        self._values = {
            "pe_ratio": np.array([10.0, 20.0, 5.0, 40.0]),
            "pb_ratio": np.array([2.0, 4.0, 1.0, 8.0]),
            "ps_ratio": np.array([4.0, 8.0, 2.0, 16.0]),
            "pcf_ratio": np.array([5.0, 10.0, 2.5, 20.0]),
        }

    def val(self, name: str) -> np.ndarray:
        return self._values[name]


@pytest.mark.parametrize(
    ("factor", "expected"),
    [
        (ValueEarningsYieldFactor(), [0.1, 0.05, 0.2, 0.025]),
        (ValueBookToPriceFactor(), [0.5, 0.25, 1.0, 0.125]),
        (ValuePbRawFactor(), np.log([2.0, 4.0, 1.0, 8.0])),
        (ValuePsInvFactor(), [0.25, 0.125, 0.5, 0.0625]),
        (ValuePcfInvFactor(), [0.2, 0.1, 0.4, 0.05]),
    ],
)
def test_value_factor_batch_uses_shared_panel(factor, expected):
    ctx = _FakePanelContext()

    result = factor.compute_batch(
        ["000001.SZ", "000002.SZ"],
        start_date="2026-07-21",
        end_date="2026-07-22",
        _ctx=ctx,
    )

    actual = result.to_numpy().T.reshape(-1)
    np.testing.assert_allclose(actual, expected)


def test_value_composite_batch_ranks_each_date_cross_sectionally():
    ctx = _FakePanelContext()

    result = ValueCompositeFactor().compute_batch(
        ["000001.SZ", "000002.SZ"],
        start_date="2026-07-21",
        end_date="2026-07-22",
        _ctx=ctx,
    )

    expected = pd.DataFrame(
        [[0.5, 1.0], [1.0, 0.5]],
        index=pd.to_datetime(["2026-07-21", "2026-07-22"]),
        columns=["000001.SZ", "000002.SZ"],
    )
    pd.testing.assert_frame_equal(result, expected, check_names=False)
