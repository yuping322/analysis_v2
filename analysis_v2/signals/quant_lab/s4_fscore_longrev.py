from __future__ import annotations

import pandas as pd

from analysis_v2.signals.base import SignalBase


def _get_factors():
    from analysis_v2.indicators.quant_lab_factors import (
        long_term_reversal,
        ma_signal,
        process_factor,
        volatility_inv,
    )

    return {
        "long_term_reversal": long_term_reversal,
        "ma_signal": ma_signal,
        "process_factor": process_factor,
        "volatility_inv": volatility_inv,
    }


class S4FscoreLongrevSignal(SignalBase):
    name = "ql_s4_fscore_longrev"
    signal_type = "quant_lab"
    description = "S4: F-Score + 长期反转 + 低波动"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol, end_date=None):
        return pd.DataFrame(
            columns=["date", "type", "direction", "strength", "metadata"]
        )

    def compute_panel(
        self,
        close,
        open=None,
        high=None,
        low=None,
        volume=None,
        amount=None,
        turnover=None,
        start=None,
        end=None,
        index_close=None,
        **kwargs,
    ):
        f = _get_factors()
        pf = f["process_factor"]
        score = (
            pf(f["long_term_reversal"](close, 504)) * 0.5
            + pf(f["ma_signal"](close, 60)) * 0.3
            + pf(f["volatility_inv"](close, 20)) * 0.2
        )
        if start:
            score = score.loc[score.index >= start]
        if end:
            score = score.loc[score.index <= end]
        return score
