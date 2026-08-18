from __future__ import annotations

import pandas as pd

from analysis_v2.signals.base import SignalBase


def _get_factors():
    from analysis_v2.indicators.quant_lab_factors import bbic, process_factor
    from analysis_v2.indicators.quant_lab_factors import turnover as turn_func

    return {
        "bbic": bbic,
        "process_factor": process_factor,
        "turn_func": turn_func,
    }


class S1EnsEqualPvSignal(SignalBase):
    name = "ql_s1_ens_equal_pv"
    signal_type = "quant_lab"
    description = "S1: 负换手率 × EMA闸门 × BBIC闸门"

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
        tu = pf(f["turn_func"](turnover, 10))
        ema120 = (close > close.ewm(span=120, adjust=False).mean()).astype(
            float
        ) * 2 - 1
        bb = (f["bbic"](close, 20) > 0).astype(float) * 2 - 1
        gate = (ema120 + bb) * 0.5
        score = -tu * gate
        if start:
            score = score.loc[score.index >= start]
        if end:
            score = score.loc[score.index <= end]
        return score
