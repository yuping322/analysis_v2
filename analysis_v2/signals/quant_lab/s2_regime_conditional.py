from __future__ import annotations

import pandas as pd

from analysis_v2.signals.base import SignalBase


def _get_factors():
    from analysis_v2.indicators.quant_lab_factors import (
        baker_wurgler_proxy,
        ma_signal,
        order_imbalance_proxy,
        process_factor,
        reversal,
        volatility_inv,
    )

    return {
        "baker_wurgler_proxy": baker_wurgler_proxy,
        "ma_signal": ma_signal,
        "order_imbalance_proxy": order_imbalance_proxy,
        "process_factor": process_factor,
        "reversal": reversal,
        "volatility_inv": volatility_inv,
    }


class S2RegimeConditionalSignal(SignalBase):
    name = "ql_s2_regime_conditional"
    signal_type = "quant_lab"
    description = "S2: 市场状态条件因子切换"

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
        xs_vol = close.pct_change(fill_method=None).std(axis=1)
        vol_pct = xs_vol.rolling(100).rank(pct=True)
        total_amt = amount.sum(axis=1)
        amt_pct = total_amt.rolling(100).rank(pct=True)
        regime = pd.Series("NEUTRAL", index=close.index)
        regime[vol_pct > 0.7] = "HIGH_VOL"
        regime[(vol_pct < 0.3) & (amt_pct < 0.5)] = "QUIET"

        def activate(f, rname):
            mask = (regime == rname).reindex(f.index, fill_value=False)
            return f.where(mask, other=0.0)

        low_vol = pf(f["volatility_inv"](close, 10))
        bw = pf(f["baker_wurgler_proxy"](turnover, 20))
        oi = pf(f["order_imbalance_proxy"](open, close, 10))
        ma = pf(f["ma_signal"](close, 20))
        rev = pf(f["reversal"](close, 10))
        score = (
            activate(low_vol, "HIGH_VOL")
            + activate(bw, "QUIET")
            + activate(oi, "HIGH_VOL") * 0.8
            + activate(ma, "NEUTRAL")
            + activate(rev, "QUIET") * 0.5
        )
        if start:
            score = score.loc[score.index >= start]
        if end:
            score = score.loc[score.index <= end]
        return score
