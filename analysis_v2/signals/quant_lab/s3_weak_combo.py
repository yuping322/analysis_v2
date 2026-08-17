from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.signals.base import SignalBase


def _get_factors():
    from analysis_v2.indicators.quant_lab_factors import (
        amihud_illiquidity,
        baker_wurgler_proxy,
        long_term_reversal,
        ma_signal,
        macd_hist,
        momentum,
        order_imbalance_proxy,
        price_10d_momentum,
        process_factor,
        reversal,
        rsi,
        volatility_inv,
        volume_amplitude,
    )
    from analysis_v2.indicators.quant_lab_factors import turnover as turn_func

    return {
        "amihud_illiquidity": amihud_illiquidity,
        "baker_wurgler_proxy": baker_wurgler_proxy,
        "long_term_reversal": long_term_reversal,
        "ma_signal": ma_signal,
        "macd_hist": macd_hist,
        "momentum": momentum,
        "order_imbalance_proxy": order_imbalance_proxy,
        "price_10d_momentum": price_10d_momentum,
        "process_factor": process_factor,
        "reversal": reversal,
        "rsi": rsi,
        "volatility_inv": volatility_inv,
        "volume_amplitude": volume_amplitude,
        "turn_func": turn_func,
    }


def _pool(close, high, low, amount, turnover, open_):
    f = _get_factors()
    pf = f["process_factor"]
    mom10 = pf(f["price_10d_momentum"](close))
    rev10 = pf(f["reversal"](close, 10))
    return {
        "mom_10": mom10,
        "rev_10": rev10,
        "ma_20": pf(f["ma_signal"](close, 20)),
        "low_vol_10": pf(f["volatility_inv"](close, 10)),
        "low_vol_20": pf(f["volatility_inv"](close, 20)),
        "low_turn_10": pf(f["turn_func"](turnover, 10)),
        "rsi_14_rev": pf(-f["rsi"](close, 14)),
        "macd_hist": pf(f["macd_hist"](close)),
        "vol_amp_20": pf(f["volume_amplitude"](close, high, low, 20)),
        "amihud": pf(f["amihud_illiquidity"](close, amount, 20)),
        "bw_proxy": pf(f["baker_wurgler_proxy"](turnover, 20)),
        "order_imb_10": pf(f["order_imbalance_proxy"](open_, close, 10)),
        "long_rev_252": pf(f["long_term_reversal"](close, 252)),
        "mom_60": pf(f["momentum"](close, 60)),
    }


def _ew(pool):
    names = list(pool.keys())
    ix = sorted(set.intersection(*[set(pool[n].index) for n in names]))
    cs = sorted(set.intersection(*[set(pool[n].columns) for n in names]))
    arr = np.stack([pool[n].loc[ix, cs].values for n in names])
    return pd.DataFrame(np.nanmean(arr, axis=0), index=ix, columns=cs)


class S3WeakComboSignal(SignalBase):
    name = "ql_s3_weak_combo"
    signal_type = "quant_lab"
    description = "S3: 弱势因子组合"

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
        pool = _pool(close, high, low, amount, turnover, open)
        score = _ew(pool)
        if start:
            score = score.loc[score.index >= start]
        if end:
            score = score.loc[score.index <= end]
        return score
