from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.signals.base import SignalBase


def _get_factors():
    from scipy.stats import spearmanr

    from analysis_v2.indicators.quant_lab_factors import (
        baker_wurgler_proxy,
        ma_signal,
        momentum,
        order_imbalance_proxy,
        price_10d_momentum,
        process_factor,
        reversal,
        volatility_inv,
    )
    from analysis_v2.indicators.quant_lab_factors import turnover as turn_func

    return {
        "spearmanr": spearmanr,
        "baker_wurgler_proxy": baker_wurgler_proxy,
        "ma_signal": ma_signal,
        "momentum": momentum,
        "order_imbalance_proxy": order_imbalance_proxy,
        "price_10d_momentum": price_10d_momentum,
        "process_factor": process_factor,
        "reversal": reversal,
        "volatility_inv": volatility_inv,
        "turn_func": turn_func,
    }


def _spearman(a, b):
    f = _get_factors()
    m = ~np.isnan(a) & ~np.isnan(b)
    return f["spearmanr"](a[m], b[m])[0] if m.sum() >= 10 else np.nan


class S5DynamicWeightsSignal(SignalBase):
    name = "ql_s5_dynamic_weights"
    signal_type = "quant_lab"
    description = "S5: IR动态加权因子组合"

    def __init__(self, lookback=60, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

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
        pool = {
            "mom_10": pf(f["price_10d_momentum"](close)),
            "rev_10": pf(f["reversal"](close, 10)),
            "ma_20": pf(f["ma_signal"](close, 20)),
            "low_vol_10": pf(f["volatility_inv"](close, 10)),
            "low_turn_10": pf(f["turn_func"](turnover, 10)),
            "bw_proxy": pf(f["baker_wurgler_proxy"](turnover, 20)),
            "order_imb_10": pf(f["order_imbalance_proxy"](open, close, 10)),
            "mom_60": pf(f["momentum"](close, 60)),
        }
        cols = sorted(set.intersection(*[set(pool[n].columns) for n in pool]))
        fwd = close.pct_change(5, fill_method=None).shift(-5)[cols].fillna(0)
        ics = pd.DataFrame(
            {
                n: pool[n][cols].apply(
                    lambda row: (
                        _spearman(row.values, fwd.loc[row.name].values)
                        if row.name in fwd.index
                        else np.nan
                    ),
                    axis=1,
                )
                for n in pool
            }
        )
        look = self.lookback
        ir = ics.rolling(look, min_periods=look // 2).mean() / ics.rolling(
            look, min_periods=look // 2
        ).std().replace(0, np.nan)
        w = ir.sub(ir.min(axis=1), axis=0)
        w = w.div(w.sum(axis=1).replace(0, np.nan), axis=0).fillna(1 / len(pool))
        comp = pd.DataFrame(0.0, index=close.index, columns=cols)
        for n in pool:
            comp = comp.add(pool[n][cols].mul(w[n], axis=0).fillna(0), axis=0)
        if start:
            comp = comp.loc[comp.index >= start]
        if end:
            comp = comp.loc[comp.index <= end]
        return comp
