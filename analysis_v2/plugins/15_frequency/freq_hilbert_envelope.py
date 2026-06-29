"""15_freq_02 — Hilbert 包络（瞬时振幅）。"""
import numpy as np
import pandas as pd
from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

@register_plugin("freq_hilbert_envelope", direction="15_frequency", window=30)
def produce(panel, window=30):
    close = panel.column_wide("close")
    if close is None or close.empty: return None
    ret = close.pct_change().fillna(0)
    out = pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float)
    from scipy.signal import hilbert
    for d in ret.index:
        past = ret.loc[ret.index <= d].tail(window)
        if len(past) < window // 2: continue
        for col in past.columns:
            x = past[col].values
            if np.std(x) < 1e-12: continue
            try:
                env = np.abs(hilbert(x - x.mean()))
                out.loc[d, col] = env[-1]
            except Exception:
                continue
    return cs_rank(out)
