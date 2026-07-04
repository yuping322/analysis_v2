"""15_freq_01 — FFT 主频能量（用 scipy 找主周期）。"""
import numpy as np
import pandas as pd
from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

@register_plugin("freq_fft_dominant", direction="15_frequency", window=60)
def produce(panel, window=60):
    close = panel.column_wide("close")
    if close is None or close.empty: return None
    ret = close.pct_change().fillna(0)
    # 找每个股票窗口内的主周期能量
    out = pd.DataFrame(index=ret.index, columns=ret.columns, dtype=float)
    for d in ret.index:
        past = ret.loc[ret.index <= d].tail(window)
        if len(past) < window // 2: continue
        for col in past.columns:
            x = past[col].values
            if np.std(x) < 1e-12: continue
            fft = np.fft.rfft(x - x.mean())
            power = np.abs(fft) ** 2
            if len(power) < 3: continue
            # 主频能量（去掉 DC）
            out.loc[d, col] = power[1:].max()
    return cs_rank(out)
