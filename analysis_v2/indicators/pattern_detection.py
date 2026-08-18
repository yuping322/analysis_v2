"""
W底/N浪底部反转形态检测

纯函数，不依赖数据源，只操作 DataFrame/Series。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .indicators import efficiency_ratio


@dataclass
class WPatternParams:
    """W底检测全部阈值。"""

    consolidation_window: int = 60
    range_pct: float = 0.15
    vol_short: int = 5
    vol_long: int = 60
    vol_ratio: float = 1.5
    swing_lookback: int = 10
    wave1_rebound_min: float = 0.05
    wave2_low_tolerance: float = 0.005
    wave2_to_entry_max: int = 30
    entry_mode: str = "breakout"
    entry_buffer: float = 0.0
    hold_days: list[int] = field(default_factory=lambda: [5, 10, 20, 60])
    max_waves: int = 2
    no_vol_expand: bool = False
    min_efficiency_ratio: float = 0.0
    min_entry_volume_ratio: float = 0.0
    max_distance_to_high_60: float = 1.0
    dynamic_vol_quantile: float = 0.0
    min_listing_days: int = 0
    skip_limit_up: bool = False
    st_symbols: set[str] = field(default_factory=set)


def detect_w_pattern(df: pd.DataFrame, p: WPatternParams) -> pd.DataFrame:
    """通用 N 浪底部反转检测。

    支持:
        N浪      — max_waves=2: 标准 W底, =3: 三浪, =4/5: 多浪
        横盘突破 — no_vol_expand=True: 仅横盘+1浪+突破, 不依赖 vol 扩张
        静态阈值 — vol_ratio
        动态阈值 — dynamic_vol_quantile >0 时取代 vol_ratio

    返回列: date, close, wave_low_i, wave_high_i, wave_n_rebound,
            days_since_last_low, vol_ratio, range_pct
    """
    required = {"open", "high", "low", "close"}
    if df.empty or not required.issubset(df.columns):
        return pd.DataFrame()
    df = df.sort_index()
    high, low, close = df["high"], df["low"], df["close"]
    volume = df.get("volume")
    n = len(df)
    min_bars = p.consolidation_window + 30
    if p.vol_long and not p.no_vol_expand:
        min_bars += p.vol_long
    if p.min_listing_days > 0:
        min_bars = max(min_bars, p.min_listing_days)
    if n < min_bars:
        return pd.DataFrame()
    pct_chg = close.pct_change(fill_method=None) * 100
    st_symbols = p.st_symbols
    sym = df.attrs.get("symbol", "")
    first_date = df.index[0]

    # ① 横盘: consolidation_window 的 (high-low)/close_median
    win = p.consolidation_window
    high_n = high.rolling(win).max()
    low_n = low.rolling(win).min()
    close_med = close.rolling(win).median()
    range_pct_s = (high_n - low_n) / close_med.replace(0, np.nan)
    consolidation = range_pct_s < p.range_pct

    # ② 波动率扩张 (除非 no_vol_expand)
    if p.no_vol_expand:
        vol_expand = pd.Series(True, index=df.index)
        vol_ratio_s = pd.Series(1.0, index=df.index)
    else:
        ret = close.pct_change(fill_method=None)
        if p.dynamic_vol_quantile > 0:
            vol_s = ret.rolling(p.vol_short).std()
            vol_l = ret.rolling(p.vol_long).std()
            vol_ratio_s = vol_s / vol_l.replace(0, np.nan)
            hist = vol_ratio_s.dropna()
            thr = (
                float(hist.quantile(p.dynamic_vol_quantile))
                if len(hist) > 20
                else p.vol_ratio
            )
            vol_expand = vol_ratio_s > thr
        else:
            vol_s = ret.rolling(p.vol_short).std()
            vol_l = ret.rolling(p.vol_long).std()
            vol_ratio_s = vol_s / vol_l.replace(0, np.nan)
            vol_expand = vol_ratio_s > p.vol_ratio

    # 辅助过滤器
    er_series: pd.Series | None = None
    if p.min_efficiency_ratio > 0:
        er_series = efficiency_ratio(close, 20)
    vol_ma: pd.Series | None = None
    if p.min_entry_volume_ratio > 0 and volume is not None:
        vol_ma = volume.rolling(20).mean()

    # 摆动局部高/低
    lb = p.swing_lookback
    is_loc_min = (low == low.rolling(2 * lb + 1, center=True).min()).fillna(False)
    is_loc_max = (high == high.rolling(2 * lb + 1, center=True).max()).fillna(False)

    out: list[dict[str, Any]] = []
    last_emitted_high_dt: pd.Timestamp | None = None
    lookback_window = p.wave2_to_entry_max + lb * 2 + 5
    start_i = win + (0 if p.no_vol_expand else p.vol_long)
    high_60_max = high.rolling(60).max()

    for i in range(start_i, n):
        if not consolidation.iat[i]:
            continue
        if not vol_expand.iat[i]:
            continue
        # float() 收窄：pandas-stubs 里 .iat 返回 Scalar 宽联合
        # （str | bytes | date | timedelta | complex | ...），后续所有算术比较
        # 都会级联出 "no overload variant" —— 本文件 363 条 mypy 错误里绝大
        # 多数源自这一处。取值语义上本来就是价格（float）。
        _c_now = close.iat[i]
        if pd.isna(_c_now):
            continue
        c_now = float(_c_now)

        lo0 = max(0, i - lookback_window)
        lo_mask = is_loc_min.iloc[lo0:i]
        hi_mask = is_loc_max.iloc[lo0:i]
        lows_recent = low.iloc[lo0:i][lo_mask]
        highs_recent = high.iloc[lo0:i][hi_mask]

        # 需要至少 max_waves 个低点 + (max_waves-1) 个高点
        n_waves = p.max_waves
        if len(lows_recent) < n_waves or len(highs_recent) < n_waves - 1:
            continue

        # 取最近 n_waves 个低点 (从远到近: wave1_low = 第一个, waveN = 最近)
        lows_idx = lows_recent.index.tolist()
        wave_low_dts = lows_idx[-n_waves:]
        wave_low_vals = [float(lows_recent.loc[dt]) for dt in wave_low_dts]
        wave1_low_val = wave_low_vals[0]

        wave_high_vals: list[float] = []
        wave_high_dts: list[pd.Timestamp] = []
        ok = True
        for j in range(n_waves - 1):
            low_a = wave_low_dts[j]
            low_b = wave_low_dts[j + 1]
            between = highs_recent[
                (highs_recent.index > low_a) & (highs_recent.index < low_b)
            ]
            if between.empty:
                ok = False
                break
            wave_high_vals.append(float(between.max()))
            wave_high_dts.append(between.idxmax())
        if not ok:
            continue

        # 最后一个低点 (最近)
        wave_n_low_val = wave_low_vals[-1]
        wave_n_low_dt = wave_low_dts[-1]
        # 最后一个高点 (最近一次反弹的顶点)
        if wave_high_dts:
            last_high_val = wave_high_vals[-1]
            last_high_dt = wave_high_dts[-1]
        else:
            continue

        # 每个低点都不能比 wave1 深太多
        all_low_ok = all(
            wave_low_vals[k] >= wave1_low_val * (1 - p.wave2_low_tolerance)
            for k in range(n_waves)
        )
        if not all_low_ok:
            continue

        # 每个反弹幅度都 >= wave1_rebound_min
        rebound_ok = True
        for j in range(n_waves - 1):
            rb = wave_high_vals[j] / wave_low_vals[j] - 1
            if rb < p.wave1_rebound_min:
                rebound_ok = False
                break
        if not rebound_ok:
            continue

        # 最后一个低点距今不太远
        days_since_low = (df.index[i] - wave_n_low_dt).days
        if days_since_low > p.wave2_to_entry_max:
            continue

        # N 浪反弹: 从最早 low 到最后一个 high 的总涨幅
        total_rebound = last_high_val / wave1_low_val - 1

        # ⑤ 入场触发 (突破最后一个高点)
        if p.entry_mode == "breakout":
            trigger = c_now > last_high_val * (1 + p.entry_buffer)
        elif p.entry_mode == "wave2_confirm":
            trigger = c_now > wave_n_low_val * (1 + p.entry_buffer)
        elif p.entry_mode == "pullback":
            trigger = (c_now > last_high_val * (1 - 0.01)) and (
                c_now > wave_n_low_val * (1 + p.entry_buffer)
            )
        else:
            trigger = False
        if not trigger:
            continue

        # ==== v2 filters (listing-age / limit-up / ST) ====
        if p.min_listing_days > 0:
            if (df.index[i] - first_date).days < p.min_listing_days * 0.7:
                continue
        if p.skip_limit_up:
            _pc = pct_chg.iat[i]
            pc = float(_pc) if pd.notna(_pc) else float("nan")
            if pd.notna(pc) and pc > 9.0:
                h_v = float(df["high"].iat[i])
                c_v = float(df["close"].iat[i])
                if h_v > 0 and c_v > 0 and abs(c_v - h_v) / h_v < 0.005:
                    continue
        if st_symbols and sym in st_symbols:
            continue

        # 去重: 同一波突破只发一次
        if last_emitted_high_dt is not None and last_high_dt <= last_emitted_high_dt:
            continue

        # 辅助过滤器: efficiency_ratio
        if er_series is not None:
            _er = er_series.iat[i]
            if pd.isna(_er) or float(_er) < p.min_efficiency_ratio:
                continue

        # 辅助过滤器: 入场日放量
        if p.min_entry_volume_ratio > 0 and volume is not None and vol_ma is not None:
            vr = float(volume.iat[i]) / max(float(vol_ma.iat[i]), 1.0)
            if pd.isna(vr) or vr < p.min_entry_volume_ratio:
                continue

        # 辅助过滤器: 距60日高点距离
        if p.max_distance_to_high_60 < 1.0:
            _hh = high_60_max.iat[i]
            hh_60 = 0.0 if pd.isna(_hh) else float(_hh)
            if hh_60 > 0:
                dist = (hh_60 - c_now) / hh_60
                if dist > p.max_distance_to_high_60:
                    continue

        out.append(
            {
                "date": df.index[i],
                "close": c_now,
                "wave_n_low": wave_n_low_val,
                "wave_n_high": last_high_val,
                "wave1_low": wave1_low_val,
                "wave_n_rebound": total_rebound,
                "days_since_last_low": days_since_low,
                "vol_ratio": float(vol_ratio_s.iat[i]),
                "range_pct": float(range_pct_s.iat[i]),
                "n_waves": n_waves,
            }
        )
        last_emitted_high_dt = last_high_dt

    return pd.DataFrame(out)
