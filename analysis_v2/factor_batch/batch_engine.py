"""向量化因子批处理引擎

提供 _BatchCollector 和 16 个 group 函数，通过 _BATCH_GROUPS 注册表统一管理。
每个 group 函数有独立 try/except，防止单组失败影响其他因子。
"""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..factor_compute._group_rolling import (
    pct_change as _rpct,
)
from ..factor_compute._group_rolling import (
    rolling_ewm_alpha as _rewm,
)
from ..factor_compute._group_rolling import (
    rolling_kurt as _rkurt,
)
from ..factor_compute._group_rolling import (
    rolling_max as _rmax,
)
from ..factor_compute._group_rolling import (
    rolling_mean as _rm,
)
from ..factor_compute._group_rolling import (
    rolling_min as _rmin,
)
from ..factor_compute._group_rolling import (
    rolling_rank as _rrank,
)
from ..factor_compute._group_rolling import (
    rolling_skew as _rskew,
)
from ..factor_compute._group_rolling import (
    rolling_std as _rs,
)
from ..factor_compute._group_rolling import (
    rolling_sum as _rsum,
)
from ..factor_compute._group_rolling import (
    rolling_var as _rvar,
)
from ..factor_compute._group_rolling import (
    shift as _rshift,
)

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════
# _BatchCollector — 延迟 concat 避免 pandas 碎片化
# ═══════════════════════════════════════════════════════════════


class _BatchCollector:
    """收集列赋值，最后一次性 concat，避免 pandas 碎片化。"""

    def __init__(self, base_df: pd.DataFrame):
        self._base = base_df
        self._data: dict[str, np.ndarray] = {}
        self._idx = base_df.index

    @property
    def index(self):
        return self._idx

    @property
    def columns(self):
        return self._base.columns.tolist() + list(self._data.keys())

    def __contains__(self, key: object) -> bool:
        return key in self._data or key in self._base.columns

    def __getitem__(self, key: str):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        return self._base[key]

    def __setitem__(self, key: str, value):
        if isinstance(value, pd.Series):
            self._data[key] = value.to_numpy(copy=False)
        elif isinstance(value, np.ndarray):
            self._data[key] = value
        else:
            self._data[key] = np.asarray(value)

    def get(self, key: str, default=None):
        if key in self._data:
            return pd.Series(self._data[key], index=self._idx, name=key)
        if key in self._base.columns:
            return self._base[key]
        return default

    def build(self) -> pd.DataFrame:
        base = self._base.reset_index(drop=True)
        if not self._data:
            return base
        data_df = pd.DataFrame(
            {k: pd.Series(v, index=self._idx) for k, v in self._data.items()},
        ).reset_index(drop=True)
        return pd.concat([base, data_df], axis=1)


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════


def _get_group_labels(df: pd.DataFrame) -> np.ndarray:
    """从 DataFrame 的 symbol 列生成连续的整数组标签。"""
    return pd.factorize(df["symbol"].values, sort=False)[0]


def _ret(df: pd.DataFrame) -> np.ndarray:
    """日收益率 (pct_change)。"""
    return _rpct(df["close"].values, _get_group_labels(df), 1)


# ═══════════════════════════════════════════════════════════════
# 16 个 Group 函数
# ═══════════════════════════════════════════════════════════════


def compute_ma_ema_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """移动平均线组: MA5/10/20/60/120, EMA5/10/12/20/26/120"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    gl = _get_group_labels(daily)

    for w in [5, 10, 20, 60, 120]:
        result[f"ma_{w}"] = _rm(close, gl, w, 1)
    for span in [5, 10, 12, 20, 26, 120]:
        alpha = 2.0 / (span + 1)
        result[f"ema_{span}"] = _rewm(close, gl, alpha, 1)
    return result


def compute_oscillator_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """摆动指标组: RSI(6/14), MACD, KDJ"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    high = daily["high"].values
    low = daily["low"].values
    gl = _get_group_labels(daily)

    # RSI
    for w in [6, 14]:
        result[f"rsi_{w}"] = _rsi(close, gl, w)

    # MACD
    macd = _macd(close, gl)
    result["macd_dif"] = macd[0]
    result["macd_dea"] = macd[1]
    result["macd_hist"] = macd[2]

    # KDJ
    kdj = _kdj(high, low, close, gl)
    result["kdj_k"] = kdj[0]
    result["kdj_d"] = kdj[1]
    result["kdj_j"] = kdj[2]

    return result


def _rsi(close: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    """RSI 计算"""
    ret = _rpct(close, gl, 1)
    gain = np.where(ret > 0, ret, 0.0)
    loss = np.where(ret < 0, -ret, 0.0)
    avg_gain = _rewm(gain, gl, 1.0 / window, 1)
    avg_loss = _rewm(loss, gl, 1.0 / window, 1)
    rs = np.where(avg_loss == 0, 100.0, avg_gain / avg_loss)
    return 100.0 - 100.0 / (1.0 + rs)


def _macd(close: np.ndarray, gl: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """MACD: DIF, DEA, HIST"""
    ema12 = _rewm(close, gl, 2.0 / 13, 1)
    ema26 = _rewm(close, gl, 2.0 / 27, 1)
    dif = ema12 - ema26
    dea = _rewm(dif, gl, 2.0 / 10, 1)
    hist = 2.0 * (dif - dea)
    return dif, dea, hist


def _kdj(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray, n: int = 9
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KDJ: K, D, J"""
    hh = _rmax(high, gl, n, 1)
    ll = _rmin(low, gl, n, 1)
    rsv = np.where(hh == ll, 50.0, (close - ll) / (hh - ll) * 100.0)
    k = np.full_like(rsv, 50.0)
    d = np.full_like(rsv, 50.0)
    for i in range(1, len(rsv)):
        k[i] = 2.0 / 3 * k[i - 1] + 1.0 / 3 * rsv[i]
        d[i] = 2.0 / 3 * d[i - 1] + 1.0 / 3 * k[i]
    j = 3.0 * k - 2.0 * d
    return k, d, j


def compute_atr_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """ATR 组: ATR14, ATR6, ATR14_raw, ATR6_raw"""
    result = daily[["date", "symbol"]].copy()
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values
    gl = _get_group_labels(daily)

    tr = _true_range(high, low, close, gl)
    for w, label in [(14, "atr_14"), (6, "atr_6")]:
        result[label] = _rewm(tr, gl, 1.0 / w, 1)

    # raw ATR (HFQ fallback target)
    for w, label in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
        result[label] = _rewm(tr, gl, 1.0 / w, 1)

    return result


def _true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray) -> np.ndarray:
    """True Range"""
    prev_close = _rshift(close, gl, 1)
    hml = high - low
    hmc = np.abs(high - prev_close)
    lmc = np.abs(low - prev_close)
    return np.maximum(np.maximum(hml, hmc), lmc)


def compute_bollinger_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """布林带组: BOLL_UP, BOLL, BOLL_DOWN, BOLL_WIDTH"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    gl = _get_group_labels(daily)

    ma = _rm(close, gl, 20, 1)
    std = _rs(close, gl, 20, 2)
    result["boll_up"] = ma + 2 * std
    result["boll"] = ma
    result["boll_down"] = ma - 2 * std
    result["boll_width"] = 2 * std
    return result


def compute_trend_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """趋势因子组: BIAS(5/10/20/60), ROC(6/12/20/60/120), Momentum(5/10/20/60/120), CCI"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    high = daily["high"].values
    low = daily["low"].values
    gl = _get_group_labels(daily)

    # BIAS
    for w in [5, 10, 20, 60]:
        ma = _rm(close, gl, w, 1)
        result[f"bias_{w}"] = np.where(ma != 0, (close - ma) / ma * 100, 0.0)

    # ROC
    for w in [6, 12, 20, 60, 120]:
        prev = _rshift(close, gl, w)
        result[f"roc_{w}"] = np.where(prev != 0, (close - prev) / prev * 100, 0.0)

    # Momentum
    for w in [5, 10, 20, 60, 120]:
        prev = _rshift(close, gl, w)
        result[f"momentum_{w}"] = close - prev

    # CCI
    tp = (high + low + close) / 3.0
    tp_ma = _rm(tp, gl, 14, 1)
    tp_mad = _mad(tp, tp_ma, gl, 14)
    result["cci_14"] = np.where(tp_mad != 0, (tp - tp_ma) / (0.015 * tp_mad), 0.0)

    return result


def _mad(values: np.ndarray, center: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    """Mean Absolute Deviation"""
    n = len(values)
    result = np.full(n, np.nan)
    ng = int(gl.max()) + 1
    for g in range(ng):
        mask = gl == g
        idx = np.where(mask)[0]
        for pos, i in enumerate(idx):
            if pos < 1:
                continue
            left = i - min(pos, window - 1) + 1
            result[i] = np.mean(np.abs(values[left : i + 1] - center[left : i + 1]))
    return result


def compute_volume_price_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """量价因子组: VOL(5/10/20/60/120/240), VROC(6/12), VSTD(6/10/20), VEMA(5/10/12/26)"""
    result = daily[["date", "symbol"]].copy()
    volume = daily["volume"].values
    close = daily["close"].values
    gl = _get_group_labels(daily)

    for w in [5, 10, 20, 60, 120, 240]:
        result[f"vol_{w}"] = _rm(volume, gl, w, 1)
    for w in [6, 12]:
        prev = _rshift(volume, gl, w)
        result[f"vroc_{w}"] = np.where(prev != 0, (volume - prev) / prev * 100, 0.0)
    for w in [6, 10, 20]:
        result[f"vstd_{w}"] = _rs(volume, gl, w, 2)
    for span, alpha in [(5, 2 / 6), (10, 2 / 11), (12, 2 / 13), (26, 2 / 27)]:
        result[f"vema_{span}"] = _rewm(volume, gl, alpha, 1)

    # 量比: VOL / VOL_MA(5)
    vol5 = _rm(volume, gl, 5, 1)
    result["vosc"] = np.where(vol5 != 0, (volume - vol5) / vol5 * 100, 0.0)

    # TVMA / TVSTD
    turnover = _turnover_rate(daily, gl)
    if turnover is not None:
        for w in [6, 20]:
            result[f"tvma_{w}"] = _rm(turnover, gl, w, 1)
            result[f"tvstd_{w}"] = _rs(turnover, gl, w, 2)

    return result


def _turnover_rate(daily: pd.DataFrame, gl: np.ndarray) -> np.ndarray | None:
    if "turnover_rate" in daily.columns:
        return daily["turnover_rate"].values
    if "amount" in daily.columns and "volume" in daily.columns:
        return daily["volume"].values / daily["amount"].values
    return None


def compute_arb_psy_vr_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """AR/BR/PSY/VR 因子组"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].values
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values
    volume = daily["volume"].values
    gl = _get_group_labels(daily)

    # AR
    h_o = _rsum(high - open_p, gl, 26, 1)
    o_l = _rsum(open_p - low, gl, 26, 1)
    result["ar"] = np.where(o_l != 0, h_o / o_l * 100, 100.0)

    # BR
    h_c = _rsum(high - _rshift(close, gl, 1), gl, 26, 1)
    c_l = _rsum(_rshift(close, gl, 1) - low, gl, 26, 1)
    result["br"] = np.where(c_l != 0, h_c / c_l * 100, 100.0)

    # PSY
    up_days = _rsum((close > _rshift(close, gl, 1)).astype(float), gl, 12, 1)
    result["psy"] = up_days / 12.0 * 100

    # VR
    vol_up = _rsum(np.where(close > _rshift(close, gl, 1), volume, 0.0), gl, 26, 1)
    vol_down = _rsum(np.where(close < _rshift(close, gl, 1), volume, 0.0), gl, 26, 1)
    result["vr"] = np.where(vol_down != 0, vol_up / vol_down * 100, 100.0)

    return result


def compute_wvad_vdiff_cr_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """WVAD/VDIFF/CR 因子组"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].values
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values
    volume = daily["volume"].values
    gl = _get_group_labels(daily)

    # WVAD
    wvad = (close - open_p) / (high - low + 1e-10) * volume
    result["wvad"] = _rsum(wvad, gl, 24, 1)

    # VDIFF (volume diff)
    v_diff = volume - _rshift(volume, gl, 1)
    result["vdiff"] = v_diff
    result["vdiff_ma_6"] = _rm(v_diff, gl, 6, 1)

    # CR (中间价)
    mid = (high + low) / 2.0
    prev_mid = _rshift(mid, gl, 1)
    cr_up = _rsum(np.where(mid > prev_mid, mid - prev_mid, 0.0), gl, 26, 1)
    cr_down = _rsum(np.where(mid < prev_mid, prev_mid - mid, 0.0), gl, 26, 1)
    result["cr"] = np.where(cr_down != 0, cr_up / cr_down * 100, 100.0)

    return result


def compute_trix_mass_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """TRIX / MASS 因子组"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    high = daily["high"].values
    low = daily["low"].values
    gl = _get_group_labels(daily)

    # TRIX: TR = EMA(EMA(EMA(close)))
    alpha_12 = 2.0 / 13
    tr = _rewm(_rewm(_rewm(close, gl, alpha_12, 1), gl, alpha_12, 1), gl, alpha_12, 1)
    tr_prev = _rshift(tr, gl, 1)
    result["trix_5"] = np.where(tr_prev != 0, (tr - tr_prev) / tr_prev * 100, 0.0)

    # MASS: EMA(diff) / EMA(EMA(diff))
    diff = high - low
    ema9 = _rewm(diff, gl, 2.0 / 10, 1)
    ema9_2 = _rewm(ema9, gl, 2.0 / 10, 1)
    ratio = np.where(ema9_2 != 0, ema9 / ema9_2, 1.0)
    result["mass"] = _rsum(ratio, gl, 25, 1)

    return result


def compute_stat_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """统计因子组: Sharpe(20), Sortino(20/60/120), Skewness(20), Kurtosis(20)"""
    result = daily[["date", "symbol"]].copy()
    gl = _get_group_labels(daily)
    ret = _ret(daily)

    for w in [20]:
        mean_ret = _rm(ret, gl, w, 1)
        std_ret = _rs(ret, gl, w, 2)
        result[f"sharpe_ratio_{w}"] = np.where(
            std_ret != 0, mean_ret / std_ret * np.sqrt(252), 0.0
        )
        result[f"skewness_{w}"] = _rskew(ret, gl, w, 5)
        result[f"kurtosis_{w}"] = _rkurt(ret, gl, w, 5)

    for w in [20, 60, 120]:
        down = np.where(ret < 0, ret, 0.0)
        down_std = _rs(down, gl, w, 2)
        mean_ret = _rm(ret, gl, w, 1)
        result[f"sortino_ratio_{w}"] = np.where(
            down_std != 0, mean_ret / down_std * np.sqrt(252), 0.0
        )

    # 方差
    for w in [20, 60, 120, 250]:
        result[f"variance_{w}"] = _rvar(ret, gl, w, 2)
        result[f"volatility_{w}"] = _rs(ret, gl, w, 2)

    return result


def compute_candlestick_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """K 线形态因子组"""
    result = daily[["date", "symbol"]].copy()
    open_p = daily["open"].values
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values

    body = np.abs(close - open_p)
    hlo = high - low

    result["body_ratio"] = np.where(hlo != 0, body / hlo, 0.0)
    upper = high - np.maximum(close, open_p)
    result["upper_shadow_ratio"] = np.where(hlo != 0, upper / hlo, 0.0)
    lower = np.minimum(close, open_p) - low
    result["lower_shadow_ratio"] = np.where(hlo != 0, lower / hlo, 0.0)
    result["close_location_value"] = np.where(
        hlo != 0, (close - low) / hlo, 0.5
    )
    result["real_body"] = body
    # 简单判断: 阳线(1) / 阴线(-1) / 平(0)
    result["candle_direction"] = np.sign(close - open_p)

    return result


def compute_price_position_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """价格位置因子组: Percentile(20/60), MaxDrawdown(20), DistanceToHigh/Low"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    high = daily["high"].values
    low = daily["low"].values
    gl = _get_group_labels(daily)

    for w in [20, 60]:
        hh = _rmax(high, gl, w, 1)
        ll = _rmin(low, gl, w, 1)
        result[f"percentile_{w}"] = np.where(
            hh != ll, (close - ll) / (hh - ll) * 100, 50.0
        )
        result[f"distance_to_high_{w}"] = np.where(hh != 0, (close - hh) / hh * 100, 0.0)
        result[f"distance_to_low_{w}"] = np.where(ll != 0, (close - ll) / ll * 100, 0.0)

    # Max Drawdown
    peak = _rmax(close, gl, 20, 1)
    result["max_drawdown_20"] = np.where(peak != 0, (close - peak) / peak * 100, 0.0)

    # Breakout strength
    close_rank = _rrank(close, gl, 20, 1)
    result["breakout_strength_20"] = close_rank

    return result


def compute_money_flow_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """资金流因子组: CMF(20), ForceIndex, VWAP, MFI(14), OBV"""
    result = daily[["date", "symbol"]].copy()
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values
    volume = daily["volume"].values
    gl = _get_group_labels(daily)

    # CMF
    clv = ((close - low) - (high - close)) / (high - low + 1e-10) * volume
    result["cmf_20"] = _rsum(clv, gl, 20, 1) / (_rsum(volume, gl, 20, 1) + 1e-10)

    # Force Index
    ret = (close - _rshift(close, gl, 1)) * volume
    result["force_index"] = ret

    # VWAP
    tp = (high + low + close) / 3.0
    result["vwap"] = _rsum(tp * volume, gl, 20, 1) / (_rsum(volume, gl, 20, 1) + 1e-10)

    # MFI
    tp_ret = tp - _rshift(tp, gl, 1)
    pos_flow = _rsum(np.where(tp_ret > 0, tp * volume, 0.0), gl, 14, 1)
    neg_flow = _rsum(np.where(tp_ret < 0, tp * volume, 0.0), gl, 14, 1)
    mfr = np.where(neg_flow != 0, pos_flow / neg_flow, 100.0)
    result["mfi_14"] = 100.0 - 100.0 / (1.0 + mfr)

    # OBV
    obv_signed = np.where(close > _rshift(close, gl, 1), volume, 0.0)
    obv_signed -= np.where(close < _rshift(close, gl, 1), volume, 0.0)
    result["obv"] = _rsum(obv_signed, gl, 99999, 1)

    return result


def compute_aroon_rsrs_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """Aroon / RSRS 因子组"""
    result = daily[["date", "symbol"]].copy()
    high = daily["high"].values
    low = daily["low"].values
    close = daily["close"].values
    gl = _get_group_labels(daily)

    # Aroon
    for w in [14, 25]:
        a_up, a_down = _aroon(high, low, gl, w)
        result[f"aroon_up_{w}"] = a_up
        result[f"aroon_down_{w}"] = a_down

    # RSRS z-score
    result["zscore"] = compute_zscore(daily)

    # WillR
    for w in [14]:
        hh = _rmax(high, gl, w, 1)
        ll = _rmin(low, gl, w, 1)
        result[f"willr_{w}"] = np.where(hh != ll, (hh - close) / (hh - ll) * -100, -50.0)

    return result


def _aroon(
    high: np.ndarray, low: np.ndarray, gl: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Aroon Up / Down"""
    n = len(high)
    a_up = np.full(n, np.nan)
    a_down = np.full(n, np.nan)
    ng = int(gl.max()) + 1
    for g in range(ng):
        mask = gl == g
        idx = np.where(mask)[0]
        for pos, i in enumerate(idx):
            if pos < window:
                continue
            window_idx = idx[pos - window + 1 : pos + 1]
            hh_pos = np.argmax(high[window_idx])
            ll_pos = np.argmin(low[window_idx])
            a_up[i] = (window - 1 - hh_pos) / (window - 1) * 100
            a_down[i] = (window - 1 - ll_pos) / (window - 1) * 100
    return a_up, a_down


def compute_zscore(daily: pd.DataFrame, window: int = 18) -> np.ndarray:
    """Z-score (RSRS 用)"""
    close = daily["close"].values
    gl = _get_group_labels(daily)
    ma = _rm(close, gl, window, 1)
    std = _rs(close, gl, window, 2)
    return np.where(std != 0, (close - ma) / std, 0.0)


def compute_gs_quant_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """GS Quant 因子组"""
    result = daily[["date", "symbol"]].copy()
    close = daily["close"].values
    gl = _get_group_labels(daily)
    ret = _ret(daily)

    result["gs_volatility_20"] = _rs(ret, gl, 20, 2)
    result["gs_volatility_60"] = _rs(ret, gl, 60, 2)
    result["gs_rolling_sharpe_20"] = _rm(ret, gl, 20, 1) / (_rs(ret, gl, 20, 2) + 1e-10)
    result["gs_rolling_sharpe_60"] = _rm(ret, gl, 60, 1) / (_rs(ret, gl, 60, 2) + 1e-10)
    result["gs_cagr_20"] = _rm(_rpct(close, gl, 1), gl, 20, 1)
    result["gs_cagr_60"] = _rm(_rpct(close, gl, 1), gl, 60, 1)
    result["gs_max_drawdown_20"] = compute_max_drawdown(close, gl, 20)

    return result


def compute_max_drawdown(values: np.ndarray, gl: np.ndarray, window: int) -> np.ndarray:
    """滚动最大回撤"""
    peak = _rmax(values, gl, window, 1)
    return np.where(peak != 0, (values - peak) / peak, 0.0)


# ═══════════════════════════════════════════════════════════════
# TA-Lib 组
# ═══════════════════════════════════════════════════════════════


def compute_talib_factors(daily: pd.DataFrame) -> pd.DataFrame:
    """TA-Lib 因子组 (单次 groupby, 批量调用)"""
    result = daily[["date", "symbol"]].copy()
    try:
        import talib
    except ImportError:
        logger.warning("TA-Lib not installed, skipping talib factors")
        return result

    close = daily["close"].values
    high = daily["high"].values
    low = daily["low"].values
    volume = daily["volume"].values
    gl = _get_group_labels(daily)
    ng = int(gl.max()) + 1

    talib_factor_fns = [
        (talib.SMA, [5, 10, 20, 30, 60], "talib_SMA"),
        (talib.EMA, [5, 10, 20, 30, 60], "talib_EMA"),
        (talib.RSI, [14], "talib_RSI"),
        (talib.WILLR, [14], "talib_WILLR"),
        (talib.MFI, [14], "talib_MFI"),
    ]

    for fn, windows, prefix in talib_factor_fns:
        for w in windows:
            col_name = f"{prefix}_{w}"
            arr = np.full(len(close), np.nan)
            for g in range(ng):
                mask = gl == g
                g_vals = close[mask]
                if len(g_vals) < w + 1:
                    continue
                result_arr = fn(g_vals, timeperiod=w)
                if result_arr is not None:
                    arr[mask] = result_arr
            result[col_name] = arr

    # BBANDS
    arr_up, arr_mid, arr_low_arr = (
        np.full(len(close), np.nan),
        np.full(len(close), np.nan),
        np.full(len(close), np.nan),
    )
    for g in range(ng):
        mask = gl == g
        g_vals = close[mask]
        if len(g_vals) < 21:
            continue
        up, mid, low_b = talib.BBANDS(g_vals, timeperiod=20, nbdevup=2, nbdevdn=2)
        arr_up[mask] = up
        arr_mid[mask] = mid
        arr_low_arr[mask] = low_b
    result["talib_BBANDS_20_upper"] = arr_up
    result["talib_BBANDS_20_middle"] = arr_mid
    result["talib_BBANDS_20_lower"] = arr_low_arr

    return result


# ═══════════════════════════════════════════════════════════════
# ATR HFQ 回退
# ═══════════════════════════════════════════════════════════════


def _apply_atr_hfq_fallback(collector: _BatchCollector, daily: pd.DataFrame) -> None:
    """ATR HFQ 回退：用 HFQ 数据算 ATR，填充已有 QFQ 计算结果。"""
    hfq = daily.get("__hfq__")
    if hfq is None:
        return
    if "ATR14_raw" not in collector and "ATR6_raw" not in collector:
        return

    gl = _get_group_labels(hfq)
    hh = hfq["high"].values
    ll = hfq["low"].values
    cc = hfq["close"].values

    tr = _true_range(hh, ll, cc, gl)
    for w, label in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
        if label in collector:
            hfq_atr = _rewm(tr, gl, 1.0 / w, 1)
            existing = collector._data.get(label)
            if existing is not None:
                collector._data[label] = np.where(
                    np.isnan(existing) & ~np.isnan(hfq_atr), hfq_atr, existing
                )


# ═══════════════════════════════════════════════════════════════
# 别名映射
# ═══════════════════════════════════════════════════════════════

_ALIAS_MAP: dict[str, str] = {
    "vol_5": "VOL5",
    "vol_10": "VOL10",
    "vol_20": "VOL20",
    "vol_60": "VOL60",
    "vol_120": "VOL120",
    "vroc_6": "VROC6",
    "vroc_12": "VROC12",
    "vstd_6": "VSTD6",
    "vstd_10": "VSTD10",
    "vstd_20": "VSTD20",
    "vema_5": "VEMA5",
    "vema_10": "VEMA10",
    "vema_12": "VEMA12",
    "vema_26": "VEMA26",
    "vosc": "VOSC",
    "ma_5": "MA5",
    "ma_10": "MA10",
    "ma_20": "MA20",
    "ma_60": "MA60",
    "ma_120": "MA120",
    "roc_6": "ROC6",
    "roc_12": "ROC12",
    "roc_20": "ROC20",
    "roc_60": "ROC60",
    "roc_120": "ROC120",
    "bias_5": "BIAS5",
    "bias_10": "BIAS10",
    "bias_20": "BIAS20",
    "bias_60": "BIAS60",
    "rsi_6": "RSI6",
    "rsi_14": "RSI14",
    "atr_14": "ATR14",
    "atr_6": "ATR6",
    "willr_14": "WILLR14",
    "mfi_14": "MFI14",
    "trix_5": "TRIX5",
    "mass": "MASS",
    "psy": "PSY",
    "vr": "VR",
    "ar": "AR",
    "br": "BR",
    "cr": "CR",
    "wvad": "WVAD",
    "cmf_20": "CMF20",
    "vwap": "VWAP",
    "obv": "OBV",
}


def _apply_alias_map(collector: _BatchCollector, requested: set[str]) -> None:
    """为已计算的因子列添加别名列。

    Parameters
    ----------
    collector : _BatchCollector
        已收集了因子列值的 collector。
    requested : set[str]
        请求的因子名（含别名）。
    """
    computed = set(collector._data.keys())

    # 1. 静态别名映射
    for src, dst in _ALIAS_MAP.items():
        if src in computed and dst not in collector:
            collector[dst] = collector._data[src]

    # 2. 自动别名 (FactorRegistry)
    try:
        from ..factors import FactorRegistry

        for name in computed:
            aliases = FactorRegistry.get_aliases(name)
            for alias in aliases:
                if alias in requested and alias not in collector:
                    collector[alias] = collector._data[name]
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# Batch 主入口
# ═══════════════════════════════════════════════════════════════

_BATCH_GROUPS: dict[str, tuple] = {
    "ma_ema": (compute_ma_ema_factors, ["ma_5", "ma_10", "ma_20", "ma_60", "ma_120",
                                        "ema_5", "ema_10", "ema_12", "ema_20", "ema_26", "ema_120",
                                        "MA5", "MA10", "MA20", "MA60", "MA120"]),
    "oscillators": (compute_oscillator_factors,
                    ["rsi_6", "rsi_14", "macd_dif", "macd_dea", "macd_hist",
                     "kdj_k", "kdj_d", "kdj_j"]),
    "atr": (compute_atr_factors, ["atr_14", "atr_6", "ATR14_raw", "ATR6_raw"]),
    "bollinger": (compute_bollinger_factors, ["boll_up", "boll", "boll_down", "boll_width"]),
    "trend": (compute_trend_factors,
              ["bias_5", "bias_10", "bias_20", "bias_60",
               "roc_6", "roc_12", "roc_20", "roc_60", "roc_120",
               "momentum_5", "momentum_10", "momentum_20", "momentum_60", "momentum_120",
               "cci_14"]),
    "vol_price": (compute_volume_price_factors,
                  ["vol_5", "vol_10", "vol_20", "vol_60", "vol_120", "vol_240",
                   "vroc_6", "vroc_12", "vstd_6", "vstd_10", "vstd_20",
                   "vema_5", "vema_10", "vema_12", "vema_26", "vosc",
                   "tvma_6", "tvma_20", "tvstd_6", "tvstd_20"]),
    "ar_br_psy_vr": (compute_arb_psy_vr_factors, ["ar", "br", "psy", "vr"]),
    "wvad_vdiff_cr": (compute_wvad_vdiff_cr_factors, ["wvad", "vdiff", "vdiff_ma_6", "cr"]),
    "trix_mass": (compute_trix_mass_factors, ["trix_5", "mass"]),
    "statistics": (compute_stat_factors,
                   ["sharpe_ratio_20", "sortino_ratio_20", "sortino_ratio_60",
                    "sortino_ratio_120", "skewness_20", "kurtosis_20",
                    "variance_20", "variance_60", "variance_120", "variance_250",
                    "volatility_20", "volatility_60", "volatility_120", "volatility_250"]),
    "candlestick": (compute_candlestick_factors,
                    ["body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
                     "close_location_value", "real_body", "candle_direction"]),
    "price_position": (compute_price_position_factors,
                       ["percentile_20", "percentile_60",
                        "distance_to_high_20", "distance_to_high_60",
                        "distance_to_low_20", "distance_to_low_60",
                        "max_drawdown_20", "breakout_strength_20"]),
    "money_flow": (compute_money_flow_factors,
                   ["cmf_20", "force_index", "vwap", "mfi_14", "obv"]),
    "aroon_rsrs": (compute_aroon_rsrs_factors,
                   ["aroon_up_14", "aroon_down_14", "aroon_up_25", "aroon_down_25",
                    "zscore", "willr_14"]),
    "talib": (compute_talib_factors,
              ["talib_SMA_5", "talib_SMA_10", "talib_SMA_20", "talib_SMA_30", "talib_SMA_60",
               "talib_EMA_5", "talib_EMA_10", "talib_EMA_20", "talib_EMA_30", "talib_EMA_60",
               "talib_RSI_14", "talib_WILLR_14", "talib_MFI_14",
               "talib_BBANDS_20_upper", "talib_BBANDS_20_middle", "talib_BBANDS_20_lower"]),
    "gs_quant": (compute_gs_quant_factors,
                 ["gs_volatility_20", "gs_volatility_60",
                  "gs_rolling_sharpe_20", "gs_rolling_sharpe_60",
                  "gs_cagr_20", "gs_cagr_60", "gs_max_drawdown_20"]),
}


def compute_batch_factors(
    daily: pd.DataFrame,
    requested: Iterable[str],
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """唯一向量化因子入口。

    根据 requested 自动选择需要执行的 group 函数。
    用 _BatchCollector 延迟 concat 避免 pandas 碎片化。

    Parameters
    ----------
    daily : pd.DataFrame
        OHLCV 数据，须含 date, symbol, open, high, low, close, volume 列。
    requested : Iterable[str]
        请求的因子名列表。

    Returns
    -------
    result_df : pd.DataFrame
        因子 DataFrame (含 date, symbol + 所有计算的因子列)。
    errors : list[tuple[str, str]]
        Group 级错误列表，格式 [(group_name, error_msg)]。
    """
    requested_set = set(requested)
    collector = _BatchCollector(daily[["date", "symbol"]])
    errors: list[tuple[str, str]] = []

    for group_name, (func, available) in _BATCH_GROUPS.items():
        needed = [c for c in available if c in requested_set]
        if not needed:
            continue
        try:
            group_result = func(daily)
        except Exception as e:
            logger.warning("Group %s failed: %s", group_name, e)
            errors.append((group_name, str(e)))
            continue
        for col in needed:
            if col in group_result.columns:
                collector[col] = group_result[col]

    # ATR HFQ 回退
    if {"atr_14", "ATR14_raw", "atr_6", "ATR6_raw"} & requested_set:
        _apply_atr_hfq_fallback(collector, daily)

    # 别名映射
    _apply_alias_map(collector, requested_set)

    return collector.build(), errors
