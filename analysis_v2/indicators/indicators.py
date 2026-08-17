"""
纯技术指标计算模块

设计原则:
1. 所有函数只接收 DataFrame/Series，不负责数据获取
2. 返回计算结果，不负责数据存储
3. 无外部依赖，可独立测试

所有指标函数都是纯函数，给定相同输入必定返回相同输出。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False

if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _rolling_mad(values: np.ndarray, window: int) -> np.ndarray:
        """Rolling Mean Absolute Deviation."""
        n = len(values)
        result = np.full(n, np.nan)
        minp = window // 2
        for i in range(window - 1, n):
            w_start = i - window + 1
            w_end = i + 1
            s = 0.0
            cnt = 0
            for j in range(w_start, w_end):
                v = values[j]
                if not np.isnan(v):
                    s += v
                    cnt += 1
            if cnt < minp:
                continue
            mean_val = s / cnt
            mad = 0.0
            for j in range(w_start, w_end):
                v = values[j]
                if not np.isnan(v):
                    mad += abs(v - mean_val)
            result[i] = mad / cnt
        return result


def _check_numeric(series: pd.Series, func_name: str) -> None:
    """验证输入序列为数值类型，防止静默类型强制转换。"""
    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(f"{func_name}() requires numeric dtype, got {series.dtype}")


def ma(series: pd.Series, window: int) -> pd.Series:
    """
    简单移动平均线

    Args:
        series: 数据序列
        window: 窗口大小

    Returns:
        移动平均序列
    """
    if window < 1:
        raise ValueError(f"ma: window must be >= 1, got {window}")
    _check_numeric(series, "ma")
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """
    指数移动平均线

    Args:
        series: 数据序列
        span: 周期

    Returns:
        EMA序列
    """
    if span < 1:
        raise ValueError(f"ema: span must be >= 1, got {span}")
    _check_numeric(series, "ema")
    return series.ewm(span=span, adjust=False).mean()


def sma(series: pd.Series, window: int) -> pd.Series:
    """
    简单移动平均（与ma相同，保留别名）
    """
    return ma(series, window)


def wma(series: pd.Series, window: int) -> pd.Series:
    """
    加权移动平均

    Args:
        series: 数据序列
        window: 窗口大小

    Returns:
        WMA序列
    """
    _check_numeric(series, "wma")
    # 替换 inf 为 NaN，避免 np.dot(inf, -inf) 产生 NaN
    series = series.replace([np.inf, -np.inf], np.nan)
    weights = np.arange(1, window + 1)
    return series.rolling(window=window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def macd(
    close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    MACD指标

    Args:
        close: 收盘价序列
        fast: 快线周期
        slow: 慢线周期
        signal: 信号线周期

    Returns:
        (DIF, DEA, MACD柱)
    """
    if len(close) < slow:
        nan_series = pd.Series(np.nan, index=close.index)
        return nan_series, nan_series, nan_series
    ema_fast = ema(close, fast)
    ema_slow = ema(close, slow)
    dif = ema_fast - ema_slow
    dea = ema(dif, signal)
    macd_hist = (dif - dea) * 2
    return dif, dea, macd_hist


def boll(
    close: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    布林带

    Args:
        close: 收盘价序列
        window: 窗口大小
        num_std: 标准差倍数

    Returns:
        (上轨, 中轨, 下轨)
    """
    mid = ma(close, window)
    std = close.rolling(window=window).std()
    upper = mid + num_std * std
    lower = mid - num_std * std
    return upper, mid, lower


def boll_width(
    close: pd.Series, window: int = 20, num_std: float = 2.0, relative: bool = False
) -> pd.Series:
    """
    布林带宽度

    Args:
        close: 收盘价序列
        window: 窗口大小
        num_std: 标准差倍数
        relative: True=相对宽度(upper-lower)/mid, False=绝对宽度upper-lower

    Returns:
        布林带宽度序列
    """
    upper, mid, lower = boll(close, window, num_std)
    width = upper - lower
    if relative:
        width = width / mid.replace(0, np.nan)
    return width


def sar(
    high: pd.Series,
    low: pd.Series,
    af_start: float = 0.02,
    af_increment: float = 0.02,
    af_max: float = 0.2,
) -> pd.Series:
    """
    抛物线SAR

    Args:
        high: 最高价序列
        low: 最低价序列
        af_start: 起始加速因子
        af_increment: 加速因子增量
        af_max: 最大加速因子

    Returns:
        SAR值序列
    """
    length = len(high)
    if length == 0:
        return pd.Series([], index=high.index)

    # 处理 NaN 入口：将 NaN 替换为前值（ffill）
    high_ffill = high.ffill()
    low_ffill = low.ffill()

    sar = pd.Series(np.zeros(length), index=high.index)
    ep = high_ffill.iloc[0]
    af = af_start
    trend = 1

    sar.iloc[0] = low_ffill.iloc[0]

    for i in range(1, length):
        sar.iloc[i] = sar.iloc[i - 1] + af * (ep - sar.iloc[i - 1])
        sar_raw = sar.iloc[i]

        if trend == 1:
            if low_ffill.iloc[i] < sar_raw:
                trend = -1
                sar.iloc[i] = ep
                ep = low_ffill.iloc[i]
                af = af_start
            else:
                sar.iloc[i] = min(sar_raw, low_ffill.iloc[i - 1], low_ffill.iloc[i])
                if high_ffill.iloc[i] > ep:
                    ep = high_ffill.iloc[i]
                    af = min(af + af_increment, af_max)
        elif high_ffill.iloc[i] > sar_raw:
            trend = 1
            sar.iloc[i] = ep
            ep = high_ffill.iloc[i]
            af = af_start
        else:
            sar.iloc[i] = max(sar_raw, high_ffill.iloc[i - 1], high_ffill.iloc[i])
            if low_ffill.iloc[i] < ep:
                ep = low_ffill.iloc[i]
                af = min(af + af_increment, af_max)

    return sar


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """
    相对强弱指标

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        RSI序列 (0-100)
    """
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        # Standard RSI is only defined when both gain and loss are non-zero.
        # gain>0, loss=0 (持续上涨) -> RSI=100; gain=loss=0 (平盘) -> NaN
        rsi_value = np.where(
            loss == 0,
            np.where(gain == 0, np.nan, 100.0),
            100 - (100 / (1 + gain / loss)),
        )
    return pd.Series(rsi_value, index=close.index)


def kdj(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 9,
    m1: int = 3,
    m2: int = 3,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    KDJ随机指标

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        n: RSV周期
        m1: K值平滑周期
        m2: D值平滑周期

    Returns:
        (K, D, J)
    """
    low_n = low.rolling(window=n).min()
    high_n = high.rolling(window=n).max()
    denom = high_n - low_n
    rsv = pd.Series(
        np.where(denom == 0, np.nan, (close - low_n) / denom * 100),
        index=close.index,
    )
    k = rsv.ewm(alpha=1 / m1, adjust=False).mean()
    d = k.ewm(alpha=1 / m2, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def wr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
    period: int | None = None,
) -> pd.Series:
    """
    威廉指标

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小 (别名 period)
        period: 窗口大小 (同 window, 为兼容 TA-Lib 命名提供)

    Returns:
        WR序列 (-100 to 0)
    """
    if period is not None:
        window = period
    high_n = high.rolling(window=window).max()
    low_n = low.rolling(window=window).min()
    denom = high_n - low_n
    with np.errstate(divide="ignore", invalid="ignore"):
        wr_value = np.where(denom == 0, np.nan, (high_n - close) / denom * -100)
    return pd.Series(wr_value, index=close.index)


def cci(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """
    顺势指标

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小

    Returns:
        CCI序列
    """
    tp = (high + low + close) / 3
    ma_tp = tp.rolling(window=window).mean()
    tp_vals = np.asarray(tp, dtype=np.float64)
    if _NUMBA_AVAILABLE:
        md_vals = _rolling_mad(tp_vals, window)
        md = pd.Series(md_vals, index=tp.index)
    else:
        md = tp.rolling(window=window).apply(
            lambda x: np.abs(x - x.mean()).mean(), raw=True
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        return (tp - ma_tp) / (0.015 * md.replace(0, np.nan))


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """
    平均真实波幅 (Wilder平滑法)

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小

    Returns:
        ATR序列
    """
    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    alpha = 1.0 / window
    tr_mod = tr.copy()
    tr_mod.iloc[: window - 1] = np.nan
    if len(tr) > window:
        tr_mod.iloc[window - 1] = tr.iloc[:window].mean()
    atr_val = tr_mod.ewm(alpha=alpha, adjust=False, min_periods=1).mean()
    atr_val.iloc[: window - 1] = np.nan
    return atr_val


def volatility(
    close: pd.Series,
    window: int = 20,
    annualize: bool = True,
    clip: float | None = None,
) -> pd.Series:
    """
    历史波动率

    Args:
        close: 收盘价序列
        window: 窗口大小
        annualize: 是否年化
        clip: 日收益率裁剪上限, None=不裁剪

    Returns:
        波动率序列
    """
    close = close.replace([np.inf, -np.inf], np.nan)
    returns = close.pct_change(fill_method=None)
    if clip is not None:
        returns = returns.clip(-clip, clip)
    vol = returns.rolling(window=window).std()
    if annualize:
        vol = vol * np.sqrt(252)
    return vol


def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """
    能量潮指标

    Args:
        close: 收盘价序列
        volume: 成交量序列

    Returns:
        OBV序列
    """
    if close.isna().all() or volume.isna().all():
        return pd.Series(np.nan, index=close.index)
    if (volume < 0).any():
        msg = "obv: volume contains negative values"
        raise ValueError(msg)
    direction = np.sign(close.diff())
    direction.iloc[0] = 0 if pd.notna(close.iloc[0]) else np.nan
    return (volume * direction).cumsum()


def vwma(close: pd.Series, volume: pd.Series, window: int = 20) -> pd.Series:
    """
    成交量加权移动平均

    Args:
        close: 收盘价序列
        volume: 成交量序列
        window: 窗口大小

    Returns:
        VWMA序列
    """
    pv = close * volume
    pv_sum = pv.rolling(window=window).sum()
    vol_sum = volume.rolling(window=window).sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        vwma_value = np.where(vol_sum == 0, np.nan, pv_sum / vol_sum)
    return pd.Series(vwma_value, index=close.index)


def mfi(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    资金流量指标

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        volume: 成交量序列
        window: 窗口大小

    Returns:
        MFI序列 (0-100)
    """
    if (
        high.isna().all()
        or low.isna().all()
        or close.isna().all()
        or volume.isna().all()
    ):
        return pd.Series(np.nan, index=close.index)

    tp = (high + low + close) / 3
    mf = tp * volume

    tp_prev = tp.shift(1)
    direction_unknown = tp.isna() | tp_prev.isna()
    positive_mf = (
        mf.where((tp > tp_prev) & ~direction_unknown, 0).rolling(window=window).sum()
    )
    negative_mf = (
        mf.where((tp < tp_prev) & ~direction_unknown, 0).rolling(window=window).sum()
    )

    ratio = np.where(
        negative_mf == 0,
        np.where(positive_mf == 0, np.nan, np.inf),
        positive_mf / negative_mf,
    )
    mfi_value = 100 - (100 / (1 + ratio))
    return pd.Series(mfi_value, index=close.index)


def cross_up(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """
    上穿信号

    Args:
        series1: 序列1
        series2: 序列2

    Returns:
        布尔序列，True表示上穿
    """
    return ((series1 > series2) & (series1.shift(1) <= series2.shift(1))).fillna(False)


def cross_down(series1: pd.Series, series2: pd.Series) -> pd.Series:
    """
    下穿信号

    Args:
        series1: 序列1
        series2: 序列2

    Returns:
        布尔序列，True表示下穿
    """
    return ((series1 < series2) & (series1.shift(1) >= series2.shift(1))).fillna(False)


def highest(series: pd.Series, window: int) -> pd.Series:
    """
    滚动最高值

    Args:
        series: 数据序列
        window: 窗口大小

    Returns:
        滚动最高值
    """
    if window < 1:
        raise ValueError(f"highest: window must be >= 1, got {window}")
    return series.rolling(window=window).max()


def lowest(series: pd.Series, window: int) -> pd.Series:
    """
    滚动最低值

    Args:
        series: 数据序列
        window: 窗口大小

    Returns:
        滚动最低值
    """
    if window < 1:
        raise ValueError(f"lowest: window must be >= 1, got {window}")
    return series.rolling(window=window).min()


def hhv(high: pd.Series, window: int) -> pd.Series:
    """Highest High Value - 滚动最高价"""
    return highest(high, window)


def llv(low: pd.Series, window: int) -> pd.Series:
    """Lowest Low Value - 滚动最低价"""
    return lowest(low, window)


def bias(close: pd.Series, window: int) -> pd.Series:
    """
    乖离率

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        BIAS序列
    """
    ma_window = ma(close, window)
    return (close - ma_window) / ma_window.replace(0, np.nan) * 100


def roc(close: pd.Series, window: int = 12) -> pd.Series:
    """
    变动率指标

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        ROC序列
    """
    close_shifted = close.shift(window)
    with np.errstate(divide="ignore", invalid="ignore"):
        roc_value = np.where(
            (close_shifted == 0) | np.isinf(close_shifted) | np.isinf(close),
            np.nan,
            (close - close_shifted) / close_shifted * 100,
        )
    return pd.Series(roc_value, index=close.index)


def momentum(close: pd.Series, window: int = 10) -> pd.Series:
    """
    动量指标

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        动量序列
    """
    return close - close.shift(window)


def adx(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """
    平均趋向指标

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小

    Returns:
        (ADX, +DI, -DI)
    """
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0)

    tr_val = atr(high, low, close, 1) * 1  # TR = ATR with window=1

    # Wilder smoothing: ewm(alpha=1/window) is equivalent to Wilder's moving average
    smoothed_tr = tr_val.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_plus_dm = plus_dm.ewm(alpha=1 / window, adjust=False).mean()
    smoothed_minus_dm = minus_dm.ewm(alpha=1 / window, adjust=False).mean()

    plus_di_arr = np.where(smoothed_tr == 0, 0.0, 100 * smoothed_plus_dm / smoothed_tr)
    minus_di_arr = np.where(
        smoothed_tr == 0, 0.0, 100 * smoothed_minus_dm / smoothed_tr
    )

    plus_di = pd.Series(plus_di_arr, index=smoothed_tr.index)
    minus_di = pd.Series(minus_di_arr, index=smoothed_tr.index)

    di_sum = plus_di + minus_di
    with np.errstate(invalid="ignore", divide="ignore"):
        dx_raw = 100 * abs(plus_di - minus_di) / di_sum
    dx = dx_raw.where(di_sum != 0, 0.0)
    adx_val = ma(dx, window)
    adx_val.iloc[:window] = np.nan

    return adx_val, plus_di, minus_di


def dmi(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> tuple[pd.Series, pd.Series]:
    """
    动向指标（简化版，只返回+DI和-DI）

    Returns:
        (+DI, -DI)
    """
    _, plus_di, minus_di = adx(high, low, close, window)
    return plus_di, minus_di


def vol_ratio(volume: pd.Series, window: int = 5) -> pd.Series:
    """
    量比: 当前成交量 / N日均量

    Args:
        volume: 成交量序列
        window: 均量窗口

    Returns:
        量比序列
    """
    vol_ma = ma(volume, window)
    return (volume / vol_ma.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def vol_ratio_cross(volume: pd.Series, short: int = 5, long: int = 20) -> pd.Series:
    """
    量比交叉: 短期均量 / 长期均量

    Args:
        volume: 成交量序列
        short: 短期窗口
        long: 长期窗口

    Returns:
        量比交叉序列
    """
    ma_short = ma(volume, short)
    ma_long = ma(volume, long)
    return (ma_short / ma_long.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def parkinson_volatility(
    high: pd.Series, low: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """
    Parkinson波动率（基于高低价的高效波动率估计）

    Args:
        high: 最高价序列
        low: 最低价序列
        window: 窗口大小
        annualize: 是否年化

    Returns:
        Parkinson波动率序列
    """
    if (high < low).any():
        msg = "parkinson_volatility: high < low detected, invalid OHLC data"
        raise ValueError(msg)
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    result = np.sqrt(log_hl.rolling(window=window).mean() / (4 * np.log(2)))
    if annualize:
        result = result * np.sqrt(252)
    return result


def garman_klass_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
    """
    Garman-Klass波动率（基于OHLC的高效波动率估计）

    Args:
        open_: 开盘价序列
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小
        annualize: 是否年化

    Returns:
        Garman-Klass波动率序列
    """
    if (high < low).any():
        msg = "garman_klass_volatility: high < low detected, invalid OHLC data"
        raise ValueError(
            msg
        )
    hl_ratio = high / low.replace(0, np.nan)
    hl_ratio = hl_ratio.clip(lower=1e-10)
    co_ratio = close / open_.replace(0, np.nan)
    co_ratio = co_ratio.clip(lower=1e-10)
    log_hl = np.log(hl_ratio) ** 2
    log_co = np.log(co_ratio) ** 2
    gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
    gk_mean = gk.rolling(window=window).mean()
    gk_mean = np.maximum(gk_mean, 0)
    result = np.sqrt(gk_mean)
    if annualize:
        result = result * np.sqrt(252)
    return result


def rogers_satchell_volatility(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
    annualize: bool = True,
) -> pd.Series:
    """
    Rogers-Satchell波动率（漂移无关的波动率估计）

    Args:
        open_: 开盘价序列
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: 窗口大小
        annualize: 是否年化

    Returns:
        Rogers-Satchell波动率序列
    """
    if (high < low).any():
        msg = "rogers_satchell_volatility: high < low detected, invalid OHLC data"
        raise ValueError(
            msg
        )
    safe = 1e-12
    h_div_c = (high / close.replace(0, np.nan)).clip(lower=safe)
    h_div_o = (high / open_.replace(0, np.nan)).clip(lower=safe)
    l_div_c = (low / close.replace(0, np.nan)).clip(lower=safe)
    l_div_o = (low / open_.replace(0, np.nan)).clip(lower=safe)
    rs = np.log(h_div_c) * np.log(h_div_o) + np.log(l_div_c) * np.log(l_div_o)
    rs_mean = rs.rolling(window=window).mean()
    rs_mean = np.maximum(rs_mean, 0)
    result = np.sqrt(rs_mean)
    if annualize:
        result = result * np.sqrt(252)
    return result


def downside_risk(
    close: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """下行风险：滚动窗口内负收益的标准差（仅以收益率为负的部分计波动）。"""
    returns = close.pct_change(fill_method=None)
    neg = returns.clip(upper=0)
    out = neg.rolling(window, min_periods=1).std()
    if annualize:
        out = out * np.sqrt(252)
    return out


def var_95(close: pd.Series, window: int = 20) -> pd.Series:
    """
    95% VaR（在险价值），基于对数收益率

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        VaR序列（负值表示损失，正值表示收益）
    """
    returns = np.log(close / close.shift(1).replace(0, np.nan))
    returns = returns.replace([np.inf, -np.inf], np.nan)
    return returns.rolling(window=window, min_periods=window).quantile(0.05)


def efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    """
    趋势效率比率（1=完美单边趋势，0=纯震荡）

    Args:
        close: 收盘价序列
        window: 窗口大小

    Returns:
        效率比率序列
    """
    price_change = (close - close.shift(window)).abs()
    total_movement = close.diff().abs().rolling(window=window).sum()
    return price_change / (total_movement + 1e-12)


def cmf(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> pd.Series:
    """
    Chaikin Money Flow（资金流量指标）

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        volume: 成交量序列
        window: 窗口大小

    Returns:
        CMF序列
    """
    hl = high - low
    hl_safe = hl.replace(0, np.nan)
    mfm = ((close - low) - (high - close)) / hl_safe
    mfm = mfm.clip(-1.0, 1.0)
    mfv = mfm * volume
    vol_sum = volume.rolling(window=window).sum()
    vol_sum_safe = vol_sum.replace(0, np.nan)
    return mfv.rolling(window=window).sum() / vol_sum_safe


def sortino_ratio(
    close: pd.Series, window: int = 20, annualize: bool = True
) -> pd.Series:
    """
    滚动Sortino比率（使用下行标准差）

    Args:
        close: 收盘价序列
        window: 窗口大小
        annualize: 是否年化

    Returns:
        Sortino比率序列
    """
    if window < 2:
        raise ValueError(f"sortino_ratio: window must be >= 2, got {window}")
    returns = close.pct_change()
    mean_ret = returns.rolling(window=window, min_periods=window).mean()
    downside = returns.clip(upper=0)
    dd_sq_sum = (downside**2).rolling(window=window, min_periods=2).sum()
    neg_count = (returns < 0).rolling(window=window, min_periods=2).sum()
    dd = np.sqrt(dd_sq_sum / neg_count.replace(0, np.nan))
    dd = dd.replace(0, np.nan)
    ratio = mean_ret / dd
    fill_no_downside = pd.Series(
        np.where(mean_ret > 0, np.inf, 0.0), index=mean_ret.index, dtype=float
    )
    ratio = ratio.where(neg_count > 0, fill_no_downside)
    ratio = ratio.replace([np.inf, -np.inf], np.nan)
    if annualize:
        ratio = ratio * np.sqrt(252)
    return ratio


def atr_norm(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """
    ATR标准化（ATR / 收盘价）

    Args:
        high: 最高价序列
        low: 最低价序列
        close: 收盘价序列
        window: ATR窗口

    Returns:
        ATR标准化序列
    """
    atr_val = atr(high, low, close, window)
    return (
        (atr_val / close.replace(0, np.nan))
        .clip(lower=0, upper=1)
        .replace([np.inf, -np.inf], np.nan)
    )


def kama(close: pd.Series, window: int = 20) -> pd.Series:
    """
    Kaufman自适应移动平均线 (KAMA)

    Args:
        close: 收盘价序列
        window: 效率比率窗口

    Returns:
        KAMA序列
    """
    c = close.values.astype(float)
    n = len(c)
    if n < window:
        return pd.Series(np.nan, index=close.index)
    change = np.abs(c[window:] - c[: n - window])
    abs_diff = np.abs(np.diff(c, prepend=c[0]))
    volatility = np.cumsum(abs_diff)
    vol_diff = volatility[window:] - volatility[: n - window]
    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing
    kama_arr = np.full(n, np.nan)
    kama_arr[window - 1] = c[window - 1]
    for i in range(window, n):
        kama_arr[i] = kama_arr[i - 1] + smoothing_sq[i - window] * (
            c[i] - kama_arr[i - 1]
        )
    return pd.Series(kama_arr, index=close.index)


def parkinson_vol(high: pd.Series, low: pd.Series, window: int = 20) -> pd.Series:
    """Parkinson波动率估计"""
    if (high < low).any():
        msg = "parkinson_vol: high < low detected, invalid OHLC data"
        raise ValueError(msg)
    log_hl = np.log(high / low.replace(0, np.nan))
    return (
        np.sqrt(1 / (4 * np.log(2)))
        * log_hl.rolling(window, min_periods=1).std()
        * np.sqrt(252)
    )


def garman_klass_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Garman-Klass波动率估计"""
    if (high < low).any():
        msg = "garman_klass_vol: high < low detected, invalid OHLC data"
        raise ValueError(msg)
    log_hl = np.log(high / low.replace(0, np.nan))
    log_ho = np.log(high / open_.replace(0, np.nan))
    log_lo = np.log(low / open_.replace(0, np.nan))
    log_co = np.log(close / open_.replace(0, np.nan))
    gk = (
        0.5 * log_hl**2 - (2 * np.log(2) - 1) * log_co**2
    )  # Bug 11: log_hl 已平方, log_co 也已平方
    return np.sqrt(gk.rolling(window, min_periods=1).mean()) * np.sqrt(252)


def variance(close: pd.Series, window: int = 20, annualize: bool = True) -> pd.Series:
    """方差"""
    returns = close.pct_change(fill_method=None)
    var = returns.rolling(window, min_periods=1).var()
    return var * 252 if annualize else var


def skewness(close: pd.Series, window: int = 20) -> pd.Series:
    """偏度"""
    return close.pct_change(fill_method=None).rolling(window, min_periods=1).skew()


def kurtosis(close: pd.Series, window: int = 20) -> pd.Series:
    """峰度"""
    return close.pct_change(fill_method=None).rolling(window, min_periods=1).kurt()


def body_ratio(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """K线实体占比 = (close - open) / (high - low)"""
    return (close - open_) / (high - low).replace(0, np.nan)


def upper_shadow_ratio(
    high: pd.Series, low: pd.Series, open_: pd.Series, close: pd.Series
) -> pd.Series:
    """上影线占比"""
    body_high = pd.concat([open_, close], axis=1).max(axis=1)
    return (high - body_high) / (high - low).replace(0, np.nan)


def lower_shadow_ratio(
    low: pd.Series, high: pd.Series, open_: pd.Series, close: pd.Series
) -> pd.Series:
    """下影线占比"""
    body_low = pd.concat([open_, close], axis=1).min(axis=1)
    return (body_low - low) / (high - low).replace(0, np.nan)


def close_location_value(
    high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.Series:
    """收盘价在K线中的位置 (0-1)"""
    return (close - low) / (high - low).replace(0, np.nan)


def high_low_ratio(high: pd.Series, low: pd.Series) -> pd.Series:
    """高低价比"""
    return high / low.replace(0, np.nan)


def close_open_ratio(close: pd.Series, open_: pd.Series) -> pd.Series:
    """收开比"""
    return close / open_.replace(0, np.nan)


def ma_multi_align(
    close: pd.Series, windows: tuple[int, ...] = (5, 10, 20, 60)
) -> pd.Series:
    """均线多头排列得分：∑(ma_short > ma_long)，全部排列=1"""
    mas = {w: ma(close, w) for w in windows}
    align = pd.Series(1.0, index=close.index)
    for i in range(len(windows) - 1):
        w_short, w_long = windows[i], windows[i + 1]
        align *= (mas[w_short] > mas[w_long]).astype(float)
    return align


def force_index(close: pd.Series, volume: pd.Series) -> pd.Series:
    """力量指数: (close - close_prev) * volume"""
    if (volume < 0).any():
        msg = "force_index: volume contains negative values"
        raise ValueError(msg)
    if close.isna().all() or volume.isna().all():
        return pd.Series(np.nan, index=close.index)
    diff = close - close.shift(1)
    diff = diff.replace([np.inf, -np.inf], np.nan)
    return (diff * volume).fillna(0)


def cmf_20(
    high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series
) -> pd.Series:
    """Chaikin Money Flow (20日)"""
    mfm = ((close - low) - (high - close)) / (high - low).replace(0, np.nan)
    mfv = mfm * volume
    return (
        mfv.rolling(20, min_periods=1).sum() / volume.rolling(20, min_periods=1).sum()
    )


def percentile_rank(close: pd.Series, window: int = 20) -> pd.Series:
    """价格在窗口中的百分位排名"""

    def _pr(x):
        if len(x) < 2:
            return np.nan
        x_clean = x[~np.isnan(x)]
        if len(x_clean) < 2:
            return np.nan
        return (x_clean[:-1] <= x_clean[-1]).sum() / (len(x_clean) - 1) * 100

    return close.rolling(window, min_periods=1).apply(_pr, raw=True)


def distance_to_high(close: pd.Series, window: int = 20) -> pd.Series:
    """距离窗口最高点的距离: (high - close)/high"""
    rolling_high = close.rolling(window, min_periods=1).max()
    return (rolling_high - close) / rolling_high.replace(0, np.nan)


def distance_to_low(close: pd.Series, window: int = 20) -> pd.Series:
    """距离窗口最低点的距离: (close - low)/low"""
    rolling_low = close.rolling(window, min_periods=1).min()
    return (close - rolling_low) / rolling_low.replace(0, np.nan)


def breakout_strength(close: pd.Series, window: int = 20) -> pd.Series:
    """突破强度: close / highest(close[1:window-1])"""
    if window < 2:
        raise ValueError(f"breakout_strength: window must be >= 2, got {window}")
    rolling_high = close.shift(1).rolling(window - 1, min_periods=1).max()
    return close / rolling_high.replace(0, np.nan)


def max_drawdown(close: pd.Series, window: int = 20) -> pd.Series:
    """最大回撤"""
    rolling_max = close.rolling(window, min_periods=1).max()
    return (close - rolling_max) / rolling_max.replace(0, np.nan)


def volume_zscore(volume: pd.Series, window: int = 20) -> pd.Series:
    """成交量Z-Score"""
    mean = volume.rolling(window, min_periods=1).mean()
    std = volume.rolling(window, min_periods=1).std()
    return (volume - mean) / std.replace(0, np.nan)


def volume_ma_ratio(volume: pd.Series, window: int = 20) -> pd.Series:
    """成交量均线比 = volume / MA(volume)"""
    return volume / volume.rolling(window, min_periods=1).mean().replace(0, np.nan)


def log_return(close: pd.Series, window: int = 1) -> pd.Series:
    """对数收益率"""
    shifted = close.shift(window).replace(0, np.nan)
    ratio = close / shifted
    ratio = ratio.clip(lower=1e-10, upper=1e10)
    return np.log(ratio)


def price_change(close: pd.Series, window: int = 1) -> pd.Series:
    """价格变化率"""
    return close.pct_change(periods=window)


def reversal(close: pd.Series, window: int = 10) -> pd.Series:
    """反转因子: -(return[1:window].mean())"""
    returns = close.pct_change()
    return -returns.rolling(window, min_periods=1).mean()


def momentum_acceleration(close: pd.Series) -> pd.Series:
    """动量加速度: momentum(5) - momentum(20)"""
    mom5 = close - close.shift(5)
    mom20 = close - close.shift(20)
    return mom5 / close.replace(0, np.nan) - mom20 / close.replace(0, np.nan)


def price_momentum_strength(close: pd.Series, window: int = 20) -> pd.Series:
    """价格动量强度: (close - close.shift(w)) / close.shift(w)"""
    return (close - close.shift(window)) / close.shift(window).replace(0, np.nan)


def ema_cross(close: pd.Series, fast: int = 12, slow: int = 26) -> pd.Series:
    """EMA交叉 = EMA(fast) / EMA(slow)"""
    return ema(close, fast) / ema(close, slow).replace(0, np.nan)


def macd_cross(close: pd.Series) -> pd.Series:
    """MACD交叉比 = MACD_dif / MACD_dea"""
    dif, dea, _ = macd(close)
    return dif / dea.replace(0, np.nan)
