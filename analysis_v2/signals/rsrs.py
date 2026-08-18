"""
RSRS择时信号

Resistance Support Relative Strength (阻力支撑相对强度)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .base import SignalBase


def compute_rsrs_slope_single(
    high: pd.Series | np.ndarray,
    low: pd.Series | np.ndarray,
    min_bars: int = 5,
) -> tuple[float, float, float]:
    """Single-symbol RSRS regression (intercept, slope, r²).

    Uses the same demean OLS solver as :func:`compute_rsrs_slopes` so
    panel and per-symbol callers agree to numerical precision.

    Args:
        high: high-price series (length ≥ ``min_bars``).
        low: low-price series.
        min_bars: minimum non-NaN bars; below this → NaN tuple.

    Returns:
        ``(intercept, slope, r2)``. Zero-variance lows yield
        ``(mean(high), 0.0, 0.0)``. Insufficient bars yield
        ``(nan, nan, 0.0)``.
    """
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    mask = ~(np.isnan(h) | np.isnan(l))
    h = h[mask]
    l = l[mask]
    if len(h) < min_bars or len(l) < min_bars:
        return (float("nan"), float("nan"), 0.0)
    k = min(len(h), len(l))
    x = l[-k:]
    y = h[-k:]
    x_d = x - x.mean()
    y_d = y - y.mean()
    denom = float((x_d * x_d).sum())
    if denom == 0.0:
        return (float(y.mean()), 0.0, 0.0)
    slope = float((x_d * y_d).sum() / denom)
    intercept = float(y.mean() - slope * x.mean())
    y_pred = slope * x + intercept
    ss_res = float(((y - y_pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return (intercept, slope, r2)


def compute_rsrs_slopes(
    high: pd.DataFrame,
    low: pd.DataFrame,
    window: int,
    min_bars: int = 5,
) -> pd.Series:
    """Per-symbol RSRS slope (OLS of high on low) over the trailing window.

    Pure panel primitive shared by strategies and signal wrappers —
    do not re-implement the regression inline (see
    docs/refactor/strategy_reuse_execution_plan.md P2b).

    Args:
        high: date × symbol high-price panel.
        low: date × symbol low-price panel.
        window: number of trailing bars for the regression.
        min_bars: minimum non-NaN bars per symbol; below this → NaN.

    Returns:
        Series indexed by symbol with the OLS slope on the panel's last
        ``window`` bars. Zero-variance lows yield slope 0.0.
    """
    if high is None or low is None or high.empty or low.empty:
        return pd.Series(dtype=float)
    symbols = high.columns.intersection(low.columns)
    out: dict[str, float] = {}
    for sym in symbols:
        h_vals = high[sym].dropna().tail(window).values
        l_vals = low[sym].dropna().tail(window).values
        if len(h_vals) < min_bars or len(l_vals) < min_bars:
            out[sym] = float("nan")
            continue
        # Align lengths
        k = min(len(h_vals), len(l_vals))
        x = l_vals[-k:]
        y = h_vals[-k:]
        # OLS slope = (X'X)^-1 X'y with intercept absorbed via demean
        x_d = x - x.mean()
        y_d = y - y.mean()
        denom = float((x_d * x_d).sum())
        if denom == 0.0:
            out[sym] = 0.0
            continue
        slope = float((x_d * y_d).sum() / denom)
        out[sym] = slope
    return pd.Series(out, dtype=float)


class RSRSSignal(SignalBase):
    """
    RSRS择时信号

    通过线性回归计算阻力支撑相对强度，判断市场趋势

    原理：
    - 对N日最高价和最低价进行线性回归
    - 斜率β代表阻力支撑强度
    - β大表示支撑强于阻力（看涨）
    - β小表示阻力强于支撑（看跌）

    使用示例:
        signal = RSRSSignal(window=18, threshold=0.8)
        result = signal.detect("000001.SZ")
    """

    name = "rsrs"
    signal_type = "timing"
    description = "RSRS阻力支撑相对强度择时信号"

    def __init__(
        self,
        window: int = 18,
        upper_threshold: float = 0.7,
        lower_threshold: float = -0.7,
        right_slope_threshold: float = 0.4,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold
        self.right_slope_threshold = right_slope_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测RSRS信号"""
        need_count = self.window * 2 + 30
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]

        # 计算每日的β值
        betas = []
        rsquared = []

        for i in range(self.window, len(df)):
            high_window = high.iloc[i - self.window : i].values
            low_window = low.iloc[i - self.window : i].values

            if np.std(high_window) < 1e-10 or np.std(low_window) < 1e-10:
                betas.append(np.nan)
                rsquared.append(0.0)
                continue

            slope, _intercept, r_value, _p_value, _std_err = stats.linregress(
                low_window, high_window
            )

            betas.append(slope)
            rsquared.append(r_value**2)

        beta_series = pd.Series(betas, index=df.index[self.window :])
        r2_series = pd.Series(rsquared, index=df.index[self.window :])

        # 标准化β值
        beta_mean = beta_series.rolling(window=self.window).mean()
        beta_std = beta_series.rolling(window=self.window).std()
        z_score = (beta_series - beta_mean) / beta_std

        # 右偏修正（考虑R²）
        right_slope = z_score * (beta_series > 0) * r2_series

        signals = []

        for i in range(self.window * 2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            zi = i - self.window

            if zi < 0 or zi >= len(z_score):
                continue

            z = z_score.iloc[zi]
            right = right_slope.iloc[zi]

            if pd.isna(z) or pd.isna(right):
                continue

            # 看涨信号
            if z > self.upper_threshold:
                strength = min(z / 2, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "rsrs_buy",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "beta": beta_series.iloc[zi],
                            "z_score": z,
                            "r_squared": r2_series.iloc[zi],
                        },
                    }
                )

            # 看跌信号
            elif z < self.lower_threshold:
                strength = min(abs(z) / 2, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "rsrs_sell",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "beta": beta_series.iloc[zi],
                            "z_score": z,
                            "r_squared": r2_series.iloc[zi],
                        },
                    }
                )

        return pd.DataFrame(signals)


class RSRSIndexSignal(SignalBase):
    """
    RSRS指数择时信号

    使用指数数据而非个股数据，更适合判断大盘趋势

    使用示例:
        signal = RSRSIndexSignal(index_symbol="000300.SH")
        result = signal.detect("000300.SH")
    """

    name = "rsrs_index"
    signal_type = "timing"
    description = "RSRS指数择时信号"

    def __init__(
        self,
        window: int = 18,
        norm_window: int = 600,
        upper_threshold: float = 0.7,
        lower_threshold: float = -0.7,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.norm_window = norm_window
        self.upper_threshold = upper_threshold
        self.lower_threshold = lower_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测指数RSRS信号"""
        need_count = self.window * 2 + 30
        df = self.data_source.get_index_daily(symbol, end_date=end_date)

        if df.empty or len(df) < need_count:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        # 取最近的足够数据
        df = df.tail(need_count)

        needed = ["high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]

        # 计算β值序列 + R² (修正标准分需要 zscore × r²)
        betas = []
        rsquared = []
        for i in range(self.window, len(df)):
            high_window = high.iloc[i - self.window : i].values
            low_window = low.iloc[i - self.window : i].values

            slope, _intercept, r_value, _p_value, _std_err = stats.linregress(
                low_window, high_window
            )
            betas.append(slope)
            rsquared.append(r_value**2)

        beta_series = pd.Series(betas, index=df.index[self.window :])
        r2_series = pd.Series(rsquared, index=df.index[self.window :])

        # 修正标准分: zscore × r² 使用长窗口标准化
        # 验证结论: norm_window=600 (长窗口) 买入命中率53.6% vs window=18 的45.8%
        beta_mean = beta_series.rolling(
            window=min(self.norm_window, len(beta_series)), min_periods=self.window
        ).mean()
        beta_std = beta_series.rolling(
            window=min(self.norm_window, len(beta_series)), min_periods=self.window
        ).std()
        z_score = (beta_series - beta_mean) / beta_std
        rsrs_standard = z_score * r2_series

        signals = []
        for i in range(self.window, len(beta_series)):
            date = beta_series.index[i]
            z = z_score.iloc[i]
            rs = rsrs_standard.iloc[i]

            if pd.isna(rs):
                continue

            if rs > self.upper_threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "rsrs_index_buy",
                        "direction": "buy",
                        "strength": min(rs / 2, 1.0),
                        "metadata": {
                            "z_score": z,
                            "beta": beta_series.iloc[i],
                            "rsrs_standard": rs,
                            "r_squared": r2_series.iloc[i],
                        },
                    }
                )
            elif rs < self.lower_threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "rsrs_index_sell",
                        "direction": "sell",
                        "strength": min(abs(rs) / 2, 1.0),
                        "metadata": {
                            "z_score": z,
                            "beta": beta_series.iloc[i],
                            "rsrs_standard": rs,
                            "r_squared": r2_series.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


# Backward compatibility aliases (will be removed in a future version)
RSSRSSignal = RSRSSignal
RSSRSIndexSignal = RSRSIndexSignal
