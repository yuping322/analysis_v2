"""
筹码分布因子 — 基于 N 日累计成交量分布的 4 个因子

参考: QuantsPlaybook/B-因子构建类/筹码因子 (cyq.py + distribution_of_chips.py)

因子:
    - chip_asr     ASR    活跃筹码比 — 当前价位 ±10% 区间筹码占比
    - chip_cyqk_c  CYQK_C 获利比例 — 当前价格以下筹码占比
    - chip_ckdw    CKDW   成本重心 — (P50 - P_min) / (P_max - P_min)
    - chip_prp     PRP    价格相对位置 — close / P50 - 1

核心算法 (N=80 日滚动窗口):
    1. 每日价格→成交量 PDF (三角分布, 峰值在 close, 区间 [low, high])
    2. 按换手率衰减累加 N 日 PDF (类 EWMA)
    3. 从累积分布计算 4 个因子
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except ImportError:

    def njit(func=None, **_kwargs):
        if func is None:
            return lambda f: f
        return func

    _NUMBA_AVAILABLE = False


DEFAULT_WINDOW = 80
DEFAULT_STEP = 0.01
DEFAULT_A = 1.0
ASR_LOWER = 0.9
ASR_UPPER = 1.1
CKDW_WINSOR_SCALE = 3


def _triang_pdf(x, c, loc, scale):
    """Vectorized NumPy triangular PDF (100x faster than Python loop without numba)."""
    if (c > 1.0 or c < 0.0) or scale <= 0.0:
        return np.zeros_like(x, dtype=float)
    peak = loc + scale * c
    upper = loc + scale
    sq_scale = scale * scale
    pdf = np.zeros_like(x, dtype=float)
    left = (x >= loc) & (x <= peak)
    right = (x > peak) & (x <= upper)
    if c > 0.0:
        pdf[left] = 2.0 * (x[left] - loc) / (c * sq_scale)
    if c < 1.0:
        pdf[right] = 2.0 * (upper - x[right]) / (sq_scale * (1.0 - c))
    return pdf


def _calc_triang_pdf(close, high, low, vol, min_p, max_p, step):
    x = np.arange(min_p, max_p + step, step)
    if high == low:
        c = 0.5
    else:
        c = (close - low) / (high - low)
        c = max(0.0, min(1.0, c))
    scale = high - low
    try:
        pdf = _triang_pdf(x, c, loc=low, scale=scale)
    except ZeroDivisionError:
        return np.zeros_like(x)
    total = np.sum(pdf)
    if total <= 0.0 or np.isnan(total):
        return np.zeros_like(x)
    return pdf / total * vol


@njit
def _calc_cumpdf(curpdf, turnover, a=1.0):
    decay = turnover * a
    diff = 1.0 - decay
    mul = (curpdf.T * decay).T
    size = len(turnover)
    cumpdf = np.empty(0)
    for i in range(size):
        if i == 0:
            cumpdf = curpdf[i] * decay[i]
        else:
            cumpdf = cumpdf * diff[i] + mul[i]
    return cumpdf


def _winner_ratio(cumpdf, prices, p_threshold):
    total = cumpdf.sum()
    if total <= 0.0 or np.isnan(total):
        return np.nan
    acc = cumpdf / total
    mask = prices <= p_threshold
    if not mask.any():
        return 0.0
    return float(acc[mask].sum())


def _cost_quantile(cumpdf, prices, q):
    if q < 0.0 or q > 1.0:
        return np.nan
    total = cumpdf.sum()
    if total <= 0.0 or np.isnan(total):
        return np.nan
    acc = (cumpdf / total).cumsum()
    idx = np.where(acc < q)[0]
    if len(idx) == 0:
        return float(prices[0]) if len(prices) else np.nan
    return float(prices[idx[-1]])


def _winsorize(cumpdf, prices, scale=3):
    if len(cumpdf) == 0:
        return np.nan, np.nan
    std = cumpdf.std()
    mean = cumpdf.mean()
    if np.isnan(std) or std == 0:
        clipped = cumpdf
    else:
        clipped = np.clip(cumpdf, mean - scale * std, mean + scale * std)
    return float(prices[int(np.argmax(clipped))]), float(
        prices[int(np.argmin(clipped))]
    )


def _compute_chip_panel(
    close,
    high,
    low,
    volume,
    turnover,
    window=DEFAULT_WINDOW,
    step=DEFAULT_STEP,
    a=DEFAULT_A,
):
    n = len(close)
    asr = np.full(n, np.nan, dtype=float)
    cyqk_c = np.full(n, np.nan, dtype=float)
    ckdw = np.full(n, np.nan, dtype=float)
    prp = np.full(n, np.nan, dtype=float)
    if n < 2:
        return {"asr": asr, "cyqk_c": cyqk_c, "ckdw": ckdw, "prp": prp}
    for t in range(window - 1, n):
        start = t - window + 1
        end = t + 1
        c_arr = close[start:end]
        h_arr = high[start:end]
        l_arr = low[start:end]
        v_arr = volume[start:end]
        t_arr = turnover[start:end]
        if np.all(np.isnan(c_arr)) or np.all(np.isnan(v_arr)):
            continue
        min_p = float(np.nanmin(l_arr))
        max_p = float(np.nanmax(h_arr))
        if not np.isfinite(min_p) or not np.isfinite(max_p) or max_p <= min_p:
            max_p = min_p + step
        xs = np.linspace(min_p, max_p, 60)
        # Vectorized 2D triangular PDF across all `window` days simultaneously
        c_col = c_arr[:, None]
        h_col = h_arr[:, None]
        l_col = l_arr[:, None]
        v_col = np.where(np.isfinite(v_arr) & (v_arr > 0), v_arr, 0.0)[:, None]
        scale = np.maximum(h_col - l_col, 1e-8)
        c_rel = np.clip((c_col - l_col) / scale, 0.01, 0.99)
        peak = l_col + scale * c_rel
        x_row = xs[None, :]
        left = (x_row >= l_col) & (x_row <= peak)
        right = (x_row > peak) & (x_row <= h_col)
        sq = scale * scale
        pdf = np.zeros((window, 60), dtype=float)
        pdf = np.where(left, 2.0 * (x_row - l_col) / (c_rel * sq), pdf)
        pdf = np.where(right, 2.0 * (h_col - x_row) / ((1.0 - c_rel) * sq), pdf)
        pdf = np.where(np.isfinite(pdf) & (pdf > 0), pdf, 0.0)
        row_sum = pdf.sum(axis=1, keepdims=True)
        curpdf = np.where(row_sum > 0, pdf / np.maximum(row_sum, 1e-12) * v_col, 0.0)
        # Vectorized reverse turnover decay weights (equivalent to _calc_cumpdf)
        tr_d = np.clip(np.nan_to_num(t_arr.astype(float), nan=0.0) * a, 0.0, 1.0)
        if np.nanmax(tr_d) > 1.0:
            tr_d = np.clip(tr_d / 100.0, 0.0, 1.0)
        rev_prod = np.ones(window, dtype=float)
        rev_prod[:-1] = np.cumprod((1.0 - tr_d)[:0:-1])[::-1]
        w_day = tr_d * rev_prod
        cum_v = w_day @ curpdf
        if cum_v.sum() <= 0.0 or np.isnan(cum_v.sum()):
            continue
        close_t = float(c_arr[window - 1])
        if not np.isfinite(close_t) or close_t <= 0.0:
            continue
        asr[t] = _winner_ratio(cum_v, xs, ASR_UPPER * close_t) - _winner_ratio(
            cum_v, xs, ASR_LOWER * close_t
        )
        cyqk_c[t] = _winner_ratio(cum_v, xs, close_t)
        p50 = _cost_quantile(cum_v, xs, 0.5)
        p_max, p_min = _winsorize(cum_v, xs, scale=CKDW_WINSOR_SCALE)
        if (
            np.isfinite(p50)
            and np.isfinite(p_max)
            and np.isfinite(p_min)
            and p_max != p_min
        ):
            ckdw[t] = (p50 - p_min) / (p_max - p_min)
        if np.isfinite(p50) and p50 > 0.0:
            prp[t] = close_t / p50 - 1.0
    return {"asr": asr, "cyqk_c": cyqk_c, "ckdw": ckdw, "prp": prp}


def _load_ohlcv_turnover(symbol, end_date=None, count=None, data_source=None):
    if data_source is None:
        return pd.DataFrame()
    fetch_count = max((count or 250) + WARMUP_MARGIN + DEFAULT_WINDOW, 250)
    df = data_source.get_stock_daily(
        symbol, end_date=end_date, count=fetch_count, adjust="qfq"
    )
    if df is None or df.empty:
        return pd.DataFrame()
    required = ["close", "high", "low", "volume", "turnover_rate"]
    rename = {"turnover": "turnover_rate", "vol": "volume"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    missing = [c for c in required if c not in df.columns]
    if missing:
        logger.warning("chip_distribution: %s missing columns %s", symbol, missing)
        return pd.DataFrame()
    return df[list(required)].dropna(how="all").sort_index()


class _ChipFactorBase(FactorBase):
    category = "chip"
    min_history = DEFAULT_WINDOW
    error_policy = "tolerant"
    _out_key = ""

    def compute(self, symbol, end_date=None, **kwargs):
        count = kwargs.get("count")
        df = _load_ohlcv_turnover(
            symbol, end_date=end_date, count=count, data_source=self.data_source
        )
        if df.empty:
            return pd.Series(dtype=float)
        panel = _compute_chip_panel(
            df["close"].to_numpy(dtype=float),
            df["high"].to_numpy(dtype=float),
            df["low"].to_numpy(dtype=float),
            df["volume"].to_numpy(dtype=float),
            df["turnover_rate"].to_numpy(dtype=float),
        )
        return _trim_result(
            pd.Series(panel[self._out_key], index=df.index, name=self.name), count
        )

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        daily = getattr(ctx, "daily", None)
        count = kwargs.get("count")

        if daily is not None and not daily.empty:
            required = {"close", "high", "low", "volume", "turnover_rate"}
            if required <= set(daily.columns):
                return self._batch_from_panel(daily, symbols, start_date, count)

        logger.debug("chip_distribution %s: fallback to per-symbol compute", self.name)
        results = {}
        for sym in symbols:
            try:
                results[sym] = self.compute(sym, end_date=end_date, **kwargs)
            except Exception:
                results[sym] = pd.Series(dtype=float)
        if not results:
            return pd.DataFrame()
        df = pd.concat(results, axis=1)
        if start_date and not df.empty:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        if count and not df.empty:
            df = df.tail(int(count))
        return df

    def _batch_from_panel(self, daily, symbols, start_date, count):
        from concurrent.futures import ThreadPoolExecutor

        cache_key = (id(daily), len(daily), str(daily["date"].max()) if "date" in daily.columns else "", len(symbols))
        if not hasattr(_ChipFactorBase, "_panel_cache"):
            _ChipFactorBase._panel_cache = {}
        cached = _ChipFactorBase._panel_cache.get(cache_key)
        if cached is None:
            sym_set = set(symbols)
            grouped = {s: g.sort_values("date") for s, g in daily.groupby("symbol", sort=False) if s in sym_set}
            tr_col = "turnover_rate" if "turnover_rate" in daily.columns else ("turnover" if "turnover" in daily.columns else "turn")

            def _worker(sym):
                sub = grouped.get(sym)
                if sub is None or sub.empty:
                    return sym, None, None
                panel = _compute_chip_panel(
                    sub["close"].to_numpy(dtype=float),
                    sub["high"].to_numpy(dtype=float),
                    sub["low"].to_numpy(dtype=float),
                    sub["volume"].to_numpy(dtype=float),
                    sub[tr_col].to_numpy(dtype=float),
                )
                return sym, pd.to_datetime(sub["date"]), panel

            all_out = {"asr": {}, "cyqk_c": {}, "ckdw": {}, "prp": {}}
            with ThreadPoolExecutor(max_workers=8) as ex:
                for sym, dates, panel in ex.map(_worker, symbols):
                    if panel is None:
                        continue
                    for k in all_out:
                        all_out[k][sym] = pd.Series(panel[k], index=dates)
            cached = {k: (pd.concat(v, axis=1) if v else pd.DataFrame()) for k, v in all_out.items()}
            if len(_ChipFactorBase._panel_cache) >= 2:
                _ChipFactorBase._panel_cache.clear()
            _ChipFactorBase._panel_cache[cache_key] = cached

        df = cached.get(self._out_key, pd.DataFrame())
        if start_date and not df.empty:
            df = df.loc[df.index >= pd.Timestamp(start_date)]
        if count and not df.empty:
            df = df.tail(int(count))
        return df


@FactorRegistry.register("chip_asr", aliases=["ASR"])
class ChipASRFactor(_ChipFactorBase):
    name = "chip_asr"
    _out_key = "asr"
    description = "活跃筹码比 — ±10%价格区间内筹码占比"


@FactorRegistry.register("chip_cyqk_c", aliases=["CYQK_C"])
class ChipProfitRatioFactor(_ChipFactorBase):
    name = "chip_cyqk_c"
    _out_key = "cyqk_c"
    description = "获利比例 — 当前价格以下筹码占比"


@FactorRegistry.register("chip_ckdw", aliases=["CKDW"])
class ChipCostCenterFactor(_ChipFactorBase):
    name = "chip_ckdw"
    _out_key = "ckdw"
    description = "成本重心 — (P50-P_min)/(P_max-P_min)"


@FactorRegistry.register("chip_prp", aliases=["PRP"])
class ChipPricePositionFactor(_ChipFactorBase):
    name = "chip_prp"
    _out_key = "prp"
    description = "价格相对位置 — close/P50 - 1"


def compute_chip_panels(
    close=None,
    high=None,
    low=None,
    volume=None,
    turnover=None,
    daily=None,
    symbols=None,
    window=DEFAULT_WINDOW,
    step=DEFAULT_STEP,
    a=DEFAULT_A,
    **_kwargs,
):
    panels = {"chip_asr": {}, "chip_cyqk_c": {}, "chip_ckdw": {}, "chip_prp": {}}

    if daily is not None and not daily.empty and "symbol" in daily.columns:
        iter_sym = symbols or sorted(daily["symbol"].unique())
        for sym in iter_sym:
            sub = daily[daily["symbol"] == sym].sort_values("date")
            if sub.empty:
                continue
            p = _compute_chip_panel(
                sub["close"].to_numpy(float),
                sub["high"].to_numpy(float),
                sub["low"].to_numpy(float),
                sub["volume"].to_numpy(float),
                sub["turnover_rate"].to_numpy(float),
                window=window,
                step=step,
                a=a,
            )
            idx = pd.to_datetime(sub["date"])
            for k, arr in p.items():
                panels[f"chip_{k}"][sym] = pd.Series(arr, index=idx)
    elif isinstance(close, pd.DataFrame) and not close.empty:
        iter_sym = symbols or list(close.columns)
        for sym in iter_sym:
            if sym not in close.columns:
                continue
            c = close[sym].dropna()
            if len(c) < window:
                continue
            h = high[sym].reindex(c.index) if high is not None else None
            low_ = low[sym].reindex(c.index) if low is not None else None
            v = (
                volume[sym].reindex(c.index)
                if volume is not None
                else pd.Series(0.0, index=c.index)
            )
            t = (
                turnover[sym].reindex(c.index)
                if turnover is not None
                else pd.Series(0.0, index=c.index)
            )
            p = _compute_chip_panel(
                c.to_numpy(float),
                h.to_numpy(float) if h is not None else c.to_numpy(float),
                low_.to_numpy(float) if low_ is not None else c.to_numpy(float),
                v.to_numpy(float),
                t.to_numpy(float),
                window=window,
                step=step,
                a=a,
            )
            for k, arr in p.items():
                panels[f"chip_{k}"][sym] = pd.Series(arr, index=c.index)

    return {
        name: pd.concat(sym_dict, axis=1)
        for name, sym_dict in panels.items()
        if sym_dict
    }


class ChipBatch:
    _compute_panels = staticmethod(compute_chip_panels)


# =============================================================================
# Chip VWAP / Cost Depth factors (QuantGPT research, B+1 practical alternative)
# =============================================================================
# OOS results (2026-01~2026-06, up to 500 stocks):
#   chip_cost_depth    5d IC=-0.060  10d IC=-0.091   (negative signal)
#   chip_vwap_gap_20d  5d IC=+0.071   (N=6 only)


@FactorRegistry.register("chip_cost_depth", aliases=["CHIP_COST_DEPTH"])
class ChipCostDepthFactor(FactorBase):
    """VWAP cost position within 20-day price range. OOS 5d IC=-0.060."""

    name = "chip_cost_depth"
    category = "chip"
    description = "VWAP成本深度（VWAP在20日区间位置）"
    min_history = 60

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.context import DataSourceContext

        df = DataSourceContext.get_data_source().get_stock_daily(
            symbol, end_date=end_date, count=kwargs.get("count", 252)
        )
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        vwap = df["vwap"].astype(float) if "vwap" in df.columns else close
        c_min = close.rolling(20, min_periods=10).min()
        c_max = close.rolling(20, min_periods=10).max()
        return (vwap - c_min) / (c_max - c_min).replace(0, np.nan)


@FactorRegistry.register("chip_vwap_gap_20d", aliases=["CHIP_VWAP_GAP_20D"])
class ChipVwapGap20dFactor(FactorBase):
    """Price-VWAP gap 20d. Negated: high gap = overbought = sell."""

    name = "chip_vwap_gap_20d"
    category = "chip"
    description = "VWAP偏离20日（负向，偏离越大=超买）"
    min_history = 60

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.context import DataSourceContext

        df = DataSourceContext.get_data_source().get_stock_daily(
            symbol, end_date=end_date, count=kwargs.get("count", 252)
        )
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        vwap = df["vwap"].astype(float) if "vwap" in df.columns else close
        vwap_sma = vwap.rolling(20, min_periods=5).mean()
        gap = (close - vwap_sma) / vwap_sma.replace(0, np.nan)
        return -gap


@FactorRegistry.register("chip_vwap_gap_60d", aliases=["CHIP_VWAP_GAP_60D"])
class ChipVwapGap60dFactor(FactorBase):
    """Price-VWAP gap 60d. Longer-horizon mean reversion."""

    name = "chip_vwap_gap_60d"
    category = "chip"
    description = "VWAP偏离60日（负向，偏离越大=超买）"
    min_history = 120

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.context import DataSourceContext

        df = DataSourceContext.get_data_source().get_stock_daily(
            symbol, end_date=end_date, count=kwargs.get("count", 252)
        )
        if df is None or df.empty or "close" not in df.columns:
            return pd.Series(dtype=float)
        close = df["close"].astype(float)
        vwap = df["vwap"].astype(float) if "vwap" in df.columns else close
        vwap_sma = vwap.rolling(60, min_periods=20).mean()
        gap = (close - vwap_sma) / vwap_sma.replace(0, np.nan)
        return -gap


@FactorRegistry.register("chip_turnover_z", aliases=["CHIP_TURNOVER_Z"])
class ChipTurnoverZFactor(FactorBase):
    """Turnover z-score: (turnover - sma20) / std20."""

    name = "chip_turnover_z"
    category = "chip"
    description = "换手率Z分数（20日滚动标准化）"
    min_history = 60

    def compute(self, symbol, end_date=None, **kwargs):
        from ..data.context import DataSourceContext

        df = DataSourceContext.get_data_source().get_stock_daily(
            symbol, end_date=end_date, count=kwargs.get("count", 252)
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)
        turnover = df["turnover"].astype(float) if "turnover" in df.columns else None
        if turnover is None:
            return pd.Series(dtype=float)
        t_sma = turnover.rolling(20, min_periods=10).mean()
        t_std = turnover.rolling(20, min_periods=10).std()
        return (turnover - t_sma) / t_std.replace(0, np.nan)
