"""PanelContext — 共享计算上下文：缓存面板数据和中间计算结果。

同一个 PanelContext 实例在多个因子的 compute_batch 之间共享：
- 数据（close, high, low, gl 等）只计算一次
- 中间量（ema(12), ma(5), macd() 等）第一次计算后缓存，后续直接复用

用法:
    ctx = PanelContext(daily, count=60, start_date="2024-01-01")

    # MA5 因子
    ma5 = ctx.ma(5)       # 第一次调用 → 计算 + 缓存
    # MAC5 因子
    mac5 = ctx.mac(5)     # 内部调用 ctx.ma(5) → 复用缓存

    # MACD 因子
    dif, dea, hist = ctx.macd()   # 内部 ema(12)+ema(26) → 计算+缓存
    # EMAC_12 因子
    emac12 = ctx.emac(12)         # 内部 ctx.ema(12) → 复用缓存
"""

# ruff: noqa: PLW0603

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.indicators.kernels.group_rolling import (
    pct_change as _rpct,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_argmax as _rargmax,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_argmin as _rargmin,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_ewm_alpha as _rewm,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_kurt as _rkurt,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_max as _rmax,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_mean as _rm,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_min as _rmin,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_skew as _rskew,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_slope as _rslope,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_std as _rstd,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_sum as _rsum,
)
from analysis_v2.indicators.kernels.group_rolling import (
    rolling_var as _rvar,
)
from analysis_v2.indicators.kernels.group_rolling import (
    shift as _rshift,
)

logger = logging.getLogger(__name__)


def _pd_factorize(symbols: np.ndarray) -> np.ndarray:
    return pd.factorize(symbols, sort=False)[0]


def get_group_labels(df: pd.DataFrame) -> np.ndarray:
    """从 DataFrame 的 symbol 列生成连续的整数组标签。"""
    return _pd_factorize(df["symbol"].to_numpy())


class PanelContext:
    """共享计算上下文。

    封装面板 DataFrame + 按 symbol 分组的 group labels，
    提供 lazy 属性访问数据列和 cached 计算中间量。

    Thread-safe: _lazy 方法使用锁保护缓存写入，避免多线程
    并发 compute_batch 时重复计算同一中间量。
    """

    def __init__(
        self,
        daily: pd.DataFrame | None = None,
        count: int | None = None,
        start_date: str | None = None,
        # ── 非 OHLCV 数据 ──
        include_financial: bool = False,
        include_valuation: bool = False,
        include_broadcast: bool = False,
        include_events: bool = False,
        include_industry: bool = False,
        include_analyst: bool = False,
        symbols: list[str] | None = None,
        start_dt: pd.Timestamp | None = None,
        end_dt: pd.Timestamp | None = None,
        data_source: Any | None = None,
    ):
        self.daily = daily
        self.count = count
        self.start_date = start_date
        self._cache: dict[str, Any] = {}
        self._cache_lock = threading.RLock()
        self._gl: np.ndarray | None = None
        self._close: np.ndarray | None = None
        self._high: np.ndarray | None = None
        self._low: np.ndarray | None = None
        self._open: np.ndarray | None = None
        self._volume: np.ndarray | None = None
        self._amount: np.ndarray | None = None
        self._turnover_rate: np.ndarray | None = None

        self._symbols = symbols
        self._start_dt = start_dt
        self._end_dt = end_dt
        self._data_source = data_source

        self._fin_cache: dict[str, np.ndarray] = {}
        self._val_cache: dict[str, np.ndarray] = {}
        self._bcast_cache: dict[str, np.ndarray] = {}
        self._evt_cache: dict[str, np.ndarray] = {}
        self._ind_cache: dict[str, np.ndarray] = {}
        self._analyst_cache: dict[str, np.ndarray] = {}

        self._fin_loaded = False
        self._val_loaded = False
        self._bcast_loaded = False
        self._evt_loaded = False
        self._ind_loaded = False
        self._analyst_loaded = False

        if include_financial and symbols is not None and data_source is not None:
            self._ensure_financial()
        if include_valuation and symbols is not None and data_source is not None:
            self._ensure_valuation()
        if include_broadcast and symbols is not None and data_source is not None:
            self._ensure_broadcast()
        if include_events and symbols is not None and data_source is not None:
            self._ensure_events()
        if include_industry and symbols is not None and data_source is not None:
            self._ensure_industry()
        if include_analyst and symbols is not None and data_source is not None:
            self._ensure_analyst()

    def _col_or_zeros(self, col: str, dtype=np.float32) -> np.ndarray:
        if self.daily is not None and col in self.daily.columns:
            return self.daily[col].to_numpy(dtype=dtype)
        logger.warning("Column '%s' not found in daily data, filling with zeros", col)
        n = len(self.daily) if self.daily is not None else 0
        return np.zeros(n, dtype=dtype)

    # ── 非 OHLCV 数据加载 ──

    def _ensure_financial(self) -> None:
        if self._fin_loaded:
            return
        with self._cache_lock:
            if self._fin_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_financial(
                    self._symbols, self._start_dt, self._end_dt, self._data_source
                )
            self._fin_loaded = True

    def _ensure_valuation(self) -> None:
        if self._val_loaded:
            return
        with self._cache_lock:
            if self._val_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_valuation(
                    self._symbols, self._start_dt, self._end_dt, self._data_source
                )
            self._val_loaded = True

    def _ensure_broadcast(self) -> None:
        if self._bcast_loaded:
            return
        with self._cache_lock:
            if self._bcast_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_broadcast(
                    self._symbols, self._start_dt, self._end_dt, self._data_source
                )
            self._bcast_loaded = True

    def _ensure_events(self) -> None:
        if self._evt_loaded:
            return
        with self._cache_lock:
            if self._evt_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_events(
                    self._symbols, self._start_dt, self._end_dt, self._data_source
                )
            self._evt_loaded = True

    def _ensure_industry(self) -> None:
        if self._ind_loaded:
            return
        with self._cache_lock:
            if self._ind_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_industry(self._symbols, self._data_source)
            self._ind_loaded = True

    def _ensure_analyst(self) -> None:
        if self._analyst_loaded:
            return
        with self._cache_lock:
            if self._analyst_loaded:
                return
            if self._symbols is not None and self._data_source is not None:
                self._load_analyst(
                    self._symbols, self._start_dt, self._end_dt, self._data_source
                )
            self._analyst_loaded = True

    @property
    def report_months(self):
        self._ensure_financial()
        if "_report_months" in self.__dict__:
            return self._report_months
        n = len(self.daily) if self.daily is not None else 0
        return np.full(n, np.nan)

    # TTM(4 期)/YoY(shift 4 期)甚至链式的"TTM 再 shift 4 期"（如
    # total_profit_growth_rate）等财务因子，需要窗口起点（start_dt）之前
    # 额外若干个报告期的历史数据才能在窗口起点算出非 NaN 结果——
    # load_financial_columns 会把财务数据严格裁到 >= start_dt（见其内部
    # `combined.loc[combined.index >= start_dt]`），这个裁剪比
    # group_rolling_sum_n_periods/group_shift_n_periods 的回看窗口更早
    # 发生，会直接砍掉回看窗口需要的历史，即使 daily_ref（自身可能覆盖
    # 更早日期）本身没有这个限制。已知最深回看链需要 8 个季度——留约
    # 13 个季度（1200 天）安全边际。2026-08-12 修复：compute()（不受这个
    # 窗口限制，直接读全量财报）跟 compute_batch() 因此在窗口起点附近的
    # 头几个报告期系统性不一致（真实回归：
    # tests/test_equivalence_financials_3.py 等文件里约 20 个 TTM/N 期
    # 回看类因子在窗口头 3~4 个季度全部 NaN，compute() 却有真实值）。
    _FINANCIAL_WARMUP_DAYS = 1200

    def _load_financial(self, symbols, start_dt, end_dt, data_source):
        if self.daily is None or self.daily.empty:
            self._fin_cache = {}
            return
        from ._data_loaders import load_financial_columns

        financial_start_dt = (
            start_dt - pd.Timedelta(days=self._FINANCIAL_WARMUP_DAYS)
            if start_dt is not None
            else None
        )
        result = load_financial_columns(
            symbols,
            financial_start_dt,
            end_dt,
            data_source,
            daily_ref=self.daily,
            period="quarterly",
            normalize_tables=True,
        )
        self._report_months = result.pop(
            "_report_month", np.full(len(self.daily), np.nan)
        )
        self._fin_cache = result

        # Add bare-name aliases for income_ / cf_ prefixed keys
        # so ctx.fin("net_profit") finds income_net_profit
        for key in list(self._fin_cache.keys()):
            if key.startswith("_"):
                continue
            for prefix in ("balance_", "income_", "cf_"):
                if key.startswith(prefix):
                    bare = key[len(prefix) :]
                    if bare not in self._fin_cache:
                        self._fin_cache[bare] = self._fin_cache[key]
                    break

    def _load_valuation(self, symbols, start_dt, end_dt, data_source):
        if self.daily is None or self.daily.empty:
            self._val_cache = {}
            return
        from ._data_loaders import load_valuation_columns

        self._val_cache = load_valuation_columns(
            symbols, start_dt, end_dt, data_source, daily_ref=self.daily
        )

    def _load_broadcast(self, symbols, start_dt, end_dt, data_source):
        if self.daily is None or self.daily.empty:
            self._bcast_cache = {}
            return
        from ._data_loaders import load_broadcast_columns

        self._bcast_cache = load_broadcast_columns(
            symbols,
            start_dt,
            end_dt,
            data_source,
            daily_ref=self.daily,
            include_macro=True,
            include_sentiment=True,
            include_news=True,
            include_index=True,
        )

    def _load_events(self, symbols, start_dt, end_dt, data_source):
        if self.daily is None or self.daily.empty:
            self._evt_cache = {}
            return
        from ._data_loaders import load_events_columns

        self._evt_cache = load_events_columns(
            symbols, start_dt, end_dt, data_source, daily_ref=self.daily
        )

    def _load_industry(self, symbols, data_source):
        if self.daily is None or self.daily.empty:
            self._ind_cache = {}
            return
        from ._data_loaders import load_industry_columns

        self._ind_cache = load_industry_columns(
            symbols, data_source, daily_ref=self.daily
        )

    def _load_analyst(self, symbols, start_dt, end_dt, data_source):
        if self.daily is None or self.daily.empty:
            self._analyst_cache = {}
            return
        from ._data_loaders import load_analyst_columns

        self._analyst_cache = load_analyst_columns(
            symbols, start_dt, end_dt, data_source, daily_ref=self.daily
        )

    # ── lazy 数据属性 ──

    @property
    def gl(self) -> np.ndarray:
        if self._gl is None:
            if "symbol" not in self.daily.columns:
                msg = "PanelContext.daily must contain 'symbol' column for group operations"
                raise ValueError(
                    msg
                )
            self._gl = _pd_factorize(self.daily["symbol"].to_numpy())
        return self._gl

    @property
    def close(self) -> np.ndarray:
        if self._close is None:
            self._close = self._col_or_zeros("close", dtype=np.float32)
        return self._close

    @property
    def high(self) -> np.ndarray:
        if self._high is None:
            self._high = self._col_or_zeros("high", dtype=np.float32)
        return self._high

    @property
    def low(self) -> np.ndarray:
        if self._low is None:
            self._low = self._col_or_zeros("low", dtype=np.float32)
        return self._low

    @property
    def open_(self) -> np.ndarray:
        if self._open is None:
            self._open = self._col_or_zeros("open", dtype=np.float32)
        return self._open

    @property
    def volume(self) -> np.ndarray:
        if self._volume is None:
            self._volume = self._col_or_zeros("volume", dtype=np.float32)
        return self._volume

    @property
    def amount(self) -> np.ndarray:
        if self._amount is None:
            col = next((c for c in ["amount"] if c in self.daily), None)
            self._amount = (
                self.daily[col].to_numpy(dtype=np.float32)
                if col
                else np.zeros(len(self.daily))
            )
        return self._amount

    @property
    def turnover_rate(self) -> np.ndarray:
        if self._turnover_rate is None:
            col = next((c for c in ["turnover_rate", "turn"] if c in self.daily), None)
            if col:
                self._turnover_rate = self.daily[col].to_numpy(dtype=np.float32)
            elif hasattr(self, "_val_cache") and "turnover_rate" in self._val_cache:
                self._turnover_rate = self._val_cache["turnover_rate"]
            else:
                logger.warning(
                    "turnover_rate not found in daily or valuation data, filling with NaN"
                )
                self._turnover_rate = np.full(len(self.daily), np.nan)
        return self._turnover_rate

    # ── 缓存中间量 ──

    def _lazy(self, key: str, fn, dtype=np.float32):
        if key not in self._cache:
            with self._cache_lock:
                if key not in self._cache:
                    result = fn()
                    # 自动转为 target dtype（全部 float32，含 OHLCV 基础列与派生量；golden 测试 rtol=1e-5 验证精度）
                    if isinstance(result, np.ndarray) and result.dtype != dtype:
                        result = result.astype(dtype, copy=False)
                    self._cache[key] = result
        return self._cache[key]

    def clear_derived(self):
        """Clear derived cache (keeps OHLCV base columns).
        Call after each sub-batch to bound cache growth.
        """
        with self._cache_lock:
            self._cache.clear()

    def clear_all(self):
        """Clear all caches, including base columns. For full release."""
        with self._cache_lock:
            self._cache.clear()
            self._close = None
            self._high = None
            self._low = None
            self._open = None
            self._volume = None
            self._report_months = None
            self.daily = None

    # ── 基础指标 ──

    def ma(self, window: int) -> np.ndarray:
        return self._lazy(
            f"ma_{window}",
            lambda: _rm(self.close, self.gl, window, 1).to_numpy(dtype=np.float32),
        )

    def ema(self, span: int) -> np.ndarray:
        return self._lazy(
            f"ema_{span}",
            lambda: _rewm(self.close, self.gl, 2.0 / (span + 1), 1).to_numpy(
                dtype=np.float32
            ),
        )

    def mac(self, window: int) -> np.ndarray:
        """MA(window) / close"""
        return self._lazy(
            f"mac_{window}",
            lambda: np.where(self.close != 0, self.ma(window) / self.close, np.nan),
        )

    def emac(self, span: int) -> np.ndarray:
        """EMA(span) / close"""
        return self._lazy(
            f"emac_{span}",
            lambda: np.where(self.close != 0, self.ema(span) / self.close, np.nan),
        )

    # ── 复合指标（多输出） ──

    def macd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD: (dif, dea, hist)"""

        def _compute():
            ema12 = self.ema(12)
            ema26 = self.ema(26)
            dif = ema12 - ema26
            dea = _rewm(dif, self.gl, 2.0 / 10, 1).to_numpy(dtype=np.float32)
            hist = 2.0 * (dif - dea)
            return dif, dea, hist

        return self._lazy("macd", _compute)

    def kdj(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """KDJ: (k, d, j)"""

        def _compute():
            n = 9
            hh = _rmax(self.high, self.gl, n, 1)
            ll = _rmin(self.low, self.gl, n, 1)
            rsv = np.where(hh == ll, 50.0, (self.close - ll) / (hh - ll) * 100.0)
            k = np.full_like(rsv, 50.0)
            d = np.full_like(rsv, 50.0)
            ng = int(self.gl.max()) + 1
            for g in range(ng):
                mask = self.gl == g
                idx = np.where(mask)[0]
                for pos, i in enumerate(idx):
                    if pos > 0:
                        k[i] = 2.0 / 3 * k[idx[pos - 1]] + 1.0 / 3 * rsv[i]
                        d[i] = 2.0 / 3 * d[idx[pos - 1]] + 1.0 / 3 * k[i]
            j = 3.0 * k - 2.0 * d
            return k, d, j

        return self._lazy("kdj", _compute)

    def rsi(self, window: int) -> np.ndarray:
        def _compute():
            ret = _rpct(self.close, self.gl, 1)
            gain = np.where(ret > 0, ret, 0.0)
            loss = np.where(ret < 0, -ret, 0.0)
            avg_gain = _rewm(gain, self.gl, 1.0 / window, 1)
            avg_loss = _rewm(loss, self.gl, 1.0 / window, 1)
            rs = np.where(
                avg_loss == 0, np.where(avg_gain == 0, 1.0, np.inf), avg_gain / avg_loss
            )
            return 100.0 - 100.0 / (1.0 + rs)

        return self._lazy(f"rsi_{window}", _compute)

    def true_range(self) -> np.ndarray:
        def _compute():
            prev_close = _rshift(self.close, self.gl, 1)
            hml = self.high - self.low
            hmc = np.abs(self.high - prev_close)
            lmc = np.abs(self.low - prev_close)
            return np.maximum(np.maximum(hml, hmc), lmc)

        return self._lazy("tr", _compute)

    # ── P1 优先级方法 ──

    def roc(self, periods: int) -> np.ndarray:
        """Rate of Change: pct_change(close, periods)"""
        return self._lazy(
            f"roc_{periods}",
            lambda: (
                _rpct(self.close, self.gl, periods).to_numpy(dtype=np.float32) * 100.0
            ),
        )

    def bias(self, window: int) -> np.ndarray:
        """BIAS 乖离率: (close - MA) / MA * 100"""
        return self._lazy(
            f"bias_{window}",
            lambda: np.where(
                ~np.isnan(self.ma(window)) & (self.ma(window) != 0),
                (self.close - self.ma(window)) / self.ma(window) * 100.0,
                np.nan,
            ),
        )

    def boll(
        self, window: int = 20, num_std: float = 2.0
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Bollinger Bands: (upper, mid, lower, width)"""

        def _compute():
            mid = self.ma(window)
            std = _rstd(self.close, self.gl, window, 2).to_numpy(dtype=np.float32)
            upper = mid + num_std * std
            lower = mid - num_std * std
            width = np.where(mid != 0, (upper - lower) / mid, np.nan)
            return upper, mid, lower, width

        return self._lazy(f"boll_{window}_{num_std}", _compute)

    def atr(self, window: int) -> np.ndarray:
        """Average True Range (Wilder's smoothing)"""
        return self._lazy(
            f"atr_{window}",
            lambda: _rewm(self.true_range(), self.gl, 1.0 / window, 1).to_numpy(
                dtype=np.float32
            ),
        )

    def cci(self, window: int) -> np.ndarray:
        """Commodity Channel Index: (TP - MA(TP)) / (0.015 * MAD(TP))"""

        def _compute():
            tp = (self.high + self.low + self.close) / 3.0
            ma_tp = _rm(tp, self.gl, window, 1).to_numpy(dtype=np.float32)
            mad = _rm(np.abs(tp - ma_tp), self.gl, window, 1).to_numpy(dtype=np.float32)
            m = np.where(mad != 0, mad, 1e-10)
            return (tp - ma_tp) / (0.015 * m)

        return self._lazy(f"cci_{window}", _compute)

    # ── P2 优先级方法 ──

    def willr(self, window: int) -> np.ndarray:
        """Williams %R: (HH - close) / (HH - LL) * -100"""

        def _compute():
            hh = _rmax(self.high, self.gl, window, 1).to_numpy(dtype=np.float32)
            ll = _rmin(self.low, self.gl, window, 1).to_numpy(dtype=np.float32)
            denom = hh - ll
            return np.where(denom != 0, (hh - self.close) / denom * -100.0, -50.0)

        return self._lazy(f"willr_{window}", _compute)

    def aroon(self, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Aroon: (up, down) both in 0-100

        分母用 window（非 window-1），与 momentum.py 的
        AroonUp25Factor/AroonDown25Factor.compute() 逐股实现保持一致：
        AroonUp = (window - DaysSinceHigh) / window * 100。
        修复前分母用 window-1，两条路径（compute vs compute_batch）
        对同一因子给出不同数值。
        """

        def _compute():
            arg_high = _rargmax(self.high, self.gl, window).to_numpy(dtype=np.float32)
            arg_low = _rargmin(self.low, self.gl, window).to_numpy(dtype=np.float32)
            w = float(window)
            aroon_up = np.where(w != 0, (w - arg_high) / w * 100.0, 0.0)
            aroon_down = np.where(w != 0, (w - arg_low) / w * 100.0, 0.0)
            return aroon_up, aroon_down

        return self._lazy(f"aroon_{window}", _compute)

    def trix(self, span: int) -> np.ndarray:
        """Triple-smoothed EMA rate of change"""

        def _compute():
            alpha = 2.0 / (span + 1)
            e1 = _rewm(self.close, self.gl, alpha, 1).to_numpy(dtype=np.float32)
            e2 = _rewm(e1, self.gl, alpha, 1).to_numpy(dtype=np.float32)
            e3 = _rewm(e2, self.gl, alpha, 1).to_numpy(dtype=np.float32)
            prev_e3 = _rshift(e3, self.gl, 1)
            return np.where(prev_e3 != 0, (e3 - prev_e3) / prev_e3 * 100.0, 0.0)

        return self._lazy(f"trix_{span}", _compute)

    def mass(self, window: int = 25, ema_span: int = 9) -> np.ndarray:
        """Mass Index: rolling sum of EMA(HL) / EMA(EMA(HL))"""

        def _compute():
            hl = self.high - self.low
            alpha = 2.0 / (ema_span + 1)
            e1 = _rewm(hl, self.gl, alpha, 1).to_numpy(dtype=np.float32)
            e2 = _rewm(e1, self.gl, alpha, 1).to_numpy(dtype=np.float32)
            ratio = np.where(e2 != 0, e1 / e2, 0.0)
            return _rsum(ratio, self.gl, window, 1).to_numpy(dtype=np.float32)

        return self._lazy(f"mass_{window}_{ema_span}", _compute)

    # ── P3: 情绪指标 ──

    def ar(self, window: int = 26) -> np.ndarray:
        """AR 人气指标: sum(H-O) / sum(O-L) * 100"""

        def _compute():
            ho = self.high - self.open_
            ol = np.maximum(self.open_ - self.low, 0.0001)
            sum_ho = _rsum(ho, self.gl, window, window).to_numpy(dtype=np.float64)
            sum_ol = _rsum(ol, self.gl, window, window).to_numpy(dtype=np.float64)
            return np.where(sum_ol != 0, sum_ho / sum_ol * 100.0, 100.0)

        return self._lazy(f"ar_{window}", _compute)

    def br(self, window: int = 26) -> np.ndarray:
        """BR 意愿指标: sum(H-PC) / sum(PC-L) * 100, PC = prev close"""

        def _compute():
            pc = _rshift(self.close, self.gl, 1)
            h_pc = np.maximum(self.high - pc, 0.0)
            pc_l = np.maximum(pc - self.low, 0.0)
            sum_h = _rsum(h_pc, self.gl, window, window).to_numpy(dtype=np.float64)
            sum_l = _rsum(pc_l, self.gl, window, window).to_numpy(dtype=np.float64)
            return np.where(sum_l != 0, sum_h / sum_l * 100.0, 100.0)

        return self._lazy(f"br_{window}", _compute)

    def psy(self, window: int = 12) -> np.ndarray:
        """PSY 心理线: 上涨天数 / window * 100"""

        def _compute():
            ret = _rpct(self.close, self.gl, 1)
            up = np.where(ret > 0, 1.0, 0.0)
            return _rm(up, self.gl, window, window).to_numpy(dtype=np.float64) * 100.0

        return self._lazy(f"psy_{window}", _compute)

    def vr(self, window: int = 26) -> np.ndarray:
        """VR 成交量变异率: (AV + 0.5*CV) / (BV + 0.5*CV) * 100"""

        def _compute():
            prev_close = _rshift(self.close, self.gl, 1)
            diff = self.close - prev_close
            av_mask = diff > 0
            bv_mask = diff < 0
            cv_mask = diff == 0
            av = np.where(av_mask, self.volume, 0.0)
            bv = np.where(bv_mask, self.volume, 0.0)
            cv = np.where(cv_mask, self.volume, 0.0)
            sum_av = _rsum(av, self.gl, window, window).to_numpy(dtype=np.float64)
            sum_bv = _rsum(bv, self.gl, window, window).to_numpy(dtype=np.float64)
            sum_cv = _rsum(cv, self.gl, window, window).to_numpy(dtype=np.float64)
            denom = sum_bv + 0.5 * sum_cv
            return np.where(denom != 0, (sum_av + 0.5 * sum_cv) / denom * 100.0, 100.0)

        return self._lazy(f"vr_{window}", _compute)

    def wvad(self, window: int = 6) -> np.ndarray:
        """WVAD 威廉变异离散量: rolling sum of (C-O)/(H-L) * V"""

        def _compute():
            # 提高精度至 float64 以匹配 pandas serial compute 的行为
            denom = np.where(self.high != self.low, self.high - self.low, np.nan)
            wad = np.where(
                np.isnan(denom), 0.0, (self.close - self.open_) / denom * self.volume
            )
            return _rsum(wad, self.gl, window, window).to_numpy(dtype=np.float64)

        return self._lazy(f"wvad_{window}", _compute)

    # ── P3: 资金流 ──

    def force_index(self) -> np.ndarray:
        """Force Index: (close - prev_close) * volume"""

        def _compute():
            prev_c = _rshift(self.close, self.gl, 1)
            return (self.close - prev_c) * self.volume

        return self._lazy("force_index", _compute)

    def force_index_ma(self, span: int = 13) -> np.ndarray:
        """Force Index EMA smoothed"""
        return self._lazy(
            f"force_index_ma_{span}",
            lambda: _rewm(self.force_index(), self.gl, 2.0 / (span + 1), 1).to_numpy(
                dtype=np.float32
            ),
        )

    # ── P3: 统计/波动率 ──

    def _returns(self) -> np.ndarray:
        """每日对数收益率"""
        return self._lazy(
            "returns",
            lambda: _rpct(self.close, self.gl, 1).to_numpy(dtype=np.float32),
        )

    def sharpe(self, window: int = 20, rf: float = 0.02) -> np.ndarray:
        """Annualized Sharpe Ratio"""

        def _compute():
            ret = self._returns()
            mu = _rm(ret, self.gl, window, 1).to_numpy(dtype=np.float32) * 252.0
            sd = _rstd(ret, self.gl, window, 2).to_numpy(dtype=np.float32)
            sigma = sd * np.sqrt(252.0)
            return np.where(sigma != 0, (mu - rf) / sigma, 0.0)

        return self._lazy(f"sharpe_{window}", _compute)

    def sortino(self, window: int = 20, rf: float = 0.02) -> np.ndarray:
        """Annualized Sortino Ratio (downside deviation)"""

        def _compute():
            ret = self._returns()
            mu = _rm(ret, self.gl, window, 1).to_numpy(dtype=np.float32) * 252.0
            downside = np.where(ret < 0, ret, 0.0)
            sd = _rstd(downside, self.gl, window, 2).to_numpy(dtype=np.float32)
            sigma_d = sd * np.sqrt(252.0)
            return np.where(sigma_d != 0, (mu - rf) / sigma_d, 0.0)

        return self._lazy(f"sortino_{window}", _compute)

    def volatility(self, window: int = 20) -> np.ndarray:
        """Annualized volatility of returns"""
        return self._lazy(
            f"volatility_{window}",
            lambda: (
                _rstd(self._returns(), self.gl, window, 2).to_numpy(dtype=np.float32)
                * np.sqrt(252.0)
            ),
        )

    def historical_sigma(self, window: int = 252) -> np.ndarray:
        """Rolling standard deviation of returns (non-annualized)"""
        return self._lazy(
            f"historical_sigma_{window}",
            lambda: _rstd(self._returns(), self.gl, window, 2).to_numpy(
                dtype=np.float32
            ),
        )

    def parkinson_vol(self, window: int = 20) -> np.ndarray:
        """Annualized Parkinson volatility (high-low based)"""

        def _compute():
            hl_ratio = np.log(np.where(self.low != 0, self.high / self.low, 1.0))
            var = _rm(hl_ratio**2, self.gl, window, 1).to_numpy(dtype=np.float32) / (
                4.0 * np.log(2.0)
            )
            return np.sqrt(np.maximum(var, 0.0)) * np.sqrt(252.0)

        return self._lazy(f"parkinson_vol_{window}", _compute)

    def rolling_var(self, window: int = 60) -> np.ndarray:
        """Rolling variance of returns (annualized)"""
        return self._lazy(
            f"rolling_var_{window}",
            lambda: (
                _rvar(self._returns(), self.gl, window, 2).to_numpy(dtype=np.float32)
                * 252.0
            ),
        )

    def rolling_skew(self, window: int = 60) -> np.ndarray:
        """Rolling skewness of returns"""
        return self._lazy(
            f"rolling_skew_{window}",
            lambda: _rskew(self._returns(), self.gl, window, 5).to_numpy(
                dtype=np.float32
            ),
        )

    def rolling_kurt(self, window: int = 60) -> np.ndarray:
        """Rolling kurtosis of returns"""
        return self._lazy(
            f"rolling_kurt_{window}",
            lambda: _rkurt(self._returns(), self.gl, window, 5).to_numpy(
                dtype=np.float32
            ),
        )

    def cumulative_range(self, window: int = 252) -> np.ndarray:
        """Cumulative range = mean of (high - low) / shift(close, 1)"""
        return self._lazy(
            f"cumulative_range_{window}",
            lambda: _compute_cumulative_range(
                self.high, self.low, self.close, self.gl, window
            ),
        )

    # ── P3: 价格位置 ──

    def distance_to_high(self, window: int) -> np.ndarray:
        """(最高价_max - close) / 最高价_max"""
        hh = _rmax(self.high, self.gl, window, 1).to_numpy(dtype=np.float32)
        return np.where(hh != 0, (hh - self.close) / hh, 0.0)

    def distance_to_low(self, window: int) -> np.ndarray:
        """(close - 最低价_min) / 最低价_min"""
        ll = _rmin(self.low, self.gl, window, 1).to_numpy(dtype=np.float32)
        return np.where(ll != 0, (self.close - ll) / ll, 0.0)

    def plrc(self, window: int) -> np.ndarray:
        """Price Linear Regression Slope (价格线性回归斜率)"""
        return self._lazy(
            f"plrc_{window}",
            lambda: _rslope(self.close, self.gl, window, 1).to_numpy(dtype=np.float32),
        )

    def efficiency_ratio(self, window: int) -> np.ndarray:
        """Efficiency Ratio: |close - close.shift(N)| / sum(|diff|)"""

        def _compute():
            direction = np.abs(self.close - _rshift(self.close, self.gl, window))
            vol = _rsum(np.abs(_rpct(self.close, self.gl, 1)), self.gl, window, 1)
            return np.where(
                vol.to_numpy(dtype=np.float32) != 0,
                direction / vol.to_numpy(dtype=np.float32),
                0.0,
            )

        return self._lazy(f"efficiency_ratio_{window}", _compute)

    # ── 非 OHLCV 数据访问器 ──

    def fin(self, name: str) -> np.ndarray:
        self._ensure_financial()
        if name in self._fin_cache:
            arr = self._fin_cache[name]
            # Ensure 1D — ravel 2D arrays that may come from empty multi-column
            # financial data, preventing downstream broadcast errors like
            # "(0,3) vs (0,)".
            if arr.ndim > 1:
                arr = np.ascontiguousarray(arr.ravel())
                self._fin_cache[name] = arr
            return arr
        return np.full(len(self.daily), np.nan, dtype=np.float32)

    def fin_ttm(self, name: str) -> np.ndarray:
        return self._lazy(
            f"fin_ttm_{name}",
            lambda: self._compute_fin_ttm(name),
        )

    def _compute_fin_ttm(self, name):
        if self.daily is None or self.daily.empty:
            return self.fin(name)
        val = self.fin(name)
        if not hasattr(self, "_report_months"):
            return np.full(len(self.daily), np.nan, dtype=np.float32)
        from analysis_v2.indicators.kernels.financial_ops import (
            ttm_ndarray,
        )

        return ttm_ndarray(val, self.gl, self._report_months)

    def fin_yoy(self, name: str) -> np.ndarray:
        return self._lazy(
            f"fin_yoy_{name}",
            lambda: self._compute_fin_yoy(name),
        )

    def _compute_fin_yoy(self, name):
        if self.daily is None or self.daily.empty:
            return self.fin(name)
        val = self.fin(name)
        if not hasattr(self, "_report_months"):
            return np.full(len(self.daily), np.nan, dtype=np.float32)
        from analysis_v2.indicators.kernels.financial_ops import (
            yoy_ndarray,
        )

        return yoy_ndarray(val, self.gl, self._report_months)

    def fin_qoq(self, name: str) -> np.ndarray:
        return self._lazy(
            f"fin_qoq_{name}",
            lambda: self._compute_fin_qoq(name),
        )

    def _compute_fin_qoq(self, name):
        if self.daily is None or self.daily.empty:
            return np.array([], dtype=np.float32)
        val = self.fin(name)
        if not hasattr(self, "_report_months"):
            return np.full(len(self.daily), np.nan, dtype=np.float32)
        from analysis_v2.indicators.kernels.financial_ops import (
            qoq_ndarray,
        )

        return qoq_ndarray(val, self.gl, self._report_months)

    def fin_avgq(self, name: str, window: int = 4) -> np.ndarray:
        """滚动 N 期均值（用于资产负债表项，不做 decumulate）。

        必须按报告期（report_months 变化）滚动，不能按行/按天——`self.fin()`
        取到的是广播到日频网格的值（同一份报告在公告日到下一份报告公告日
        之间逐行重复），若直接用 `group_rolling_sum_n` 在行维度上滚动 N
        行求平均，一个季度内随便 4 个交易日的均值恒等于当季自己这一个值，
        根本没有跨季度平均，与 compute() 侧 `_calc_avg_q`（在按季度去重的
        Series 上 `.rolling(4).mean()`）不等价（见
        test_equivalence_style_quality.py 里 turnover/ROAEBITTTM 等因子的
        回归）。
        """
        val = self.fin(name)
        if val is None or len(val) == 0 or np.all(np.isnan(val)):
            return val
        if not hasattr(self, "_report_months"):
            return np.full(len(val), np.nan, dtype=np.float32)
        from analysis_v2.indicators.kernels.group_rolling import (
            group_rolling_sum_n_periods,
        )

        ng = int(self.gl.max()) + 1 if len(self.gl) > 0 else 0
        return (
            group_rolling_sum_n_periods(
                val, self.gl, ng, self._report_months, window, window
            ).to_numpy(dtype=np.float32)
            / window
        )

    def fin_lag(self, name: str, n: int = 1) -> np.ndarray:
        return self._lazy(
            f"fin_lag{n}_{name}",
            lambda: self._compute_fin_lag(name, n),
        )

    def _compute_fin_lag(self, name, n):
        if self.daily is None or self.daily.empty:
            return np.array([], dtype=np.float32)
        val = self.fin(name)
        if not hasattr(self, "_report_months"):
            return np.full(len(self.daily), np.nan, dtype=np.float32)
        from analysis_v2.indicators.kernels.financial_ops import (
            lag_ndarray,
        )

        return lag_ndarray(val, self.gl, self._report_months, n)

    def val(self, name: str) -> np.ndarray:
        self._ensure_valuation()
        if name in self._val_cache:
            return self._val_cache[name]
        return np.full(len(self.daily), np.nan, dtype=np.float32)

    def bcast(self, name: str) -> np.ndarray:
        self._ensure_broadcast()
        if name in self._bcast_cache:
            return self._bcast_cache[name]
        return np.full(len(self.daily), np.nan, dtype=np.float32)

    def evt(self, name: str) -> np.ndarray:
        self._ensure_events()
        if name in self._evt_cache:
            return self._evt_cache[name]
        return np.full(len(self.daily), np.nan, dtype=np.float32)

    def ind_is(self, name: str) -> np.ndarray:
        self._ensure_industry()
        key = f"industry_{name}"
        if key in self._ind_cache:
            return (self._ind_cache[key] > 0.5).astype(bool)
        return np.full(len(self.daily), False, dtype=bool)

    def analyst(self, name: str) -> np.ndarray:
        self._ensure_analyst()
        key = f"analyst_{name}"
        if key in self._analyst_cache:
            return self._analyst_cache[key]
        return np.full(len(self.daily), np.nan, dtype=np.float32)


def _compute_cumulative_range(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, gl: np.ndarray, window: int
) -> np.ndarray:
    """Compute cumulative range: mean of (high - low) / shift(close, 1)"""
    # Compute previous close using shift
    prev_close = _rshift(close, gl, 1)
    # Compute daily range ratio
    with np.errstate(divide="ignore", invalid="ignore"):
        cr = np.where(prev_close != 0, (high - low) / prev_close, np.nan)
    # Replace inf with nan
    cr = np.where(np.isinf(cr), np.nan, cr)
    # Rolling mean
    return _rm(cr, gl, window, 1).to_numpy(dtype=np.float32)


# ── 批次共享 context registry ──


class LazyPanelCtx:
    """延迟构建 PanelContext，首次访问属性时才触发数据加载。"""

    def __init__(self, builder):
        self._builder = builder
        self._ctx: PanelContext | None = None
        self._lock = threading.Lock()

    def _ensure(self) -> PanelContext:
        if self._ctx is None:
            with self._lock:
                if self._ctx is None:
                    self._ctx = self._builder()
        return self._ctx

    def __getattr__(self, name):
        return getattr(self._ensure(), name)


_batch_ctx: LazyPanelCtx | None = None


def set_batch_ctx_builder(builder):
    """注册一个 builder，供 get_or_create_ctx 在批次计算中复用。"""
    global _batch_ctx
    _batch_ctx = LazyPanelCtx(builder)


def get_batch_ctx():
    """返回当前批次的共享 LazyPanelCtx，无批次时返回 None。"""
    return _batch_ctx


def clear_batch_ctx():
    """清除批次 context，通常在 compute_factors_batch 结束时调用。"""
    global _batch_ctx
    _batch_ctx = None
