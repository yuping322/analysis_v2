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

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import pandas as pd

from ..factor_batch._group_rolling import (
    pct_change as _rpct,
)
from ..factor_batch._group_rolling import (
    rolling_ewm_alpha as _rewm,
)
from ..factor_batch._group_rolling import (
    rolling_max as _rmax,
)
from ..factor_batch._group_rolling import (
    rolling_mean as _rm,
)
from ..factor_batch._group_rolling import (
    rolling_min as _rmin,
)
from ..factor_batch._group_rolling import (
    shift as _rshift,
)

logger = logging.getLogger(__name__)


def _pd_factorize(symbols: np.ndarray) -> np.ndarray:
    return pd.factorize(symbols, sort=False)[0]


class PanelContext:
    """共享计算上下文。

    封装面板 DataFrame + 按 symbol 分组的 group labels，
    提供 lazy 属性访问数据列和 cached 计算中间量。

    Thread-safe: _lazy 方法使用锁保护缓存写入，避免多线程
    并发 compute_batch 时重复计算同一中间量。
    """

    def __init__(
        self,
        daily: pd.DataFrame,
        count: int | None = None,
        start_date: str | None = None,
    ):
        self.daily = daily
        self.count = count
        self.start_date = start_date
        self._cache: dict[str, Any] = {}
        self._cache_lock = threading.Lock()
        self._gl: np.ndarray | None = None
        self._close: np.ndarray | None = None
        self._high: np.ndarray | None = None
        self._low: np.ndarray | None = None
        self._open: np.ndarray | None = None
        self._volume: np.ndarray | None = None

    # ── lazy 数据属性 ──

    @property
    def gl(self) -> np.ndarray:
        if self._gl is None:
            self._gl = _pd_factorize(self.daily["symbol"].to_numpy())
        return self._gl

    @property
    def close(self) -> np.ndarray:
        if self._close is None:
            self._close = self.daily["close"].to_numpy(dtype=float)
        return self._close

    @property
    def high(self) -> np.ndarray:
        if self._high is None:
            self._high = self.daily["high"].to_numpy(dtype=float)
        return self._high

    @property
    def low(self) -> np.ndarray:
        if self._low is None:
            self._low = self.daily["low"].to_numpy(dtype=float)
        return self._low

    @property
    def open_(self) -> np.ndarray:
        if self._open is None:
            self._open = self.daily["open"].to_numpy(dtype=float)
        return self._open

    @property
    def volume(self) -> np.ndarray:
        if self._volume is None:
            self._volume = self.daily["volume"].to_numpy(dtype=float)
        return self._volume

    # ── 缓存中间量 ──

    def _lazy(self, key: str, fn):
        if key not in self._cache:
            with self._cache_lock:
                if key not in self._cache:
                    self._cache[key] = fn()
        return self._cache[key]

    def ma(self, window: int) -> np.ndarray:
        return self._lazy(
            f"ma_{window}",
            lambda: _rm(self.close, self.gl, window, 1).to_numpy(dtype=float),
        )

    def ema(self, span: int) -> np.ndarray:
        return self._lazy(
            f"ema_{span}",
            lambda: _rewm(self.close, self.gl, 2.0 / (span + 1), 1).to_numpy(
                dtype=float
            ),
        )

    def mac(self, window: int) -> np.ndarray:
        """MA(window) / close"""
        return self._lazy(
            f"mac_{window}",
            lambda: np.where(self.close != 0, self.ma(window) / self.close, 0.0),
        )

    def emac(self, span: int) -> np.ndarray:
        """EMA(span) / close"""
        return self._lazy(
            f"emac_{span}",
            lambda: np.where(self.close != 0, self.ema(span) / self.close, 0.0),
        )

    # ── 复合指标（多输出） ──

    def macd(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """MACD: (dif, dea, hist)"""

        def _compute():
            ema12 = self.ema(12)
            ema26 = self.ema(26)
            dif = ema12 - ema26
            dea = _rewm(dif, self.gl, 2.0 / 10, 1).to_numpy(dtype=float)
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
            rs = np.where(avg_loss == 0, 100.0, avg_gain / avg_loss)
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


# ---- 批次共享 context registry ----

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
