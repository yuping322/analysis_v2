"""`ComputeFallbackFactor` — 以 ``compute`` 为真源的统一因子基类。

默认 ``evaluate``：在 Phase1 面板上对齐 ``compute`` 的逐日输出（按 symbol 去重
调用 ``compute``，再按行贴回交易日），语义与单票路径一致。

子类若声明 ``inputs`` 并实现向量化 ``evaluate``，则 Phase1 走宽表 + numpy，
避免逐票 IO；优先 ``FinancialCubePassthroughFactor``、``FinancialIncomeCubeTTM`` 族、
或 ``EBITFactor`` 等多列立方体公式。

**非漏迁基类**（仍继承 `FactorBase` 的范式，不划入本类）：

- `ExpressionFactor`：字符串表达式求值，走独立 ``compute`` 图。
- `MacroFactorBase` 族：宏观序列 + 交易日对齐；广播类因子已实现 Phase1 ``evaluate``（按日期 reindex），与 ``ShiborBetaFactor`` 等非广播类仍走 ``ComputeFallbackFactor`` / 自有 ``compute``。
- `Factor` / `FactorBase`：统一基类与旧式 ``compute`` API，并非待迁移单因子。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .base import Factor
from .context import DataContext
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

logger = logging.getLogger(__name__)

# Phase 1：声明最小 ohlcv 列，使 ``build_batch_groups()`` 纳入该因子；
# ``evaluate`` 仍可由本类默认实现经 ``compute`` 贴回面板（语义与单票路径一致）。
PHASE1_ANCHOR_CLOSE: dict[str, tuple[str, str, str]] = {
    "close": ("ohlcv", "close", "qfq"),
}
PHASE1_OHLC: dict[str, tuple[str, str, str]] = {
    "open": ("ohlcv", "open", "qfq"),
    "high": ("ohlcv", "high", "qfq"),
    "low": ("ohlcv", "low", "qfq"),
    "close": ("ohlcv", "close", "qfq"),
}
PHASE1_OHLC_VOL: dict[str, tuple[str, str, str]] = {
    **PHASE1_OHLC,
    "volume": ("ohlcv", "volume", "qfq"),
}
PHASE1_CLOSE_TURNOVER: dict[str, tuple[str, str, str]] = {
    "close": ("ohlcv", "close", "qfq"),
    "turnover_rate": ("ohlcv", "turnover_rate", "qfq"),
}
PHASE1_CLOSE_VOL: dict[str, tuple[str, str, str]] = {
    "close": ("ohlcv", "close", "qfq"),
    "volume": ("ohlcv", "volume", "qfq"),
}


class ComputeFallbackFactor(Factor):
    """子类实现 ``compute``；默认 ``evaluate`` 从 ``compute`` 贴回面板。"""

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        return _evaluate_via_compute(self, ctx)


def _evaluate_via_compute(self: ComputeFallbackFactor, ctx: DataContext) -> np.ndarray:
    """用 ``__date__`` / ``__symbol__`` 将 ``compute`` 输出对齐到面板行。"""
    n = len(ctx.group_labels)
    if n == 0:
        return np.array([], dtype=np.float32)

    dates_raw = ctx.get_field("__date__")
    syms_raw = ctx.get_field("__symbol__")
    if dates_raw is None or syms_raw is None:
        return np.full(n, np.nan, dtype=np.float32)

    syms = np.asarray(syms_raw, dtype=object)
    dates = pd.to_datetime(dates_raw, errors="coerce")
    out = np.full(n, np.nan, dtype=np.float64)

    for sym in pd.unique(syms):
        mask = syms == sym
        row_ix = np.flatnonzero(mask)
        if row_ix.size == 0:
            continue
        d_sub = dates[row_ix]
        sym_s = str(sym)
        uniq_d = np.unique(d_sub[~pd.isna(d_sub)])
        val_by_d: dict[pd.Timestamp, float] = {}
        for d in uniq_d:
            d_ts = pd.Timestamp(d)
            d_str = d_ts.strftime("%Y-%m-%d")
            try:
                ser = self.compute(sym_s, end_date=d_str)
            except NotImplementedError:
                continue
            except API_EXCEPTIONS:
                logger.debug(
                    "compute fallback failed name=%s symbol=%s date=%s",
                    getattr(self, "name", ""),
                    sym_s,
                    d_str,
                    exc_info=True,
                )
                continue
            if ser is None:
                continue
            if isinstance(ser, pd.DataFrame):
                if ser.empty:
                    continue
                ser = ser.iloc[:, 0]
            if not isinstance(ser, pd.Series) or ser.empty:
                continue
            ser = ser.sort_index()
            ser.index = pd.DatetimeIndex(
                pd.to_datetime(ser.index, errors="coerce"), name=ser.index.name
            )
            v_loc = ser.reindex([d_ts]).iloc[0]
            if pd.isna(v_loc) and len(ser) > 0:
                past = ser.loc[ser.index <= d_ts]
                if len(past) > 0:
                    v_loc = past.iloc[-1]
            if not pd.isna(v_loc):
                val_by_d[d_ts] = float(v_loc)

        for i, d in zip(row_ix, d_sub):
            if pd.isna(d):
                continue
            dt = pd.Timestamp(d)
            if dt in val_by_d:
                out[i] = val_by_d[dt]

    return out.astype(np.float32)


__all__ = [
    "PHASE1_ANCHOR_CLOSE",
    "PHASE1_CLOSE_TURNOVER",
    "PHASE1_CLOSE_VOL",
    "PHASE1_OHLC",
    "PHASE1_OHLC_VOL",
    "ComputeFallbackFactor",
]
