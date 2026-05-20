"""财务立方体日用累计列 → TTM（与 ``calc_ttm`` 对齐）向量工具。

Cube 已将季报对齐交易日并 ``ffill``，同一季度内多日常量。按 symbol 分组找跳变点，
还原稀疏季度口径序列后调用 ``calc_ttm``，再将 TTM forward-fill 回完整日线轴。
"""

from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from analysis_v2.core.utils import calc_ttm
from analysis_v2.data._error import API_EXCEPTIONS


def _float_jump_mask(vals: np.ndarray) -> np.ndarray:
    n = int(vals.shape[0])
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    out[0] = True
    if n == 1:
        return out
    a = vals[:-1]
    b = vals[1:]
    bn = np.isnan(b)
    an = np.isnan(a)
    diff = (~an & bn) | (an & ~bn)
    finite = (~an & ~bn) & (~np.isclose(a, b, rtol=1e-7, atol=1e-5))
    out[1:] = diff | finite
    return out


def ttm_aligned_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    cum_values: np.ndarray,
    *,
    abs_values: bool = False,
) -> np.ndarray:
    """对整块 (date × symbol) 面板计算 TTM，与单日 ``calc_ttm`` 一致。"""
    n = len(cum_values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_sub = np.asarray(cum_values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size == 0:
            continue

        cum_ser = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()
        if abs_values:
            cum_ser = cum_ser.abs()

        try:
            ttm_sparse = calc_ttm(cum_ser)
        except API_EXCEPTIONS:
            continue
        if getattr(ttm_sparse, "empty", True):
            continue

        aligned = (
            pd.Series(ttm_sparse.to_numpy(), index=ttm_sparse.index.sort_values())
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    return out


def ttm_yoy_growth_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    cum_values: np.ndarray,
) -> np.ndarray:
    """对整块面板计算 TTM 同比增长率 = (TTM / TTM₋₄) - 1。"""
    n = len(cum_values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_sub = np.asarray(cum_values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size == 0:
            continue

        cum_ser = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()

        try:
            ttm_sparse = calc_ttm(cum_ser)
        except API_EXCEPTIONS:
            continue
        if getattr(ttm_sparse, "empty", True):
            continue

        prev_ttm = ttm_sparse.shift(4)
        with np.errstate(divide="ignore", invalid="ignore"):
            growth_sparse = (ttm_sparse - prev_ttm) / np.abs(prev_ttm)
        growth_sparse = growth_sparse.where(np.isfinite(growth_sparse), np.nan)

        aligned = (
            pd.Series(
                growth_sparse.to_numpy(), index=ttm_sparse.index.sort_values()
            )
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    return out


def dual_column_fallback_yoy_growth_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    primary_cum: np.ndarray,
    fallback_cum: np.ndarray,
) -> np.ndarray:
    a = ttm_yoy_growth_to_panel(dates_ns, symbols, primary_cum)
    b = ttm_yoy_growth_to_panel(dates_ns, symbols, fallback_cum)
    return np.where(np.isfinite(a), a, np.where(np.isfinite(b), b, np.nan))


def dual_column_fallback_ttm_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    primary_cum: np.ndarray,
    fallback_cum: np.ndarray,
) -> np.ndarray:
    a = ttm_aligned_to_panel(dates_ns, symbols, primary_cum)
    b = ttm_aligned_to_panel(dates_ns, symbols, fallback_cum)
    return np.where(np.isfinite(a), a, np.where(np.isfinite(b), b, np.nan))


def ttm_over_ttm_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    cum_a: np.ndarray,
    cum_b: np.ndarray,
    *,
    abs_values: bool = False,
) -> np.ndarray:
    """TTM(a) / TTM(b) — two cumulative panel arrays, ratio at TTM level."""
    a_ttm = ttm_aligned_to_panel(dates_ns, symbols, cum_a, abs_values=abs_values)
    b_ttm = ttm_aligned_to_panel(dates_ns, symbols, cum_b)
    return np.where(b_ttm != 0, a_ttm / b_ttm, np.nan)


def ttm_ratio_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    cum_numerator: np.ndarray,
    denominator: np.ndarray,
    *,
    abs_values: bool = False,
) -> np.ndarray:
    """TTM(numerator) / denominator (passthrough)."""
    ttm = ttm_aligned_to_panel(dates_ns, symbols, cum_numerator, abs_values=abs_values)
    denom = np.asarray(denominator, dtype=np.float64)
    return np.where(denom != 0, ttm / denom, np.nan)


_MIN_QUARTERS_FOR_PANEL_YOY = 5


def panel_yoy_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    values: np.ndarray,
    *,
    multiply_100: bool = True,
) -> np.ndarray:
    """Simple passthrough YoY: values / values.shift(4) - 1 on panel."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_sub = np.asarray(values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size < _MIN_QUARTERS_FOR_PANEL_YOY:
            continue

        sparse = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()
        prev = sparse.shift(4)
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = (sparse - prev) / np.abs(prev)
        growth = growth.where(np.isfinite(growth), np.nan)

        aligned = (
            pd.Series(growth.to_numpy(), index=growth.index.sort_values())
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    if multiply_100:
        out = out * 100.0
    return out


def quarterly_shift1_avg_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    values: np.ndarray,
    shift_periods: int = 1,
) -> np.ndarray:
    """逐 symbol 提取季频跳点 → (val + val.shift(n)) / 2 → ffill 回日频。

    适用于 balance 列（时点值）需要与相邻季度做均值（如周转率分母）。
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_sub = np.asarray(values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size < shift_periods + 1:
            continue

        sparse = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()
        prev = sparse.shift(shift_periods)
        avg = (sparse + prev) / 2.0

        aligned = (
            pd.Series(avg.to_numpy(), index=avg.index.sort_values())
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    return out


def panel_yoy_shift_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    values: np.ndarray,
    shift_periods: int = 4,
    multiply_100: bool = False,
) -> np.ndarray:
    """逐 symbol 提取季频跳点 → simple YoY = (val / val.shift(n) - 1).

    与 ``panel_yoy_to_panel`` 不同：可自定义 shift_periods（如 shift(3)），且不做 ×100。
    适用 balance 列直接 YoY（非 TTM-based）。
    """
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_sub = np.asarray(values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size < shift_periods + 1:
            continue

        sparse = pd.Series(vjmp, index=pd.DatetimeIndex(dsp)).sort_index()
        prev = sparse.shift(shift_periods)
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = (sparse - prev) / np.abs(prev)
        growth = growth.where(np.isfinite(growth), np.nan)

        aligned = (
            pd.Series(growth.to_numpy(), index=growth.index.sort_values())
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    if multiply_100:
        out = out * 100.0
    return out


def cum_over_avg_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    cum_values: np.ndarray,
    balance_values: np.ndarray,
    *,
    shift_periods: int = 1,
) -> np.ndarray:
    """cumulative(quarterly) / avg(balance, shift(n)).

    逐 symbol 从累计列提取季频跳点 → 从 balance 列提取季频跳点 →
    cum / (balance + balance.shift(n)) / 2 → ffill 回日频。

    适用于周转率等需要 income cumulative / avg(balance) 的因子。
    """
    n = len(cum_values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        ix = cast("np.ndarray", m)
        d_sub = dates_ord[ix]
        v_cum = np.asarray(cum_values[ix], dtype=np.float64)
        v_bal = np.asarray(balance_values[ix], dtype=np.float64)

        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        cum_vals = v_cum[ord_idx]
        bal_vals = v_bal[ord_idx]

        cum_jmp = _float_jump_mask(cum_vals)
        bal_jmp = _float_jump_mask(bal_vals)
        dsp_cum = ds.to_numpy()[cum_jmp]
        v_cum_q = cum_vals[cum_jmp]
        dsp_bal = ds.to_numpy()[bal_jmp]
        v_bal_q = bal_vals[bal_jmp]

        if dsp_cum.size < 1 or dsp_bal.size < shift_periods + 1:
            continue

        cum_ser = pd.Series(v_cum_q, index=pd.DatetimeIndex(dsp_cum)).sort_index()
        bal_ser = pd.Series(v_bal_q, index=pd.DatetimeIndex(dsp_bal)).sort_index()
        prev_bal = bal_ser.shift(shift_periods)
        avg_bal = (bal_ser + prev_bal) / 2.0

        sparse = cum_ser / avg_bal.reindex(cum_ser.index)
        sparse = sparse.where(np.isfinite(sparse), np.nan)

        aligned = (
            pd.Series(sparse.to_numpy(), index=sparse.index.sort_values())
            .reindex(ds)
            .ffill()
        )
        vals_out = aligned.to_numpy(dtype=np.float64, copy=False)
        rows = np.flatnonzero(ix)[ord_idx]
        out[rows] = vals_out

    return out


def _raw_yoy_growth_to_panel(
    dates_ns: np.ndarray,
    symbols: np.ndarray,
    values: np.ndarray,
) -> np.ndarray:
    """逐 symbol 从日频面板提取季频跳点，计算 raw YoY 比率 (val / val.shift(4))，ffill 回日频。"""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out

    sym_obj = symbols.astype(object, copy=False)
    dates_ord = pd.to_datetime(dates_ns)
    uniq = pd.unique(sym_obj)

    for sym in uniq:
        m = sym_obj == sym
        d_sub = dates_ord[m]
        v_sub = np.asarray(values[m], dtype=np.float64)
        ord_idx = np.argsort(pd.DatetimeIndex(d_sub).asi8)
        ds = pd.DatetimeIndex(pd.DatetimeIndex(d_sub)[ord_idx])
        vals = v_sub[ord_idx]
        jmp = _float_jump_mask(vals)
        dsp = ds.to_numpy()[jmp]
        vjmp = vals[jmp]
        if dsp.size < 5:  # need at least 5 quarters to shift by 4
            continue
        # raw ratio: current / 4-quarters-ago
        ratio = vjmp[4:] / vjmp[:-4]
        daily_series = pd.Series(
            np.where(np.isfinite(ratio), ratio, np.nan),
            index=pd.DatetimeIndex(dsp[4:]),
        )
        daily_series = daily_series.reindex(ds, method="ffill")
        out[m] = np.where(
            np.isfinite(daily_series.to_numpy()),
            daily_series.to_numpy(),
            np.nan,
        )
    return out


__all__ = [
    "_raw_yoy_growth_to_panel",
    "cum_over_avg_to_panel",
    "dual_column_fallback_ttm_to_panel",
    "dual_column_fallback_yoy_growth_to_panel",
    "panel_yoy_to_panel",
    "panel_yoy_shift_to_panel",
    "quarterly_shift1_avg_to_panel",
    "ttm_aligned_to_panel",
    "ttm_over_ttm_to_panel",
    "ttm_ratio_to_panel",
    "ttm_yoy_growth_to_panel",
]
