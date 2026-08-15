"""向量化批计算工具函数

get_or_create_ctx — 获取或创建 PanelContext
vec_to_wide    — 向量化结果 → wide DataFrame
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# 财务面板（TTM/YoY/N 期回看类因子）的额外历史边际（交易日）——见
# get_or_create_ctx 里的使用处注释，需要跟 _panel_ctx.py::PanelContext.
# _FINANCIAL_WARMUP_DAYS（日历天）配合：这里负责让 daily_ref 本身有足够
# 早的行，那边负责让财务原始数据的取数范围覆盖到这些行。
_FINANCIAL_WARMUP_TRADING_DAYS = 850


def coerce_symbol_panel_to_dict(raw: Any) -> dict[str, pd.DataFrame] | None:
    """把按 symbol 批量取数（如 get_stock_daily/get_valuation）的两种合法
    返回形状统一成 dict[symbol, DataFrame]。

    旧 AutoDataSource 对多 symbol 输入返回 dict[symbol, DataFrame]；新
    data_v2 View（见 docs/design/data_v2_and_data_download_v2_20260803.md）
    没有 dict 语义，一律返回按 symbol 列拼好的单张扁平面板。二者都是合法
    输入，按 symbol 列切回 dict 就能复用调用方已有的按 symbol 取用逻辑，
    不用给每个调用点分叉两套代码。两种形状都不是时返回 None（调用方按
    "取数失败"处理）——不能默认返回空 dict，那样会把"取数本身失败"悄悄
    混同成"每个 symbol 都没数据"。
    """
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, pd.DataFrame):
        if raw.empty:
            return {}
        if "symbol" not in raw.columns:
            return None
        return {str(sym): g for sym, g in raw.groupby("symbol", sort=False)}
    return None


def get_or_create_ctx(
    ctx: object | None,
    symbols: list[str],
    end_date: str | None,
    start_date: str | None,
    data_source: Any,
    min_history: int = 0,
    **kwargs: Any,
):
    """获取或创建 PanelContext。

    若调用方通过 ctx 传入共享上下文，直接复用（数据只加载一次）；
    否则从 data_source 批量取数并创建新的 PanelContext。
    """
    if ctx is not None:
        return ctx

    from ._panel_ctx import PanelContext, get_batch_ctx

    # Guard: if no data_source, return empty context immediately
    if data_source is None:
        logger.warning("get_or_create_ctx: no data_source, returning empty context")
        return PanelContext(
            pd.DataFrame(
                {
                    "date": pd.Series(dtype="datetime64[ns]"),
                    "symbol": pd.Series(dtype=str),
                }
            ),
            count=0,
            symbols=symbols,
        )

    batch_ctx = get_batch_ctx()
    if batch_ctx is not None:
        return batch_ctx

    count = kwargs.get("count")
    if start_date and not count:
        start = pd.Timestamp(start_date)
        end = pd.Timestamp(end_date) if end_date else pd.Timestamp.now()
        count = max(int((end - start).days * 0.7), 252) + min_history
        if kwargs.get("include_financial"):
            # 财务面板（TTM/YoY/N 期回看类因子）需要 daily_ref（下面的日频
            # 参考网格）本身往 start_date 之前多延伸一段——group_rolling_
            # sum_n_periods/group_shift_n_periods 统计"第几个报告期"是按
            # daily_ref 里实际可见的 report_months 变化次数计的，不是按
            # 日历天数；即使 _panel_ctx.py::_load_financial 已经把原始
            # 财务取数范围往前扩（financial_start_dt），如果 daily_ref
            # 自己没有对应那几个季度的行，report_months 里根本看不到那些
            # 期次的变化点，一样数不出足够的历史期数。2026-08-12 修复：
            # 之前只有下面的 WARMUP_MARGIN=50 个交易日（不到一个季度），
            # compute()（不受这个窗口限制，直接读全量财报）跟
            # compute_batch() 因此在窗口起点附近的头几个报告期系统性
            # 不一致（真实回归：test_equivalence_financials_3.py 等文件
            # 里约 20 个 TTM/N 期回看类因子在窗口头 3~4 个季度全部 NaN，
            # compute() 却有真实值）。
            count += _FINANCIAL_WARMUP_TRADING_DAYS
    from ..core.config import WARMUP_MARGIN

    fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250

    raw = data_source.get_stock_daily(
        symbols, end_date=end_date, count=fetch_count, adjust="qfq"
    )
    raw_dict = coerce_symbol_panel_to_dict(raw)
    if raw_dict is None:
        logger.warning(
            "get_stock_daily returned %s, expected dict or symbol-keyed "
            "DataFrame — returning empty context",
            type(raw).__name__,
        )
        return PanelContext(pd.DataFrame(), count=count, start_date=start_date)
    parts: list[pd.DataFrame] = []
    for sym in symbols:
        df = raw_dict.get(sym)
        if df is None or df.empty:
            continue
        from .base import FactorBase

        parts.append(FactorBase._standardize_daily(df, sym))
    if not parts:
        return PanelContext(pd.DataFrame(), count=count, start_date=start_date)
    panel = pd.concat(parts, ignore_index=True)
    panel = panel.sort_values(["symbol", "date"], kind="mergesort").reset_index(
        drop=True
    )

    panel_kwargs = {
        k: kwargs[k]
        for k in (
            "include_financial",
            "include_valuation",
            "include_broadcast",
            "include_events",
            "include_industry",
            "include_analyst",
        )
        if k in kwargs
    }

    return PanelContext(
        panel,
        count=count,
        start_date=start_date,
        symbols=symbols,
        start_dt=pd.Timestamp(start_date) if start_date else None,
        end_dt=pd.Timestamp(end_date) if end_date else None,
        data_source=data_source,
        **panel_kwargs,
    )


def vec_to_wide(
    result_vec: np.ndarray,
    ctx: Any,
    symbols: list[str],
    start_date: str | None,
    name: str,  # noqa: ARG001  kept for API compat
    **kwargs: Any,
) -> pd.DataFrame:
    """将向量化结果转为 wide DataFrame（index=date, columns=symbols）。

    Args:
        result_vec: 与 ctx.daily 行数对齐的计算结果数组。
        ctx: PanelContext 实例。
        symbols: 股票代码列表。
        start_date: 起始日期过滤。
        name: 因子名称（保留参数，兼容旧接口）。
        **kwargs: count 等参数。

    Returns:
        DataFrame，index 为日期，columns 为 symbol。
    """
    daily = ctx.daily
    if daily.empty or not symbols:
        return pd.DataFrame()

    arr = np.asarray(result_vec, dtype=float)
    if arr.size == 0:
        return (
            pd.DataFrame(columns=["date", "symbol", name]) if name else pd.DataFrame()
        )

    dates_arr = pd.to_datetime(daily["date"].values)
    syms = daily["symbol"].to_numpy()

    unique_dates, date_idx = np.unique(dates_arr, return_inverse=True)
    unique_syms, sym_idx = np.unique(syms, return_inverse=True)
    n_dates = len(unique_dates)
    n_syms = len(unique_syms)

    result = np.full((n_dates, n_syms), np.nan, dtype=float)
    result[date_idx, sym_idx] = arr

    frame = pd.DataFrame(result, index=unique_dates, columns=unique_syms)

    present = set(unique_syms)
    kept = [s for s in symbols if s in present]
    missing = [s for s in symbols if s not in present]

    out: dict[str, pd.Series] = {c: frame[c] for c in kept}
    for c in missing:
        out[c] = pd.Series(dtype=float)
    frame = pd.DataFrame(out)

    _start = start_date or (ctx.start_date if hasattr(ctx, "start_date") else None)
    if _start and not frame.empty:
        frame = frame.loc[frame.index >= pd.Timestamp(_start)]

    _count = kwargs.get("count") or (ctx.count if hasattr(ctx, "count") else None)
    if _count and not frame.empty:
        frame = frame.tail(int(_count))

    return frame


def panel_to_row_array(panel: pd.DataFrame, ctx: Any) -> np.ndarray:
    """把 compute_batch() 返回的 date×symbol wide 面板对齐回 ctx.daily 的行序。

    用于在一个因子的 compute_batch 内部复用另一个已注册因子的批量计算结果
    （如复用 beta/wacc_estimate），缺失位置填 NaN。
    """
    n = len(ctx.daily) if ctx.daily is not None else 0
    if panel is None or panel.empty or n == 0:
        return np.full(n, np.nan, dtype=float)
    index_name = panel.index.name or "index"
    long = panel.reset_index().melt(
        id_vars=index_name, var_name="symbol", value_name="_value"
    )
    long = long.rename(columns={index_name: "date"})
    long["date"] = pd.to_datetime(long["date"])
    ref = ctx.daily[["date", "symbol"]].copy()
    ref["date"] = pd.to_datetime(ref["date"])
    merged = ref.merge(long, on=["date", "symbol"], how="left")
    return merged["_value"].to_numpy(dtype=float)
