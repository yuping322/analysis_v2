"""shareholder 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。

本域 5 张表里，institution_holdings 和 shareholder_changes 两张**未实现**，
原因见文件末尾"未实现表"一节——不是"忘了做"，是研究旧 adapter 后判断不该
把可疑/错误的实现原样搬过来。

真实 API 验证范围：见文件末尾"验证记录"——本轮 Tushare token 撞上账号 IP
数量上限，全部函数均未做真实调用验证。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.date_utils import tushare_date

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _call_kwargs(
    start: str | None, end: str | None, symbols: Sequence[str] | None
) -> dict[str, str]:
    ts_start = tushare_date(start) if start else None
    ts_end = tushare_date(end) if end else None
    kwargs: dict[str, str] = {}
    if symbols:
        kwargs["ts_code"] = ",".join(symbols)
    if ts_start and ts_start == ts_end:
        kwargs["trade_date"] = ts_start
    else:
        if ts_start:
            kwargs["start_date"] = ts_start
        if ts_end:
            kwargs["end_date"] = ts_end
    return kwargs


def _normalize_ymd_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    import pandas as pd

    if col in df.columns:
        df[col] = pd.to_datetime(df[col], format="%Y%m%d", errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
    return df


def _fetch_by_symbols(
    pro_fn: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    *,
    table: str,
) -> pd.DataFrame:
    """Tushare 股东类端点不支持逗号拼接多只 ts_code（传入多个会静默返回空表），
    传入 2+ symbols 时逐只拉取再合并。"""
    import pandas as pd

    from analysis_v2.data._error import collect_per_symbol

    if symbols and len(symbols) > 1:
        frames = collect_per_symbol(
            symbols,
            lambda sym: pro_fn(**_call_kwargs(start, end, [sym])),
            table=table,
        )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw = pro_fn(**_call_kwargs(start, end, symbols))
    return raw if raw is not None else pd.DataFrame()


def _fetch_shareholder(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.stk_holdernumber()（股东人数）。未经真实验证——字段名基于
    Tushare 官方文档：该端点实际只有 ts_code/ann_date/end_date/holder_num
    四个字段，没有 trade_date（旧 adapter 里对 trade_date 的 rename 是死
    代码，不沿用）。

    num_shareholders_change / num_shareholders_change_pct 是 schema 需要的
    两个环比字段，Tushare 不直接提供——由
    schemas/contracts/shareholder.py::_fill_shareholder_change（transform）
    按 symbol 分组对 num_shareholders 做 diff/pct_change 补算，不在这里算
    （Source 不做派生列计算）。
    """
    import pandas as pd

    raw = _fetch_by_symbols(pro.stk_holdernumber, start, end, symbols, table="shareholder")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "end_date": "report_date",
        "holder_num": "num_shareholders",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "report_date")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "report_date",
        "num_shareholders",
        "num_shareholders_change",
        "num_shareholders_change_pct",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_top10_float_shareholders(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.top10_floatholders()（前十大流通股东）。未经真实验证——字段名
    基于 Tushare 官方文档（ts_code/ann_date/end_date/holder_name/
    hold_amount/hold_ratio/hold_change，无 holder_type——这与新 schema
    没有 shareholder_type 字段吻合）。旧 adapter
    （get_top10_float_shareholders, tushare_adapter.py:2830）只做了日期列
    归一。

    rank 字段 Tushare 不提供，由
    schemas/contracts/shareholder.py::_fill_shareholder_rank（transform）
    按 symbol+report_date 分组、按 holding_ratio 降序补算，不在这里算。
    """
    import pandas as pd

    raw = _fetch_by_symbols(pro.top10_floatholders, start, end, symbols, table="top10_float_shareholders")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "end_date": "report_date",
        "holder_name": "shareholder_name",
        "hold_amount": "holding_shares",
        "hold_ratio": "holding_ratio",
        "hold_change": "change",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "report_date")
    keep = [
        "symbol",
        "report_date",
        "rank",
        "shareholder_name",
        "holding_shares",
        "holding_ratio",
        "change",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_top_shareholders(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.top10_holders()（前十大股东）。未经真实验证——字段名基于
    Tushare 官方文档（ts_code/ann_date/end_date/holder_name/hold_amount/
    hold_ratio/hold_float_ratio/hold_change/holder_type）。旧 adapter
    （get_top_shareholders, tushare_adapter.py:2801）只做了日期列归一。

    rank 同 top10_float_shareholders，由 transform 补算。
    """
    import pandas as pd

    raw = _fetch_by_symbols(pro.top10_holders, start, end, symbols, table="top_shareholders")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "end_date": "report_date",
        "holder_name": "shareholder_name",
        "hold_amount": "holding_shares",
        "hold_ratio": "holding_ratio",
        "hold_change": "change",
        "holder_type": "shareholder_type",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "report_date")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "report_date",
        "rank",
        "shareholder_name",
        "holding_shares",
        "holding_ratio",
        "change",
        "shareholder_type",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


FETCHERS = {
    "shareholder": _fetch_shareholder,
    "top10_float_shareholders": _fetch_top10_float_shareholders,
    "top_shareholders": _fetch_top_shareholders,
}

# 未实现表：
#
# - institution_holdings：旧 adapter（get_institution_holdings,
#   tushare_adapter.py:2859）调的是 pro.institution_holding()。这个方法名
#   在 Tushare Pro 官方文档里找不到对应（不是我们熟悉的标准端点），本轮 IP
#   配额耗尽也没法用真实调用去确认它到底存不存在。与其把一个真实性存疑的
#   端点名字写进新代码，选择不实现——akshare 侧用新浪
#   `stock_fund_stock_holder`（真实验证可用，见
#   sources/_akshare_shareholder.py）覆盖了这张表，tushare 版本留空不影响
#   可用性。
#
# - shareholder_changes：旧 adapter（get_shareholder_changes,
#   tushare_adapter.py:2884）调的是 pro.stk_holdernumber()——和 shareholder
#   表（get_shareholder_data）**完全相同**的端点、完全相同的调用方式，两个
#   方法唯一的区别只有函数名。stk_holdernumber 返回的是"股东人数"
#   （holder_num），跟 shareholder_changes schema 要的 shareholder/
#   change_shares/change_reason/after_shares 这些"股东增减持明细"字段毫无
#   关系。这是旧 adapter 里一处明显的复制粘贴 bug，不是"实现不完整"。本次
#   不沿用这个 bug，也不擅自换成看起来更合适的 pro.stk_holdertrade()（那会
#   是没有旧代码依据的新猜测）——akshare 侧用同花顺
#   `stock_shareholder_change_ths` 覆盖了这张表（真实验证可用，见
#   sources/_akshare_shareholder.py），tushare 版本留空。

# 验证记录（2026-08-04）：3 张已实现表均未做真实 API 验证——Tushare token
# 被 5 个并行 agent session 共享，账号 IP 数量上限（5）已打满，pro_api 调用
# 一律返回"您的IP数量超限"，重试确认非瞬时抖动后按要求停止重试。
