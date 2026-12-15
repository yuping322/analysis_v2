"""fund 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射优先取自 data/tushare_adapter.py 里对应方法的真实
实现；fund_portfolio 的映射旧 adapter 已经写得很完整（含真实字段注释），
直接复用。其余表的映射按 Tushare 官方文档字段名补全（旧 adapter 大多只做了
日期列归一，没有把 Tushare 原始列名映到新 schema 字段名）。

真实 API 验证范围：见文件末尾"验证记录"——本轮 Tushare token 撞上账号 IP
数量上限，全部 8 张表均未做真实调用验证。

convert_bond_hist 需要先读 convert_bond_list 拿可转债代码列表，函数签名比
其它表多一个 manager 参数（主会话整合时传入 StoreManager 实例）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.date_utils import shanghai_today, tushare_date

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


def _fetch_etf_list(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_basic(market="E")。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/name/management/custodian/fund_type/list_date 等）。旧
    adapter（get_etf_list, tushare_adapter.py:2189）原样返回，没有做列名
    映射。
    """
    import pandas as pd

    raw = pro.fund_basic(market="E")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {"ts_code": "etf_code", "list_date": "listing_date"}
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "listing_date")
    df["fetch_date"] = shanghai_today()
    df["_source"] = "tushare"
    keep = [
        "etf_code",
        "name",
        "fund_type",
        "management",
        "custodian",
        "listing_date",
        "fetch_date",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_etf_hist(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_daily(ts_code=...)。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/trade_date/open/high/low/close/vol/amount/pct_chg），
    结构与 pro.daily() 同属"日线"家族。vol/amount 的手->股、千元->元换算
    沿用 stock_daily 已验证过的同家族端点惯例（见 data/sources/tushare.py
    头部注释），本表未独立用真实数据核对过，如果 fund_daily 实际单位口径
    不同，这里会算错，需要之后补真实验证。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame()
    frames = []
    for etf_code in symbols:
        raw = pro.fund_daily(
            ts_code=etf_code,
            **{
                k: v
                for k, v in _call_kwargs(start, end, None).items()
                if k != "ts_code"
            },
        )
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {"ts_code": "etf_code", "trade_date": "date", "vol": "volume"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df = _normalize_ymd_col(df, "date")
    df["volume"] = df["volume"] * 100
    df["amount"] = df["amount"] * 1000
    df["_source"] = "tushare"
    keep = [
        "etf_code",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_fund_nav(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_nav(ts_code=...)。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/ann_date/nav_date/unit_nav/accum_nav）。daily_return
    没有对应原始字段，Tushare 不直接提供——由
    schemas/contracts/fund.py::_fill_fund_nav_daily_return（transform）用
    nav 逐日 pct_change 补算，不在这里算（Source 不做派生列计算）。
    """
    import pandas as pd

    raw = pro.fund_nav(**_call_kwargs(start, end, symbols))
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "fund_code",
        "nav_date": "date",
        "unit_nav": "nav",
        "accum_nav": "acc_nav",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "date")
    df["_source"] = "tushare"
    keep = ["fund_code", "date", "nav", "acc_nav", "daily_return", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_fund_portfolio(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_portfolio(ts_code=fund_code)。col_map 直接取自旧 adapter
    的 get_fund_portfolio()（tushare_adapter.py:2369），该方法的注释里写
    明了真实返回列（ts_code, ann_date, end_date, symbol, mkv, amount,
    stk_mkv_ratio），可信度高于本文件其它函数，但同样受本轮 IP 配额限制
    未能重新用真实数据核对。fund_portfolio 逐基金查询，不支持批量 ts_code，
    这里循环 symbols 逐个请求。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame()
    frames = []
    for fund_code in symbols:
        raw = pro.fund_portfolio(ts_code=fund_code)
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {
        "ts_code": "fund_code",
        "ann_date": "date",
        "mkv": "market_value",
        "amount": "shares",
        "stk_mkv_ratio": "weight",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df = _normalize_ymd_col(df, "date")
    df["_source"] = "tushare"
    keep = [
        "fund_code",
        "date",
        "symbol",
        "weight",
        "shares",
        "market_value",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_lof_list(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_basic(market="O")。未经真实验证。旧 adapter
    （get_lof_list, tushare_adapter.py:2406）就是这么调的——market="O"
    通常表示场外基金而不是 LOF，但这是旧代码的原样行为，未在此擅自换成
    market="E" + type 过滤（那会是没有代码依据的新猜测）。若实际返回里
    LOF 占比很低甚至没有，说明这确实是旧 adapter 的一个选错端点的 bug，
    需要后续用真实数据验证后再调整。
    """
    import pandas as pd

    raw = pro.fund_basic(market="O")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {"ts_code": "lof_code", "list_date": "listing_date"}
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "listing_date")
    df["fetch_date"] = shanghai_today()
    df["_source"] = "tushare"
    keep = ["lof_code", "name", "listing_date", "fetch_date", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_fund_list(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.fund_basic()（无 market 过滤，全量）。col_map 直接取自旧
    adapter 的 get_fund_list()（tushare_adapter.py:2419），该方法已经把
    Tushare 原始列映射到 schema 字段名，可信度较高。
    """
    import pandas as pd

    raw = pro.fund_basic()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "fund_code",
        "issue_date": "issue_date",
        "found_date": "found_date",
        "invest_type": "invest_type",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "type" in df.columns and "fund_type" not in df.columns:
        df["fund_type"] = df["type"]
    df = _normalize_ymd_col(df, "issue_date")
    df = _normalize_ymd_col(df, "found_date")
    df["fetch_date"] = shanghai_today()
    df["_source"] = "tushare"
    keep = [
        "fund_code",
        "name",
        "fund_type",
        "management",
        "custodian",
        "issue_date",
        "found_date",
        "invest_type",
        "fetch_date",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_convert_bond_list(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.cb_basic()。未经真实验证——字段名基于 Tushare 官方文档
    （ts_code/bond_short_name/stk_code/stk_short_name/list_date）。旧
    adapter（get_convert_bond_list, tushare_adapter.py:2331）原样返回，
    没有做列名映射。
    """
    import pandas as pd

    raw = pro.cb_basic()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "bond_code",
        "bond_short_name": "bond_name",
        "stk_code": "stock_code",
        "stk_short_name": "stock_name",
        "list_date": "listing_date",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "listing_date")
    df["fetch_date"] = shanghai_today()
    df["_source"] = "tushare"
    keep = [
        "bond_code",
        "bond_name",
        "stock_code",
        "stock_name",
        "listing_date",
        "fetch_date",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_convert_bond_hist(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.cb_daily(ts_code=...)。未经真实验证——字段名基于 Tushare 官方
    文档、结构比照 pro.daily()（同属日线家族）。vol/amount 的手->股、
    千元->元换算同样是沿用同家族惯例的假设，未独立核对。

    依赖模式（合法，不是本地计算）：symbols 为空时，从已落盘的
    convert_bond_list 里读可转债代码列表，再据此发起 cb_daily 请求——见
    docs/reference/table_inventory.csv 里 convert_bond_hist 的
    reads_other_table_as_dependency=True。manager 由主会话整合时传入。
    """
    import pandas as pd

    bond_codes = list(symbols) if symbols else []
    if not bond_codes and manager is not None:
        listing = manager.read("convert_bond_list")
        if listing is not None and not listing.empty and "bond_code" in listing.columns:
            bond_codes = sorted(listing["bond_code"].dropna().unique().tolist())
    if not bond_codes:
        return pd.DataFrame()

    kwargs = {k: v for k, v in _call_kwargs(start, end, None).items() if k != "ts_code"}
    from analysis_v2.data._error import collect_per_symbol

    if len(bond_codes) > 1:
        frames = collect_per_symbol(
            bond_codes,
            lambda code: pro.cb_daily(ts_code=code, **kwargs),
            table="convert_bond_hist",
        )
        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        raw = pro.cb_daily(ts_code=bond_codes[0], **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "trade_date": "date",
        "vol": "volume",
        "pct_chg": "change_pct",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df = _normalize_ymd_col(df, "date")
    df["volume"] = df["volume"] * 100
    df["amount"] = df["amount"] * 1000
    keep = [
        "symbol",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "change",
        "change_pct",
        "pre_close",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


FETCHERS = {
    "etf_list": _fetch_etf_list,
    "etf_hist": _fetch_etf_hist,
    "fund_nav": _fetch_fund_nav,
    "fund_portfolio": _fetch_fund_portfolio,
    "lof_list": _fetch_lof_list,
    "fund_list": _fetch_fund_list,
    "convert_bond_list": _fetch_convert_bond_list,
    "convert_bond_hist": _fetch_convert_bond_hist,
}

# 验证记录（2026-08-04）：全部 8 张表均未做真实 API 验证——Tushare token 被
# 5 个并行 agent session 共享，账号 IP 数量上限（5）已打满，pro_api 调用一律
# 返回"您的IP数量超限"，重试确认非瞬时抖动后按要求停止重试。
# fund_portfolio 的字段映射抄自旧 adapter 里已经调试过、带真实字段注释的
# get_fund_portfolio()，可信度最高；lof_list 沿用旧 adapter 的
# market="O" 选择但标注了对该选择本身的疑虑；etf_hist/convert_bond_hist 的
# 手/千元单位换算是"同属日线家族"的类比假设，不是独立验证结论。
