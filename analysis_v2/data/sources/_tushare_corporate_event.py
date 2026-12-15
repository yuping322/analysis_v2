"""corporate_event 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射/单位换算优先取自 data/tushare_adapter.py 里对应方法
的真实实现——但本域大半张表的旧方法只做了 `date` 列归一（靠旧系统
`core/store/normalize.py::normalize_for_storage` 的 FIELD_ALIASES/
CHINESE_TO_ENGLISH 兜底做最终字段改名，那是我们不能 import 的旧栈），旧
adapter 本身并没有把 Tushare 原始列名映到新 schema 的字段名。本文件按
Tushare 官方文档字段名 + 旧 adapter 里已经写清楚的部分（如
stock_pledge_detail 的 col_map）重新做了完整映射。

真实 API 验证范围：本轮 Tushare token 撞上账号 IP 数量上限（5 个，5 个并行
agent session 共享同一 token 导致），所有 pro_api 真实调用均返回
"您的IP数量超限"，本文件的 Tushare 字段映射**全部未经真实验证**，基于
Tushare 官方文档字段名 + 旧 adapter 代码线索推断，如实标注在每个函数头部。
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
    """和 tushare.py::TushareSource._call_kwargs 逻辑一致——独立一份，避免
    这批 domain 文件反过来依赖主文件（保持文件是纯函数、无状态）。"""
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


def _fetch_pledge_detail_raw(
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    *,
    table: str,
) -> pd.DataFrame:
    """pro.pledge_detail 不支持逗号拼接多只 ts_code，传入 2+ symbols 时逐只拉取。"""
    import pandas as pd

    from analysis_v2.data._error import collect_per_symbol

    if symbols and len(symbols) > 1:
        frames = collect_per_symbol(
            symbols,
            lambda sym: pro.pledge_detail(**_call_kwargs(start, end, [sym])),
            table=table,
        )
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    raw = pro.pledge_detail(**_call_kwargs(start, end, symbols))
    return raw if raw is not None else pd.DataFrame()


def _fetch_equity_pledge(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.pledge_detail() —— 与 stock_pledge_detail 同一个端点。

    未经真实验证。旧 adapter 的 get_equity_pledge()（tushare_adapter.py:1814）
    只做了日期列归一，没有把 holder_name/pledgor/pledge_amount 等原始列映射
    到新 schema 的 pledgor/pledgee/pledge_shares 等字段——那些映射只存在于
    stock_pledge_detail 对应的 get_pledge_detail()（同一端点，col_map 写得
    很清楚，见 tushare_adapter.py:3959）。本函数复用那份已经在生产验证过的
    col_map，外加 h_total_ratio -> total_pledge_ratio
    （h_total_ratio = 质押股数占总股本比例，equity_pledge schema 独有的
    字段，stock_pledge_detail 不需要所以旧 col_map 没有覆盖，本次按 Tushare
    文档字段含义外推，未做真实验证）。
    """
    import pandas as pd

    raw = _fetch_pledge_detail_raw(pro, start, end, symbols, table="equity_pledge")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "holder_name": "pledgor",
        "pledgor": "pledgee",  # Tushare 原始字段名 pledgor 实际指质权方
        "pledge_amount": "pledge_shares",
        "p_total_ratio": "pledge_ratio",
        "h_total_ratio": "total_pledge_ratio",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["announce_date"] = pd.to_datetime(
        df["announce_date"], format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "announce_date",
        "pledgor",
        "pledgee",
        "pledge_shares",
        "pledge_ratio",
        "total_pledge_ratio",
        "_source",
    ]
    return df[[c for c in keep if c in df.columns]]


def _fetch_goodwill(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.balancesheet(..., fields="ts_code,ann_date,end_date,goodwill")。

    已真实验证：pro.fina_indicator() 不返回 goodwill 列，商誉科目位于资产负债表
    pro.balancesheet()。当传入多个 symbols 时逐只请求避免 Tushare 单次限制。
    """
    import pandas as pd

    from analysis_v2.data._error import collect_per_symbol

    fields = "ts_code,ann_date,end_date,goodwill"
    if symbols:
        def _fetch_one(sym: str) -> Any | None:
            kw = _call_kwargs(start, end, [sym])
            r = pro.balancesheet(fields=fields, **kw)
            return r if r is not None and not r.empty else None

        frames = collect_per_symbol(symbols, _fetch_one, table="goodwill")
        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        raw = pro.balancesheet(fields=fields, **_call_kwargs(start, end, None))
    if raw is None or raw.empty or "goodwill" not in raw.columns:
        return pd.DataFrame()
    df = raw[raw["goodwill"].notna()].copy()
    if df.empty:
        return pd.DataFrame()
    col_map = {"ts_code": "symbol", "end_date": "report_date"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["report_date"] = pd.to_datetime(
        df["report_date"], format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "report_date",
        "goodwill",
        "goodwill_impairment",
        "net_profit",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_institutional_research(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.stk_surv()（机构调研）。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/surv_date/fund_visitors/rece_org/content 等），旧 adapter
    （get_institutional_research, tushare_adapter.py:1979）只做了日期列
    归一，没有把 rece_org/fund_visitors/content 映射到 schema 字段。
    """
    import pandas as pd

    raw = pro.stk_surv(**_call_kwargs(start, end, symbols))
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "surv_date": "survey_date",
        "rece_org": "institution",
        "fund_visitors": "num_participants",
        "content": "summary",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "survey_date" in df.columns:
        df["survey_date"] = pd.to_datetime(
            df["survey_date"], format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "survey_date",
        "institution",
        "num_participants",
        "summary",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_performance_express(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.express()（业绩快报）。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/ann_date/end_date/revenue/n_income/diluted_eps/
    diluted_roe 等）。旧 adapter（get_performance_express,
    tushare_adapter.py:1953）只做了日期列归一。
    """
    import pandas as pd

    raw = pro.express(**_call_kwargs(start, end, symbols))
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "end_date": "period",
        "revenue": "operating_revenue",
        "n_income": "net_profit",
        "diluted_eps": "eps",
        "diluted_roe": "roe",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "announce_date" in df.columns:
        df["announce_date"] = pd.to_datetime(
            df["announce_date"], format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "announce_date",
        "period",
        "operating_revenue",
        "net_profit",
        "eps",
        "roe",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_performance_forecast(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.forecast()（业绩预告）。未经真实验证——字段名基于 Tushare 官方
    文档（ts_code/ann_date/end_date/type/net_profit_min/net_profit_max/
    p_change_min/p_change_max 等）。旧 adapter（get_performance_forecast,
    tushare_adapter.py:1927）只做了日期列归一。
    """
    import pandas as pd

    from analysis_v2.data._error import collect_per_symbol

    if symbols:
        def _fetch_one(sym: str) -> Any | None:
            r = pro.forecast(**_call_kwargs(start, end, [sym]))
            return r if r is not None and not r.empty else None

        frames = collect_per_symbol(symbols, _fetch_one, table="performance_forecast")
        raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    else:
        ts_start = tushare_date(start) if start else None
        ts_end = tushare_date(end) if end else None
        if ts_start and ts_start == ts_end:
            raw = pro.forecast(ann_date=ts_start)
        elif ts_start or ts_end:
            # pro.forecast 严格要求 ann_date 或 ts_code 至少输入一个，按日期逐日查询 ann_date
            d0 = pd.to_datetime(ts_start or ts_end, format="%Y%m%d")
            d1 = pd.to_datetime(ts_end or ts_start, format="%Y%m%d")
            frames = []
            for d in pd.date_range(d0, d1, freq="D"):
                r = pro.forecast(ann_date=d.strftime("%Y%m%d"))
                if r is not None and not r.empty:
                    frames.append(r)
            raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        else:
            raw = pro.forecast()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "end_date": "period",
        "type": "forecast_type",
        "net_profit_min": "net_profit_lower",
        "net_profit_max": "net_profit_upper",
        "p_change_min": "change_ratio_lower",
        "p_change_max": "change_ratio_upper",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "announce_date" in df.columns:
        df["announce_date"] = pd.to_datetime(
            df["announce_date"], format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "announce_date",
        "period",
        "forecast_type",
        "net_profit_lower",
        "net_profit_upper",
        "change_ratio_lower",
        "change_ratio_upper",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_repurchase(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.repurchase()（股票回购）。未经真实验证——字段名基于 Tushare
    官方文档（ts_code/ann_date/vol/amount/high_limit/low_limit/proc）。
    旧 adapter（get_repurchase_data, tushare_adapter.py:1901）只做了日期列
    归一。
    """
    import pandas as pd

    raw = pro.repurchase(**_call_kwargs(start, end, symbols))
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "vol": "repurchase_shares",
        "amount": "repurchase_amount",
        "high_limit": "price_high",
        "low_limit": "price_low",
        "proc": "status",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "announce_date" in df.columns:
        df["announce_date"] = pd.to_datetime(
            df["announce_date"], format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "announce_date",
        "repurchase_shares",
        "repurchase_amount",
        "price_low",
        "price_high",
        "status",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_restricted_release(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.share_float()（限售股解禁）。未经真实验证——字段名基于 Tushare
    官方文档（ts_code/ann_date/float_date/float_share/float_ratio/
    holder_name）。

    旧 adapter（get_restricted_release, tushare_adapter.py:1836）把
    "trade_date" 重命名为 "date"，但 share_float 端点根本不返回
    trade_date（该接口的日期字段是 float_date）——这个 rename 在真实调用里
    是死代码，形同没有设索引。本函数直接用 float_date，不沿用这个疑似
    遗留 bug 的写法。

    release_market_value（解禁市值）没有对应的原始字段，schema 里留空
    （已知缺口，同 market_data 域 amplitude/turnover_rate 的处理方式）。
    """
    import pandas as pd

    raw = pro.share_float(**_call_kwargs(start, end, symbols))
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "float_date": "release_date",
        "float_share": "release_shares",
        "float_ratio": "release_ratio",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "release_date" in df.columns:
        df["release_date"] = pd.to_datetime(
            df["release_date"], format="%Y%m%d", errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [
        "symbol",
        "release_date",
        "release_shares",
        "release_ratio",
        "release_market_value",
        "_source",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_stock_pledge_detail(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,
    manager: Any = None,
) -> pd.DataFrame:
    """pro.pledge_detail()。col_map 直接取自旧 adapter 的
    get_pledge_detail()（tushare_adapter.py:3959），那份映射本身就写得很
    完整、有真实字段注释，可信度高于本文件其它函数——但本轮同样因 IP 配额
    没能重新用真实数据核对。
    """
    import pandas as pd

    raw = _fetch_pledge_detail_raw(pro, start, end, symbols, table="stock_pledge_detail")
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {
        "ts_code": "symbol",
        "ann_date": "announce_date",
        "holder_name": "pledgor",
        "pledgor": "pledgee",
        "pledged_amount": "total_shares_pledged",
        "pledge_amount": "pledge_shares",
        "holding_amount": "total_shares",
        "p_total_ratio": "pledge_ratio",
        "end_date": "pledge_end_date",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["announce_date"] = pd.to_datetime(
        df["announce_date"], format="%Y%m%d", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["announce_date"])
    keep = [
        "symbol",
        "announce_date",
        "pledgor",
        "pledgee",
        "pledge_shares",
        "pledge_ratio",
        "total_shares_pledged",
        "total_shares",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


FETCHERS = {
    "equity_pledge": _fetch_equity_pledge,
    "goodwill": _fetch_goodwill,
    "institutional_research": _fetch_institutional_research,
    "performance_express": _fetch_performance_express,
    "performance_forecast": _fetch_performance_forecast,
    "repurchase": _fetch_repurchase,
    "restricted_release": _fetch_restricted_release,
    "stock_pledge_detail": _fetch_stock_pledge_detail,
}

# 验证记录（2026-08-04）：
# - 全部 8 张表均未做真实 API 验证——本轮 5 个并行 agent session 共享同一个
#   Tushare token，账号 IP 数量上限（5）被打满，pro_api 任何调用都返回
#   "您的IP数量超限，最大数量为5个！"，重试两次（pledge_detail、fund_nav）确认
#   非瞬时抖动后停止重试（遵循"不绕过配额限制"的要求）。
# - stock_pledge_detail 的 col_map 抄自旧 adapter 里已经调试过的
#   get_pledge_detail()（有真实字段注释），可信度最高；equity_pledge 复用
#   同一份 col_map（同一端点）外加 h_total_ratio 外推。
# - goodwill（fina_indicator 端点）、restricted_release（trade_date 死代码）
#   两处标注了对旧 adapter 实现本身的疑虑，未擅自"修正"为没有代码依据的新
#   端点/新字段。
