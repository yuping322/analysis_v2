"""corporate_event 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

本域 8 张表里，AKShare 只实现了 restricted_release 这一张。旧 adapter
（akshare_adapter.py 的 AKShareAdapter 类方法，equity_pledge/goodwill/
repurchase/performance_forecast/performance_express/institutional_research
六个方法）全部走东方财富 `_em` 端点（`ak.stock_gpzy_pledge_ratio_detail_em`/
`ak.stock_sy_em`/`ak.stock_repurchase_em`/`ak.stock_yjyg_em`/
`ak.stock_yjkb_em`/`ak.stock_jgdy_tj_em`），这个沙箱的出口代理不放行东方财富
（`push2his.eastmoney.com` 等域名 ProxyError），未实现。stock_pledge_detail
旧 adapter 里没有 akshare 实现（`docs/reference/table_inventory.csv` 该表
sources_implementing 只有 tushare），未实现。

restricted_release 用的不是 AKShareAdapter 类方法（那个也是 `_em`），而是
akshare_adapter.py 里独立的 `get_restricted_release_sina()`
（新浪端点，akshare_adapter.py:5653）。这个独立函数本身调用签名有 bug——传
了 `start_date=`/`end_date=` 两个关键字参数，但真实的
`ak.stock_restricted_release_queue_sina()` 函数签名只有一个 `symbol`
参数（真实调用验证，2026-08-04），旧代码这么调会直接 TypeError。本文件按
真实签名重新实现（按 symbol 逐个查询），不沿用旧代码的错误调用方式。

真实 API 验证（2026-08-04，真实网络调用）：
`ak.stock_restricted_release_queue_sina(symbol="sz000001")` 返回
["代码","名称","解禁日期","解禁数量","解禁股流通市值","上市批次","公告日期"]
共 7 列，8 行数据（平安银行历史解禁记录）。解禁数量/解禁股流通市值的原始
单位是"万股"/"万元"（列名本身写明，非独立数值核对），本文件按此换算成
股/元，未用另一数据源交叉核对过具体数值。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _sina_symbol(symbol: str) -> str:
    """"000001.SZ" -> "sz000001"；"600000.SH" -> "sh600000"（新浪端点原生
    格式，market_data 域 akshare.py::_split_symbol 同款约定，真实调用验证
    可用，见文件头"真实 API 验证"）。"""
    code, _, exchange = symbol.partition(".")
    return f"{exchange.lower()}{code}"


def _fetch_restricted_release(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    """签名比 `_tushare_*.py` 少一个 `pro`（AKShare 没有预建的 client 对象，
    与 `akshare.py::AKShareSinaSource` 的写法一致）：
    `(source, start, end, symbols, adjust)`。"""
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> Any | None:
        raw = ak.stock_restricted_release_queue_sina(symbol=_sina_symbol(symbol))
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["symbol"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="restricted_release")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {"解禁日期": "release_date", "解禁数量": "release_shares", "解禁股流通市值": "release_market_value"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["release_shares"] = pd.to_numeric(df["release_shares"], errors="coerce") * 10000
    df["release_market_value"] = pd.to_numeric(df["release_market_value"], errors="coerce") * 10000
    df["release_ratio"] = pd.NA  # 该端点不提供占比，已知缺口
    df["_source"] = "akshare_sina"
    keep = ["symbol", "release_date", "release_shares", "release_ratio", "release_market_value", "_source"]
    return df[keep]


FETCHERS = {
    "restricted_release": _fetch_restricted_release,
}
