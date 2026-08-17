"""money_flow 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。

沙箱网络约束（2026-08-04 真实验证）：AKShare 底层调用东方财富的接口分两类
域名——`push2his.eastmoney.com`（K 线/资金流明细）被出口代理拦截
（ProxyError），`datacenter-web.eastmoney.com` / `data.eastmoney.com`
不受影响，可以正常访问。这与 `data/sources/akshare.py` 头部注释里"这个
沙箱的出口代理不放行东方财富"的表述范围不完全一致——准确说法是只拦
push2his 这一个子域名，其它东财数据接口是通的，**这是本次 money_flow +
macro 域研究中的一个重要发现，供后续集成参考**。

逐表真实验证：
- money_flow（个股资金流，ak.stock_individual_fund_flow）：真实调用返回
  ProxyError，域名是 push2his.eastmoney.com/api/qt/stock/fflow/daykline/get
  ——确认被拦截，不实现。
- north_money（ak.stock_hsgt_hist_em）：真实调用成功，域名是
  datacenter-web.eastmoney.com，返回列与旧 adapter 的 col_map 完全匹配。
- north_holdings（ak.stock_hsgt_individual_em）：真实调用成功（symbol=
  "000001"），域名是 data.eastmoney.com，返回列与旧 adapter 的 col_map
  完全匹配。真实返回数据只到 2024-08-16（该接口似乎已停止更新，是一个
  值得记录的真实发现，不是本文件的 bug）。

`_source` 用 "akshare_eastmoney"（不是 market_data 域用的
"akshare_sina"）——本域真实可用的两张表走的是东财 datacenter-web/
data.eastmoney.com 上游，不是新浪，如实标注来源，不套用别的域名下已经在用
的 `_source` 字符串。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_SOURCE_NAME = "akshare_eastmoney"

# ==================== north_money ====================

_NORTH_MONEY_COLUMNS = [
    "date",
    "net_inflow",
    "sh_north_net_inflow",
    "sz_north_net_inflow",
    "north_net_inflow",
    "south_net_inflow",
    "_source",
]


def _fetch_north_money(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。走 ak.stock_hsgt_hist_em(symbol="北向资金")，
    真实返回列：日期, 当日成交净买额, 买入成交额, 卖出成交额,
    历史累计净买额, 当日资金流入, 当日余额, 持股市值, 领涨股, ...

    与旧 adapter get_north_money() 的 col_map 完全匹配："当日成交净买额"→
    net_inflow。旧 adapter 没有拆分沪/深两腿、也没有南向数据（这个端点
    symbol="北向资金" 本身只返回北向，没有沪/深单独两列，也没有南向）——
    sh_north_net_inflow/sz_north_net_inflow/south_net_inflow/
    north_net_inflow 这四列该端点提供不了，不生造，留空；net_inflow 是唯一
    能真实填上的列。
    """
    import akshare as ak
    import pandas as pd

    raw = ak.stock_hsgt_hist_em(symbol="北向资金")
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_NORTH_MONEY_COLUMNS)

    col_map = {"日期": "date", "当日成交净买额": "net_inflow"}
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    if "date" not in df.columns or "net_inflow" not in df.columns:
        return pd.DataFrame(columns=_NORTH_MONEY_COLUMNS)
    df = df[["date", "net_inflow"]].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["net_inflow"] = pd.to_numeric(df["net_inflow"], errors="coerce")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    for c in (
        "sh_north_net_inflow",
        "sz_north_net_inflow",
        "north_net_inflow",
        "south_net_inflow",
    ):
        df[c] = pd.NA
    df["_source"] = _SOURCE_NAME
    return df[_NORTH_MONEY_COLUMNS]


# ==================== north_holdings ====================

_NORTH_HOLDINGS_COLUMNS = [
    "symbol",
    "date",
    "holding_shares",
    "holding_ratio",
    "hold_amount",
    "change_ratio",
    "_source",
]


def _split_code(symbol: str) -> str:
    """ "000001.SZ" -> "000001"：ak.stock_hsgt_individual_em 的 symbol 只要
    6 位代码，不带交易所后缀。"""
    return symbol.partition(".")[0]


def _fetch_north_holdings(
    source: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04，symbol="000001"）。走
    ak.stock_hsgt_individual_em(symbol=code)，真实返回列：持股日期, 当日收盘价,
    当日涨跌幅, 持股数量, 持股市值, 持股数量占A股百分比, 今日增持股数,
    今日增持资金, 今日持股市值变化——与旧 adapter 的 col_map 完全匹配。

    真实数据只更新到 2024-08-16（本次真实调用观察到的现象，不是本文件的
    实现问题——该接口似乎已经停止更新，如实记录）。
    """
    import akshare as ak
    import pandas as pd

    col_map = {
        "持股日期": "date",
        "持股数量": "holding_shares",
        "持股数量占A股百分比": "holding_ratio",
        "持股市值": "hold_amount",
    }

    def _fetch_one(symbol: str) -> Any | None:
        code = _split_code(symbol)
        raw = ak.stock_hsgt_individual_em(symbol=code)
        if raw is None or raw.empty:
            return None
        raw = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
        keep_cols = [c for c in col_map.values() if c in raw.columns]
        if "date" not in keep_cols:
            return None
        raw = raw[keep_cols].copy()
        raw["symbol"] = symbol
        return raw

    frames: list[Any] = collect_per_symbol(symbols, _fetch_one, table="north_holdings")
    if not frames:
        return pd.DataFrame(columns=_NORTH_HOLDINGS_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    for c in ("holding_shares", "holding_ratio", "hold_amount"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["change_ratio"] = pd.NA
    df["_source"] = _SOURCE_NAME
    keep = [c for c in _NORTH_HOLDINGS_COLUMNS if c in df.columns]
    return df[keep]


FETCHERS = {
    "north_money": _fetch_north_money,
    "north_holdings": _fetch_north_holdings,
}
