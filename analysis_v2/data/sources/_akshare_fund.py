"""fund 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`：`(source, start, end, symbols, adjust)`。

本域 8 张表里，4 张实现：etf_list、etf_hist、convert_bond_list、
convert_bond_hist——全部用真实调用验证过（2026-08-04）。其余 4 张
（fund_nav、fund_portfolio、lof_list）旧 adapter 走的是东方财富
`_em`/`fund.eastmoney.com` 端点（`ak.fund_etf_fund_info_em`/
`ak.fund_portfolio_hold_em`/`ak.fund_lof_spot_em`），被沙箱代理拦截，未实现；
fund_list 旧 adapter 自己就说明"AKShare 没有全量公募基金 API 支持"，未实现。

真实 API 验证（2026-08-04，真实网络调用）：

- etf_list：`ak.fund_etf_category_sina(symbol="ETF基金")`
  （不是旧 adapter 用的 `fund_etf_category_sina()` 无参调用——真实签名要求
  传 symbol 分类，试了 "ETF基金" 能跑通，返回 1618 行）。返回列是
  ["代码","名称","最新价","涨跌额","涨跌幅","买入","卖出","昨收","今开",
  "最高","最低","成交量","成交额"]——**这是实时行情快照，不是基金元数据**，
  fund_type/management/custodian/listing_date 这些 schema 字段该端点根本
  不提供（已知缺口，旧 adapter 的 get_etf_list 同样只是原样转发这份行情数据，
  从没真正填过这些字段）。
- etf_hist：`ak.fund_etf_hist_sina(symbol="sh510300")`
  （akshare_adapter.py 里独立函数 get_etf_hist_sina 用的端点，不是
  AKShareAdapter 类方法那个 `_em` 版本）。真实返回 3448 行，列
  ["date","open","high","low","close","volume","amount","postVol","postAmt"]
  ——比东财版本字段更全（含 amount），postVol/postAmt（盘后成交）丢弃不用。
- convert_bond_list：`ak.bond_cb_jsl()`（集思录 jsl.com，不是东方财富）。
  真实返回 30 行 23 列，含 ["代码","转债名称","正股代码","正股名称", ...]；
  没有上市日期字段（该端点是"当前存量可转债概览"，不含发行历史），
  listing_date 留空（已知缺口）。
- convert_bond_hist：旧 adapter 的 `get_convert_bond_hist` 调用
  `ak.bond_cb_adj_logs_jsl(symbol=...)`——真实验证返回**空 DataFrame（0
  列）**，且函数名含义是"转股价调整记录"，根本不是日线行情，schema 要的
  open/high/low/close/volume 这类 OHLCV 字段这个端点从来就没有——旧 adapter
  这里选错了端点，是真实 bug，不沿用。改用
  `ak.bond_zh_hs_cov_daily(symbol="sh010107")`（新浪可转债日线，真实验证
  返回 4806 行，列 ["date","open","high","low","close","volume"]，无
  amount/change/change_pct/pre_close，已知缺口）——这是研究旧 adapter 发现
  其实现有误后，换用同一 akshare_adapter.py 文件里能找到线索的真实可用替代
  端点，不是凭空新增数据源。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _split_symbol(symbol: str) -> tuple[str, str]:
    """"000001.SZ" -> ("sz", "000001")；market_data 域 akshare.py 同款约定。"""
    code, _, exchange = symbol.partition(".")
    return exchange.lower(), code


def _cb_exchange_prefix(bond_code: str) -> str:
    """可转债代码前缀区分交易所：'11' 开头沪市，'12' 开头深市——这是市场
    惯例（沪市转债 110xxx/113xxx，深市转债 123xxx/127xxx 等），不是本表独有
    的猜测；未用真实数据逐个核对过全部前缀区间。"""
    return "sh" if bond_code.startswith("11") else "sz"


def _fetch_etf_list(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.fund_etf_category_sina(symbol="ETF基金")
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"代码": "etf_code", "名称": "name"})
    df["etf_code"] = df["etf_code"].astype(str)
    df["fund_type"] = pd.NA
    df["management"] = pd.NA
    df["custodian"] = pd.NA
    df["listing_date"] = pd.NA
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "akshare_sina"
    keep = ["etf_code", "name", "fund_type", "management", "custodian", "listing_date", "fetch_date", "_source"]
    return df[keep]


def _fetch_etf_hist(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()
    frames = []
    for etf_code in symbols:
        exchange, code = _split_symbol(etf_code)
        raw = ak.fund_etf_hist_sina(symbol=f"{exchange}{code}")
        if raw is None or raw.empty:
            continue
        raw = raw.copy()
        raw["etf_code"] = etf_code
        frames.append(raw)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    df["_source"] = "akshare_sina"
    keep = ["etf_code", "date", "open", "high", "low", "close", "volume", "amount", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_convert_bond_list(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.bond_cb_jsl()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {"代码": "bond_code", "转债名称": "bond_name", "正股代码": "stock_code", "正股名称": "stock_name"}
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["listing_date"] = pd.NA
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "akshare_jsl"
    keep = ["bond_code", "bond_name", "stock_code", "stock_name", "listing_date", "fetch_date", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_convert_bond_hist(  # noqa: C901, PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,
) -> pd.DataFrame:
    """依赖模式（合法，不是本地计算）：symbols 为空时从已落盘的
    convert_bond_list 读可转债代码列表——见
    docs/reference/table_inventory.csv 的 reads_other_table_as_dependency。
    manager 由主会话整合时传入。"""
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    bond_codes = list(symbols) if symbols else []
    if not bond_codes and manager is not None:
        listing = manager.read("convert_bond_list")
        if listing is not None and not listing.empty and "bond_code" in listing.columns:
            bond_codes = sorted(listing["bond_code"].dropna().unique().tolist())
    if not bond_codes:
        return pd.DataFrame()

    frames = []
    for bond_code in bond_codes:
        code = str(bond_code)
        sina_symbol = f"{_cb_exchange_prefix(code)}{code}"
        raw = ak.bond_zh_hs_cov_daily(symbol=sina_symbol)
        if raw is None or raw.empty:
            continue
        raw = raw.copy()
        raw["symbol"] = code
        frames.append(raw)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if start:
        df = df[df["date"] >= start]
    if end:
        df = df[df["date"] <= end]
    keep = [
        "symbol", "date", "open", "high", "low", "close", "volume", "amount",
        "change", "change_pct", "pre_close",
    ]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


FETCHERS = {
    "etf_list": _fetch_etf_list,
    "etf_hist": _fetch_etf_hist,
    "convert_bond_list": _fetch_convert_bond_list,
    "convert_bond_hist": _fetch_convert_bond_hist,
}
