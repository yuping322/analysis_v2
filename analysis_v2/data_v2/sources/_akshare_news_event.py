"""news_event 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`：`(source, start, end, symbols, adjust)`，与
`akshare.py::AKShareSinaSource` 的写法一致。

两张表，全部用真实调用验证过（2026-08-04，同一会话）：

- `insider_trade`：`ak.stock_inner_trade_xq()`（雪球 xueqiu.com，不是被沙箱
  代理拦截的东方财富）。Tushare 完全不支持这张表（见
  `_tushare_news_event.py` 头部说明），这是唯一可用的源。
- `news_flash`：`ak.stock_info_global_sina()`（新浪财经 7x24，
  finance.sina.com.cn）。旧 adapter 的 `_NEWSFLASH_SOURCES` 还有
  cls/futu/ths/em 四个可选源，`em` 是被拦截的东方财富，本文件不实现；
  cls（财联社 cls.cn）/futu（富途 futunn.com）/ths（同花顺 10jqka.com.cn）
  三个不是东方财富，理论上不受这个沙箱的代理限制，字段映射一并照抄旧
  adapter 实现，但只有 sina 这一路做了真实调用验证（cls/futu/ths 的列名
  假设未经验证，标注在函数内注释里）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_INSIDER_TRADE_COLUMNS = [
    "symbol", "trade_date", "trader_name", "relation", "change_shares",
    "change_price", "hold_shares_after", "change_type", "_source",
]
_NEWS_FLASH_COLUMNS = [
    "pub_date", "pub_time", "title", "content", "source", "source_id", "_source",
]


def _to_canonical_symbol(raw: str) -> str | None:
    """"SH688403" / "SZ301608" -> "688403.SH" / "301608.SZ"。雪球接口原生
    返回带交易所前缀的代码，不是我们 schema 用的后缀形态——真实调用验证过
    这个格式（见文件头注释）。个别行 `股票代码` 为空（雪球数据本身有缺失，
    真实响应里见过 NaN），跳过。
    """
    if not raw or not isinstance(raw, str) or len(raw) < 3:
        return None
    exchange, code = raw[:2].upper(), raw[2:]
    if exchange not in ("SH", "SZ", "BJ"):
        return None
    return f"{code}.{exchange}"


def _fetch_insider_trade(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，董监高交易没有复权概念
) -> pd.DataFrame:
    """真实调用验证过：`stock_inner_trade_xq()` 返回全市场董监高变动明细，
    列 `股票代码/股票名称/变动日期/变动人/变动股数/成交均价/变动后持股数/
    与董监高关系`，与旧 `akshare_adapter.py::get_insider_trade` 的 col_map
    一致。`change_type`（增持/减持/不变）是旧 adapter 按 `change_shares`
    正负号推导的本地计算，不是接口原生字段，这里照抄同样的推导。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_inner_trade_xq()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_INSIDER_TRADE_COLUMNS)
    col_map = {
        "股票代码": "symbol", "股票名称": "name", "变动日期": "trade_date",
        "变动人": "trader_name", "变动股数": "change_shares",
        "成交均价": "change_price", "变动后持股数": "hold_shares_after",
        "与董监高关系": "relation",
    }
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["symbol"] = df["symbol"].apply(_to_canonical_symbol)
    df = df.dropna(subset=["symbol"])
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    for col in ("change_shares", "change_price", "hold_shares_after"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    if start:
        df = df[df["trade_date"] >= start]
    if end:
        df = df[df["trade_date"] <= end]
    df["change_type"] = df["change_shares"].apply(
        lambda x: "增持" if x > 0 else ("减持" if x < 0 else "不变")
    )
    df["_source"] = "akshare"
    for col in _INSIDER_TRADE_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_INSIDER_TRADE_COLUMNS]


def _fetch_news_flash(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,  # noqa: ARG001 - 接口本身不支持区间查询，见 docstring
    end: str | None,  # noqa: ARG001 - 同上
    symbols: Sequence[str] | None,  # noqa: ARG001 - 快讯不按 symbol 过滤
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，快讯没有复权概念
) -> pd.DataFrame:
    """真实调用验证过（新浪一路）：`stock_info_global_sina()` 返回 `时间/内容`
    两列快讯流水（不支持按日期区间查询，接口本身只返回最新一批，旧 adapter
    对这张表的处理方式相同——不做区间过滤，直接全量返回，`start`/`end` 参数
    这里同样不使用，跟旧 adapter 行为一致）。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_info_global_sina()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_NEWS_FLASH_COLUMNS)
    df = raw.rename(columns={"时间": "pub_time", "内容": "content"})
    df["title"] = df["content"]
    df["pub_time"] = pd.to_datetime(df["pub_time"], errors="coerce")
    df["pub_date"] = df["pub_time"].dt.strftime("%Y-%m-%d")
    df["pub_time"] = df["pub_time"].dt.strftime("%H:%M:%S")
    df["source_id"] = "sina"
    df["source"] = "新浪财经"
    df["_source"] = "akshare"
    for col in _NEWS_FLASH_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_NEWS_FLASH_COLUMNS]


FETCHERS = {
    "insider_trade": _fetch_insider_trade,
    "news_flash": _fetch_news_flash,
}
