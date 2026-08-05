"""auxiliary 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`（AKShare 没有预建的 client 对象，每次函数内部
`import akshare as ak` 直接调用，与现有 `akshare.py::AKShareSinaSource` 的写法
一致）：`(source, start, end, symbols, adjust)`。

三张表在这里实现，全部用真实调用验证过（2026-08-04，同一会话）：

- `stock_info`：`ak.stock_profile_cninfo`（巨潮资讯 cninfo.com.cn，不是被沙箱
  代理拦截的东方财富）。逐 symbol 调用（cninfo 这个接口本身要求传 symbol，
  没有全市场一次拉取的形态）。
- `share_structure`：`ak.stock_share_change_cninfo`（同样 cninfo）。
- `margin_trading`：`ak.stock_margin_detail_sse` / `_szse`（上交所/深交所官网
  自己的数据接口，`www.sse.com.cn` / `www.szse.cn`，不是东方财富）——比
  `_tushare_auxiliary.py` 里交易所粒度的 `pro.margin()` 更精细，是真正的
  单只股票级别融资融券明细，字段映射与旧 `akshare_adapter.py::
  get_margin_trading` 一致。

字段名/单位全部来自 `data/akshare_adapter.py` 对应方法的真实实现，不重新猜测。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_STOCK_INFO_COLUMNS = [
    "symbol", "name", "industry", "list_date", "delist_date",
    "special_name", "fetch_date", "_source",
]
_SHARE_STRUCTURE_COLUMNS = [
    "symbol", "fetch_date", "share_type", "share_count", "share_ratio", "_source",
]
_MARGIN_TRADING_COLUMNS = [
    "symbol", "date", "margin_balance", "margin_buy", "margin_repay",
    "short_balance", "short_sell", "_source",
]


def _bare_code(symbol: str) -> str:
    """"000001.SZ" -> "000001"（cninfo/交易所接口原生要求 6 位纯数字代码，
    不带交易所后缀——与 `data/abstract_data_source.py::_normalize_symbol`
    对 akshare 系适配器的约定一致）。"""
    return symbol.split(".", maxsplit=1)[0]


def _profile_field(col: str, value: Any) -> tuple[str, str] | None:
    """把 `stock_profile_cninfo` 一列中文列名匹配到 schema 字段——旧 adapter
    的关键字子串匹配逻辑原样照抄，不是重新设计（见 `_fetch_stock_info`）。
    """
    if "公司" in col and "名称" in col:
        return "name", str(value)
    if "行业" in col:
        return "industry", str(value)
    if "上市" in col and "日期" in col:
        return "list_date", str(value)
    if "退市" in col or "delist" in col.lower():
        return "delist_date", str(value)
    if "ST" in col or "特殊" in col:
        return "special_name", str(value)
    return None


def _parse_profile_row(symbol: str, raw: pd.DataFrame, fetch_date: str) -> dict[str, Any]:
    import pandas as pd  # noqa: PLC0415

    info: dict[str, Any] = {
        "symbol": symbol, "name": None, "industry": None, "list_date": None,
        "delist_date": None, "special_name": None,
    }
    for col in raw.columns:
        value = raw[col].iloc[0]
        if value is None or (isinstance(value, float) and pd.isna(value)):
            continue
        mapped = _profile_field(col, value)
        if mapped is not None:
            info[mapped[0]] = mapped[1]
    info["fetch_date"] = fetch_date
    info["_source"] = "akshare"
    return info


def _fetch_stock_info(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,  # noqa: ARG001 - cninfo 接口不支持按日期过滤，全量返回
    end: str | None,  # noqa: ARG001 - 同上
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，公司信息没有复权概念
) -> pd.DataFrame:
    """真实调用验证过：`stock_profile_cninfo(symbol="000001")` 返回
    `公司名称/所属行业/上市日期` 等 26 列中文字段；字段匹配逻辑见
    `_profile_field`（原样照抄旧 adapter 的关键字子串匹配，不是重新设计）。
    没有 symbols 时无法调用（cninfo 接口要求 symbol），返回空表。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_STOCK_INFO_COLUMNS)
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    rows: list[dict[str, Any]] = []
    for symbol in symbols:
        raw = ak.stock_profile_cninfo(symbol=_bare_code(symbol))
        if raw is None or raw.empty:
            continue
        rows.append(_parse_profile_row(symbol, raw, today))
    if not rows:
        return pd.DataFrame(columns=_STOCK_INFO_COLUMNS)
    return pd.DataFrame(rows)[_STOCK_INFO_COLUMNS]


def _fetch_share_structure(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，股本结构没有复权概念
) -> pd.DataFrame:
    """真实调用验证过：`stock_share_change_cninfo(symbol="000001", ...)`
    返回列含 `总股本/已流通股份/流通受限股份/变动日期`，与旧 adapter
    （`tushare_adapter.py::get_share_structure`——真正走的是 akshare cninfo，
    不是 tushare 原生接口；`akshare_adapter.py::get_share_structure` 是同一份
    逻辑）拆成 total/circulating/restricted 三行的做法一致。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_SHARE_STRUCTURE_COLUMNS)
    frames = []
    for symbol in symbols:
        raw = ak.stock_share_change_cninfo(
            symbol=_bare_code(symbol), start_date="19900101", end_date="20991231"
        )
        if raw is None or raw.empty:
            continue
        total = pd.to_numeric(raw["总股本"], errors="coerce")
        parts = {
            "total": total,
            "circulating": pd.to_numeric(raw["已流通股份"], errors="coerce"),
            "restricted": pd.to_numeric(raw["流通受限股份"], errors="coerce"),
        }
        for share_type, count in parts.items():
            part = pd.DataFrame(
                {
                    "symbol": symbol,
                    "fetch_date": pd.to_datetime(raw["变动日期"], errors="coerce"),
                    "share_type": share_type,
                    "share_count": count,
                    "share_ratio": count / total,
                }
            )
            frames.append(part)
    if not frames:
        return pd.DataFrame(columns=_SHARE_STRUCTURE_COLUMNS)
    result = pd.concat(frames, ignore_index=True)
    result = result.dropna(subset=["fetch_date", "share_count"])
    result["fetch_date"] = result["fetch_date"].dt.strftime("%Y-%m-%d")
    if start:
        result = result[result["fetch_date"] >= start]
    if end:
        result = result[result["fetch_date"] <= end]
    result["_source"] = "akshare"
    return result[_SHARE_STRUCTURE_COLUMNS]


def _margin_col_map() -> dict[str, str]:
    return {
        "信用交易日期": "date",
        "日期": "date",
        "标的证券代码": "symbol",
        "证券代码": "symbol",
        "融资余额": "margin_balance",
        "融资买入额": "margin_buy",
        "融资偿还额": "margin_repay",
        "融券余量": "short_balance",
        "融券卖出量": "short_sell",
    }


def _fetch_margin_trading(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，融资融券没有复权概念
) -> pd.DataFrame:
    """真实调用验证过：`stock_margin_detail_sse(date="20260731")` 返回列
    `信用交易日期/标的证券代码/融资余额/融资买入额/融资偿还额/融券余量/
    融券卖出量`，与旧 `akshare_adapter.py::get_margin_trading` 的 col_map
    一致。这两个接口按单日返回当日全市场明细（不是区间），旧 adapter 循环
    单个交易日调用；这里同样按 `start`（若未给则退化为 `end`）单日取数，
    区间取数留给引擎在编排层按交易日循环调用（与 `stock_daily` 单日/区间
    两种调用形态的处理方式一致）。SSE 用 6 位代码开头判断沪市（'6'/'9'/'688'
    等），非沪市一律走 SZSE——与旧 adapter 的 `is_sh = code.startswith("6")`
    一致，原样照抄。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    date_str = (start or end or pd.Timestamp.today().strftime("%Y-%m-%d")).replace(
        "-", ""
    )
    frames = []
    for fn, suffix in (
        (ak.stock_margin_detail_sse, ".SH"),
        (ak.stock_margin_detail_szse, ".SZ"),
    ):
        raw = fn(date=date_str)
        if raw is None or raw.empty:
            continue
        df = raw.rename(columns={k: v for k, v in _margin_col_map().items() if k in raw.columns})
        if "symbol" in df.columns:
            df["symbol"] = df["symbol"].astype(str).str.zfill(6) + suffix
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=_MARGIN_TRADING_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    if "date" not in df.columns:
        df["date"] = pd.to_datetime(date_str, format="%Y%m%d").strftime("%Y-%m-%d")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    numeric_cols = ["margin_balance", "margin_buy", "margin_repay", "short_balance", "short_sell"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = pd.NA
    df["_source"] = "akshare"
    return df[_MARGIN_TRADING_COLUMNS]


FETCHERS = {
    "stock_info": _fetch_stock_info,
    "share_structure": _fetch_share_structure,
    "margin_trading": _fetch_margin_trading,
}
