"""auxiliary 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`（AKShare 没有预建的 client 对象，每次函数内部
`import akshare as ak` 直接调用，与现有 `akshare.py::AKShareSinaSource` 的写法
一致）：`(source, start, end, symbols, adjust)`。

四张表在这里实现，全部用真实调用验证过：

- `stock_info`：`ak.stock_profile_cninfo`（巨潮资讯 cninfo.com.cn，不是被沙箱
  代理拦截的东方财富）。逐 symbol 调用（cninfo 这个接口本身要求传 symbol，
  没有全市场一次拉取的形态）。
- `share_structure`：`ak.stock_share_change_cninfo`（同样 cninfo）。
- `margin_trading`：`ak.stock_margin_detail_sse` / `_szse`（上交所/深交所官网
  自己的数据接口，`www.sse.com.cn` / `www.szse.cn`，不是东方财富）——比
  `_tushare_auxiliary.py` 里交易所粒度的 `pro.margin()` 更精细，是真正的
  单只股票级别融资融券明细，字段映射与旧 `akshare_adapter.py::
  get_margin_trading` 一致。
- `ah_premium`（2026-08-05 补，见下方"网络复测"）：`ak.stock_zh_ah_spot_em()`
  ——东方财富接口，之前判断被沙箱代理拦截，复测发现其实能连通，见下方说明。

字段名/单位全部来自 `data/akshare_adapter.py` 对应方法的真实实现，不重新猜测。

**网络复测（2026-08-05）——更正之前"东方财富被代理拦截"的结论**：
`docs/plans/data_v2_migration_plan_20260803.md` P3/P4 之前记录过
`push2his.eastmoney.com`（及一批 `_em` 后缀接口，包括本文件新增的
`stock_zh_ah_spot_em`）连接超时/挂起，判断是这个沙箱出口代理拦截了东方财富
域名。用户要求重新测试后发现：直接用 `requests` 带明确 `timeout` 参数请求
同样的东方财富域名（`push2his.eastmoney.com`/`emappdata.eastmoney.com`）
能正常拿到数据，`ak.stock_zh_a_hist`/`ak.stock_hot_rank_em`/
`ak.stock_zdhtmx_em`/`ak.stock_zh_ah_spot_em` 真实调用也都成功——之前的
"代理拦截"结论不成立，更可能是之前测试时机赶上瞬时网络抖动或
`timeout 20` 卡在了 akshare 内部某次重试/退避上，不是持续性的策略拦截。
这里如实记录更正，不删除之前的记录（`docs/plans/...` 里的历史记录保留，
新加"复测"说明）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_TRADING_CALENDAR_COLUMNS = ["date", "is_trading_day", "fetch_date", "_source"]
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

    def _fetch_one(symbol: str) -> dict[str, Any] | None:
        raw = ak.stock_profile_cninfo(symbol=_bare_code(symbol))
        if raw is None or raw.empty:
            return None
        return _parse_profile_row(symbol, raw, today)

    rows: list[dict[str, Any]] = collect_per_symbol(
        symbols, _fetch_one, table="stock_info"
    )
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

    def _fetch_one(symbol: str) -> list[Any] | None:
        raw = ak.stock_share_change_cninfo(
            symbol=_bare_code(symbol), start_date="19900101", end_date="20991231"
        )
        if raw is None or raw.empty:
            return None
        total = pd.to_numeric(raw["总股本"], errors="coerce")
        parts = {
            "total": total,
            "circulating": pd.to_numeric(raw["已流通股份"], errors="coerce"),
            "restricted": pd.to_numeric(raw["流通受限股份"], errors="coerce"),
        }
        return [
            pd.DataFrame(
                {
                    "symbol": symbol,
                    "fetch_date": pd.to_datetime(raw["变动日期"], errors="coerce"),
                    "share_type": share_type,
                    "share_count": count,
                    "share_ratio": count / total,
                }
            )
            for share_type, count in parts.items()
        ]

    frames = [
        part
        for parts in collect_per_symbol(symbols, _fetch_one, table="share_structure")
        for part in parts
    ]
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


_AH_PREMIUM_COLUMNS = [
    "symbol", "date", "a_price", "h_price", "exchange_rate", "premium_rate", "_source",
]


def _guess_exchange_suffix(code: str) -> str:
    """6 位裸代码猜交易所后缀：6 开头沪市，其余深市（与
    `_akshare_index_industry.py::_guess_exchange_suffix` 同款写法，A 股
    场景下足够）。"""
    return "SH" if code.startswith("6") else "SZ"


def _fetch_ah_premium(
    source: Any,  # noqa: ARG001 - 固定签名占位
    start: str | None,  # noqa: ARG001 - 实时快照接口，不支持历史区间
    end: str | None,  # noqa: ARG001 - 同上
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，AH 溢价没有复权概念
) -> pd.DataFrame:
    """真实调用验证（2026-08-05）：`ak.stock_zh_ah_spot_em()` 返回
    `名称/H股代码/最新价-HKD/A股代码/最新价-RMB/比价/溢价` 等列（不含
    H股简称，旧 `akshare_adapter.py::get_ah_premium` 的 col_map 里
    "H股简称"这个字段名是错的，真实列就是"名称"一列，本文件不沿用那份
    映射）。这是全市场实时快照（不是历史时间序列，旧 adapter 自己的
    docstring 也这么写），`date` 用取数当天日期，不是逐日历史。

    `exchange_rate`（HKD/CNY 汇率）这一列 akshare 不直接提供——"比价"/"溢价"
    是 akshare 服务端已经算好的比价结果，反推汇率是自己做派生计算，Source
    不做这个，`exchange_rate` 留空，是已知缺口不是遗漏。`premium_rate` 直接
    用"溢价"原始值，不重新计算。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_zh_ah_spot_em()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_AH_PREMIUM_COLUMNS)
    df = raw.rename(
        columns={"最新价-RMB": "a_price", "最新价-HKD": "h_price", "溢价": "premium_rate"}
    )
    df["symbol"] = df["A股代码"].astype(str).apply(
        lambda code: f"{code}.{_guess_exchange_suffix(code)}"
    )
    df["date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["exchange_rate"] = pd.NA
    df["_source"] = "akshare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_AH_PREMIUM_COLUMNS]


def _fetch_trading_calendar(
    source: Any,  # noqa: ARG001 - 固定签名占位，交易日历不需要 source
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,  # noqa: ARG001 - 全市场表，不按 symbol 过滤
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，日历没有复权概念
) -> pd.DataFrame:
    """全市场交易日历——`ak.tool_trade_date_hist_sina()`（新浪）。

    2026-08-14 补。此前 `trading_calendar` 只有 Tushare 实现，而它是全链路的
    门控表：`factor_batch` 会拿它过滤日期，日历落后于行情时整批因子计算会被
    滤成空。Tushare 在出口 IP 会漂的环境下不可用，等于让一张基础表把整条链路
    卡死——所以补上不依赖 token 的 akshare 路径。

    **与 Tushare 版的语义差异（重要）**：`pro.trade_cal()` 返回开市日**和**
    休市日（带 `is_open` 0/1），新浪这个接口**只返回开市日**（实测 8797 行，
    全部是交易日）。schema 声明了 `is_trading_day` 布尔列，所以这里按请求的
    日期区间补齐休市日：区间内出现在新浪列表里的记 True，其余记 False。
    不传区间时只写新浪给出的开市日（无法凭空知道边界外该补到哪）。
    """
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.tool_trade_date_hist_sina()
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_TRADING_CALENDAR_COLUMNS)

    open_days = set(pd.to_datetime(raw["trade_date"]).dt.strftime("%Y-%m-%d"))

    if start and end:
        all_days = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    else:
        all_days = pd.Index(sorted(open_days))

    df = pd.DataFrame({"date": list(all_days)})
    df["is_trading_day"] = df["date"].isin(open_days)
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "akshare"
    return df[_TRADING_CALENDAR_COLUMNS]


FETCHERS = {
    "stock_info": _fetch_stock_info,
    "share_structure": _fetch_share_structure,
    "margin_trading": _fetch_margin_trading,
    "ah_premium": _fetch_ah_premium,
    "trading_calendar": _fetch_trading_calendar,
}
