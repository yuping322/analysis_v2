"""news_event 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射全部来自 `data/tushare_adapter.py` 对应方法的真实实现，
不重新猜测；每个函数的 docstring 里单独标出旧代码本身就有的缺口（不是这里
新引入的）。

真实 API 验证范围：**本轮全部未验证**。本会话开始时 Tushare 账号 IP 配额已被
此前会话打满（`您的IP数量超限，最大数量为5个`，与
docs/plans/data_v2_migration_plan_20260803.md P2 执行记录里的已知问题一致，
不是本次新引入的问题），只有 `trading_calendar`（见 `_tushare_auxiliary.py`）
在配额打满前抢到了一次真实调用。这里四张表（analyst_report / eco_calendar /
news_flash / stock_announcement）的实现是对旧 adapter 代码的忠实移植，未经
真实数据验证——需要真实验证时优先跑这几个（预算允许后）。

已知跳过（旧 adapter 里明确标了"Tushare 不支持"）：
- insider_trade：`get_insider_trade` 直接 `return pd.DataFrame()`，日志写
  "not available in Tushare Pro; use AKShare"。AKShare 侧见
  `_akshare_news_event.py`（雪球 `stock_inner_trade_xq`，已用真实调用验证）。
- major_contract：同上，"not available in Tushare Pro; use AKShare"；但
  AKShare 侧走的是 `ak.stock_zdhtmx_em`——东方财富端点，被沙箱代理拦截，
  两条路都不可用，本轮不实现。
- stock_hot_rank / stock_news：`tushare_adapter.py` 里对应方法直接
  `raise NotImplementedError`（不是"返回空表"那种优雅降级，是真没写）。
  AKShare 侧分别是 `ak.stock_hot_rank_em` / `ak.stock_news_em`，同样是被拦截
  的东方财富端点。两张表本轮都不实现。
- news_sentiment_daily / industry_news_sentiment / concept_sentiment：这三个
  方法在 tushare_adapter.py 和 akshare_adapter.py 里都不是真实远程调用——
  原实现是 `from analysis_v2.data.storage import StorageDataSource; return
  ds.get_news_sentiment_daily(...)`（storage.py 已于 P6-B1、2026-08-07 物理
  删除，现改为 `_sentiment_reader.py::_read_sentiment_table()` 直接经
  `StoreManager` 读，语义不变），即读本地已落盘的缓存再转手返回，不是
  向外部 API 发请求。这与 `docs/reference/table_inventory.csv` 里
  `concept_sentiment`/`industry_news_sentiment` 的 `provider_method` 为空
  互相印证（后两者确实没有任何实现）；但 `news_sentiment_daily` 在
  inventory 里被标了 `provider_method=get_news_sentiment_daily`、
  `sources_implementing=akshare,tushare`，这条记录具有误导性——两个"实现"
  都是本地读缓存的转发，不是真实数据源，本轮同样不实现，按无 Source 处理。
- news_raw：两个 adapter 都没有任何 `news_raw` 相关方法（grep 确认）。
- ah_premium：见 `_tushare_auxiliary.py` 头部注释（字段映射不完整 + 配额
  打满 + AKShare 侧被拦截，三重原因跳过）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ...core.date_utils import tushare_date

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_ANALYST_REPORT_COLUMNS = [
    "symbol", "pub_date", "title", "broker", "rating", "url", "_source",
]
_ECO_CALENDAR_COLUMNS = [
    "date", "country", "event", "value", "pre_value", "fore_value",
    "importance", "_source",
]
_NEWS_FLASH_COLUMNS = [
    "pub_date", "pub_time", "title", "content", "source", "source_id", "_source",
]
_STOCK_ANNOUNCEMENT_COLUMNS = [
    "symbol", "announce_date", "title", "category", "url", "_source",
]


def _fill_missing(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df[columns]


def _fetch_analyst_report(  # noqa: PLR0913 - 六参数是 FETCHERS 分发的固定签名
    source: Any,  # noqa: ARG001 - 固定签名占位
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，研报没有复权概念
) -> pd.DataFrame:
    """研报。旧 adapter 的 col_map：`trade_date`→`pub_date`，`title`/`abstr`
    都映射到 `title`——如果 `pro.research_report()` 同时返回这两列，rename 后
    会产生两个同名 `title` 列（pandas 允许，但下游按列名取值会拿到 DataFrame
    而不是 Series）。这是旧代码本身的写法，这里原样照抄，不是这次引入的新
    问题；未做真实调用验证，无法确认 `research_report()` 是否真的会同时
    返回两者。`symbols` 为空时不传 `ts_code`（跟旧 adapter 一致，无参数 =
    不按股票过滤）。
    """
    import pandas as pd  # noqa: PLC0415

    col_map = {
        "trade_date": "pub_date",
        "title": "title",
        "abstr": "title",
        "report_type": "report_type",
        "author": "author",
        "name": "name",
        "ts_code": "symbol",
        "inst_csname": "broker",
        "url": "url",
    }
    frames = []
    call_list: list[str | None] = list(symbols) if symbols else [None]
    for symbol in call_list:
        params: dict[str, str] = {}
        if symbol:
            params["ts_code"] = symbol
        if start:
            params["start_date"] = tushare_date(start)
        if end:
            params["end_date"] = tushare_date(end)
        raw = pro.research_report(**params)
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=_ANALYST_REPORT_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={k: v for k, v in col_map.items() if k in frames[0].columns}
    )
    if "pub_date" not in df.columns:
        df["pub_date"] = pd.NaT
    df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    df["_source"] = "tushare"
    return _fill_missing(df, _ANALYST_REPORT_COLUMNS)


def _fetch_eco_calendar(  # noqa: PLR0913 - 六参数是 FETCHERS 分发的固定签名
    source: Any,  # noqa: ARG001 - 固定签名占位
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,  # noqa: ARG001 - 经济日历不按 symbol 过滤
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，经济日历没有复权概念
) -> pd.DataFrame:
    """经济日历。`pro.eco_cal()` 按单日查询（`date` 参数，不支持区间），
    旧 adapter 的签名就是 `get_eco_calendar(date=None, country=None)`——这里
    按自然日（不是交易日）展开成逐日调用后拼接：经济日历本身不是"只在交易日
    发生"的东西（海外经济数据发布不跟中国交易日历对齐），用自然日区间更
    合适；`core.date_utils.dates_between` 会读本地 `trading_calendar` 缓存
    做交易日过滤，那是"读 data_cache"，Source 不允许这样做（见设计文档
    §4），这里不借用它。`country` 不做过滤（旧 adapter 支持但引擎侧目前
    没有 country 维度的入参通道，等需要时再接）。`importance` 列旧 adapter
    的 col_map 里没有映射（`pro.eco_cal()` 是否返回这一列未知），照抄旧
    代码不映射，写 NA。
    """
    import pandas as pd  # noqa: PLC0415

    col_map = {
        "date": "date", "time": "time", "currency": "currency",
        "country": "country", "event": "event", "value": "value",
        "pre_value": "pre_value", "fore_value": "fore_value",
    }
    if start and end:
        days = [d.strftime("%Y-%m-%d") for d in pd.date_range(start, end)]
    else:
        days = [start or end] if (start or end) else []
    frames = []
    for day in [d for d in days if d]:
        raw = pro.eco_cal(date=tushare_date(day))
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=_ECO_CALENDAR_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    for col in ("value", "pre_value", "fore_value"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df["_source"] = "tushare"
    return _fill_missing(df, _ECO_CALENDAR_COLUMNS)


_NEWS_FLASH_SRC = {
    "sina", "wallstreetcn", "cls", "eastmoney", "10jqka",
    "yuncaijing", "fenghuang", "jinrongjie", "yicai",
}


def _fetch_news_flash(  # noqa: PLR0913 - 六参数是 FETCHERS 分发的固定签名
    source: Any,  # noqa: ARG001 - 固定签名占位
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,  # noqa: ARG001 - 快讯不按 symbol 过滤
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，快讯没有复权概念
) -> pd.DataFrame:
    """快讯。`pro.news(src=..., start_date=, end_date=)`——`src` 是 tushare 自
    定义的枚举字符串（sina/cls/wallstreetcn/eastmoney/... 见上面集合），走
    tushare 自己的官方 API，不是 AKShare 那种网页抓取，不受沙箱代理拦截影响
    （未验证，因为本轮 tushare 配额已打满，见文件头注释）。默认只取 `sina`
    一路（旧 adapter 的默认行为：`sources` 不传时 `src = sources[0] if
    sources else "sina"`，只取第一个，不是遍历全部）——这里保留同样的默认，
    不额外遍历，忠实移植。

    旧 adapter 从未设置 `source` 列（只设置了 `source_id = api_src`），schema
    却同时要求 `source` 和 `source_id` 两列——这是旧代码本身的缺口。这里用
    `api_src` 同时填两列，让 schema 完整，但这是本次移植时的合理选择，不是
    从旧代码里"读"出来的事实，如实标注。
    """
    import pandas as pd  # noqa: PLC0415

    api_src = "sina"
    kwargs: dict[str, str] = {"src": api_src}
    if start:
        kwargs["start_date"] = start
    if end:
        kwargs["end_date"] = end
    raw = pro.news(**kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_NEWS_FLASH_COLUMNS)
    df = raw.rename(
        columns={"datetime": "pub_time", "content": "content", "title": "title"}
    )
    if "pub_time" in df.columns:
        df["pub_date"] = pd.to_datetime(df["pub_time"], errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
    if "title" not in df.columns and "content" in df.columns:
        df["title"] = df["content"].str[:80]
    df["source_id"] = api_src
    df["source"] = api_src  # 旧 adapter 未设置，见上方 docstring
    df["_source"] = "tushare"
    return _fill_missing(df, _NEWS_FLASH_COLUMNS)


def _fetch_stock_announcement(  # noqa: PLR0913 - 六参数是 FETCHERS 分发的固定签名
    source: Any,  # noqa: ARG001 - 固定签名占位
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001 - 固定签名占位，公告没有复权概念
) -> pd.DataFrame:
    """公告。`pro.anns_d(ts_code=, start_date=, end_date=)`。旧 adapter 有一段
    死代码 `if category and "category" not in df.columns: pass`——看起来想在
    `category` 缺失时做点什么，实际什么都没做，`category` 列从未被真正填充。
    这里同样不编造 category 的值，写 NA，跟旧代码的实际行为（而不是看起来
    想做的行为）保持一致。
    """
    import pandas as pd  # noqa: PLC0415

    col_map = {
        "ts_code": "symbol", "name": "name", "title": "title",
        "ann_date": "announce_date", "url": "url",
    }
    call_list: list[str | None] = list(symbols) if symbols else [None]
    frames = []
    for symbol in call_list:
        params: dict[str, str] = {}
        if symbol:
            params["ts_code"] = symbol
        if start:
            params["start_date"] = tushare_date(start)
        if end:
            params["end_date"] = tushare_date(end)
        raw = pro.anns_d(**params)
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame(columns=_STOCK_ANNOUNCEMENT_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if "announce_date" in df.columns:
        df["announce_date"] = pd.to_datetime(
            df["announce_date"], errors="coerce"
        ).dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return _fill_missing(df, _STOCK_ANNOUNCEMENT_COLUMNS)


FETCHERS = {
    "analyst_report": _fetch_analyst_report,
    "eco_calendar": _fetch_eco_calendar,
    "news_flash": _fetch_news_flash,
    "stock_announcement": _fetch_stock_announcement,
}
