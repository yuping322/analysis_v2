"""trading_event 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。

FETCHERS 覆盖 dragon_tiger + limit_data/limit_up_pool/limit_down_pool/
limit_stats（2026-08-05 补，见下方"涨跌停四张表"）。trading_event 域其余表
在 tushare 侧不实现，原因逐表说明（不是遗漏）：

- **block_trade**：provider_method 是 `get_block_deal`（date+symbol 维度的
  个股大宗交易），但旧 adapter 里这个方法是纯 stub——
  `tushare_adapter.py:1809` 的 `get_block_deal()` 函数体只有
  `return pd.DataFrame()`，不发起任何请求。这不是"字段映射不完整"，是
  "从未实现"，按任务要求不编造。（旧 adapter 另有一个同名相近的
  `get_block_trade()` 方法用 `pro.block_trade()`，但那是 schemas 契约里单独
  的 OperationDef「get_block_trade」，不是 TableDef「block_trade」的
  provider_method，两者是不同的调用路径，不能互相替代。）
- **block_deal_summary**：旧 adapter 的 get_block_deal_summary()
  （tushare_adapter.py:3481）用 `pro.block_trade()` 自己聚合出
  total_count/total_amount/total_volume 三列，与本表 schema 要求的
  index_close/index_change_pct/premium_amount/premium_ratio/discount_amount/
  discount_ratio 完全对不上——7 个非日期字段里只有 total_amount 一个能
  部分对应，其余 6 个（尤其是溢价/折价统计，这张表存在的核心意义）tushare
  的 block_trade 端点根本不提供。akshare 侧（ak.stock_dzjy_sctj()）有完整
  匹配的官方统计接口，tushare 侧不用聚合猜的方式凑数据。
- **dragon_tiger_detail**：schema 要求经纪商粒度（broker/type 两列），但
  旧 adapter 的 get_dragon_tiger_summary()（tushare_adapter.py:1697）只是
  按 ts_code 过滤后的 pro.top_list()——与 dragon_tiger 表同一个端点、同一个
  股票级别粒度，完全没有经纪商买卖明细。tushare 官方确实有经纪商席位数据
  端点（`top_inst`），但旧 adapter 从未使用过，本文件不去调一个代码库里
  从未出现过的端点、自己拼一套映射（那是编造，不是研究）。akshare 侧
  （ak.stock_lhb_stock_detail_em）有旧 adapter 已经在用的真实经纪商明细
  实现，见 _akshare_trading_event.py。

**涨跌停四张表（2026-08-05，真实调用验证，trade_date=20260803）——更正
P4 第一批的错误结论**：上一批把这四张表标记为"本地计算表，不该建
Source"，理由是 schema 要求 first_time/last_time/open_times 这类盘中数据，
`pro.limit_list_d()` 只是"逐股票明细，不是按日聚合"。真实调用后发现这个
结论只对了一半：`limit_list_d()` 确实是逐股票行，但**这些行本身就带
first_time/last_time/open_times/limit_times 这些盘中字段**（Tushare 服务端
用 tick 数据算好的，不是本地能从 stock_daily 的收盘价推出来的——
`stock_daily` 完全不含盘中时间信息）。也就是说这四张表恰恰**不能**用
`source="stock_daily"+transform` 做本地计算，必须走远程调用；`limit_stats`
需要的是"对同一次 `limit_list_d()` 返回结果做本地 groupby 计数"，这是
Source 内部对自己刚拉回来的数据做整形（和 `_fetch_index_spot` 的
groupby-tail 是同一类操作），不是"读取另一张已落盘表再算"，不违反
"Source 不做跨表派生"的约束。

真实返回列（trade_date, ts_code, industry, name, close, pct_chg, amount,
limit_amount, float_mv, total_mv, turnover_ratio, fd_amount, first_time,
last_time, open_times, up_stat, limit_times, limit）。`limit` 只有三个值：
`U`(涨停)/`D`(跌停)/`Z`(炸板——盘中摸过涨停但收盘未封住，`up_stat`/
`limit_times` 这两列只有 U 才有值，D/Z 恒为 NaN)。

已知缺口，不编造：
- `limit_reason`（涨停/跌停原因，题材面文字）：`limit_list_d()` 不提供，
  留空。
- `limit_stats.break_downboard_count`（跌停炸板计数）：真实数据显示 D 行的
  `open_times` 几乎全部 >0（下跌途中正常的分时波动也会让 open_times 计数，
  不是"跌停后打开又没跌停"的信号），用 `open_times>0` 当"跌停炸板"判据会
  把几乎全部跌停股都算进去，明显是错的。`limit_list_d()` 这个端点本身没有
  D 方向的"Z"等价标记，暂时没有可靠信号能算这一列，恒填 0 并在函数里标注，
  不是漏算。

真实 API 验证（本会话，2026-08-04）：
- dragon_tiger（pro.top_list）：真实调用验证（trade_date=20260731，80 行）。
  **发现旧 adapter 的一处死代码**：get_dragon_tiger_list()
  （tushare_adapter.py:1670）里 `df.rename(columns={"buy": "buy_amount",
  "sell": "sell_amount"})`——真实返回列根本没有 "buy"/"sell"，而是
  "l_buy"/"l_sell"（真实列：trade_date, ts_code, name, close, pct_change,
  turnover_rate, amount, l_sell, l_buy, l_amount, net_amount, net_rate,
  amount_rate, float_values, reason）。旧代码这个 rename 从未生效过，
  buy_amount/sell_amount 两列在旧代码路径下永远是 NaN。本文件用真实验证到
  的列名 l_buy/l_sell 重新映射。net_amount/reason 是真实字段本身就同名，
  不需要 rename。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ts_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date  # noqa: PLC0415, TID252

    return tushare_date(d)


_DRAGON_TIGER_COLUMNS = [
    "date",
    "symbol",
    "reason",
    "buy_amount",
    "sell_amount",
    "net_amount",
    "_source",
]


def _fetch_dragon_tiger(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-04）。见文件头注释——修正了旧 adapter buy/sell 死
    代码 rename 为真实字段 l_buy/l_sell。single-day 调用用 trade_date（与
    旧 adapter get_dragon_tiger_list(date) 一致，一次一天）；多天区间时
    tushare top_list 不支持区间参数，逐个交易日调用不在 Source 层做（那是
    编排层职责），这里只透传 start==end 的单日语义，多天由上层按天调度。
    rank 由该表的 TableDef.transform（_assign_rank_within_date）统一补，
    不在这里算。
    """
    import pandas as pd  # noqa: PLC0415

    ts_date = _ts_date(start) or _ts_date(end)
    if not ts_date:
        return pd.DataFrame(columns=_DRAGON_TIGER_COLUMNS)
    raw = pro.top_list(trade_date=ts_date)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_DRAGON_TIGER_COLUMNS)
    df = raw.rename(
        columns={
            "trade_date": "date",
            "ts_code": "symbol",
            "l_buy": "buy_amount",
            "l_sell": "sell_amount",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_DRAGON_TIGER_COLUMNS]


_LIMIT_LIST_RENAME = {
    "trade_date": "date",
    "ts_code": "symbol",
    "turnover_ratio": "turnover_rate",
    "float_mv": "float_mkt_cap",
}


def _fetch_limit_list_raw(pro: Any, ts_date: str) -> pd.DataFrame:
    """`limit_data`/`limit_up_pool`/`limit_down_pool`/`limit_stats` 共用同
    一个远程调用（`pro.limit_list_d()`，单日全市场涨跌停明细），各表只是
    对同一份返回结果做不同的过滤/改列名/聚合——不是四次独立的远程请求。"""
    import pandas as pd  # noqa: PLC0415

    raw = pro.limit_list_d(trade_date=ts_date)
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns=_LIMIT_LIST_RENAME)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    return df


_LIMIT_DATA_COLUMNS = [
    "date", "symbol", "limit_type", "limit_times", "first_time", "last_time",
    "open_times", "turnover_rate", "float_mkt_cap", "_source",
]
_LIMIT_TYPE_MAP = {"U": "up", "D": "down", "Z": "break"}


def _fetch_limit_data(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-05，trade_date=20260803）。三种 limit 状态
    （U/D/Z）都保留，映射成 limit_type=up/down/break（对应本表 TableDef 的
    `aliases=("get_limit_up_pool","get_limit_down_pool")`——这是
    limit_up_pool/limit_down_pool 的底层明细表）。limit_reason 是已知缺口，
    见文件头注释，不编造。"""
    import pandas as pd  # noqa: PLC0415

    ts_date = _ts_date(start) or _ts_date(end)
    if not ts_date:
        return pd.DataFrame(columns=_LIMIT_DATA_COLUMNS)
    df = _fetch_limit_list_raw(pro, ts_date)
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_DATA_COLUMNS)
    df["limit_type"] = df["limit"].map(_LIMIT_TYPE_MAP)
    df["_source"] = "tushare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    for col in _LIMIT_DATA_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_LIMIT_DATA_COLUMNS]


_LIMIT_UP_POOL_COLUMNS = [
    "date", "symbol", "name", "limit_times", "first_limit_time",
    "last_limit_time", "open_times", "limit_reason", "turnover_rate",
    "float_mkt_cap", "pool_type", "_source",
]


def _fetch_limit_up_pool(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-05）。只取 limit=='U' 的行。`pool_type` 这个维度
    在旧 adapter（akshare 侧）对应"今日/昨日/强势/次新"等多个不同股池接口，
    但 tushare 的 `limit_list_d()` 只有一种"当日涨停"口径，固定填
    `pool_type="today"`，不冒充其它池子。"""
    import pandas as pd  # noqa: PLC0415

    ts_date = _ts_date(start) or _ts_date(end)
    if not ts_date:
        return pd.DataFrame(columns=_LIMIT_UP_POOL_COLUMNS)
    df = _fetch_limit_list_raw(pro, ts_date)
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_UP_POOL_COLUMNS)
    df = df[df["limit"] == "U"].copy()
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_UP_POOL_COLUMNS)
    df = df.rename(columns={"first_time": "first_limit_time", "last_time": "last_limit_time"})
    df["limit_reason"] = pd.NA
    df["pool_type"] = "today"
    df["_source"] = "tushare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_LIMIT_UP_POOL_COLUMNS]


_LIMIT_DOWN_POOL_COLUMNS = [
    "date", "symbol", "name", "limit_time", "limit_reason", "turnover_rate", "_source",
]


def _fetch_limit_down_pool(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-05）。只取 limit=='D' 的行。真实数据里 D 行的
    first_time 几乎全是 NaN（跌停封住后不再有"首次触及"这个概念更新，只有
    last_time 稳定有值），limit_time 用 last_time，不用 first_time。"""
    import pandas as pd  # noqa: PLC0415

    ts_date = _ts_date(start) or _ts_date(end)
    if not ts_date:
        return pd.DataFrame(columns=_LIMIT_DOWN_POOL_COLUMNS)
    df = _fetch_limit_list_raw(pro, ts_date)
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_DOWN_POOL_COLUMNS)
    df = df[df["limit"] == "D"].copy()
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_DOWN_POOL_COLUMNS)
    df = df.rename(columns={"last_time": "limit_time"})
    df["limit_reason"] = pd.NA
    df["_source"] = "tushare"
    if symbols:
        df = df[df["symbol"].isin(symbols)]
    return df[_LIMIT_DOWN_POOL_COLUMNS]


_LIMIT_STATS_COLUMNS = [
    "date", "limit_up_count", "limit_down_count", "break_upboard_count",
    "break_downboard_count", "_source",
]


def _fetch_limit_stats(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None,  # noqa: ARG001
) -> pd.DataFrame:
    """真实验证（2026-08-05）。对同一次 limit_list_d() 返回结果按 limit 列
    做本地计数——Source 对自己刚拉回来的数据整形，不是读别的表算衍生数据，
    不违反"Source 不做跨表派生"。break_downboard_count 恒为 0，是已知缺口
    不是漏算，见文件头注释。"""
    import pandas as pd  # noqa: PLC0415

    ts_date = _ts_date(start) or _ts_date(end)
    if not ts_date:
        return pd.DataFrame(columns=_LIMIT_STATS_COLUMNS)
    df = _fetch_limit_list_raw(pro, ts_date)
    if df.empty:
        return pd.DataFrame(columns=_LIMIT_STATS_COLUMNS)
    counts = df["limit"].value_counts()
    return pd.DataFrame(
        {
            "date": [ts_date[:4] + "-" + ts_date[4:6] + "-" + ts_date[6:]],
            "limit_up_count": [int(counts.get("U", 0))],
            "limit_down_count": [int(counts.get("D", 0))],
            "break_upboard_count": [int(counts.get("Z", 0))],
            "break_downboard_count": [0],
            "_source": ["tushare"],
        }
    )


FETCHERS: dict[str, Any] = {
    "dragon_tiger": _fetch_dragon_tiger,
    "limit_data": _fetch_limit_data,
    "limit_up_pool": _fetch_limit_up_pool,
    "limit_down_pool": _fetch_limit_down_pool,
    "limit_stats": _fetch_limit_stats,
}
