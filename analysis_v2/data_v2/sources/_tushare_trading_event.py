"""trading_event 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data_v2/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。

FETCHERS 只有一个 key：dragon_tiger。trading_event 域其余表在 tushare 侧不
实现，原因逐表说明（不是遗漏）：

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
- **limit_stats**：schema 要求聚合统计（limit_up_count/limit_down_count/
  break_upboard_count/break_downboard_count 四个计数列），但旧 adapter 的
  get_limit_stats()（tushare_adapter.py:1767）实际调用的是
  `pro.limit_list_d()`——这与 get_limit_list()/limit_up_pool 是同一个个股
  涨跌停明细端点，返回的是逐股票行，不是按日聚合的计数。这与
  table_inventory.csv 标记为 likely_local_compute=True 的
  limit_data/limit_up_pool/limit_down_pool 三张表性质相同（本任务已被
  指示跳过）：真正的聚合计数需要在本地对涨跌停明细做 groupby 计数，是"本地
  算出来的数据"，不是 Source 该做的远程取数，且不在本次任务范围内。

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


FETCHERS: dict[str, Any] = {
    "dragon_tiger": _fetch_dragon_tiger,
}
