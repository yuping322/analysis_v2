"""auxiliary 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射/单位换算来自 data/tushare_adapter.py 里对应方法的真实
实现（已在生产验证过），本文件不重新猜测；有出入的地方在各函数 docstring
里单独说明。

真实 API 验证范围（2026-08-04）：
- trading_calendar：`pro.trade_cal()` 真实调用一次，返回列
  `exchange/cal_date/is_open/pretrade_date`，与本文件字段假设一致 —— 已验证。
- margin_trading：本会话开始时 Tushare 账号 IP 配额已被此前会话打满
  （`您的IP数量超限，最大数量为5个`，与
  docs/plans/data_v2_migration_plan_20260803.md P2 执行记录里的已知问题一致），
  未能真实调用验证；字段映射照抄旧 adapter 的 `pro.margin(ts_code=...)` 调用
  方式，包括其"传 ts_code 给按交易所汇总的 margin 端点"这个未经验证的假设
  ——旧 adapter 本身就是这样调的，这里原样保留，不是本次新增的猜测。

已知跳过：
- ah_premium：旧 tushare adapter 的 `get_ah_premium` 只把 `trade_date` 重命名为
  `date`，`ah_daily()` 返回的原始字段从未被映射到 schema 要求的
  `a_price/h_price/exchange_rate/premium_rate`——这是旧代码本身的缺口，不是
  遗漏抄漏。本轮 Tushare 配额打满、AKShare 的对应实现
  （`ak.stock_zh_ah_spot_em`）又是被沙箱代理拦截的东方财富端点，两条路都
  无法用真实数据核实 `ah_daily()` 的实际返回字段，为避免编造字段映射，
  ah_premium 本轮不实现。见
  docs/plans/data_v2_migration_plan_20260803.md P4 执行记录。
- stock_info：tushare 的 `pro.stock_basic()` 字段映射简单可信
  （`ts_code/name/industry/list_date/delist_date` 直接对应 schema），但本轮
  被同一个 IP 配额问题挡住，没有真实调用验证。AKShare 一侧（cninfo）已经
  真实验证通过，见 `_akshare_auxiliary.py`——因为 stock_info 已经有一个真实
  验证过的源，这里暂不补 tushare 版本，避免在配额允许之前引入一份完全没有
  实测过的第二个源。需要时可参照 `data/tushare_adapter.py::get_stock_info`
  直接补上（`pro.stock_basic(fields="ts_code,name,industry,list_date,
  delist_date")`）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

from ...core.date_utils import tushare_date

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

_TRADING_CALENDAR_COLUMNS = ["date", "is_trading_day", "fetch_date", "_source"]
_MARGIN_TRADING_COLUMNS = [
    "symbol",
    "date",
    "margin_balance",
    "margin_buy",
    "margin_repay",
    "short_balance",
    "short_sell",
    "_source",
]


def _call_kwargs(
    start: str | None, end: str | None, symbols: Sequence[str] | None
) -> dict[str, str]:
    """和 tushare.py::TushareSource._call_kwargs 逻辑一致——这里独立一份，
    避免这批 domain 文件反过来依赖主文件（保持文件是纯函数、无状态）。"""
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


def _fetch_trading_calendar(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """全市场交易日历（上交所 SSE），不按 symbol 过滤。

    旧 `get_trading_calendar` 只返回开市日的 `DatetimeIndex`（配合
    `TableDef.result_type="datetime_index"` 的读取层语义）——那是"过滤+转型"，
    是读取层的职责。这里落盘用的 Source 保留全部日历行（开市/休市都写），
    因为 schema 本身声明了 `is_trading_day` 布尔列，只写开市日会丢失"哪些是
    休市日"这个信息，且下游按需自己转 DatetimeIndex 更简单。

    真实调用验证过（2026-08-04）：`pro.trade_cal(exchange="SSE", ...)` 返回
    `exchange/cal_date/is_open/pretrade_date`，与下面的重命名假设一致。
    """
    import pandas as pd

    kwargs = _call_kwargs(start, end, symbols=None)
    kwargs.pop("ts_code", None)  # trade_cal 不支持 ts_code
    raw = pro.trade_cal(exchange="SSE", **kwargs)
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_TRADING_CALENDAR_COLUMNS)
    df = raw.rename(columns={"cal_date": "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["is_trading_day"] = df["is_open"] == 1
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_TRADING_CALENDAR_COLUMNS]


def _fetch_margin_trading(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """融资融券。旧 adapter 按单只股票调用 `pro.margin(ts_code=..., ...)`，
    返回字段按交易所汇总（`rzye/rzmre/rzche/rqyl/rqmc` 等），`exchange_id`
    （'SSE'/'SZSE'）被重命名为 `symbol` 并归一成 'SSE.SH'/'SZSE.SZ'——不是
    真正的单只股票粒度，是交易所粒度，旧代码原样如此，这里原样照抄，不是
    本次引入的新行为。`symbols` 逐个循环请求（与旧 adapter 单 symbol 签名
    一致），未做真实调用验证（见文件头注释，配额打满）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_MARGIN_TRADING_COLUMNS)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.margin(**_call_kwargs(start, end, symbols=[symbol]))
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="margin_trading")
    if not frames:
        return pd.DataFrame(columns=_MARGIN_TRADING_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={
            "trade_date": "date",
            "rzye": "margin_balance",
            "rzmre": "margin_buy",
            "rzche": "margin_repay",
            "rqyl": "short_balance",
            "rqmc": "short_sell",
            "exchange_id": "symbol",
        }
    )
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].map(
            lambda x: {"SSE": "SSE.SH", "SZSE": "SZSE.SZ"}.get(str(x).upper(), str(x))
        )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    for col in _MARGIN_TRADING_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_MARGIN_TRADING_COLUMNS]


_STOCK_INFO_COLUMNS = [
    "symbol",
    "name",
    "industry",
    "list_date",
    "delist_date",
    "special_name",
    "fetch_date",
    "_source",
]


def _fetch_stock_info(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """全市场股票基础信息，走 pro.stock_basic()。"""
    import pandas as pd

    raw = pro.stock_basic(
        exchange="",
        list_status="L",
        fields="ts_code,name,industry,list_date,delist_date",
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_STOCK_INFO_COLUMNS)
    df = raw.rename(columns={"ts_code": "symbol"})
    if symbols:
        sym_set = set(symbols)
        df = df[df["symbol"].isin(sym_set)]
    for dcol in ("list_date", "delist_date"):
        if dcol in df.columns:
            df[dcol] = pd.to_datetime(
                df[dcol], format="%Y%m%d", errors="coerce"
            ).dt.strftime("%Y-%m-%d")
    df["special_name"] = df["name"].where(
        df["name"].astype(str).str.contains("ST", case=False, na=False), pd.NA
    )
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_STOCK_INFO_COLUMNS]


FETCHERS = {
    "trading_calendar": _fetch_trading_calendar,
    "margin_trading": _fetch_margin_trading,
    "stock_info": _fetch_stock_info,
}
