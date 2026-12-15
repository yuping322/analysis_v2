"""valuation 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。adj_factor 已经在主文件里实现，本文件不重复。
index_daily_basic 的 sources_implementing 是 "(none)"（table_inventory.csv），
旧 tushare/akshare adapter 都没有实现，不在这里编造。

真实 API 验证范围（2026-08-04；同一会话验证 financial 域几张表之后，
Tushare 账号 IP 配额打满，之后的表未再验证）：
- stock_valuation（daily_basic() 端点，get_valuation 分支）：真实调用验证，
  请求字段 trade_date/pe/pe_ttm/pb/ps/ps_ttm/total_mv/circ_mv/
  turnover_rate/dv_ratio/dv_ttm 全部命中真实返回列。
- daily_basic 表（daily_basic() 端点，get_daily_basic 分支，同一端点、不同
  字段子集）：真实调用验证，pe_ttm/pb/ps_ttm/total_mv/circ_mv/
  turnover_rate/turnover_rate_f/volume_ratio/total_share/free_share/
  dv_ratio/dv_ttm 全部命中真实返回列（这批字段本身就是 schema 目标列名，
  不需要 rename）。
- index_valuation（index_dailybasic() 端点）：**未验证**，字段映射基于
  tushare 官方文档已知字段名，未在本轮发起真实调用确认（IP 配额已打满）。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ts_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date

    return tushare_date(d)


# 超过这个 symbol 数就改走"按交易日整市场拉"的 bulk 路径（见 _daily_basic_frames）。
_BULK_SYMBOL_THRESHOLD = 2


def _daily_basic_frames(
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    fields: str,
) -> list[Any]:
    """按 `pro.daily_basic()` 取数，返回原始 DataFrame 列表。

    `stock_valuation` 和 `daily_basic` 两张表走的是同一个端点，只是取的
    字段子集不同，取数策略应当一致，所以抽在这里共用。

    **为什么要有 bulk 路径**：`daily_basic` 支持 `trade_date=` 单参数一次
    返回全市场（实测单请求 ~5500 行 / 0.2s）。原实现无条件逐 symbol 循环，
    全市场同步一天要发 ~5850 次请求——请求数放大近 6000 倍，必然撞
    Tushare 的"每分钟最多访问该接口 500 次"，而且极慢。旧栈
    `data_download/fetcher.py`（P6-B1 已删）本来就有这条 bulk 路径，注释
    写着"11047 symbols × 1 天 = 1 次 API（vs. per-symbol 11047 次）"，
    新引擎迁移时把它丢了，这里补回。

    选择策略（与旧栈同口径）：
    - symbols 少（<= _BULK_SYMBOL_THRESHOLD）：逐 symbol 拉，请求数已经很小，
      且能用 start/end 一次覆盖整个区间，比按日循环更省。
    - symbols 多：按交易日循环 bulk，请求数 = 天数（与 symbol 数无关）。
      日期区间未知（start/end 为空）时退化回逐 symbol，不猜日历。
    """
    import pandas as pd

    syms = list(symbols or [])
    ts_start, ts_end = _ts_date(start), _ts_date(end)

    n_days = (
        (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
        if (ts_start and ts_end)
        else 0
    )
    use_bulk = (
        bool(ts_start)
        and bool(ts_end)
        and len(syms) > max(_BULK_SYMBOL_THRESHOLD, n_days)
    )
    frames: list[Any] = []

    if use_bulk:
        wanted = set(syms)
        for day in pd.date_range(pd.Timestamp(start), pd.Timestamp(end)):
            raw = pro.daily_basic(trade_date=day.strftime("%Y%m%d"), fields=fields)
            if raw is None or raw.empty:
                continue
            # bulk 返回全市场，按调用方请求的 symbols 过滤回去，保证与
            # per-symbol 路径的结果集完全一致（非交易日自然返回空，跳过）。
            if "ts_code" in raw.columns:
                raw = raw[raw["ts_code"].isin(wanted)]
            if not raw.empty:
                frames.append(raw)
        return frames

    for symbol in syms:
        raw = pro.daily_basic(
            ts_code=symbol, start_date=ts_start, end_date=ts_end, fields=fields
        )
        if raw is not None and not raw.empty:
            frames.append(raw)
    return frames


# ==================== stock_valuation ====================

_STOCK_VALUATION_COLUMNS = [
    "symbol",
    "date",
    "pe_ratio",
    "pe_ttm",
    "pb_ratio",
    "ps_ratio",
    "market_cap",
    "circulating_market_cap",
    "dv_ratio",
    "dv_ttm",
    "turnover_ratio",
    "_source",
]
_VALUATION_FIELDS = (
    "ts_code,trade_date,pe,pe_ttm,pb,ps,ps_ttm,total_mv,circ_mv,"
    "turnover_rate,dv_ratio,dv_ttm"
)


def _fetch_stock_valuation(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。对应旧 adapter 的 get_valuation()
    （tushare_adapter.py:448），走 pro.daily_basic()。

    单位换算与旧 adapter 一致：market_cap/circulating_market_cap 原始单位
    是万元，×10000 转成元；pe_ttm 单独设一列，取值与 pe_ratio 相同（tushare
    的 pe_ttm 字段本身就是 TTM 市盈率，pe_ratio 是 schema 里的目标列名，
    pe_ttm 是 schema 的独立列，两者理应同值，与旧 adapter 逻辑一致）。

    与旧 adapter 的一处差异：旧代码请求了 turnover_rate 但从未 rename 成
    schema 要求的 turnover_ratio（一直是遗漏，schema 里没有 turnover_rate
    这一列），这里补上这个 rename。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_STOCK_VALUATION_COLUMNS)
    frames = _daily_basic_frames(pro, start, end, symbols, _VALUATION_FIELDS)
    if not frames:
        return pd.DataFrame(columns=_STOCK_VALUATION_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "ts_code": "symbol",
            "trade_date": "date",
            "pe_ttm": "pe_ratio",
            "pb": "pb_ratio",
            "ps_ttm": "ps_ratio",
            "total_mv": "market_cap",
            "circ_mv": "circulating_market_cap",
            "turnover_rate": "turnover_ratio",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    for col in ("market_cap", "circulating_market_cap"):
        if col in df.columns:
            df[col] = df[col] * 10000  # 万 -> 元
    if "pe_ratio" in df.columns:
        df["pe_ttm"] = df["pe_ratio"]
    df["_source"] = "tushare"
    keep = [c for c in _STOCK_VALUATION_COLUMNS if c in df.columns]
    return df[keep]


# ==================== daily_basic ====================

_DAILY_BASIC_COLUMNS = [
    "symbol",
    "date",
    "pe_ttm",
    "pb",
    "ps_ttm",
    "dv_ratio",
    "dv_ttm",
    "total_mv",
    "circ_mv",
    "turnover_rate",
    "turnover_rate_f",
    "volume_ratio",
    "total_share",
    "circulating_shares",
    "free_share",
    "_source",
]
_DAILY_BASIC_FIELDS = (
    "ts_code,trade_date,pe_ttm,pb,ps_ttm,total_mv,circ_mv,turnover_rate,"
    "turnover_rate_f,volume_ratio,total_share,float_share,free_share,"
    "dv_ratio,dv_ttm"
)


def _fetch_daily_basic(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04）。对应旧 adapter 的 get_daily_basic()
    （tushare_adapter.py:3098），走同一个 pro.daily_basic() 端点，取的字段
    子集与 stock_valuation 不同（这是全量 19 列版本，用于
    compute_derived_columns.py 的 post-sync 补全，见旧 adapter 该方法的
    docstring）。

    - float_share（流通股本）rename 成 schema 用的 circulating_shares——
      circulating_shares 不是 daily_basic 的合法字段名，请求它拿不到值。
    - turnover_rate / turnover_rate_f 原始单位是百分数点，schema 约定小数，
      ÷100（与旧 adapter 一致）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_DAILY_BASIC_COLUMNS)
    frames = _daily_basic_frames(pro, start, end, symbols, _DAILY_BASIC_FIELDS)
    if not frames:
        return pd.DataFrame(columns=_DAILY_BASIC_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={
            "ts_code": "symbol",
            "trade_date": "date",
            "float_share": "circulating_shares",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    for col in ("turnover_rate", "turnover_rate_f"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") / 100.0
    df["_source"] = "tushare"
    keep = [c for c in _DAILY_BASIC_COLUMNS if c in df.columns]
    return df[keep]


# ==================== index_valuation ====================

_INDEX_VALUATION_COLUMNS = [
    "index_code",
    "date",
    "pe",
    "pb",
    "dividend_yield",
    "_source",
]


def _fetch_index_valuation(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。对应旧 adapter 的 get_index_valuation()
    （tushare_adapter.py:567），走 pro.index_dailybasic()。

    旧 adapter 只 rename 了 trade_date→date，pe/pb 保留原名（与本表
    schema 列名一致，不需要改）。index_code 旧 adapter是把 symbol 参数
    直接当函数入参用、没有作为返回列处理——这里补上 ts_code→index_code
    （tushare 官方文档字段名，未经真实调用验证）。dividend_yield
    这一列 index_dailybasic() 端点没有对应字段（该端点不提供股息率），
    schema 要求但拿不到，不生造，留空——这是已知缺口，不是遗漏。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDEX_VALUATION_COLUMNS)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.index_dailybasic(
            ts_code=symbol,
            start_date=_ts_date(start),
            end_date=_ts_date(end),
        )
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_valuation")
    if not frames:
        return pd.DataFrame(columns=_INDEX_VALUATION_COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df = df.rename(columns={"ts_code": "index_code", "trade_date": "date"})
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [c for c in _INDEX_VALUATION_COLUMNS if c in df.columns]
    return df[keep]


FETCHERS = {
    "stock_valuation": _fetch_stock_valuation,
    "daily_basic": _fetch_daily_basic,
    "index_valuation": _fetch_index_valuation,
}
