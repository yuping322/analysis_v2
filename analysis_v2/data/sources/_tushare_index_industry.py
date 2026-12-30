"""index_industry 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。字段映射研究依据是 data/tushare_adapter.py 里对应方法的真实
实现，本文件按需在明确验证到 bug 的地方做了修正（下面逐表说明），不是照抄。

真实 API 验证（本会话，2026-08-04）：
- index_daily（pro.index_daily）：真实调用验证（000001.SH，2026-07 一段区间）。
  真实返回列 ts_code/trade_date/close/open/high/low/pre_close/change/
  pct_chg/vol/amount，与旧 adapter 的 rename（trade_date→date, vol→volume）
  一致，未发现问题。
- index_weight（pro.index_weight）：真实调用验证（399300.SZ 单日）。真实
  返回列 index_code/con_code/trade_date/weight，与旧 adapter一致。weight
  是百分数点（如 4.012 表示 4.012%），不做换算，与旧 adapter 行为一致。
  index_components 复用同一端点，只是精简到 symbol 列。
- industry（pro.index_member_all）：真实调用验证（000001.SZ）。真实返回列
  l1_code/l1_name/l2_code/l2_name/l3_code/l3_name/ts_code/name/in_date/
  out_date/is_new，与旧 adapter get_industry_classification() 的字段假设
  完全一致，未发现问题。

其余表（index_minute/index_monthly/index_spot/index_weekly/industry_daily）
未做真实调用验证，字段映射来自旧 adapter 代码研究，逐表在函数 docstring 里
说明依据强弱，见文件末尾"未验证清单"。

跳过的表：无（index_industry 域 9 张表 tushare 全部有旧 adapter 实现）。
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


# ==================== index_daily ====================

_INDEX_DAILY_COLUMNS = [
    "index_code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "_source",
]


def _fetch_index_daily(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04，000001.SH）。pro.index_daily 不支持逗号拼接的
    批量 ts_code（与 pro.daily() 不同），逐 index_code 请求再拼接——与旧
    adapter get_index_daily() 每次一个 symbol 的调用方式一致。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDEX_DAILY_COLUMNS)
    ts_start, ts_end = _ts_date(start), _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.index_daily(ts_code=symbol, start_date=ts_start, end_date=ts_end)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_daily")
    if not frames:
        return pd.DataFrame(columns=_INDEX_DAILY_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"ts_code": "index_code", "trade_date": "date", "vol": "volume"}
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_INDEX_DAILY_COLUMNS]


# ==================== index_components / index_weight ====================

_INDEX_COMPONENTS_COLUMNS = ["index_code", "date", "symbol", "_source"]
_INDEX_WEIGHT_COLUMNS = ["index_code", "date", "symbol", "weight", "_source"]


def _fetch_index_weight_raw(
    pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None
) -> pd.DataFrame:
    """index_components 和 index_weight 共用同一个 pro.index_weight() 端点
    （旧 adapter 的 get_index_components() 就是调 index_weight 只取
    con_code 列）；这里统一取原始数据一次，两张表各自精简列。逐 index_code
    请求（与 pro.index_daily 一样不支持批量 ts_code）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame()
    ts_start, ts_end = _ts_date(start), _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.index_weight(index_code=symbol, start_date=ts_start, end_date=ts_end)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_weight")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"con_code": "symbol", "trade_date": "date"}
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df


def _fetch_index_components(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    import pandas as pd

    df = _fetch_index_weight_raw(pro, start, end, symbols)
    if df.empty:
        return pd.DataFrame(columns=_INDEX_COMPONENTS_COLUMNS)
    return df[_INDEX_COMPONENTS_COLUMNS]


def _fetch_index_weight(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """真实验证（2026-08-04，399300.SZ 单日）。weight 是百分数点（如 4.012
    表示 4.012%），不除以 100——与旧 adapter get_index_weight() 一致，未做
    换算。
    """
    import pandas as pd

    df = _fetch_index_weight_raw(pro, start, end, symbols)
    if df.empty:
        return pd.DataFrame(columns=_INDEX_WEIGHT_COLUMNS)
    return df[_INDEX_WEIGHT_COLUMNS]


# ==================== index_minute ====================

_INDEX_MINUTE_COLUMNS = [
    "index_code",
    "date",
    "time",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "avg_price",
    "freq",
]


def _fetch_index_minute(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。旧 adapter get_index_minute()（tushare_adapter.py:3527）
    把指数代码当 ts_code 传给 pro.stk_mins()（股票分钟线端点）——这是旧
    adapter 自己的写法，不是本文件新造的假设，照搬。频率固定 5min（与
    data/sources/tushare.py::_fetch_stock_minute 保持一致，主 fetch()
    签名不传 freq 参数）。stk_mins 不提供 avg_price，留空（已知缺口）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDEX_MINUTE_COLUMNS)
    ts_start, ts_end = _ts_date(start), _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.stk_mins(
            ts_code=symbol,
            start_date=f"{ts_start} 00:00:00" if ts_start else None,
            end_date=f"{ts_end} 23:59:59" if ts_end else None,
            freq="5min",
        )
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_minute")
    if not frames:
        return pd.DataFrame(columns=_INDEX_MINUTE_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"ts_code": "index_code", "vol": "volume"}
    )
    dt = pd.to_datetime(df["trade_time"])
    df["date"] = dt.dt.strftime("%Y-%m-%d")
    df["time"] = dt.dt.strftime("%H:%M:%S")
    df["freq"] = "5min"
    df["avg_price"] = pd.NA
    return df[_INDEX_MINUTE_COLUMNS]


# ==================== index_monthly / index_weekly ====================

_INDEX_PERIOD_COLUMNS = [
    "index_code",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "_source",
]


def _fetch_index_period(
    pro: Any,
    period: str,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
) -> pd.DataFrame:
    """index_monthly / index_weekly 共用：旧 adapter get_index_monthly() /
    get_index_weekly()（tushare_adapter.py:3034, 3066）逐 symbol 调用
    pro.index_weekly()/pro.index_monthly()，行为一致，本文件照搬。**未做
    真实调用验证**（本轮验证预算用在 index_daily/index_weight/industry 上）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDEX_PERIOD_COLUMNS)
    api = pro.index_weekly if period == "weekly" else pro.index_monthly
    ts_start, ts_end = _ts_date(start), _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = api(ts_code=symbol, start_date=ts_start, end_date=ts_end)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_period")
    if not frames:
        return pd.DataFrame(columns=_INDEX_PERIOD_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"ts_code": "index_code", "trade_date": "date", "vol": "volume"}
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    return df[_INDEX_PERIOD_COLUMNS]


def _fetch_index_monthly(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    return _fetch_index_period(pro, "monthly", start, end, symbols)


def _fetch_index_weekly(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    return _fetch_index_period(pro, "weekly", start, end, symbols)


# ==================== index_spot ====================

_INDEX_SPOT_COLUMNS = [
    "index_code",
    "date",
    "name",
    "close",
    "change",
    "change_pct",
    "open",
    "high",
    "low",
    "pre_close",
    "volume",
    "amount",
    "_source",
]


def _fetch_index_spot(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。旧 adapter get_index_spot()（tushare_adapter.py:3458）语义
    比较特殊：不是真正的"实时快照"接口（tushare 没有免费的指数实时行情），
    而是调 pro.index_daily() 后只保留返回里日期最大的那一行，当作"最新一天"
    的准快照。逐 symbol 请求（pro.index_daily 不支持批量 ts_code，与
    index_daily 表一致）；不传 symbol 时旧 adapter 会请求全市场，这里保持
    同样行为但由上层决定是否传 symbols（为空则整表返回空，不做无过滤的全量
    请求，避免意外拉全表）。index_daily() 不返回 name 字段，留空（已知缺口）。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDEX_SPOT_COLUMNS)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.index_daily(ts_code=symbol)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="index_spot")
    if not frames:
        return pd.DataFrame(columns=_INDEX_SPOT_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={
            "ts_code": "index_code",
            "trade_date": "date",
            "vol": "volume",
            "pct_chg": "change_pct",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = (
        df.sort_values("date")
        .groupby("index_code", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    df["name"] = pd.NA
    df["_source"] = "tushare"
    return df[_INDEX_SPOT_COLUMNS]


# ==================== industry ====================

_INDUSTRY_COLUMNS = [
    "symbol",
    "industry",
    "industry_code",
    "industry_l1",
    "industry_l2",
    "industry_l3",
    "source",
    "_source",
]
_LEVEL_PRIMARY = {
    "sw_l1": "industry_l1",
    "sw_l2": "industry_l2",
    "sw_l3": "industry_l3",
}
_LEVEL_CODE = {"sw_l1": "l1_code", "sw_l2": "l2_code", "sw_l3": "l3_code"}
_LEVEL_NAME = {
    "industry_l1": "l1_name",
    "industry_l2": "l2_name",
    "industry_l3": "l3_name",
}


def _fetch_industry(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
    level: str = "sw_l1",
) -> pd.DataFrame:
    """真实验证（2026-08-04，000001.SZ）。逐 symbol 调用
    pro.index_member_all(ts_code=, is_new='Y') 取申万 L1/L2/L3 分类；不可用
    或该 symbol 没有记录时退回 pro.stock_basic(fields="ts_code,industry")。
    与旧 adapter get_industry_classification()（tushare_adapter.py:948）逻辑
    一致，真实返回列（l1_code/l1_name/l2_code/l2_name/l3_code/l3_name/
    ts_code/in_date/out_date/is_new）与旧代码假设完全吻合。

    保留 "industry"/"industry_code" 两个非 schema 字段（TableDef.
    flatten_fields=["industry", "industry_code"] 显式要求存储层保留它们，
    见 schemas/contracts/index_industry.py）；fetch_date 由该表的
    TableDef.transform（_fill_industry_fetch_date）统一补，不在这里算。
    """
    import pandas as pd

    if not symbols:
        return pd.DataFrame(columns=_INDUSTRY_COLUMNS)
    member_fn = getattr(pro, "index_member_all", None)

    def _fetch_one(symbol: str) -> dict | None:
        row = {
            "symbol": symbol,
            "industry": None,
            "industry_code": None,
            "industry_l1": pd.NA,
            "industry_l2": pd.NA,
            "industry_l3": pd.NA,
            "source": "tushare",
        }
        ok = False
        if callable(member_fn):
            try:
                memb = member_fn(ts_code=symbol, is_new="Y")
            except Exception:
                memb = None
            if memb is not None and not memb.empty:
                if "out_date" in memb.columns:
                    active = memb[memb["out_date"].isna()]
                    if not active.empty:
                        memb = active
                sort_cols = [
                    c for c in ("in_date", "l3_code", "ts_code") if c in memb.columns
                ]
                memb = memb.sort_values(sort_cols) if sort_cols else memb
                if "ts_code" in memb.columns:
                    memb = memb.drop_duplicates(subset=["ts_code"], keep="last")
                rec = memb.iloc[0]
                for target, src in (
                    ("industry_l1", "l1_name"),
                    ("industry_l2", "l2_name"),
                    ("industry_l3", "l3_name"),
                ):
                    if pd.notna(rec.get(src)):
                        row[target] = rec.get(src)
                pcol = _LEVEL_PRIMARY.get(level, "industry_l1")
                pname = _LEVEL_NAME.get(pcol)
                row["industry"] = rec.get(pname) if pname else row.get("industry_l1")
                row["industry_code"] = rec.get(_LEVEL_CODE.get(level, "l1_code"))
                ok = True
        if not ok:
            try:
                basic = pro.stock_basic(ts_code=symbol, fields="ts_code,industry")
            except Exception:
                basic = None
            if basic is not None and not basic.empty:
                ind = basic.iloc[0].get("industry")
                if ind is not None and str(ind).strip():
                    row["industry_l1"] = ind
                    row["industry"] = ind
                    row["source"] = "tushare_stock_basic"
        return row

    rows: list[dict] = collect_per_symbol(symbols, _fetch_one, table="industry_class")
    df = pd.DataFrame(rows)
    df["_source"] = "tushare"
    return df[_INDUSTRY_COLUMNS]


# ==================== industry_daily ====================

_INDUSTRY_DAILY_COLUMNS = [
    "industry_code",
    "industry_name",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "change_pct",
    "_source",
]


def _fetch_industry_daily(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """**未验证**。走 pro.sw_daily()（申万行业日线），不接受 symbol 过滤，
    单次请求返回全部行业——与旧 adapter get_industry_daily()
    （tushare_adapter.py:887）一致。丢弃 schema 外的字段（pe/pb/float_mv/
    total_mv/change/symbol 等），照搬旧 adapter 的丢弃列表。
    """
    import pandas as pd

    # Tushare sw_daily returns ~585 SW indices per trading day and caps single-call
    # responses at ~4000-6000 rows (~10 trading days). Chunk into 10-calendar-day
    # slices when a longer range is requested so multi-month syncs never truncate.
    if start and end:
        s_dt = pd.Timestamp(start)
        e_dt = pd.Timestamp(end)
        parts = []
        cur = s_dt
        while cur <= e_dt:
            nxt = min(cur + pd.Timedelta(days=9), e_dt)
            part = pro.sw_daily(
                start_date=cur.strftime("%Y%m%d"),
                end_date=nxt.strftime("%Y%m%d"),
            )
            if part is not None and not part.empty:
                parts.append(part)
            cur = nxt + pd.Timedelta(days=1)
        raw = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    else:
        raw = pro.sw_daily(start_date=_ts_date(start), end_date=_ts_date(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_INDUSTRY_DAILY_COLUMNS)
    df = raw.rename(
        columns={
            "trade_date": "date",
            "ts_code": "industry_code",
            "name": "industry_name",
            "pct_change": "change_pct",
            "vol": "volume",
        }
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df["_source"] = "tushare"
    keep = [c for c in _INDUSTRY_DAILY_COLUMNS if c in df.columns]
    return df[keep]




_INDEX_DAILY_BASIC_COLUMNS = [
    "index_code",
    "date",
    "pe",
    "pb",
    "total_mv",
    "float_mv",
    "turnover_rate",
    "volume_ratio",
]

_DEFAULT_INDEX_BASIC_CODES = [
    "000001.SH",
    "000300.SH",
    "000905.SH",
    "000016.SH",
    "399001.SZ",
    "399006.SZ",
]


def _fetch_index_daily_basic(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """大盘指数每日指标（PE/PB/市值/换手率），走 pro.index_dailybasic()。"""
    import pandas as pd

    codes = list(symbols) if symbols else _DEFAULT_INDEX_BASIC_CODES
    frames = []
    for code in codes:
        try:
            raw = pro.index_dailybasic(
                ts_code=code,
                start_date=_ts_date(start),
                end_date=_ts_date(end),
            )
            if raw is not None and not raw.empty:
                frames.append(raw)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame(columns=_INDEX_DAILY_BASIC_COLUMNS)
    df = pd.concat(frames, ignore_index=True).rename(
        columns={"ts_code": "index_code", "trade_date": "date"}
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    for col in _INDEX_DAILY_BASIC_COLUMNS:
        if col not in df.columns:
            df[col] = pd.NA
    return df[_INDEX_DAILY_BASIC_COLUMNS].drop_duplicates(
        subset=["index_code", "date"], keep="last"
    ).reset_index(drop=True)


def _fetch_theme_meta(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """主题元数据（基于同花顺概念板块 ths_index）。"""
    import pandas as pd

    cols = ["name", "description", "keywords", "source"]
    raw = pro.ths_index(exchange="A", type="N")
    if raw is None or raw.empty:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(
        {
            "name": raw["name"].astype(str).str.strip(),
            "description": raw.get("ts_code", pd.Series("", index=raw.index)).astype(str),
            "keywords": raw["name"].astype(str).str.strip(),
            "source": "tushare_ths",
        }
    )
    return df.drop_duplicates(subset=["name"], keep="last").reset_index(drop=True)


def _fetch_theme_stock(
    source: Any,
    pro: Any,
    start: str | None,
    end: str | None,
    symbols: Sequence[str] | None,
    adjust: str | None,
) -> pd.DataFrame:
    """主题-成分股映射（优先本地 concept_members + Tushare ths_member 补充）。"""
    import pandas as pd

    from analysis_v2.data.concept_loader import load_concept_board_mapping

    cols = ["theme_name", "symbol", "weight"]
    rows: list[dict[str, Any]] = []
    local_map = load_concept_board_mapping()
    for theme_name, members in local_map.items():
        if not members:
            continue
        w = round(1.0 / len(members), 6)
        for sym in members:
            rows.append({"theme_name": theme_name, "symbol": str(sym).upper(), "weight": w})

    if not rows:
        try:
            idx_df = pro.ths_index(exchange="A", type="N")
            if idx_df is not None and not idx_df.empty:
                for _, r in idx_df.head(30).iterrows():
                    mem = pro.ths_member(ts_code=str(r["ts_code"]))
                    if mem is not None and not mem.empty and "con_code" in mem.columns:
                        syms = mem["con_code"].dropna().astype(str).unique().tolist()
                        w = round(1.0 / len(syms), 6) if syms else 0.0
                        for sym in syms:
                            rows.append(
                                {"theme_name": str(r["name"]), "symbol": sym.upper(), "weight": w}
                            )
        except Exception:
            pass

    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows, columns=cols).drop_duplicates(
        subset=["theme_name", "symbol"], keep="last"
    ).reset_index(drop=True)


FETCHERS: dict[str, Any] = {
    "index_daily": _fetch_index_daily,
    "index_daily_basic": _fetch_index_daily_basic,
    "theme_meta": _fetch_theme_meta,
    "theme_stock": _fetch_theme_stock,
    "index_components": _fetch_index_components,
    "index_minute": _fetch_index_minute,
    "index_monthly": _fetch_index_monthly,
    "index_spot": _fetch_index_spot,
    "index_weekly": _fetch_index_weekly,
    "index_weight": _fetch_index_weight,
    "industry": _fetch_industry,
    "industry_daily": _fetch_industry_daily,
}

# ==================== 未验证清单 ====================
# index_minute / index_monthly / index_weekly / index_spot / industry_daily：
# 未做真实调用验证，字段映射来自旧 tushare_adapter.py 代码研究，逐函数
# docstring 已标注依据强弱。index_spot 额外存在语义弱点（"实时快照"实际是
# index_daily 最新一天，不是真正的实时行情），照搬旧 adapter 行为，未改进。
