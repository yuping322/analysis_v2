"""macro 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。

**重要背景，读代码前先看**：`data/tushare_adapter.py` 里 cpi_data/ppi_data/
pmi_index/gdp_data/m2_supply/social_financing 对应的 get_xxx() 方法（分别在
tushare_adapter.py:2459/2476/2493/2510/2527/2644 附近）全部是"裸透传"——
只调用对应的 pro_api 端点，`return df` 时不做任何列名映射，既不把 `month`
列改名成 `date`，也不把 `nt_yoy`/`ppi_yoy` 这类原始字段改名成 schema 要求的
`cpi_yoy`/`ppi_mom` 等目标列名。这不是本文件瞎猜出来的判断——把这几个方法
的源码通读一遍就能看到 `return df` 前没有任何 `.rename()`/`.set_index()`
调用（对比同一个文件里 `get_commodity_futures_daily`/`get_money_flow` 这些
真正做了完整映射的方法就能看出差异）。换句话说，旧 adapter 对这批表提供的
"实现"并不能真正产出 schema 要求的列，等于没有可用的字段映射可抄。

本文件没有编造字段名：以下每张表的映射都基于 2026-08-04 用真实 token 对
pro_api 端点发起的真实调用返回的真实列名（逐表在函数 docstring 里列出真实
返回列），只有 shibor_rate 一张表因为当时 IP 配额打满没有实际发起成功请求，
按 Tushare 官方文档里非常稳定的字段名实现，标注为未验证。

真实 API 验证范围（本会话，2026-08-04）：
- cn_cpi → cpi_data：真实调用验证。
- cn_ppi → ppi_data：真实调用验证。
- cn_pmi → pmi_index：真实调用验证。
- cn_gdp → gdp_data：真实调用验证（gdp_qoq 该端点不提供，留空，见下方
  函数注释）。
- cn_m → m2_supply：真实调用验证。
- sf_month → social_financing：真实调用验证（total_yoy/new_rmb_loans 该
  端点不提供，留空，见下方函数注释）。
- fut_daily → commodity_futures_daily：未重新真实调用（旧 adapter
  get_commodity_futures_daily 本身就有完整、正确的列名映射，与
  market_data 域 stock_daily 同一类调用风格，可信度高，本文件直接复用）。
- shibor → shibor_rate：**未验证**（IP 配额已打满），字段名来自 Tushare
  官方文档（date/on/1w/2w/1m/3m/6m/9m/1y），该端点极其基础稳定。

确认损坏、本文件跳过不实现的表（同样是真实调用验证出来的，不是猜测）：
- bond_yield：`pro.cb_rate()` 真实调用返回的是可转债数据（`ts_code` 形如
  "100001.SH"，是可转债代码格式，不是国债收益率曲线），与"国债收益率曲线"
  语义完全不相关——旧 adapter 调用了错误的接口名。akshare 侧
  （`_akshare_macro.py::_fetch_bond_yield`）已验证可用，改用它。
- crude_oil：`pro.crude_oil()` 真实调用报错"请指定正确的接口名"，说明这
  个方法名在当前 SDK/token 权限下根本不是一个有效端点。akshare 侧已验证
  可用，改用它。
- foreign_trade：`pro.external()` 同样报错"请指定正确的接口名"，无效端点。
  akshare 侧已验证可用，改用它。
- currency_exchange_rate：`pro.fx_daily()` 未做真实调用（预算限制），但
  它是逐货币对查询的接口（需要 ts_code 如 "USDCNH.FXCM"），旧 adapter 调用
  时完全没传 ts_code，也没有把结果 reshape 成 schema 要求的
  usd_cny/eur_cny/... 宽表——与 crude_oil/foreign_trade 那两个"接口名都是错
  的"情况相比风险性质不同，但旧代码同样没有可用的映射逻辑可抄，为避免编造
  reshape 逻辑，本文件不实现，akshare 侧（真实验证可用）覆盖这张表。
- gold_price：`pro.sge_daily()` 未做真实调用（预算限制）。它同样是需要
  ts_code（具体金交所合约代码如 "Au99.99"）的端点，旧 adapter 调用时没有传
  ts_code，行为不确定（可能报错，也可能返回混杂多个合约的数据）。akshare
  侧真实验证可用，改用它。

macro_indicator / macro_series 两张表：旧 adapter 对应方法（get_macro_indicator/
get_macro_series）内部按 indicator 分派到上面这些端点后直接 `return df`
或 `pd.concat`，同样没有 reshape 成 schema 要求的 (date, indicator, value)
长表；`data_download/fetcher.py::_fetch_macro` 里有一段专门做这个 reshape
的逻辑，但它是"取第一个非 date/indicator 的数值列当 value"的启发式，对
shibor/m2 这种一次返回多个子字段的指标会丢掉除第一个之外的所有字段——本
文件不复刻这个有损行为，而是对上面每张已实现的表的**每个**目标列单独生成
一行 (date, indicator=目标列名, value)，指标粒度细化到字段级（如
"shibor_1w"/"cpi_yoy"），不再是"cpi"/"shibor"这种粗粒度，信息更完整。
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _ym(d: str | None) -> str | None:
    """"2024-01-15"/"20240115" -> "202401"（tushare 月度端点要求的
    start_month/end_month 格式）。"""
    if not d:
        return None
    from ...core.date_utils import tushare_date  # noqa: PLC0415

    return tushare_date(d)[:6]


def _year(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date  # noqa: PLC0415

    return tushare_date(d)[:4]


def _ts_date(d: str | None) -> str | None:
    if not d:
        return None
    from ...core.date_utils import tushare_date  # noqa: PLC0415

    return tushare_date(d)


def _month_col_to_date(series: pd.Series) -> pd.Series:
    """"202401" -> "2024-01-01"（月度端点的 month 列统一转月初日期）。"""
    import pandas as pd  # noqa: PLC0415

    s = series.astype(str)
    return pd.to_datetime(s, format="%Y%m", errors="coerce")


def _quarter_col_to_date(series: pd.Series) -> pd.Series:
    """"2026Q1" -> 该季度末日期（3/6/9/12 月最后一天）。"""
    import pandas as pd  # noqa: PLC0415

    def _one(q: object) -> pd.Timestamp | None:
        m = re.match(r"(\d{4})Q(\d)", str(q))
        if not m:
            return None
        year, quarter = int(m.group(1)), int(m.group(2))
        month = quarter * 3
        return pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(0)

    return series.apply(_one)


# ==================== cpi_data ====================

_CPI_COLUMNS = ["date", "cpi_yoy", "cpi_mom", "cpi_level", "_source"]


def _fetch_cpi_data(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.cn_cpi()，真实返回列：month, nt_val,
    nt_yoy, nt_mom, nt_accu, town_val, town_yoy, town_mom, town_accu,
    cnt_val, cnt_yoy, cnt_mom, cnt_accu（nt_=全国，town_=城市，cnt_=农村）。
    schema 只要全国口径：nt_val→cpi_level，nt_yoy→cpi_yoy，nt_mom→cpi_mom。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.cn_cpi(start_month=_ym(start), end_month=_ym(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_CPI_COLUMNS)
    df = raw.rename(
        columns={"nt_val": "cpi_level", "nt_yoy": "cpi_yoy", "nt_mom": "cpi_mom"}
    )
    df["date"] = _month_col_to_date(df["month"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("cpi_yoy", "cpi_mom", "cpi_level"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _CPI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== ppi_data ====================

_PPI_COLUMNS = ["date", "ppi_yoy", "ppi_mom", "_source"]


def _fetch_ppi_data(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.cn_ppi()，真实返回列（31 列，涵盖
    生产资料/生活资料细分）里的头两个就是全部工业品口径的 ppi_yoy/ppi_mom，
    与 schema 目标列同名，不需要 rename。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.cn_ppi(start_month=_ym(start), end_month=_ym(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_PPI_COLUMNS)
    df = raw.copy()
    df["date"] = _month_col_to_date(df["month"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("ppi_yoy", "ppi_mom"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _PPI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== pmi_index ====================

_PMI_COLUMNS = [
    "date", "pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite", "_source",
]


def _fetch_pmi_index(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.cn_pmi()，真实返回 65 列，月份列名
    是大写 "MONTH"（这张表其它所有列名也是大写的国家统计局代码，如
    PMI010000）。三个 headline 指标（国家统计局官方定义，与真实返回列核对
    过存在）：PMI010000=制造业PMI，PMI020100=非制造业PMI:商务活动，
    PMI030000=中国综合PMI:产出指数。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.cn_pmi(start_month=_ym(start), end_month=_ym(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_PMI_COLUMNS)
    df = raw.rename(
        columns={
            "MONTH": "month",
            "PMI010000": "pmi_manufacturing",
            "PMI020100": "pmi_non_manufacturing",
            "PMI030000": "pmi_composite",
        }
    )
    if "month" not in df.columns:
        return pd.DataFrame(columns=_PMI_COLUMNS)
    df["date"] = _month_col_to_date(df["month"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _PMI_COLUMNS if c in df.columns]
    return df[keep]


# ==================== gdp_data ====================

_GDP_COLUMNS = ["date", "gdp", "gdp_yoy", "gdp_qoq", "_source"]


def _fetch_gdp_data(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.cn_gdp()，真实返回列：quarter（格式
    "2026Q1"）, gdp, gdp_yoy, pi, pi_yoy, si, si_yoy, ti, ti_yoy（pi/si/ti=
    第一/二/三产业）。gdp/gdp_yoy 与 schema 同名，不需要 rename。

    gdp_qoq（环比）：该端点不提供环比字段，也没有累计值可以反推单季环比
    （akshare 侧的 get_gdp 是从"累积值"倒推单季再算环比，但 cn_gdp 这里
    gdp 本身已经是单季值，不是累积值，无法照搬那套推算逻辑）——不生造，
    留空。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.cn_gdp(start_year=_year(start), end_year=_year(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_GDP_COLUMNS)
    df = raw.copy()
    df["date"] = _quarter_col_to_date(df["quarter"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("gdp", "gdp_yoy"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["gdp_qoq"] = pd.NA
    df["_source"] = "tushare"
    keep = [c for c in _GDP_COLUMNS if c in df.columns]
    return df[keep]


# ==================== m2_supply ====================

_M2_COLUMNS = ["date", "m2", "m2_yoy", "m1", "m1_yoy", "m0", "_source"]


def _fetch_m2_supply(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.cn_m()，真实返回列：month, m0, m0_yoy,
    m0_mom, m1, m1_yoy, m1_mom, m2, m2_yoy, m2_mom——m2/m2_yoy/m1/m1_yoy/m0
    与 schema 同名，不需要 rename。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.cn_m(start_month=_ym(start), end_month=_ym(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_M2_COLUMNS)
    df = raw.copy()
    df["date"] = _month_col_to_date(df["month"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in ("m2", "m2_yoy", "m1", "m1_yoy", "m0"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _M2_COLUMNS if c in df.columns]
    return df[keep]


# ==================== social_financing ====================

_SOCIAL_FINANCING_COLUMNS = [
    "date", "total_amount", "total_yoy", "new_rmb_loans", "_source",
]


def _fetch_social_financing(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """真实验证（2026-08-04）。走 pro.sf_month()，真实返回列只有 4 个：
    month, inc_month（当月社融增量）, inc_cumval（累计增量）,
    stk_endval（期末存量）——**没有同比字段，也没有人民币贷款细分**。
    旧 adapter 的 schema 设计假定这个端点能给 total_yoy/new_rmb_loans，
    实际端点提供不了：inc_month→total_amount 是唯一能真实映射的列，
    total_yoy/new_rmb_loans 不生造，留空（akshare 侧
    ak.macro_china_shrzgm()/ak.macro_china_new_financial_credit() 能提供
    这两个字段，见 `_akshare_macro.py`）。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.sf_month(start_month=_ym(start), end_month=_ym(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_SOCIAL_FINANCING_COLUMNS)
    df = raw.rename(columns={"inc_month": "total_amount"})
    df["date"] = _month_col_to_date(df["month"]).dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    df["total_amount"] = pd.to_numeric(df.get("total_amount"), errors="coerce")
    df["total_yoy"] = pd.NA
    df["new_rmb_loans"] = pd.NA
    df["_source"] = "tushare"
    keep = [c for c in _SOCIAL_FINANCING_COLUMNS if c in df.columns]
    return df[keep]


# ==================== shibor_rate ====================

_SHIBOR_COLUMNS = [
    "date", "shibor_overnight", "shibor_1w", "shibor_2w", "shibor_1m",
    "shibor_3m", "shibor_6m", "shibor_9m", "shibor_1y", "_source",
]
_SHIBOR_RENAME = {
    "on": "shibor_overnight",
    "1w": "shibor_1w",
    "2w": "shibor_2w",
    "1m": "shibor_1m",
    "3m": "shibor_3m",
    "6m": "shibor_6m",
    "9m": "shibor_9m",
    "1y": "shibor_1y",
}


def _fetch_shibor_rate(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """**未做真实调用验证**（IP 配额限制）。走 pro.shibor()。字段名
    date/on/1w/2w/1m/3m/6m/9m/1y 来自 Tushare 官方文档，这是最基础的免费
    端点之一，字段名多年未变，可信度较高，但严格说本轮没有发起过成功请求
    确认。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.shibor(start_date=_ts_date(start), end_date=_ts_date(end))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=_SHIBOR_COLUMNS)
    df = raw.rename(columns=_SHIBOR_RENAME)
    if "date" not in df.columns:
        return pd.DataFrame(columns=_SHIBOR_COLUMNS)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["date"])
    for c in _SHIBOR_RENAME.values():
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _SHIBOR_COLUMNS if c in df.columns]
    return df[keep]


# ==================== commodity_futures_daily ====================

_COMMODITY_FUTURES_COLUMNS = [
    "symbol", "date", "open", "high", "low", "close", "volume",
    "open_interest", "_source",
]


def _fetch_commodity_futures_daily(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: ARG001, PLR0913
    """未在本轮重新真实调用（预算优先给了 macro 生态指标），但旧 adapter
    的 get_commodity_futures_daily()（tushare_adapter.py:2580）本身就是
    完整、正确的映射实现（trade_date→date, vol→volume, oi→open_interest），
    与同一文件里 stock_daily 一类的规范写法一致，可信度高，直接复用其逻辑。
    """
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame(columns=_COMMODITY_FUTURES_COLUMNS)
    ts_start = _ts_date(start)
    ts_end = _ts_date(end)

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.fut_daily(ts_code=symbol, start_date=ts_start, end_date=ts_end)
        if raw is None or raw.empty:
            return None
        raw = raw.copy()
        raw["symbol"] = symbol
        return raw

    frames = collect_per_symbol(symbols, _fetch_one, table="commodity_futures")
    if not frames:
        return pd.DataFrame(columns=_COMMODITY_FUTURES_COLUMNS)

    df = pd.concat(frames, ignore_index=True)
    df = df.rename(
        columns={"trade_date": "date", "vol": "volume", "oi": "open_interest"}
    )
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["date"])
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    for c in ("open", "high", "low", "close", "volume", "open_interest"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["_source"] = "tushare"
    keep = [c for c in _COMMODITY_FUTURES_COLUMNS if c in df.columns]
    return df[keep]


# ==================== macro_indicator / macro_series（长表 melt） ====================

# indicator 名 -> (取数函数, 该函数输出里要 melt 的目标列)。只收本文件里
# 已经真实实现的表，bond_yield/gold_price/crude_oil/foreign_trade/
# currency_exchange_rate 这几张 tushare 侧跳过的表不在这里出现（akshare
# 侧的 macro_indicator/macro_series 会覆盖它们，见 _akshare_macro.py）。
_MELT_SOURCES: dict[str, tuple[Any, list[str]]] = {
    "cpi": (_fetch_cpi_data, ["cpi_yoy", "cpi_mom", "cpi_level"]),
    "ppi": (_fetch_ppi_data, ["ppi_yoy", "ppi_mom"]),
    "pmi": (_fetch_pmi_index, ["pmi_manufacturing", "pmi_non_manufacturing", "pmi_composite"]),
    "m2": (_fetch_m2_supply, ["m2", "m2_yoy", "m1", "m1_yoy", "m0"]),
    "shibor": (_fetch_shibor_rate, list(_SHIBOR_RENAME.values())),
    "gdp": (_fetch_gdp_data, ["gdp", "gdp_yoy"]),
    "social_financing": (_fetch_social_financing, ["total_amount"]),
}


def _melt_macro(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None, *, with_source: bool) -> pd.DataFrame:  # noqa: PLR0913
    import pandas as pd  # noqa: PLC0415

    frames = []
    for fn, cols in _MELT_SOURCES.values():
        df = fn(source, pro, start, end, symbols, adjust)
        if df.empty:
            continue
        for col in cols:
            if col not in df.columns:
                continue
            sub = df[["date", col]].dropna(subset=[col]).rename(columns={col: "value"})
            if sub.empty:
                continue
            sub["indicator"] = col
            frames.append(sub[["date", "indicator", "value"]])
    if not frames:
        cols = ["date", "indicator", "value", "_source"] if with_source else ["date", "indicator", "value"]
        return pd.DataFrame(columns=cols)
    out = pd.concat(frames, ignore_index=True)
    if with_source:
        out["_source"] = "tushare"
    return out


def _fetch_macro_indicator(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: PLR0913
    """长表 melt：对每个已实现指标表的每个目标列单独生成一行
    (date, indicator=列名, value)。指标粒度到字段级（如 "cpi_yoy"、
    "shibor_1w"），不是旧 fetcher.py::_fetch_macro 那种粗粒度的
    "cpi"/"shibor" 字符串——那种粗粒度还要求从多列里启发式挑一列当
    value，会丢数据，这里不复刻这个问题，见文件头注释。
    """
    return _melt_macro(source, pro, start, end, symbols, adjust, with_source=True)


def _fetch_macro_series(source: Any, pro: Any, start: str | None, end: str | None, symbols: Sequence[str] | None, adjust: str | None) -> pd.DataFrame:  # noqa: PLR0913
    """同 macro_indicator，但 schema 没有 _source 列。"""
    return _melt_macro(source, pro, start, end, symbols, adjust, with_source=False)


FETCHERS = {
    "cpi_data": _fetch_cpi_data,
    "ppi_data": _fetch_ppi_data,
    "pmi_index": _fetch_pmi_index,
    "gdp_data": _fetch_gdp_data,
    "m2_supply": _fetch_m2_supply,
    "social_financing": _fetch_social_financing,
    "shibor_rate": _fetch_shibor_rate,
    "commodity_futures_daily": _fetch_commodity_futures_daily,
    "macro_indicator": _fetch_macro_indicator,
    "macro_series": _fetch_macro_series,
}
