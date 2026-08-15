"""concept 域的 Tushare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/tushare.py::TushareSource.fetch() 按表名分发到这里的
FETCHERS 字典。

concept_member 需要先读 concept_list 拿概念代码列表，函数签名比其它表多一个
manager 参数（主会话整合时传入 StoreManager 实例）。

真实 API 验证范围：见文件末尾"验证记录"——本轮 Tushare token 撞上账号 IP
数量上限，全部函数均未做真实调用验证。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

from ...core.date_utils import shanghai_today

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _normalize_ymd_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    import pandas as pd  # noqa: PLC0415

    if col in df.columns:
        df[col] = pd.to_datetime(df[col], format="%Y%m%d", errors="coerce").dt.strftime(
            "%Y-%m-%d"
        )
    return df


def _fetch_concept_list(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    """pro.ths_index()（同花顺概念/行业指数列表）。未经真实验证——字段名
    基于 Tushare 官方文档（ts_code/name/count/exchange/list_date/type）。
    旧 adapter（get_concept_list, tushare_adapter.py:2045）原样返回，没有
    做列名映射。不传 exchange 参数，与旧代码行为一致（返回全部市场，不只
    A股）。

    source 字段（区分概念分类来源）固定填 "ths"——ths_index 只返回同花顺
    自己的概念分类体系，没有"来源"的原始字段可映射。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.ths_index()
    if raw is None or raw.empty:
        return pd.DataFrame()
    col_map = {"ts_code": "concept_code", "name": "concept_name", "count": "stock_count"}
    df = raw.rename(columns={k: v for k, v in col_map.items() if k in raw.columns})
    df["source"] = "ths"
    df["fetch_date"] = shanghai_today()
    df["_source"] = "tushare"
    keep = ["concept_code", "concept_name", "stock_count", "source", "fetch_date", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_concept_member(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,
) -> pd.DataFrame:
    """pro.ths_member(ts_code=concept_code)（同花顺概念成分股）。未经真实
    验证——字段名基于 Tushare 官方文档（ts_code=概念代码本身、con_code=
    个股代码、in_date=纳入日期）。旧 adapter（get_concept_constituents,
    tushare_adapter.py:2058）原样返回，没有做列名映射。

    con_code -> symbol 这条映射额外有旧系统
    core/store/normalize.py::FIELD_ALIASES 里 "con_code": "symbol" 的记录
    印证（虽然那份表我们不能 import，但可以作为字段含义的佐证）。

    依赖模式（合法，不是本地计算）：symbols（这里语义是"概念代码列表"）为
    空时，从已落盘的 concept_list 里读概念代码列表，逐个请求 ths_member 再
    拼接——见 docs/reference/table_inventory.csv 里 concept_member 的
    reads_other_table_as_dependency=True。manager 由主会话整合时传入。
    ths_member 一次只认一个概念代码，没有批量参数，所以是逐个循环，不是
    一次性传逗号分隔列表（与 ths_index 不同）。
    """
    import pandas as pd  # noqa: PLC0415

    concept_codes = list(symbols) if symbols else []
    if not concept_codes and manager is not None:
        listing = manager.read("concept_list")
        if listing is not None and not listing.empty and "concept_code" in listing.columns:
            concept_codes = sorted(listing["concept_code"].dropna().unique().tolist())
    if not concept_codes:
        return pd.DataFrame()

    frames = []
    for concept_code in concept_codes:
        raw = pro.ths_member(ts_code=concept_code)
        if raw is not None and not raw.empty:
            frames.append(raw)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {"ts_code": "concept_code", "con_code": "symbol", "in_date": "include_date"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df = _normalize_ymd_col(df, "include_date")
    df["fetch_date"] = shanghai_today()
    keep = ["concept_code", "symbol", "include_date", "fetch_date"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_name_history(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    """pro.namechange(ts_code=symbol)（股票曾用名）。未经真实验证——字段
    名基于 Tushare 官方文档（ts_code/name/start_date/end_date/ann_date/
    change_reason；name 是"变更后生效的名称"，不是 old/new 一对）。旧
    adapter（get_name_history, tushare_adapter.py:2126）只做了日期列归一。

    old_name/new_name 需要把同一 symbol 按 start_date 排序后相邻两行的
    name 错位配对——这是跨行的派生计算，按规范放到
    schemas/contracts/concept.py::_fill_name_history_old_new（transform）
    里做，不在这里算。这里只把原始列改名。
    """
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> Any | None:
        raw = pro.namechange(ts_code=symbol)
        return raw if raw is not None and not raw.empty else None

    frames = collect_per_symbol(symbols, _fetch_one, table="name_change")
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    col_map = {"ts_code": "symbol", "start_date": "effective_date", "name": "new_name"}
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    df = _normalize_ymd_col(df, "effective_date")
    df["_source"] = "tushare"
    keep = ["symbol", "effective_date", "old_name", "new_name", "change_reason", "_source"]
    for col in keep:
        if col not in df.columns:
            df[col] = pd.NA
    return df[keep]


def _fetch_st_history(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    pro: Any,
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    """pro.stock_basic(list_status="L")。旧 adapter（get_st_stocks,
    tushare_adapter.py:2160）返回的是纯 list[str]（当前在市的 ST 股票代码
    列表），不是按日期的历史记录——这与 schema 上 `result_type="list"` 的
    标注吻合，说明这张表设计上就是"当前快照"语义，不是完整历史。

    本函数保留 name 字段用来区分 "*ST"（重大风险警示）和普通 "ST"，这是
    旧 adapter 丢弃掉但 stock_basic 本身就有的信息，不是新造字段。date 用
    当次抓取日期（fetch snapshot 的日期，不是 ST 生效日期——Tushare
    stock_basic 不提供 ST 生效日期，这是已知缺口）。
    """
    import pandas as pd  # noqa: PLC0415

    raw = pro.stock_basic(list_status="L", fields="ts_code,name")
    if raw is None or raw.empty:
        return pd.DataFrame()
    st_df = raw[raw["name"].str.contains("ST", na=False)].copy()
    if st_df.empty:
        return pd.DataFrame()
    st_df["symbol"] = st_df["ts_code"]
    st_df["date"] = shanghai_today()
    st_df["st_type"] = st_df["name"].apply(lambda n: "*ST" if "*ST" in str(n) else "ST")
    st_df["is_st"] = True
    st_df["_source"] = "tushare"
    return st_df[["symbol", "date", "st_type", "is_st", "_source"]]


FETCHERS = {
    "concept_list": _fetch_concept_list,
    "concept_member": _fetch_concept_member,
    "name_history": _fetch_name_history,
    "st_history": _fetch_st_history,
}

# 验证记录（2026-08-04）：全部 4 张表均未做真实 API 验证——Tushare token
# 被 5 个并行 agent session 共享，账号 IP 数量上限（5）已打满，pro_api 调用
# 一律返回"您的IP数量超限"，重试确认非瞬时抖动后按要求停止重试。
