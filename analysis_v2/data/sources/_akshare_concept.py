"""concept 域的 AKShare 取数——一个源一个文件的补充（见
docs/design/data_v2_and_data_download_v2_20260803.md §4）。

主入口 data/sources/akshare.py 按表名分发到这里的 FETCHERS 字典。签名比
`_tushare_*.py` 少一个 `pro`：`(source, start, end, symbols, adjust)`。

本域 4 张表里，2 张实现：concept_list、name_history。concept_member、
st_history 旧 adapter 走的东方财富 `_em` 端点被拦截，未实现；concept_member
额外确认过当前 akshare 版本（1.18.64）里没有同花顺/新浪的概念成分股函数可替代
（`stock_board_concept_cons_ths` 不存在，`dir(akshare)` 里同花顺概念相关只有
`_name_ths`/`_info_ths`/`_index_ths`/`_summary_ths`，都不是成分股列表）。

真实 API 验证（2026-08-04，真实网络调用）：

- concept_list：不是旧 adapter AKShareAdapter.get_concept_list 用的
  `ak.stock_board_concept_name_em()`（东财，被拦截），也不是旧 adapter 里
  独立函数 `get_concept_list_ths()` 用的 `ak.stock_board_concept_info_ths()`
  ——真实验证后发现那个函数需要传具体某个概念板块的名称，返回的是那一个
  板块的实时行情摘要（今开/昨收/涨跌幅等 10 个键值对），根本不是"概念列表"，
  旧 adapter 这里选错了函数。改用 `ak.stock_board_concept_name_ths()`
  （无参，同花顺全量概念列表），真实验证返回 375 行，列 ["name","code"]。
  stock_count（成分股数量）该端点不提供，已知缺口。
- name_history：旧 adapter 主路径 `ak.stock_info_sz_change_name()`
  （深交所官网）真实验证 `ConnectionResetError`——沙箱代理不放行，与
  东方财富同类阻断，跳过，不重试。回退路径
  `ak.stock_info_change_name(symbol="000001")`（新浪财经）真实验证可用，
  返回 3 行 ["index","name"]——只有连续曾用名序列，**没有变更日期**（新浪
  这个端点本身不提供日期，旧 adapter 注释里也写了"无日期"）。相邻两个名称
  错位配对成 old_name/new_name，effective_date 留空——这会导致同一 symbol
  多次改名时 primary_key=[symbol, effective_date] 撞主键（多行 effective_date
  都是 None），是这个数据源本身的真实限制，不是本文件的实现缺陷，如实标注、
  不隐藏。
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from analysis_v2.data._error import collect_per_symbol

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def _fetch_concept_list(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,  # noqa: ARG001
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    raw = ak.stock_board_concept_name_ths()
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.rename(columns={"code": "concept_code", "name": "concept_name"})
    df["stock_count"] = pd.NA
    df["source"] = "ths"
    df["fetch_date"] = pd.Timestamp.today().strftime("%Y-%m-%d")
    df["_source"] = "akshare_ths"
    keep = ["concept_code", "concept_name", "stock_count", "source", "fetch_date", "_source"]
    return df[keep]


def _fetch_name_history(  # noqa: PLR0913
    source: Any,  # noqa: ARG001
    start: str | None,  # noqa: ARG001
    end: str | None,  # noqa: ARG001
    symbols: Sequence[str] | None,
    adjust: str | None = None,  # noqa: ARG001
    manager: Any = None,  # noqa: ARG001
) -> pd.DataFrame:
    """深交所官网路径（stock_info_sz_change_name）被沙箱代理拦截，只用新浪
    回退路径（stock_info_change_name）——见文件头"真实 API 验证"里对
    effective_date 缺失、可能撞主键的说明。"""
    import akshare as ak  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    if not symbols:
        return pd.DataFrame()

    def _fetch_one(symbol: str) -> list[dict[str, Any]] | None:
        code = symbol.split(".", maxsplit=1)[0]
        raw = ak.stock_info_change_name(symbol=code)
        if raw is None or raw.empty or len(raw) < 2 or "name" not in raw.columns:
            return None
        return [
            {
                "symbol": symbol,
                "effective_date": None,
                "old_name": raw.iloc[i]["name"],
                "new_name": raw.iloc[i + 1]["name"],
                "change_reason": None,
                "_source": "akshare_sina",
            }
            for i in range(len(raw) - 1)
        ]

    rows: list[dict[str, Any]] = [
        row
        for group in collect_per_symbol(symbols, _fetch_one, table="name_change")
        for row in group
    ]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


FETCHERS = {
    "concept_list": _fetch_concept_list,
    "name_history": _fetch_name_history,
}
