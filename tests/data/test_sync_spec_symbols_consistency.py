"""门禁：`SyncSpec.symbols=None` 的表，其 fetcher 不能是"没有 symbols 就返回空"。

`SyncSpec.symbols` 的语义是"这张表要不要按 symbol 迭代"：
  - `"all"` / `"indices"` / ... → `data sync` 解析成真实代码列表传给 fetcher
  - `None`                     → 原样把 None 传给 fetcher（静态/宏观表）

真实事故：`stock_info` 的 SyncSpec 写着 `symbols=None`（本意大概是"这是
static plan 的表"），但它的 fetcher 是逐 symbol 调 cninfo 接口的，拿到 None
就走 `if not symbols: return 空表`——于是 `data sync` 每次都写 0 行，
而且退出码是 0、日志只有一句"写入行数: 0"，静默丢数据。

这个组合（契约声明不要 symbols × fetcher 要 symbols）永远是 bug，用静态
检查锁住，不需要联网。
"""

from __future__ import annotations

import inspect
import re

import pytest

from analysis_v2.data.sources.akshare import _DOMAIN_FETCHERS as AK_FETCHERS
from analysis_v2.data.sources.tushare import _DOMAIN_FETCHERS as TS_FETCHERS
from analysis_v2.schemas import _load_all_table_defs

# fetcher 里"没有 symbols 就直接返回空"的写法
_EARLY_RETURN = re.compile(r"if\s+not\s+symbols\s*:")

# 例外：fetcher 虽然有 `if not symbols` 分支，但前面会先从别处补出待取列表
# （如 concept_member 在 symbols 为空时从已落盘的 concept_list 读概念代码），
# 属于"依赖上游表"而不是"契约写错"。这类表单独在下面的用例里跟踪。
_DEPENDS_ON_UPSTREAM = {"concept_member"}


def _requires_symbols(fn) -> bool:
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return False
    return bool(_EARLY_RETURN.search(src))


def _pairs():
    out = []
    for td in _load_all_table_defs():
        specs = getattr(td, "sync", None) or ()
        if not specs or specs[0].symbols is not None:
            continue
        for source_name, registry in (("tushare", TS_FETCHERS), ("akshare", AK_FETCHERS)):
            fn = registry.get(td.name)
            if fn is not None:
                out.append((td.name, source_name, fn))
    return out


@pytest.mark.parametrize(
    ("table", "source", "fetcher"), _pairs(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_symbols_none_tables_have_symbol_free_fetchers(table, source, fetcher):
    if table in _DEPENDS_ON_UPSTREAM:
        pytest.skip(f"{table} 走上游表兜底，见 _DEPENDS_ON_UPSTREAM")
    assert not _requires_symbols(fetcher), (
        f"{table} 的 SyncSpec 声明 symbols=None（不按 symbol 迭代），但 "
        f"{source} 的 fetcher 里有 `if not symbols: return 空表`——"
        f"`data sync` 会静默写 0 行。要么把 SyncSpec.symbols 改成 'all'，"
        f"要么让 fetcher 不依赖 symbols。"
    )


def test_stock_info_declares_symbols_all():
    """回归：stock_info 曾因 symbols=None 每次同步静默写 0 行。"""
    td = {t.name: t for t in _load_all_table_defs()}["stock_info"]
    assert td.sync[0].symbols == "all", (
        "stock_info 是逐 symbol 取数的表，SyncSpec.symbols 必须是 'all'"
    )
