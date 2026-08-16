"""stock_daily 补算缺失派生字段——离线，不需要凭证。

Tushare 的 pro.daily() 直接给 pre_close/change/change_pct；AKShare 新浪端点
不给。两个源写同一张表，缺的字段统一补一次，不是每个 Source 各自算一遍。
见 docs/plans/data_v2_migration_plan_20260803.md P3 执行记录。

2026-08-15 机制换了，业务契约没变：原先是 `TableDef.transform` 挂一个回调，
回调内部延迟 import `core.store.normalize`——那让 `schemas` 这个零依赖契约层
静态依赖了 core（延迟 import 绕开的只是运行时的环，tach 照报违规）。现在
schemas 只声明 `fill_missing_ohlc_derived=True`，计算由写入方
`core/store/writer.py::write_table` 执行。

本文件因此改测两件事：契约仍然声明了这个需求，以及计算本身仍然"只补缺的、
不覆盖已有的"。契约层零依赖的性质由 `tests/test_schemas_zero_dependency.py`
用 AST 静态检查把守（那里也覆盖延迟 import）。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.store.normalize import compute_missing_derived_fields
from analysis_v2.schemas.contracts.market_data import TABLES

_STOCK_DAILY = next(t for t in TABLES if t.name == "stock_daily")


def test_contract_still_declares_the_need():
    """契约只声明、不实现——计算挂回 transform 就是把 core 依赖带回契约层的原路。"""
    assert _STOCK_DAILY.fill_missing_ohlc_derived is True
    assert _STOCK_DAILY.transform is None


def test_fills_missing_fields_without_overwriting_existing():
    """核心业务契约：已有值原样保留，只补缺的那些。"""
    df = pd.DataFrame(
        {
            "symbol": ["000001.SZ", "600000.SH"],
            "date": ["2026-08-03", "2026-08-03"],
            "close": [11.62, 9.63],
            # 000001.SZ 已有 pre_close（模拟 Tushare 路径）；600000.SH 没有
            # （模拟 AKShare-新浪路径）。
            "pre_close": [11.54, None],
        }
    )
    out = compute_missing_derived_fields(df)
    assert out.loc[out["symbol"] == "000001.SZ", "pre_close"].iloc[0] == 11.54
    assert out["pre_close"].notna().all()


def test_writer_is_the_one_that_applies_it():
    """声明得有人执行，否则就是把一个 bug 换成另一个（声明了但没人算）。"""
    import inspect

    from analysis_v2.core.store import writer

    src = inspect.getsource(writer.write_table)
    assert "fill_missing_ohlc_derived" in src
    assert "compute_missing_derived_fields" in src
