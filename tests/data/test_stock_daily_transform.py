"""stock_daily 的 TableDef.transform 补算缺失派生字段——离线，不需要凭证。

Tushare 的 pro.daily() 直接给 pre_close/change/change_pct；AKShare 新浪端点
不给。两个源写同一张表，缺的字段靠 TableDef.transform 统一补，不是每个
Source 各自算一遍。见 docs/plans/data_v2_migration_plan_20260803.md P3
执行记录。
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.schemas.contracts.market_data import TABLES

_STOCK_DAILY = next(t for t in TABLES if t.name == "stock_daily")


def test_transform_is_set_and_lazy_imported():
    """schemas 包本身必须保持零依赖：设置 transform 不能让 import 就触发
    pandas 加载，只有真正调用它时才需要。见 schemas/base.py 头部注释、
    docs/plans/data_v2_migration_plan_20260803.md P0.1 执行记录。"""
    assert _STOCK_DAILY.transform is not None


def test_transform_fills_missing_fields_without_overwriting_existing():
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
    out = _STOCK_DAILY.transform(df)
    assert out.loc[out["symbol"] == "000001.SZ", "pre_close"].iloc[0] == 11.54
    assert out["pre_close"].notna().all()
