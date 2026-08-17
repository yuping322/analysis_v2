"""P5 完成度对照「B」：因子/回测路径一致性——不是"数值本身对不对"（那需要
真实市场数据规模，见 docs/plans/data_v2_migration_plan_20260803.md P5"未
覆盖"），是"切换数据源对象（legacy → View）会不会改变同一份本地数据算出
来的因子面板/回测结果"。这是原 P5 verify 标准第 3 条("因子零改动验证：
结果 checksum 与切换前一致")第一次被真正执行，用当前本地已有数据（不需要
额外真实网络数据），不是离线 mock。

用 `stock_daily`（本地是 synthetic_fixture，但两条读路径读的是同一份
数据，不影响"路径一致性"这个验证目的）构建 close_panel + 动量因子，
跑一次完整的 factor → weights → `run_strategy_backtest` 流水线，验证 View
自己的两条子路径（`get_stock_daily` 的领域覆盖 vs `manager.read()` 直读）
在喂给同一个执行核心（`run_strategy_backtest`）后产出逐 bit 一致的
回测结果——这是"读路径不改变下游数值"这条不变量的直接验证。

P6-B1（2026-08-07）：原本跟旧 `StorageDataSource`（已物理删除）做 pe_ttm
排名因子面板对拍的
`test_daily_basic_value_factor_panel_matches_between_view_and_legacy` 已随
storage.py 删除而移除——对拍基线不存在之后不再可测。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_view_backtest_pipeline_deterministic_across_read_paths():
    """View 的 `get_stock_daily` 领域覆盖 vs `manager.read()` 直读，各自
    独立构建 close_panel，喂给同一个动量因子 + `run_strategy_backtest`
    执行核心，回测结果逐字段一致——验证 View 的读路径包装本身不改变下游
    数值，这是"读路径切换不影响因子/回测"这条不变量能在当前数据条件下
    验证到的最大范围（stock_daily 本地是 synthetic_fixture，不是真实
    行情，不代表数值本身有意义，只用于路径一致性）。"""
    from analysis_v2.backtesting.strategy_runner import run_strategy_backtest
    from analysis_v2.data import build_production_view

    view = build_production_view()
    all_daily = view.manager.read("stock_daily", where={"adjust": "qfq"})
    if all_daily.empty:
        pytest.skip("data_cache/market_data 里没有 stock_daily 数据（qfq）")

    symbols = sorted(all_daily["symbol"].unique())[:5]
    if len(symbols) < 2:
        pytest.skip("stock_daily 本地数据不足 2 个 symbol")
    start, end = (
        all_daily["date"].astype(str).min(),
        all_daily["date"].astype(str).max(),
    )

    def _close_panel_via_view_method() -> pd.DataFrame:
        cols = {}
        for sym in symbols:
            df = view.get_stock_daily(
                symbol=sym, start_date=start, end_date=end, adjust="qfq"
            )
            if not df.empty:
                cols[sym] = df["close"]
        return pd.DataFrame(cols)

    def _close_panel_via_raw_manager_read() -> pd.DataFrame:
        raw = view.manager.read(
            "stock_daily",
            where={"symbol": symbols, "date": (start, end), "adjust": "qfq"},
        )
        raw = raw.sort_values("date").drop_duplicates(
            subset=["symbol", "date"], keep="last"
        )
        return raw.pivot(index="date", columns="symbol", values="close")

    close_a = _close_panel_via_view_method().sort_index()
    close_b = _close_panel_via_raw_manager_read().sort_index()
    close_a.index = pd.to_datetime(close_a.index)
    close_b.index = pd.to_datetime(close_b.index)
    common_idx = close_a.index.intersection(close_b.index)
    common_cols = close_a.columns.intersection(close_b.columns)
    close_a = close_a.loc[common_idx, common_cols]
    close_b = close_b.loc[common_idx, common_cols]
    if close_a.empty or len(common_idx) < 25:
        pytest.skip("stock_daily 本地数据不足以构建有意义的动量因子（需要 >20 天）")

    def _momentum_weights(close: pd.DataFrame) -> pd.DataFrame:
        factor = close.pct_change(20)
        ranks = factor.rank(axis=1, pct=True, ascending=False)
        selected = ranks <= 0.5
        weights = selected.astype(float)
        row_sum = weights.sum(axis=1).replace(0, np.nan)
        return weights.div(row_sum, axis=0).fillna(0.0)

    bt_a = run_strategy_backtest(_momentum_weights(close_a), close_a)
    bt_b = run_strategy_backtest(_momentum_weights(close_b), close_b)

    dict_a, dict_b = bt_a.to_dict(), bt_b.to_dict()
    assert dict_a["result"].keys() == dict_b["result"].keys()
    for key in dict_a["result"]:
        va, vb = dict_a["result"][key], dict_b["result"][key]
        if isinstance(va, float) and isinstance(vb, float):
            assert abs(va - vb) < 1e-9, f"{key}: {va} != {vb}"
        else:
            assert va == vb, f"{key}: {va!r} != {vb!r}"
