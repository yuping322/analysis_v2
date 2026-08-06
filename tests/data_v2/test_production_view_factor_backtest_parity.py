"""P5 完成度对照「B」：因子/回测路径一致性——不是"数值本身对不对"（那需要
真实市场数据规模，见 docs/plans/data_v2_migration_plan_20260803.md P5"未
覆盖"），是"切换数据源对象（legacy → View）会不会改变同一份本地数据算出
来的因子面板/回测结果"。这是原 P5 verify 标准第 3 条("因子零改动验证：
结果 checksum 与切换前一致")第一次被真正执行，用当前本地已有数据（不需要
额外真实网络数据），不是离线 mock。

两条测试对应两种可行的对拍：

1. `daily_basic` 是目前唯一确认没被 `_auto_generate_storage_readers` 的
   `_manual_methods` 保护名单坑掉的、有真实本地数据的表（见 P5 执行记录
   "发现的旧栈问题"）——用它构建一个真实的价值因子面板（pe_ttm 截面排名），
   legacy `StorageDataSource` 和 `View` 两条独立读路径对拍。

2. 用 `stock_daily`（本地是 synthetic_fixture，但两条读路径读的是同一份
   数据，不影响"路径一致性"这个验证目的）构建 close_panel + 动量因子，
   跑一次完整的 factor → weights → `run_strategy_backtest` 流水线。
   **这里没有做 legacy StorageDataSource 对拍**：P5 执行记录已经证实
   `StorageDataSource.get_stock_daily` 被那个 pre-existing bug 坑成恒返回
   空——拿它当对拍基线只会得到"legacy 是空、View 有数据"这种因为 legacy
   自身故障导致的伪·不一致，不是这个测试要验证的东西。改成验证 View 自己
   的两条子路径（`get_stock_daily` 的领域覆盖 vs `manager.read()` 直读）
   在喂给同一个执行核心（`run_strategy_backtest`）后产出逐 bit 一致的
   回测结果——这是"读路径不改变下游数值"这条不变量的直接验证。
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_daily_basic_value_factor_panel_matches_between_view_and_legacy():
    """pe_ttm 截面排名因子：legacy StorageDataSource 和 View 各自独立构建
    面板，逐 cell 数值一致。"""
    from analysis_v2.data.storage import StorageDataSource
    from analysis_v2.data_v2 import build_production_view

    view = build_production_view()
    real = view.manager.read("daily_basic")
    real = real[real.get("_source", "") != "synthetic_fixture"] if not real.empty else real
    if real.empty:
        pytest.skip("data_cache/market_data 里没有真实（非 synthetic_fixture）daily_basic 数据")

    symbols = sorted(real["symbol"].unique())
    if len(symbols) < 2:
        pytest.skip("真实 daily_basic 数据只有一个 symbol，做不了截面排名")
    start, end = real["date"].astype(str).min(), real["date"].astype(str).max()

    legacy = StorageDataSource()

    def _build_pe_panel(ds) -> pd.DataFrame:
        cols = {}
        for sym in symbols:
            df = ds.get_daily_basic(sym, start_date=start, end_date=end)
            if df.empty:
                continue
            cols[sym] = df["pe_ttm"]
        panel = pd.DataFrame(cols)
        # 截面排名：pe_ttm 越低排名越靠前（越"便宜"），标准的价值因子构造方式。
        return panel.rank(axis=1, pct=True, ascending=True)

    legacy_panel = _build_pe_panel(legacy).sort_index()
    view_panel = _build_pe_panel(view).sort_index()

    assert legacy_panel.shape == view_panel.shape, (
        f"legacy {legacy_panel.shape} vs view {view_panel.shape}"
    )
    assert list(legacy_panel.columns) == list(view_panel.columns)
    diff = (legacy_panel.to_numpy() - view_panel.to_numpy())
    diff = np.abs(np.nan_to_num(diff, nan=0.0))
    assert diff.max() < 1e-9, (
        f"legacy 和 view 构建的 pe_ttm 排名因子面板不一致，最大差异 {diff.max()}"
    )


def test_view_backtest_pipeline_deterministic_across_read_paths():
    """View 的 `get_stock_daily` 领域覆盖 vs `manager.read()` 直读，各自
    独立构建 close_panel，喂给同一个动量因子 + `run_strategy_backtest`
    执行核心，回测结果逐字段一致——验证 View 的读路径包装本身不改变下游
    数值，这是"读路径切换不影响因子/回测"这条不变量能在当前数据条件下
    验证到的最大范围（stock_daily 本地是 synthetic_fixture，不是真实
    行情，不代表数值本身有意义，只用于路径一致性）。"""
    from analysis_v2.backtesting.strategy_runner import run_strategy_backtest
    from analysis_v2.data_v2 import build_production_view

    view = build_production_view()
    all_daily = view.manager.read("stock_daily", where={"adjust": "qfq"})
    if all_daily.empty:
        pytest.skip("data_cache/market_data 里没有 stock_daily 数据（qfq）")

    symbols = sorted(all_daily["symbol"].unique())[:5]
    if len(symbols) < 2:
        pytest.skip("stock_daily 本地数据不足 2 个 symbol")
    start, end = all_daily["date"].astype(str).min(), all_daily["date"].astype(str).max()

    def _close_panel_via_view_method() -> pd.DataFrame:
        cols = {}
        for sym in symbols:
            df = view.get_stock_daily(symbol=sym, start_date=start, end_date=end, adjust="qfq")
            if not df.empty:
                cols[sym] = df["close"]
        return pd.DataFrame(cols)

    def _close_panel_via_raw_manager_read() -> pd.DataFrame:
        raw = view.manager.read(
            "stock_daily",
            where={"symbol": symbols, "date": (start, end), "adjust": "qfq"},
        )
        raw = raw.sort_values("date").drop_duplicates(subset=["symbol", "date"], keep="last")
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
