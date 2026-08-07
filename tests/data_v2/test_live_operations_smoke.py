"""`data_v2/sources/live_operations.py::NewStackLiveOperations` 的 live
smoke——从旧栈 `AutoDataSource` 路由搬到新栈直连 SDK/本地文件的
`OperationDef` 方法（见 P5 "C：真正删除 router.py 的隐式联网 fallback"
执行记录，`get_interactive_qa` 是 P6 步骤2补齐时新增的，`get_policy_news`/
`get_realtime_news`/`resolve_symbol_themes` 是 P6-B1 深化（2026-08-07）
补齐的最后 3 个）。

`get_market_anomalies`/`get_new_high_low_stat`/`get_realtime_hot`/
`get_interactive_qa` 是 AKShare（不需要 token，按连接异常 skip，跟
`test_akshare_live_smoke.py` 同一个约定）；`get_block_trade`/
`get_policy_news` 是 Tushare（按 token 是否设置 skip，跟
`test_tushare_live_smoke.py` 同一个约定）；`get_realtime_news` 依赖
NewsNow 公共 API（网络异常 skip）；`resolve_symbol_themes` 纯读本地
parquet/JSON 文件，不联网，不需要 skip。
"""

from __future__ import annotations

import os

import pytest


def test_get_market_anomalies_real_fetch():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_market_anomalies")
    except Exception as e:
        pytest.skip(f"AKShare stock_changes_em 这次不可达，跳过：{e}")
    assert df is not None


def test_get_new_high_low_stat_real_fetch():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_new_high_low_stat")
    except Exception as e:
        pytest.skip(f"AKShare stock_a_high_low_statistics 这次不可达，跳过：{e}")
    assert df is not None


def test_get_realtime_hot_real_fetch():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_realtime_hot")
    except Exception as e:
        pytest.skip(f"AKShare stock_hot_rank_detail_realtime_em 这次不可达，跳过：{e}")
    assert df is not None
    if not df.empty:
        assert "hot_rank" in df.columns or "排名" in df.columns


def test_get_block_trade_real_fetch():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN")
    if not token:
        pytest.skip("ANALYSIS_TUSHARE_TOKEN not set, skipping tushare live smoke")

    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    df = NewStackLiveOperations().call("get_block_trade", "2026-08-05")
    assert df is not None


def test_get_interactive_qa_real_fetch():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_interactive_qa", "000001.SZ", limit=5)
    except Exception as e:
        pytest.skip(f"AKShare 互动易接口这次不可达，跳过：{e}")
    assert df is not None


def test_get_policy_news_real_fetch():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN")
    if not token:
        pytest.skip("ANALYSIS_TUSHARE_TOKEN not set, skipping tushare live smoke")

    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_policy_news")
    except Exception as e:
        # `pro.npr()` 是付费权限接口，不是所有 token 套餐都有——跟
        # `call_auction`（`stk_auction`）是同一类"代码没问题，token 权限不够"
        # 的已知限制，见 fetch_policy_news docstring。
        pytest.skip(f"Tushare npr 权限不足或不可达，跳过：{e}")
    assert df is not None


def test_get_realtime_news_real_fetch():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    try:
        df = NewStackLiveOperations().call("get_realtime_news", limit_per_source=5)
    except Exception as e:
        pytest.skip(f"NewsNow 这次不可达，跳过：{e}")
    assert df is not None


def test_resolve_symbol_themes_returns_list():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    result = NewStackLiveOperations().call("resolve_symbol_themes", "000001.SZ")
    assert isinstance(result, list)


def test_unsupported_method_raises_value_error():
    from analysis_v2.data_v2.sources.live_operations import NewStackLiveOperations

    ops = NewStackLiveOperations()
    assert not ops.supports("get_this_method_does_not_exist")
    with pytest.raises(ValueError, match="不支持"):
        ops.call("get_this_method_does_not_exist")
