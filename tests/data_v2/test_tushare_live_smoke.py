"""TushareSource 的 live smoke + 与旧 adapter 的真实双跑对拍。

不依赖网络的默认 pytest 不运行本文件的实质断言——无 ANALYSIS_TUSHARE_TOKEN
时全部 skip（与 tests/test_batch_write.py 的既有约定一致）。有 token 时才真正
发起远程调用，验证：

1. data_v2/sources/tushare.py 的 fetch() 能拿到真实数据；
2. 与旧 analysis_v2/data/tushare_adapter.py（真实 API，独立代码路径）逐字段
   比对完全一致——这是 stock_daily 唯一的权威对拍基线：
   data_cache/market_data/ 里的现有数据 _source="synthetic_fixture"，是测试
   合成数据，不能作为对拍基线（见 docs/plans/data_v2_migration_plan_20260803.md
   P2 执行记录）；
3. 下载→写→读的完整 data_v2/data_download_v2 链路对真实数据同样成立。

见 docs/design/data_v2_and_data_download_v2_20260803.md §12（对应旧编号，实际
见本设计文档 §7 已知的坑）。
"""

from __future__ import annotations

import os

import pytest

TEST_DATE = "2026-08-03"  # 固定一个已知的真实交易日，避免"今天"随运行时间漂移
TEST_SYMBOLS = ["000001.SZ", "600000.SH", "000002.SZ"]


def _require_token() -> str:
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN")
    if not token:
        pytest.skip("ANALYSIS_TUSHARE_TOKEN not set, skipping tushare live smoke")
    return token


def test_source_fetch_returns_real_stock_daily():
    _require_token()
    from analysis_v2.data_v2.sources.tushare import TushareSource

    src = TushareSource()
    df = src.fetch("stock_daily", TEST_DATE, TEST_DATE, TEST_SYMBOLS)
    assert not df.empty
    assert set(df["symbol"]) == set(TEST_SYMBOLS)
    assert (df["adjust"] == "none").all()
    assert (df["_source"] == "tushare").all()
    # 单位换算回归锚点：Tushare daily() 原始 vol 单位是手，amount 单位是千元；
    # 这里用真实数值的量级做粗校验（新股/极端行情除外，三只银行/地产大盘股
    # 成交量不可能低于百万股或成交额不可能低于十万元）。
    assert (df["volume"] > 1_000_000).all()
    assert (df["amount"] > 100_000).all()


def test_source_matches_legacy_adapter_field_by_field():
    """真正的双跑：新旧两条独立代码路径打同一个真实 API，逐字段必须完全一致。"""
    _require_token()
    import pandas as pd

    from analysis_v2.data.tushare_adapter import TushareDataSource
    from analysis_v2.data_v2.sources.tushare import TushareSource

    old = TushareDataSource()
    old_result = old.get_stock_daily(
        TEST_SYMBOLS, start_date=TEST_DATE, end_date=TEST_DATE, adjust="none"
    )
    if isinstance(old_result, dict):
        old_df = pd.concat(
            [df.reset_index().assign(symbol=s) for s, df in old_result.items()],
            ignore_index=True,
        )
    else:
        old_df = old_result.reset_index()
    old_df = old_df.sort_values("symbol").reset_index(drop=True)

    new_src = TushareSource()
    new_df = new_src.fetch("stock_daily", TEST_DATE, TEST_DATE, TEST_SYMBOLS)
    new_df = new_df.sort_values("symbol").reset_index(drop=True)

    common_cols = [
        c for c in old_df.columns if c in new_df.columns and c != "date"
    ]
    assert "amount" in common_cols and "volume" in common_cols
    for col in common_cols:
        old_v = old_df[col].astype(str).tolist()
        new_v = new_df[col].astype(str).tolist()
        assert old_v == new_v, f"字段 {col!r} 与旧 adapter 不一致：{old_v} vs {new_v}"


def test_adj_factor_matches_direct_pro_api_call():
    _require_token()
    from analysis_v2.data.tushare_adapter import TushareDataSource
    from analysis_v2.data_v2.sources.tushare import TushareSource

    old = TushareDataSource()
    old._ensure_pro()
    raw = old._pro.adj_factor(
        ts_code=",".join(TEST_SYMBOLS), trade_date=TEST_DATE.replace("-", "")
    )
    raw = raw.sort_values("ts_code").reset_index(drop=True)

    new_src = TushareSource()
    new_df = new_src.fetch("adj_factor", TEST_DATE, TEST_DATE, TEST_SYMBOLS)
    new_df = new_df.sort_values("symbol").reset_index(drop=True)

    assert raw["adj_factor"].tolist() == new_df["adj_factor"].tolist()


def test_full_pipeline_download_write_read_real_data(tmp_path):
    """P1 骨架（build_view + download_and_write）接真实 TushareSource 端到端跑通。

    已知限制：Tushare 账号有"最大 IP 数"配额（本轮验证中命中过
    "您的IP数量超限，最大数量为5个"），配额打满后本测试会失败，不是代码缺陷。
    见 docs/plans/data_v2_migration_plan_20260803.md P2 执行记录。
    """
    _require_token()
    from analysis_v2.data_download_v2 import FetchContext, download_and_write
    from analysis_v2.data_v2 import build_view
    from analysis_v2.data_v2.sources.tushare import TushareSource
    from analysis_v2.schemas.contracts import market_data, valuation

    stock_daily = next(td for td in market_data.TABLES if td.name == "stock_daily")
    adj_factor = next(td for td in valuation.TABLES if td.name == "adj_factor")

    view = build_view([stock_daily, adj_factor], base_dir=tmp_path)
    source = TushareSource()
    ctx = FetchContext(start=TEST_DATE, end=TEST_DATE, symbols=TEST_SYMBOLS)

    rows = download_and_write(stock_daily, source, view.manager, ctx)
    assert rows == len(TEST_SYMBOLS)
    rows_adj = download_and_write(adj_factor, source, view.manager, ctx)
    assert rows_adj == len(TEST_SYMBOLS)

    got = view.get_stock_daily(start_date=TEST_DATE, end_date=TEST_DATE)
    assert set(got["symbol"]) == set(TEST_SYMBOLS)
    assert (got["date"].astype(str) == TEST_DATE).all()

    got_adj = view.get_adj_factor(start_date=TEST_DATE, end_date=TEST_DATE)
    assert set(got_adj["symbol"]) == set(TEST_SYMBOLS)
