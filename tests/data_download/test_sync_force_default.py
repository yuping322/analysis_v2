"""Tests for sync force default and CLI --force override behavior.

锁定以下契约（防止 force 默认回归）：
1. DownloadStage.force 默认 False（不能回到 True，否则 daily sync 把 6 年全量重拉）
2. PLANS 中所有 stage 默认 force=False
3. DataDownloader 接受 force override，CLI --force 时强制覆盖所有 stage
4. stage.force=False 时 _needed_stock_daily_adjusts 走增量判断路径（不直接 return all）
5. ctx.force=True 时 _needed_stock_daily_adjusts 直接 return 全部 adjust（保留强制重拉能力）
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from analysis_v2.data_download.fetcher import ADJUST_TYPES, DataFetcher, FetchContext
from analysis_v2.data_download.plans import PLANS, DownloadStage


def test_download_stage_force_default_is_false():
    """Defaults must be False — daily sync 应走增量跳过路径."""
    stage = DownloadStage(tables=["stock_daily"])
    assert stage.force is False


def test_all_plans_stages_default_force_false():
    """No stage should rely on force=True by default."""
    for plan_name, plan in PLANS.items():
        for i, stage in enumerate(plan.stages):
            assert stage.force is False, (
                f"plan={plan_name} stage[{i}] tables={stage.tables} force={stage.force}; "
                "must be False (走增量跳过路径，--force 由 CLI 显式启用)"
            )


def test_downloader_user_force_override_applies_to_all_stages():
    """CLI --force 应该覆盖所有 stage 的 force 设置."""
    from analysis_v2.data_download.downloader import DataDownloader

    dl = DataDownloader()
    dl._user_force = True

    for plan_name in ("daily", "bulk", "event"):
        plan = PLANS[plan_name]
        for stage in plan.stages:
            kwargs = dl._stage_to_fetch_kwargs(stage, "2026-07-24", {})
            assert kwargs["force"] is True, (
                f"plan={plan_name} tables={stage.tables} force 不应保留 stage 默认值"
            )

    # 不设 override 时，应保留 stage.force=False
    dl._user_force = None
    plan = PLANS["daily"]
    stage = plan.stages[0]
    kwargs = dl._stage_to_fetch_kwargs(stage, "2026-07-24", {})
    assert kwargs["force"] is False


def test_needed_stock_daily_adjusts_force_returns_all_when_forced():
    """ctx.force=True 必须保留强制重拉能力（不能丢这个能力）."""
    fetcher = DataFetcher()
    ctx = FetchContext(
        symbols=["000001.SZ"],
        start_date="2020-01-01",
        end_date="2026-07-24",
        force=True,
    )
    needed = fetcher._needed_stock_daily_adjusts(ctx)
    assert needed == list(ADJUST_TYPES)


def test_needed_stock_daily_adjusts_skips_when_not_forced_and_complete(monkeypatch):
    """force=False 且 latest partition 完整时应返回空 list（增量跳过路径）."""
    fetcher = DataFetcher()
    fetcher._existing_stock_daily_adjusts = MagicMock(
        return_value={"qfq", "hfq", "none"}
    )
    ctx = FetchContext(
        symbols=["000001.SZ"],
        start_date="2020-01-01",
        end_date="2026-07-24",
        force=False,
    )
    needed = fetcher._needed_stock_daily_adjusts(ctx)
    assert needed == []
    fetcher._existing_stock_daily_adjusts.assert_called_once_with(ctx)


def test_needed_stock_daily_adjusts_partial_when_some_adjusts_missing(monkeypatch):
    """force=False 且 latest partition 缺 hfq 时只返回缺失 adjust."""
    fetcher = DataFetcher()
    fetcher._existing_stock_daily_adjusts = MagicMock(return_value={"qfq", "none"})
    ctx = FetchContext(
        symbols=["000001.SZ"],
        start_date="2020-01-01",
        end_date="2026-07-24",
        force=False,
    )
    needed = fetcher._needed_stock_daily_adjusts(ctx)
    assert needed == ["hfq"]


def test_needed_stock_daily_adjusts_all_when_no_partition(monkeypatch):
    """force=False 但 latest partition 不存在时返回全部 adjust（首次拉数据）."""
    fetcher = DataFetcher()
    fetcher._existing_stock_daily_adjusts = MagicMock(return_value=None)
    ctx = FetchContext(
        symbols=["000001.SZ"],
        start_date="2020-01-01",
        end_date="2026-07-24",
        force=False,
    )
    needed = fetcher._needed_stock_daily_adjusts(ctx)
    assert needed == list(ADJUST_TYPES)


# ─── _should_skip 范围模式：last-mile 增量语义 ──────────────────────────────


def _ctx(force=False, start="2020-01-01", end="2026-07-24"):
    """Helper：构造 FetchContext.
    
    is_single_day 由 property 自动判断 (start_date == end_date)。
    """
    from datetime import datetime as _dt

    return FetchContext(
        symbols=["000001.SZ"],
        start_date=_dt.strptime(start, "%Y-%m-%d"),
        end_date=_dt.strptime(end, "%Y-%m-%d"),
        force=force,
    )


def test_should_skip_returns_false_when_force(monkeypatch):
    """ctx.force=True 时 _should_skip 始终 False（强制重拉能力保留）."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher._manager, "list_partitions", lambda t: ["2026-07-22"])
    monkeypatch.setattr(fetcher, "_get_trading_day_set", lambda: {"2026-07-23", "2026-07-24"})
    assert fetcher._should_skip("stock_valuation", _ctx(force=True)) is False


def test_should_skip_returns_false_when_no_partitions(monkeypatch):
    """冷启动时（无 partition）不跳——给 handler 拉数据机会."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher._manager, "list_partitions", lambda t: [])
    monkeypatch.setattr(fetcher, "_get_trading_day_set", lambda: {"2026-07-23"})
    assert fetcher._should_skip("stock_valuation", _ctx()) is False


def test_should_skip_returns_false_when_history_has_gaps(monkeypatch):
    """全量缺口检查：范围内有缺口日（07-23 缺失）即使 latest 已覆盖 → 不跳过.

    防止历史缺口被当成"已完成"而永不修复（防止数据写坏）。
    """
    fetcher = DataFetcher()
    # latest=2026-07-24 已覆盖 latest_expected，但 07-23 缺失 → 不能跳
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2020-01-15", "2024-06-01", "2026-07-22", "2026-07-24"],
    )
    monkeypatch.setattr(
        fetcher,
        "_get_trading_day_set",
        lambda: {"2026-07-22", "2026-07-23", "2026-07-24"},
    )
    assert fetcher._should_skip("stock_valuation", _ctx()) is False


def test_should_skip_returns_true_when_all_partitions_present(monkeypatch):
    """全量缺口检查：范围内所有预期交易日分区都存在 → 跳过."""
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2026-07-22", "2026-07-23", "2026-07-24"],
    )
    monkeypatch.setattr(
        fetcher,
        "_get_trading_day_set",
        lambda: {"2026-07-22", "2026-07-23", "2026-07-24"},
    )
    assert fetcher._should_skip("stock_valuation", _ctx()) is True


def test_should_skip_returns_false_when_latest_partition_older_than_latest_expected(
    monkeypatch,
):
    """latest_existing=2026-07-22 < latest_expected=2026-07-24 → 跳不过，handler 拉新."""
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2020-01-15", "2026-07-22"],
    )
    monkeypatch.setattr(
        fetcher,
        "_get_trading_day_set",
        lambda: {"2026-07-22", "2026-07-23", "2026-07-24"},
    )
    assert fetcher._should_skip("stock_valuation", _ctx()) is False


# ─── _incremental_range：handler 增量 fetch 起点裁剪 ───────────────────────


def test_incremental_range_returns_original_when_force(monkeypatch):
    """force=True 时不裁剪——返回原始 [start, end]."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher._manager, "list_partitions", lambda t: ["2026-07-22"])
    s, e = fetcher._incremental_range("stock_valuation", _ctx(force=True))
    assert s == "2020-01-01"
    assert e == "2026-07-24"


def test_incremental_range_returns_original_when_no_partitions(monkeypatch):
    """冷启动时保留原始 [start, end]."""
    fetcher = DataFetcher()
    monkeypatch.setattr(fetcher._manager, "list_partitions", lambda t: [])
    s, e = fetcher._incremental_range("stock_valuation", _ctx())
    assert s == "2020-01-01"
    assert e == "2026-07-24"


def test_incremental_range_clips_start_when_history_contiguous(monkeypatch):
    """历史连续（无缺口）→ 增量 start=latest_existing+1=2026-07-23."""
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2026-07-20", "2026-07-21", "2026-07-22"],
    )
    monkeypatch.setattr(
        fetcher,
        "_get_trading_day_set",
        lambda: {"2026-07-20", "2026-07-21", "2026-07-22", "2026-07-23", "2026-07-24"},
    )
    s, e = fetcher._incremental_range("stock_valuation", _ctx())
    assert s == "2026-07-23"
    assert e == "2026-07-24"


def test_incremental_range_returns_full_when_history_has_gap(monkeypatch):
    """历史有缺口（07-21 缺失）→ 返回全量 range 重拉修复，而非只补最新."""
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2026-07-20", "2026-07-22"],
    )
    monkeypatch.setattr(
        fetcher,
        "_get_trading_day_set",
        lambda: {"2026-07-20", "2026-07-21", "2026-07-22", "2026-07-23", "2026-07-24"},
    )
    s, e = fetcher._incremental_range("stock_valuation", _ctx())
    assert s == "2020-01-01"
    assert e == "2026-07-24"


def test_incremental_range_never_earlier_than_original_start(monkeypatch):
    """latest_existing 比 ctx.start_date 还早时不前移到原起点之前."""
    fetcher = DataFetcher()
    monkeypatch.setattr(
        fetcher._manager,
        "list_partitions",
        lambda t: ["2019-12-30"],
    )
    s, e = fetcher._incremental_range("stock_valuation", _ctx(start="2020-01-01"))
    assert s == "2020-01-01"  # 不回到 2019-12-31
    assert e == "2026-07-24"
