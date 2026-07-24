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
