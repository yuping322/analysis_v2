"""build_sync_plan_stages：从 TableDef.sync 直接派生，不经过 AutoRegistry。"""

from __future__ import annotations

import pytest

from analysis_v2.data_download_v2 import PlanConflictError, build_sync_plan_stages
from analysis_v2.schemas.base import SyncSpec, TableDef


def _table(name: str, plan: str, stage: int, **spec_kwargs) -> TableDef:
    return TableDef(
        name=name,
        schema={"symbol": "string", "date": "date"},
        primary_key=["symbol", "date"],
        partition_by="date",
        sync=(SyncSpec(plan=plan, stage=stage, **spec_kwargs),),
        source="remote",
        custom_storage=False,
    )


def test_same_stage_multiple_tables_merge():
    tables = [
        _table("dummy_a", "daily", 1, symbols="all", start="2020-01-01", workers=2),
        _table("dummy_b", "daily", 1, symbols="all", start="2020-01-01", workers=2),
    ]
    stages = build_sync_plan_stages(tables)
    assert stages["daily"][0]["tables"] == ["dummy_a", "dummy_b"]


def test_different_stage_order_preserved():
    tables = [
        _table("dummy_late", "daily", 2),
        _table("dummy_early", "daily", 1),
    ]
    stages = build_sync_plan_stages(tables)
    assert [s["tables"][0] for s in stages["daily"]] == ["dummy_early", "dummy_late"]


def test_inconsistent_reuse_raises():
    tables = [
        _table("dummy_a", "daily", 1, workers=2),
        _table("dummy_b", "daily", 1, workers=4),
    ]
    with pytest.raises(PlanConflictError, match="被不一致地复用"):
        build_sync_plan_stages(tables)
