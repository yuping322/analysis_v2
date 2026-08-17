"""P1 骨架验收：2 张假表（一张 remote、一张 derived）+ mock source，
端到端跑通 下载→写→读，不碰真实网络和真实 data_cache/。

见 docs/plans/data_v2_migration_plan_20260803.md P1.1 / P1.2 verify。
"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data_download import FetchContext, download_and_write
from analysis_v2.data import build_view
from analysis_v2.schemas.base import SyncSpec, TableDef

REMOTE_TABLE = TableDef(
    name="dummy_quote",
    schema={"symbol": "string", "date": "date", "close": "float64"},
    primary_key=["symbol", "date"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=1),),
    source="remote",
    custom_storage=False,
)

DERIVED_TABLE = TableDef(
    name="dummy_high_price_flag",
    schema={"symbol": "string", "date": "date", "flagged": "bool"},
    primary_key=["symbol", "date"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=2),),
    source="dummy_quote",
    transform=lambda df: df.assign(flagged=df["close"] > 10.0)[
        ["symbol", "date", "flagged"]
    ],
    custom_storage=False,
)


class _MockSource:
    """离线假源：固定返回预置 DataFrame，不发起任何网络调用。"""

    name = "mock"

    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def fetch(self, table, start, end, symbols):
        return self._frame.copy()


@pytest.fixture
def raw_quotes() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["000001.SZ", "000002.SZ"],
            "date": ["2026-08-01", "2026-08-01"],
            "close": [9.5, 12.3],
        }
    )


def test_remote_table_download_write_read(tmp_path, raw_quotes):
    view = build_view([REMOTE_TABLE], base_dir=tmp_path)
    source = _MockSource(raw_quotes)
    ctx = FetchContext(start="2026-08-01", end="2026-08-01")

    rows = download_and_write(REMOTE_TABLE, source, view.manager, ctx)
    assert rows == 2

    got = view.get_dummy_quote(start_date="2026-08-01", end_date="2026-08-01")
    assert sorted(got["symbol"]) == ["000001.SZ", "000002.SZ"]
    assert set(got["close"]) == {9.5, 12.3}


def test_derived_table_reads_upstream_and_transforms(tmp_path, raw_quotes):
    """本地计算的表 = 统一格式前的一次转换：输入是已落盘的上游表，不联网。"""
    view = build_view([REMOTE_TABLE, DERIVED_TABLE], base_dir=tmp_path)
    source = _MockSource(raw_quotes)
    ctx = FetchContext(start="2026-08-01", end="2026-08-01")

    download_and_write(REMOTE_TABLE, source, view.manager, ctx)
    rows = download_and_write(DERIVED_TABLE, None, view.manager, ctx)
    assert rows == 2

    got = view.get_dummy_high_price_flag(start_date="2026-08-01", end_date="2026-08-01")
    flags = dict(zip(got["symbol"], got["flagged"], strict=True))
    assert flags == {"000001.SZ": False, "000002.SZ": True}


def test_derived_table_never_calls_source(tmp_path, raw_quotes):
    """derived 表传 source=None 也能跑通——证明它真的不联网。"""
    view = build_view([REMOTE_TABLE, DERIVED_TABLE], base_dir=tmp_path)
    download_and_write(
        REMOTE_TABLE, _MockSource(raw_quotes), view.manager, FetchContext()
    )
    rows = download_and_write(DERIVED_TABLE, None, view.manager, FetchContext())
    assert rows == 2


def test_remote_table_without_source_raises(tmp_path):
    view = build_view([REMOTE_TABLE], base_dir=tmp_path)
    with pytest.raises(ValueError, match="source"):
        download_and_write(REMOTE_TABLE, None, view.manager, FetchContext())


def test_adding_a_table_touches_only_its_own_tabledef(tmp_path, raw_quotes):
    """新增第三张表（不同 schema/plan）不需要改 view/engine 任何一行——
    同一套 build_view/download_and_write 代码原样处理它。"""
    third_table = TableDef(
        name="dummy_volume",
        schema={"symbol": "string", "date": "date", "volume": "float64"},
        primary_key=["symbol", "date"],
        partition_by="date",
        sync=(SyncSpec(plan="weekly", stage=1),),
        source="remote",
        custom_storage=False,
    )
    view = build_view([REMOTE_TABLE, DERIVED_TABLE, third_table], base_dir=tmp_path)
    frame = pd.DataFrame(
        {"symbol": ["000001.SZ"], "date": ["2026-08-01"], "volume": [1000.0]}
    )
    rows = download_and_write(
        third_table, _MockSource(frame), view.manager, FetchContext()
    )
    assert rows == 1
    got = view.get_dummy_volume(start_date="2026-08-01", end_date="2026-08-01")
    assert got["volume"].iloc[0] == 1000.0
