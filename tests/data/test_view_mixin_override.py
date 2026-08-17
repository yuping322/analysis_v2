"""DomainMixin 覆盖优先于默认装配的读实现。"""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data import DomainMixin, build_view
from analysis_v2.schemas.base import SyncSpec, TableDef

TABLE = TableDef(
    name="dummy_override_target",
    schema={"symbol": "string", "date": "date", "close": "float64"},
    primary_key=["symbol", "date"],
    partition_by="date",
    sync=(SyncSpec(plan="daily", stage=1),),
    source="remote",
    custom_storage=False,
)


class _MarketOverride(DomainMixin):
    def get_dummy_override_target(self, symbol=None, start_date=None, end_date=None):
        return pd.DataFrame(
            {"symbol": ["OVERRIDDEN"], "date": ["2026-08-01"], "close": [0.0]}
        )


def test_mixin_override_wins_over_default_reader(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path, mixins=[_MarketOverride])
    got = view.get_dummy_override_target()
    assert got["symbol"].iloc[0] == "OVERRIDDEN"


def test_no_override_falls_back_to_default_reader(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path, mixins=[])
    got = view.get_dummy_override_target()
    assert got.empty


def test_unknown_table_raises_attribute_error(tmp_path):
    view = build_view([TABLE], base_dir=tmp_path)
    with pytest.raises(AttributeError):
        view.get_table_that_does_not_exist()
