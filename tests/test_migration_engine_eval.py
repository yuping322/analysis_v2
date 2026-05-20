"""L3：``evaluate`` 与 ``batch_vector_engine`` 引擎组列对齐。"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.context import DataContext
from analysis_v2.factors.migration_scope import engine_group_implemented_factors

from tests.conftest_migration import repopulate_factor_registry_after_contract_clear  # noqa: F401
from tests.test_compute_batch_eval_equivalence import _two_symbol_panel


@pytest.fixture(autouse=True)
def _registry(repopulate_factor_registry_after_contract_clear):  # noqa: ANN001
    return None


# evaluate vs engine group 对齐测试覆盖所有 16 个引擎组
_L3_ENGINE_GROUPS: frozenset[str] = frozenset({
    "ma_ema", "oscillators", "atr", "bollinger", "trend", "vol_price",
    "ar_br_psy_vr", "wvad_vdiff_cr", "trix_mass", "statistics",
    "candlestick", "price_position", "money_flow", "aroon_rsrs",
    "risk_metrics", "momentum_quality",
})

_L3_ATOL_BY_GROUP: dict[str, float] = {
    "bollinger": 5e-3,
    "trend": 1e-3,
    "oscillators": 1e-3,
    "volume": 1e-3,
    "ar_br_psy_vr": 1e-3,
    "wvad_vdiff_cr": 1e-3,
    "trix_mass": 1e-3,
    "statistics": 5e-3,
    "candlestick": 1e-5,
    "price_position": 1e-3,
    "money_flow": 1e-3,
    "aroon_rsrs": 1e-3,
    "risk_metrics": 1e-3,
    "momentum_quality": 1e-3,
}


def _engine_groups_for_l3() -> list[tuple[str, str]]:
    """(group_id, factor_name) 参数化用。"""
    pairs: list[tuple[str, str]] = []
    for gid, names in engine_group_implemented_factors().items():
        if gid not in _L3_ENGINE_GROUPS:
            continue
        for name in names:
            if gid == "oscillators" and name.startswith("emac_"):
                continue
            pairs.append((gid, name))
    return pairs


@pytest.mark.slow
@pytest.mark.parametrize(("group_id", "factor_name"), _engine_groups_for_l3())
def test_evaluate_matches_engine_group_column(
    group_id: str, factor_name: str
) -> None:
    """已实现因子：``evaluate`` 与向量引擎组同名列一致。"""
    daily = _two_symbol_panel()
    groups = get_engine_batch_groups()
    assert group_id in groups
    fn, avail = groups[group_id]
    assert factor_name in avail

    gdf = fn(daily)
    assert factor_name in gdf.columns

    fac = FactorRegistry.get(factor_name)
    ctx = DataContext.from_df(
        daily, fac.batch_input_map(), mode="batch", symbol_col="symbol"
    )
    row = fac.evaluate(ctx)
    atol = _L3_ATOL_BY_GROUP.get(group_id, 1e-5)
    np.testing.assert_allclose(
        np.asarray(row, dtype=np.float64),
        np.asarray(gdf[factor_name].values, dtype=np.float64),
        rtol=1e-5,
        atol=atol,
        equal_nan=True,
        err_msg=f"{factor_name} vs engine group {group_id}",
    )
