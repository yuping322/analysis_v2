"""向量引擎组与 eval_* 分组语义：引擎清单因子不应出现在 build_batch_groups。"""

from __future__ import annotations

import importlib

import pytest

from analysis_v2.factor_batch.batch_engine import (
    _invalidate_auto_groups_cache,
    build_batch_groups,
)
from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups
from analysis_v2.factor_batch.engine_group_specs import ENGINE_GROUP_SPECS


@pytest.fixture(autouse=True)
def _reload_factors_and_clear_eval_cache():
    import analysis_v2.factors.technical as technical_mod
    from analysis_v2.factors.legacy_factor_delegate import register_legacy_factor_delegates
    from analysis_v2.factors.ohlcv_batch_bridge import (
        register_bridged_vector_factors,
        register_synthetic_vector_output_factors,
    )

    importlib.reload(technical_mod)
    register_synthetic_vector_output_factors()
    register_bridged_vector_factors()
    register_legacy_factor_delegates()
    _invalidate_auto_groups_cache()
    yield
    _invalidate_auto_groups_cache()


def test_engine_managed_factors_not_in_eval_groups() -> None:
    engine_names = {n for _, _, names in ENGINE_GROUP_SPECS for n in names}
    eval_names = {n for _fn, avail in build_batch_groups().values() for n in avail}
    overlap = engine_names & eval_names
    assert not overlap, f"engine/eval overlap: {sorted(overlap)[:20]}"


def test_ma5_only_in_vector_engine_groups() -> None:
    eval_names = {n for _fn, avail in build_batch_groups().values() for n in avail}
    assert "ma_5" not in eval_names
    assert "ma_5" in get_engine_batch_groups()["ma_ema"][1]
