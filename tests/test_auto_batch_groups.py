"""build_batch_groups 自动生成与引擎组统一调度"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch.batch_engine import (
    _invalidate_auto_groups_cache,
    build_batch_groups,
    compute_batch_factors,
)
from analysis_v2.factor_batch.batch_vector_engine import get_engine_batch_groups


@pytest.fixture(autouse=True)
def _reload_technical_factors_after_registry_clear():
    """其它用例可能 FactorRegistry.clear()；重载 technical 以恢复 MA 等注册。"""
    import analysis_v2.factors.technical as technical_mod
    from analysis_v2.factors.legacy_factor_delegate import (
        register_legacy_factor_delegates,
    )
    from analysis_v2.factors.ohlcv_batch_bridge import (
        register_bridged_vector_factors,
        register_synthetic_vector_output_factors,
    )

    importlib.reload(technical_mod)
    register_synthetic_vector_output_factors()
    register_bridged_vector_factors()
    register_legacy_factor_delegates()
    _invalidate_auto_groups_cache()


def test_ma5_engine_spec_not_in_eval_groups():
    """ENGINE_GROUP_SPECS 内的 ma_5 仅走向量引擎，不参与 eval_* 分组（口径单一）。"""
    _invalidate_auto_groups_cache()
    groups = build_batch_groups()
    names_in_eval = {n for _fn, avail in groups.values() for n in avail}
    assert "ma_5" not in names_in_eval
    assert all(k.startswith("eval_") for k in groups)


def test_engine_group_spec_names_not_duplicated_in_eval_groups():
    """ENGINE_GROUP_SPECS 产出名不得出现在 eval_* 分组（避免双路径混算）。"""
    from analysis_v2.factor_batch.engine_group_specs import ENGINE_GROUP_SPECS

    _invalidate_auto_groups_cache()
    engine_names = frozenset(n for _, _, names in ENGINE_GROUP_SPECS for n in names)
    eval_names = {n for _fn, avail in build_batch_groups().values() for n in avail}
    overlap = sorted(engine_names & eval_names)
    assert not overlap, f"engine names in eval groups: {overlap[:10]}"


def test_engine_specs_expose_ma_ema():
    assert "ma_ema" in get_engine_batch_groups()


def test_vector_spec_names_include_ma5_family():
    from analysis_v2.factor_batch.batch_vector_registry import (
        all_vector_batch_factor_names,
    )

    names = all_vector_batch_factor_names()
    assert "ma_5" in names
    assert "ema_5" in names


def test_engine_ma_ema_fn_runs_on_sample_daily():
    _invalidate_auto_groups_cache()
    groups = get_engine_batch_groups()
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 4),
            "symbol": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "close": np.linspace(10.0, 12.0, 8),
            "open": np.linspace(10.0, 12.0, 8),
            "high": np.linspace(11.0, 13.0, 8),
            "low": np.linspace(9.0, 11.0, 8),
            "volume": [1e6] * 8,
        }
    )
    fn, avail = groups["ma_ema"]
    assert "ma_5" in avail
    out = fn(daily)
    assert "ma_5" in out.columns
    assert not out["ma_5"].isna().all()


def test_compute_batch_computes_ma5():
    daily = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02"] * 4 + ["2024-01-03"] * 4),
            "symbol": ["a", "a", "a", "a", "b", "b", "b", "b"],
            "close": np.linspace(10.0, 12.0, 8),
            "open": np.linspace(10.0, 12.0, 8),
            "high": np.linspace(11.0, 13.0, 8),
            "low": np.linspace(9.0, 11.0, 8),
            "volume": [1e6] * 8,
        }
    )
    df, errs = compute_batch_factors(daily, ["ma_5"])
    assert not df.empty
    assert "ma_5" in df.columns
    assert not errs
