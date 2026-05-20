"""迁移等价性测试 fixtures（由 test_migration_equivalence 导入）。"""

from __future__ import annotations

import importlib

import pytest

import analysis_v2.factors.financials as _financials_mod
import analysis_v2.factors.momentum as _momentum_mod
import analysis_v2.factors.style_value as _style_value_mod
import analysis_v2.factors.technical as _technical_mod
from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.legacy_factor_delegate import register_legacy_factor_delegates
from analysis_v2.factors.ohlcv_batch_bridge import (
    register_bridged_vector_factors,
    register_synthetic_vector_output_factors,
)

_REGISTRY_PROBE_NAMES = (
    "ma_5",
    "macd_dif",
    "market_cap",
    "cci_20",
    "ebit",
    "net_interest_expense",
    "non_operating_net_profit_ttm",
)


def factor_registry_probe_ok() -> bool:
    try:
        for name in _REGISTRY_PROBE_NAMES:
            FactorRegistry.get(name)
    except ValueError:
        return False
    return True


@pytest.fixture(autouse=True)
def repopulate_factor_registry_after_contract_clear() -> None:
    """契约测试会 ``FactorRegistry.clear()``；包已缓存时不会重跑子模块注册。"""
    if factor_registry_probe_ok():
        return
    importlib.reload(_technical_mod)
    importlib.reload(_style_value_mod)
    importlib.reload(_momentum_mod)
    importlib.reload(_financials_mod)
    register_synthetic_vector_output_factors()
    register_bridged_vector_factors()
    register_legacy_factor_delegates()
