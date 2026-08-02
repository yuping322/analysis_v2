"""WATCH: deprecated factors (e.g. 28 oscillators) must not enter the batch pipeline.

Background:
    factor_batch/pipeline.py:547, _pipeline_helpers.py:112, _phase_compute.py:920/1100
    all call FactorRegistry.list_factors(). Pre-fix these returned every factor
    regardless of status, so deprecated oscillators (e.g. CCI / Aroon / BBIC) still
    got recomputed daily, wasting ~28 factors x 5000 stocks x N dates of CPU.

    After 2026-07-31 patch, list_factors(status="active") is the default - this
    test guards the change.

If this test fails: 有人删了 status="active", 导致 deprecated 因子重新进 batch.
"""
from __future__ import annotations

from analysis_v2.factor_batch._pipeline_helpers import resolve_factors
from analysis_v2.factor_batch.pipeline import _resolve_factors
from analysis_v2.factor_batch.types import BatchConfig
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.core.oscillator_set import OSCILLATOR_FACTOR_NAMES


def _make_config(**overrides) -> BatchConfig:
    base = {"start_date": "2026-01-01", "end_date": "2026-01-02"}
    base.update(overrides)
    return BatchConfig(**base)


def test_resolve_factors_excludes_deprecated_by_default():
    FactorRegistry._ensure_loaded()
    cfg = _make_config()
    factors = resolve_factors(cfg)

    all_factors = list(FactorRegistry.list_factors())
    deprecated = [f for f in all_factors
                  if FactorRegistry.get(f).status == "deprecated"]
    leaked = [f for f in factors if f in deprecated]
    assert not leaked, (
        f"resolve_factors() leaked {len(leaked)} deprecated factors: {leaked[:5]}"
    )


def test_resolve_factors_excludes_all_oscillators():
    FactorRegistry._ensure_loaded()
    cfg = _make_config()
    factors = set(resolve_factors(cfg))

    registered_oscs = [n for n in OSCILLATOR_FACTOR_NAMES
                       if n in FactorRegistry.list_factors()]
    leaked = [n for n in registered_oscs if n in factors]
    assert not leaked, (
        f"resolve_factors() 仍包含 {len(leaked)} 个 oscillator: {leaked[:5]}"
    )


def test_pipeline_resolve_factors_also_filters():
    """pipeline._resolve_factors 用的也是 list_factors() 默认全过滤."""
    FactorRegistry._ensure_loaded()
    cfg = _make_config()
    factors = set(_resolve_factors(cfg))

    registered = list(FactorRegistry.list_factors())
    deprecated = [f for f in registered
                  if FactorRegistry.get(f).status == "deprecated"]
    leaked = [f for f in deprecated if f in factors]
    assert not leaked, (
        f"pipeline._resolve_factors() 漏 {len(leaked)} 个 deprecated: {leaked[:5]}"
    )


def test_explicit_factors_list_bypasses_status_filter():
    """向后兼容: 显式 config.factors (含 deprecated) 仍要能跑 - 用于诊断."""
    FactorRegistry._ensure_loaded()
    cfg = _make_config(factors=["kdj_kdj_k", "cci_10"])
    factors = resolve_factors(cfg)
    assert "kdj_kdj_k" in factors and "cci_10" in factors, (
        f"显式 config.factors 也被过滤了 - 失去向后兼容: {factors}"
    )


def test_resolve_factors_active_subset_matches_registry():
    """resolve_factors 返回的列表 包含于 FactorRegistry.list_factors(status='active')."""
    FactorRegistry._ensure_loaded()
    cfg = _make_config()
    resolved = set(resolve_factors(cfg))
    active = set(FactorRegistry.list_factors(status="active"))
    assert resolved.issubset(active), (
        f"resolve_factors 包含不在 active 列表里的因子: "
        f"{sorted(resolved - active)[:5]}"
    )


def test_categories_filter_still_works():
    """加 status 过滤后, categories 选项仍要生效."""
    FactorRegistry._ensure_loaded()
    cfg = _make_config(categories=["momentum"])
    factors = resolve_factors(cfg)
    for name in factors:
        cat = FactorRegistry.get(name).category
        assert cat == "momentum", (
            f"categories=['momentum'] 漏过了 {name} (category={cat})"
        )
