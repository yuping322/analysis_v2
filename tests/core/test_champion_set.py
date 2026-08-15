"""Tests for analysis_v2.core.champion_set — 25 代表 helper.

来源: docs/research/factor_dedup_25_champions_20260722.md (2026-07-22 聚类)
"""

from __future__ import annotations

import pytest

from analysis_v2.core.champion_set import (
    CHAMPION_25,
    CHAMPION_25_FAMILIES,
    by_family,
    family_of,
    names,
)


# ── 静态不变量 ─────────────────────────────────────────────────────────


def test_champion_25_has_24_or_25_entries():
    # 2026-07-31: atr_6 被 168-backtest 诊断列入 oscillator sweep (status=deprecated)。
    # CHAMPION_25 从 25 → 24。risk_premium_reversal 家族仍由 vol_10 代表。
    assert len(CHAMPION_25) in (24, 25), (
        f"应 24-25, 实={len(CHAMPION_25)} — 重新核对 docs/research/factor_dedup_25_champions_20260722.md"
    )


def test_champion_25_no_duplicate_names():
    seen = [c["name"] for c in CHAMPION_25]
    assert len(seen) == len(set(seen)), f"重复名: {seen}"


def test_champion_25_all_entries_have_required_fields():
    required = {"name", "family", "ic", "ir", "coverage", "cluster_size", "note"}
    for c in CHAMPION_25:
        missing = required - c.keys()
        assert not missing, f"{c['name']} 缺字段: {missing}"


def test_champion_25_ic_ir_finite_and_reasonable():
    """IC/IR 必须是有限 float, |IR| < 5 (与 doc §3 一致: 25 个代表 |IR| 都在 0.14~3.2 之间)。"""
    for c in CHAMPION_25:
        assert -5.0 < c["ir"] < 5.0, f"{c['name']} IR={c['ir']} 越界"
        assert -0.5 < c["ic"] < 0.5, f"{c['name']} IC={c['ic']} 越界"
        assert 0.0 < c["coverage"] <= 1.0, f"{c['name']} coverage={c['coverage']} 越界"
        assert c["cluster_size"] >= 1, (
            f"{c['name']} cluster_size={c['cluster_size']} 越界"
        )


# ── 11 经济族 ─────────────────────────────────────────────────────────


def test_families_count_matches_doc():
    """doc §4 表列 12 个经济族 (doc 正文写 11 是 typo, 表里 12 行); 25 个代表按族归并。"""
    n = len(CHAMPION_25_FAMILIES)
    assert n == 12, f"应=12, 实={n}"


def test_families_cover_every_champion_exactly_once():
    """每个 25 代表名必须出现在且仅出现在一个族里。"""
    all_members: list[str] = []
    for members in CHAMPION_25_FAMILIES.values():
        for m in members:
            assert m not in all_members, f"{m} 出现在多个族里"
            all_members.append(m)
    champion_names = {c["name"] for c in CHAMPION_25}
    assert set(all_members) == champion_names, (
        f"族清单与 CHAMPION_25 不一致: "
        f"差 = {champion_names.symmetric_difference(set(all_members))}"
    )


def test_known_families_present():
    """doc §4 列出的族名一个不能少。"""
    expected = {
        "liquidity_reversal",
        "short_term_reversal",
        "volume_price_resonance",
        "oscillator",
        "trend_strength",
        "risk_premium_reversal",
        "bab_low_beta",
        "value_pb",
        "size",
        "candlestick",
        "risk_compensation",
        "macro_equity",
    }
    assert set(CHAMPION_25_FAMILIES.keys()) == expected


# ── 公开方法 ───────────────────────────────────────────────────────────


def test_names_returns_24_in_doc_order():
    # 2026-07-31: atr_6 移除后, names() 返回 24 个
    result = names()
    assert len(result) == 24
    # doc §3 排序: |IR| 降序
    # 第 1 名: gold_ts_momentum (|IR|=3.197)
    assert result[0] == "gold_ts_momentum"
    # atr_6 移除
    assert "atr_6" not in result, "atr_6 应被移除 — 见 2026-07-31 changelog"


def test_family_of_roundtrip():
    for c in CHAMPION_25:
        assert family_of(c["name"]) == c["family"]


def test_family_of_unknown_returns_none():
    assert family_of("definitely_not_in_champion_set") is None
    assert family_of("") is None


def test_by_family_inverse_roundtrip():
    for expected_fam, members in CHAMPION_25_FAMILIES.items():
        for m in members:
            assert family_of(m) == expected_fam


def test_by_family_unknown_returns_empty():
    assert by_family("nonexistent_family") == []


# ── 运行时方法 (FactorRegistry 集成) ───────────────────────────────────


def test_registered_factors_returns_subset_of_25():
    """registered_factors() 不抛异常, 返回值是 25 名的子集。"""
    from analysis_v2.factors.champion_set_filter import registered_factors

    result = registered_factors()
    assert isinstance(result, list)
    assert set(result) <= set(names()), "registered_factors() 不应返回 25 之外的名字"


def test_missing_from_registry_partition_25():
    """missing_from_registry + registered_factors = names() (完备性)。"""
    from analysis_v2.factors.champion_set_filter import (
        missing_from_registry,
        registered_factors,
    )

    reg = set(registered_factors())
    miss = set(missing_from_registry())
    assert reg | miss == set(names())
    assert reg & miss == set()
