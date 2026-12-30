"""Tests for analysis_v2.data.concept_industry_mapping."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis_v2.data.concept_industry_mapping import (
    get_concept_industries,
    get_concept_industry_map,
    get_industry_concept_map,
    get_industry_concepts,
    load_concept_industry_mapping,
)


@pytest.fixture(autouse=True)
def isolated_membership(tmp_path, monkeypatch):
    """Exercise the membership loader and intersection code without a private cache."""
    from analysis_v2.core import config
    from analysis_v2.data import concept_industry_mapping as mapping
    from analysis_v2.data import concept_loader

    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "MARKET_DATA_DIR", tmp_path / "market_data")
    monkeypatch.setattr(concept_loader, "_concept_mapping", None)
    for attr in ("_manager", "_concept_industry_map", "_industry_concept_map"):
        monkeypatch.setattr(mapping, attr, None)
    concept_dir = tmp_path / "temp" / "concept_members"
    concept_dir.mkdir(parents=True)
    industry_dir = (
        config.MARKET_DATA_DIR / "meta" / "industry" / "fetch_date=2024-01-02"
    )
    industry_dir.mkdir(parents=True)
    groups = {"fd": "电力设备", "cxy": "医药生物", "gfjg": "国防军工", "hwqc": "汽车"}
    rows = []
    for group, (key, industry) in enumerate(groups.items()):
        symbols = [f"TEST{group}{i}.SZ" for i in range(5)]
        rows.extend({"symbol": sym, "industry_l1": industry} for sym in symbols)
        # One unrelated constituent stays below the configured overlap threshold.
        pd.DataFrame(
            {"instrument": [*symbols, f"TEST{(group + 1) % 4}0.SZ"]}
        ).to_parquet(concept_dir / f"gn_{key}.parquet", index=False)
    pd.DataFrame(rows).assign(
        fetch_date=pd.Timestamp("2024-01-02"), _source="synthetic_fixture"
    ).to_parquet(industry_dir / "data.parquet", index=False)


class TestConceptIndustryMapping:
    """Contract tests for concept↔industry mapping."""

    def test_mapping_loads_non_empty(self):
        mapping = load_concept_industry_mapping()
        assert isinstance(mapping, dict)
        assert len(mapping) > 0, "Concept→industry mapping must be non-empty"

    def test_each_concept_has_at_least_one_industry(self):
        mapping = load_concept_industry_mapping()
        for concept, industries in mapping.items():
            assert len(industries) > 0, f"Concept '{concept}' has no mapped industries"

    def test_industry_concept_reverse_non_empty(self):
        ic = get_industry_concept_map()
        assert isinstance(ic, dict)
        assert len(ic) > 0, "Industry→concept mapping must be non-empty"

    def test_bidirectional_consistency(self):
        """If concept C → industry I, then I → C should include C."""
        ci = get_concept_industry_map()
        ic = get_industry_concept_map()
        checked = 0
        for concept, industries in ci.items():
            for ind in industries:
                assert concept in ic.get(ind, []), (
                    f"Bidirectional violation: {concept} -> {ind}, but {ind} does not contain {concept}"
                )
                checked += 1
        assert checked > 0, "Must check at least one bidirectional pair"

    def test_get_concept_industries_returns_list(self):
        result = get_concept_industries("风电")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_get_concept_industries_unknown_returns_empty(self):
        result = get_concept_industries("不存在的概念")
        assert isinstance(result, list)
        assert len(result) == 0

    def test_get_industry_concepts_returns_list(self):
        result = get_industry_concepts("电力设备")
        assert isinstance(result, list)
        assert len(result) > 0

    def test_get_industry_concepts_unknown_returns_empty(self):
        result = get_industry_concepts("不存在的行业")
        assert isinstance(result, list)
        assert len(result) == 0

    def test_singleton_caching(self):
        """Multiple calls return the same object."""
        m1 = load_concept_industry_mapping()
        m2 = load_concept_industry_mapping()
        assert m1 is m2

    def test_force_reload(self):
        """force_reload=True should still return non-empty result."""
        m1 = load_concept_industry_mapping(force_reload=True)
        assert len(m1) > 0

    def test_known_mappings(self):
        """Sanity check: known concept→industry relationships."""
        ci = get_concept_industry_map()
        assert "风电" in ci
        assert "医药生物" in ci["创新药"]
        assert "国防军工" in ci["国防军工"]
        assert "汽车" in ci["华为汽车"]
