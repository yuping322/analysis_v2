"""Tests for analysis_v2.data.concept_industry_mapping."""
from __future__ import annotations

import pytest

from analysis_v2.data.concept_industry_mapping import (
    get_concept_industries,
    get_concept_industry_map,
    get_industry_concept_map,
    get_industry_concepts,
    load_concept_industry_mapping,
)


class TestConceptIndustryMapping:
    """Contract tests for concept↔industry mapping."""

    def test_mapping_loads_non_empty(self):
        mapping = load_concept_industry_mapping()
        assert isinstance(mapping, dict)
        assert len(mapping) > 0, "Concept→industry mapping must be non-empty"

    def test_each_concept_has_at_least_one_industry(self):
        mapping = load_concept_industry_mapping()
        for concept, industries in mapping.items():
            assert len(industries) > 0, (
                f"Concept '{concept}' has no mapped industries"
            )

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
