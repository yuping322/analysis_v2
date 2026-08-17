"""Roundtrip contract test for docs/reference/factor_file_contract.md.

Builds a small, deterministic factor_cache/ tree (tests/fixtures/
factor_cache_sample.py) and verifies FactorCache reads it correctly and
analysis_v2.api.factor_manifest() / the ``analysis-v2 data manifest`` CLI
command produce manifests consistent with the fixture's known content.
qsearch's AnalysisCacheReader should be validated against an equivalent
fixture to confirm both sides agree on the documented schema.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixtures.factor_cache_sample import (
    FACTOR_NAMES,
    N_DATES,
    SYMBOLS,
    build_sample_factor_cache,
)


@pytest.fixture
def sample_cache_dir(tmp_path: Path) -> tuple[Path, dict]:
    data_cache = tmp_path / "data_cache"
    expected = build_sample_factor_cache(data_cache)
    return data_cache, expected


def test_factor_cache_reads_fixture_panels(sample_cache_dir):
    """FactorCache.get() reindexes to the full business-day calendar of
    [start, end] and forward-fills small gaps (ffill_days=5 default) — so
    querying the exact fixture date range (not the whole year) is what
    makes the row count line up with N_DATES."""
    from analysis_v2.core.factor_cache import FactorCache

    data_cache, expected = sample_cache_dir
    cache = FactorCache(cache_dir=str(data_cache))
    first_date = expected[FACTOR_NAMES[0]]["first_date"]
    last_date = expected[FACTOR_NAMES[0]]["last_date"]

    for name in FACTOR_NAMES:
        panel = cache.get(name, first_date, last_date)
        assert not panel.empty, f"factor {name!r} should be readable"
        assert len(panel) == N_DATES
        assert set(panel.columns) == {s.lower() for s in SYMBOLS}, (
            "FactorCache lowercases symbols on load per the documented contract"
        )
        assert panel.notna().all().all(), "all fixture dates have real (non-NaN) data"


def test_factor_cache_merges_multi_file_date_dirs(sample_cache_dir):
    """The fixture deliberately splits 5 factors across two parquet files
    per date directory — this must merge into a single coherent panel per
    factor, not silently drop the second file's columns."""
    from analysis_v2.core.factor_cache import FactorCache

    data_cache, _ = sample_cache_dir
    cache = FactorCache(cache_dir=str(data_cache))

    batch1_factor = cache.get(FACTOR_NAMES[0], "2025-01-01", "2025-12-31")
    batch2_factor = cache.get(FACTOR_NAMES[-1], "2025-01-01", "2025-12-31")
    assert not batch1_factor.empty
    assert not batch2_factor.empty


def test_manifest_matches_fixture_expected_content(sample_cache_dir):
    from analysis_v2.core.factor_cache import FactorCache

    data_cache, expected = sample_cache_dir
    cache = FactorCache(cache_dir=str(data_cache))

    manifest = cache.list_available_with_dates("2025-01-01", "2025-12-31")

    assert set(manifest.keys()) == set(expected.keys())
    for name, exp in expected.items():
        assert manifest[name]["first_date"] == exp["first_date"]
        assert manifest[name]["last_date"] == exp["last_date"]
        assert manifest[name]["n_dates"] == exp["n_dates"]


def test_api_factor_manifest_schema_matches_documented_contract(
    sample_cache_dir, monkeypatch
):
    """api.factor_manifest() output must match the JSON shape documented in
    factor_file_contract.md (schema_version, generated_at, factors,
    n_factors) — a change to FactorCache.list_available_with_dates() that
    silently altered field names would break this."""
    from analysis_v2 import api

    data_cache, expected = sample_cache_dir

    class _PatchedCache:
        def __init__(self, *a, **kw):
            from analysis_v2.core.factor_cache import FactorCache as _Real

            self._real = _Real(cache_dir=str(data_cache))

        def list_available_with_dates(self, start, end):
            return self._real.list_available_with_dates(start, end)

    monkeypatch.setattr(api, "FactorCache", _PatchedCache)

    manifest = api.factor_manifest("2025-01-01", "2025-12-31")

    assert set(manifest.keys()) == {
        "schema_version",
        "generated_at",
        "factors",
        "n_factors",
    }
    assert manifest["schema_version"] == "1.0"
    assert manifest["n_factors"] == len(expected)
    assert set(manifest["factors"].keys()) == set(expected.keys())
    # Roundtrip through JSON must not lose or mutate anything (manifest is
    # written to disk verbatim by the CLI).
    assert json.loads(json.dumps(manifest)) == manifest
