"""Tests for mining pipeline orchestrator."""
import pandas as pd
import pytest

from analysis_v2.mining.orchestrator import (
    run_mining_pipeline, search_and_promote, _default_config,
)


def test_default_config():
    cfg = _default_config()
    assert cfg["population_size"] == 50
    assert cfg["n_generations"] == 20
    assert cfg["top_k"] == 10


def test_run_mining_pipeline_empty_config():
    result = run_mining_pipeline({"base_factors": [], "data": None})
    assert "error" in result or "status" in result


def test_search_and_promote_empty():
    result = search_and_promote({"base_factors": [], "data": None})
    assert "error" in result or "status" in result
