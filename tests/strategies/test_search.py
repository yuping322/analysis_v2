"""Tests for strategy search."""
import pandas as pd

from analysis_v2.mining.search_strategy import (
    SearchConfig, SearchResult, enumerate_templates,
)


def test_search_config():
    c = SearchConfig(method="random", n_trials=10)
    assert c.method == "random"
    assert c.n_trials == 10


def test_search_result():
    r = SearchResult(best_params={"top_n": 5}, best_score=0.85)
    assert r.best_score == 0.85
    assert r.best_params["top_n"] == 5


def test_enumerate_templates():
    templates = enumerate_templates(["momentum"], {"top_n": [5, 10]})
    assert isinstance(templates, list)
