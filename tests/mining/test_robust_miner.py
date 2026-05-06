"""Tests for robust genetic miner."""
from analysis_v2.mining.robust_miner import (
    count_nodes, expr_depth, count_factor_refs,
)


def test_count_nodes():
    assert count_nodes("close + volume") > 0
    assert count_nodes("close") >= 1


def test_expr_depth():
    depth = expr_depth("(close + volume)")
    assert depth > 0


def test_count_factor_refs():
    refs = count_factor_refs("close + volume", {"close", "volume"})
    assert refs == 2
