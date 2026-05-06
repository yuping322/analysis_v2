"""Tests for strategy comparison."""
import pandas as pd
import pytest

from analysis_v2.backtesting.comparison import (
    BatchResult, compare_strategies, strategies_to_dataframe, run_batch_backtest,
)


def test_batch_result_defaults():
    r = BatchResult()
    assert r.results == {}
    assert r.ranking.empty


def test_compare_strategies_empty():
    result = compare_strategies(pd.DataFrame(), {}, {})
    assert result == {}


def test_strategies_to_dataframe_with_empty():
    result = strategies_to_dataframe({})
    assert result.empty
