#!/usr/bin/env python
"""Basic API contract tests"""

import inspect
import pytest
from typing import get_type_hints, List, Dict, Optional
import pandas as pd

# Add repo root to path
import sys
from pathlib import Path
repo_root = Path(__file__).parent.parent
sys.path.insert(0, str(repo_root))

from analysis_v2.data.abstract_data_source import AbstractDataSource


def test_abstract_data_source_method_count():
    """Test that AbstractDataSource has expected number of abstract methods"""
    abstract_methods = []
    for name, member in inspect.getmembers(AbstractDataSource, predicate=inspect.isfunction):
        if getattr(member, '__isabstractmethod__', False):
            abstract_methods.append(name)

    # Based on our audit, there should be 69 abstract methods
    assert len(abstract_methods) == 69, f"Expected 69 abstract methods, found {len(abstract_methods)}"


def test_abstract_data_source_has_required_methods():
    """Test that AbstractDataSource has all required methods"""
    required_methods = [
        "get_stock_daily", "get_stock_minute", "get_call_auction",
        "get_valuation", "get_index_valuation",
        "get_financial", "get_finance_indicators", "get_dividend",
        "get_index_daily", "get_index_components", "get_industry_daily",
        "get_industry_list", "get_industry_classification",
        "get_bond_yield", "get_market_spot", "get_money_flow",
        "get_north_money", "get_north_money_holdings", "get_analyst_forecast",
        "get_trading_calendar", "get_stock_info", "get_ah_premium",
        "get_margin_trading", "is_available"
    ]

    for method in required_methods:
        assert hasattr(AbstractDataSource, method), f"AbstractDataSource missing method {method}"


def test_abstract_data_source_get_trading_calendar_return_type():
    """Test return type annotation of get_trading_calendar"""
    method = getattr(AbstractDataSource, "get_trading_calendar")
    hints = get_type_hints(method)
    assert "return" in hints
    assert hints["return"] == pd.DatetimeIndex


def test_abstract_data_source_get_stock_daily_signature():
    """Test signature of get_stock_daily method"""
    method = getattr(AbstractDataSource, "get_stock_daily")
    sig = inspect.signature(method)
    params = list(sig.parameters.keys())

    assert "self" in params
    assert "symbol" in params
    assert "start_date" in params
    assert "end_date" in params
    assert "count" in params
    assert "adjust" in params


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
