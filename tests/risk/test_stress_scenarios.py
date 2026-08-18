"""Pre-built A-share stress scenarios cover 5 distinct events."""

import pytest

from analysis_v2.backtesting.risk_stress_test import STRESS_SCENARIOS


def test_all_5_scenarios_present():
    expected = {
        "2015_stock_crash",
        "2016_circuit_breaker",
        "2018_bear",
        "2020_covid_crash",
        "2022_bear_market",
    }
    assert expected.issubset(STRESS_SCENARIOS.keys())


def test_2018_bear_window():
    start, end = STRESS_SCENARIOS["2018_bear"]
    assert start == "2018-01-29"
    assert end == "2019-01-03"


def test_scenario_format_tuple_of_str():
    for name, window in STRESS_SCENARIOS.items():
        assert isinstance(window, tuple), f"{name} window not a tuple"
        assert len(window) == 2
        start, end = window
        assert isinstance(start, str)
        assert isinstance(end, str)
        # start < end
        assert start < end, f"{name}: start {start} should be < end {end}"
