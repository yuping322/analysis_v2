"""factors/analyst_consensus.py — 从多年份分析师预测里选最新年份的业务筛选。"""

from __future__ import annotations

import math

import pandas as pd

from analysis_v2.factors.analyst_consensus import select_latest_forecast


def test_select_latest_forecast_picks_newest_year() -> None:
    forecast = pd.DataFrame(
        {
            "year": [2023, 2025, 2024],
            "eps_mean": [1.0, 3.0, 2.0],
            "eps_min": [0.5, 2.5, 1.5],
            "eps_max": [1.5, 3.5, 2.5],
            "num_analysts": [3, 5, 4],
        }
    )
    result = select_latest_forecast(forecast, "000001.SZ", "2024-06-01")
    assert result == {
        "symbol": "000001.SZ",
        "year": 2025,
        "eps_mean": 3.0,
        "eps_min": 2.5,
        "eps_max": 3.5,
        "num_analysts": 5,
        "date": "2024-06-01",
    }


def test_select_latest_forecast_empty_returns_none() -> None:
    assert select_latest_forecast(pd.DataFrame(), "000001.SZ", "2024-06-01") is None
    assert select_latest_forecast(None, "000001.SZ", "2024-06-01") is None


def test_select_latest_forecast_nan_year_becomes_none() -> None:
    forecast = pd.DataFrame(
        {
            "year": [float("nan")],
            "eps_mean": [1.0],
            "eps_min": [0.5],
            "eps_max": [1.5],
            "num_analysts": [float("nan")],
        }
    )
    result = select_latest_forecast(forecast, "000001.SZ", "2024-06-01")
    assert result["year"] is None
    assert result["num_analysts"] is None
    assert result["eps_mean"] == 1.0


def test_select_latest_forecast_non_numeric_eps_becomes_nan() -> None:
    forecast = pd.DataFrame(
        {
            "year": [2024],
            "eps_mean": ["n/a"],
            "eps_min": [0.5],
            "eps_max": [1.5],
            "num_analysts": [3],
        }
    )
    result = select_latest_forecast(forecast, "000001.SZ", "2024-06-01")
    assert math.isnan(result["eps_mean"])
