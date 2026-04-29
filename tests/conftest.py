"""Pytest configuration and fixtures."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any

from alt_data_pipeline.config import config
from alt_data_pipeline.utils import setup_logging


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment."""
    # Setup logging for tests
    setup_logging("test", level="WARNING")


@pytest.fixture
def sample_ohlcv_data() -> pd.DataFrame:
    """Sample OHLCV data for testing."""
    np.random.seed(42)
    dates = pd.date_range("2023-01-01", periods=100, freq="D")

    # Generate realistic OHLCV data
    base_price = 100.0
    prices = []
    current_price = base_price

    for _ in range(100):
        change = np.random.normal(0, 0.02)  # 2% daily volatility
        current_price *= (1 + change)
        prices.append(current_price)

    prices = np.array(prices)

    # Create OHLCV
    high_mult = 1 + np.random.uniform(0, 0.03, 100)
    low_mult = 1 - np.random.uniform(0, 0.03, 100)

    data = {
        "open": prices * (1 + np.random.normal(0, 0.005, 100)),
        "high": prices * high_mult,
        "low": prices * low_mult,
        "close": prices,
        "volume": np.random.randint(100000, 1000000, 100)
    }

    df = pd.DataFrame(data, index=dates)
    return df


@pytest.fixture
def sample_financial_data() -> Dict[str, Any]:
    """Sample financial data for testing."""
    return {
        "symbol": "000001.SZ",
        "report_date": "2023-12-31",
        "period": "annual",
        "revenue": 1000000000.0,
        "net_profit": 100000000.0,
        "total_assets": 5000000000.0,
        "total_liabilities": 3000000000.0,
        "equity": 2000000000.0
    }


@pytest.fixture
def sample_valuation_data() -> Dict[str, Any]:
    """Sample valuation data for testing."""
    return {
        "symbol": "000001.SZ",
        "date": "2023-12-31",
        "pe_ratio": 15.5,
        "pb_ratio": 1.2,
        "market_cap": 2000000000.0,
        "circulating_cap": 1800000000.0
    }


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Temporary directory for tests."""
    return tmp_path


@pytest.fixture
def mock_config():
    """Mock configuration for tests."""
    from alt_data_pipeline.config import AppConfig, DataSourceConfig

    # Create test config
    test_config = AppConfig(
        env="test",
        data_source=DataSourceConfig(
            default_source="mock",
            tushare_token="test_token"
        )
    )

    return test_config