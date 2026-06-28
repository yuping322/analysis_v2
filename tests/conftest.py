"""Pytest configuration and fixtures."""

import os

# Enable intraday factor loading for tests (default is skipped for performance).
# Must be set before any import of analysis_v2.factors.
os.environ.setdefault("ANALYSIS_SKIP_INTRADAY", "0")

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

# Fix v2 path alias for tests in analysis_v2/ml/v2/ that use "from v2.xxx import ..."
# Create a dummy module that proxies to the correct analysis_v2.ml.v2 namespace
import types

_v2_proxy = types.ModuleType("v2")
_v2_proxy.__dict__["__name__"] = "v2"
_v2_proxy.__dict__["__path__"] = ["analysis_v2.ml.v2"]

# Import the actual module
import analysis_v2.ml.v2 as _v2_real
_v2_proxy.__dict__.update(_v2_real.__dict__)

# Add sub-packages
for _sub in ["data", "data_download", "portfolio", "research"]:
    try:
        _submod = getattr(_v2_real, _sub)
        _v2_proxy.__dict__[_sub] = _submod
        sys.modules[f"v2.{_sub}"] = _submod
    except AttributeError:
        pass

sys.modules["v2"] = _v2_proxy

# These imports are from the refactored codebase
try:
    from analysis_v2.core.config import config  # type: ignore
except ImportError:
    # Fallback: create a minimal config stub
    from types import SimpleNamespace

    config = SimpleNamespace()
    config.env = "test"
    config.data_source = SimpleNamespace()
    config.data_source.default_source = "mock"
    config.data_source.tushare_token = "test_token"
    config.ANALYSIS_DEFAULT_DATA_SOURCE = "mock"
try:
    from analysis_v2.core.utils import setup_logging  # type: ignore
except ImportError:
    import logging

    def setup_logging(env: str = "test", level: str = "WARNING"):
        logging.basicConfig(level=getattr(logging, level.upper(), logging.WARNING))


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
        current_price *= 1 + change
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
        "volume": np.random.randint(100000, 1000000, 100),
    }

    df = pd.DataFrame(data, index=dates)
    return df


@pytest.fixture
def sample_financial_data() -> dict[str, Any]:
    """Sample financial data for testing."""
    return {
        "symbol": "000001.SZ",
        "report_date": "2023-12-31",
        "period": "annual",
        "revenue": 1000000000.0,
        "net_profit": 100000000.0,
        "total_assets": 5000000000.0,
        "total_liabilities": 3000000000.0,
        "equity": 2000000000.0,
    }


@pytest.fixture
def sample_valuation_data() -> dict[str, Any]:
    """Sample valuation data for testing."""
    return {
        "symbol": "000001.SZ",
        "date": "2023-12-31",
        "pe_ratio": 15.5,
        "pb_ratio": 1.2,
        "market_cap": 2000000000.0,
        "circulating_cap": 1800000000.0,
    }


@pytest.fixture
def temp_dir(tmp_path: Path) -> Path:
    """Temporary directory for tests."""
    return tmp_path


@pytest.fixture
def mock_config():
    """Mock configuration for tests."""

    # Create mock config compatible with the actual codebase
    class AppConfig:
        def __init__(self, env, data_source):
            self.env = env
            self.data_source = data_source

    class DataSourceConfig:
        def __init__(self, default_source, tushare_token):
            self.default_source = default_source
            self.tushare_token = tushare_token

    # Create test config
    test_config = AppConfig(
        env="test",
        data_source=DataSourceConfig(default_source="mock", tushare_token="test_token"),
    )

    return test_config


def get_valid_trading_date(days_back: int = 10) -> str:
    """Get a valid trading date (weekday) for testing."""
    from datetime import datetime, timedelta

    date = datetime.now() - timedelta(days=days_back)
    # Ensure it's a weekday (0-4 = Mon-Fri)
    while date.weekday() >= 5:
        date -= timedelta(days=1)
    return date.strftime("%Y-%m-%d")


def get_trading_date_range(start_date: str = None, end_date: str = None) -> list:
    """Get a range of trading dates for testing."""
    from datetime import datetime, timedelta

    if start_date is None:
        start = datetime.now() - timedelta(days=30)
    else:
        start = datetime.strptime(start_date, "%Y-%m-%d")

    if end_date is None:
        end = datetime.now()
    else:
        end = datetime.strptime(end_date, "%Y-%m-%d")

    dates = []
    current = start
    while current <= end:
        if current.weekday() < 5:  # Weekday only
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)
    return dates


@pytest.fixture
def factor_name() -> str:
    """Fixture providing a factor name for equivalence tests."""
    return "ma_5"


@pytest.fixture(scope="module")
def tushare_ds():
    """Tushare data source fixture for testing.

    Returns a TushareDataSource instance if available, otherwise skips tests.
    """
    import os

    from analysis_v2.data.tushare_adapter import TushareDataSource

    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN")
    if not token:
        pytest.skip("ANALYSIS_TUSHARE_TOKEN not set, skipping tushare tests")

    ds = TushareDataSource()
    if not ds.is_available():
        pytest.skip("Tushare is not available")

    return ds
