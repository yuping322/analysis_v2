"""Tests for Group 3 Index Data (index_daily, index_minute, index_weekly, index_monthly, index_weight, index_spot)."""

import pytest

from analysis_v2.core.schemas import get_table_schema


TEST_INDEX = "000001.SH"
TEST_DATE = None


def get_valid_trading_date(days_back: int = 10) -> str:
    """Get a valid trading date (weekday) for testing."""
    from datetime import datetime, timedelta

    date = datetime.now() - timedelta(days=days_back)
    while date.weekday() >= 5:
        date -= timedelta(days=1)
    return date.strftime("%Y-%m-%d")


@pytest.fixture(scope="module")
def trading_date():
    """Get a valid trading date for tests."""
    global TEST_DATE
    if TEST_DATE is None:
        TEST_DATE = get_valid_trading_date()
    return TEST_DATE


class TestGroup3IndexData:
    """Test index data methods in TushareDataSource."""

    def test_index_daily(self, tushare_ds, trading_date):
        """Test get_index_daily for index_daily table."""
        schema = get_table_schema("index_daily")
        expected_columns = set(schema.schema.keys()) if schema else None

        df = tushare_ds.get_index_daily(TEST_INDEX, start_date=trading_date, end_date=trading_date)

        if df.empty:
            pytest.skip(f"No index_daily data for {TEST_INDEX} on {trading_date}")

        assert not df.empty, f"index_daily returned empty DataFrame for {TEST_INDEX}"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_daily column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_daily: {missing}"

    def test_index_minute(self, tushare_ds, trading_date):
        """Test get_index_minute for index_minute table."""
        schema = get_table_schema("index_minute")
        expected_columns = set(schema.schema.keys()) if schema else None

        try:
            df = tushare_ds.get_index_minute(TEST_INDEX, freq="5min", start_date=trading_date, end_date=trading_date)
        except NotImplementedError:
            pytest.skip("get_index_minute not implemented in TushareDataSource")

        if df.empty:
            pytest.skip(f"No index_minute data for {TEST_INDEX} on {trading_date}")

        assert not df.empty, f"index_minute returned empty DataFrame for {TEST_INDEX}"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_minute column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_minute: {missing}"

    def test_index_weekly(self, tushare_ds, trading_date):
        """Test get_index_weekly for index_weekly table."""
        schema = get_table_schema("index_weekly")
        expected_columns = set(schema.schema.keys()) if schema else None

        try:
            df = tushare_ds.get_index_weekly(TEST_INDEX, start_date=trading_date, end_date=trading_date)
        except NotImplementedError:
            pytest.skip("get_index_weekly not implemented in TushareDataSource")

        if df.empty:
            pytest.skip(f"No index_weekly data for {TEST_INDEX} on {trading_date}")

        assert not df.empty, f"index_weekly returned empty DataFrame for {TEST_INDEX}"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_weekly column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_weekly: {missing}"

    def test_index_monthly(self, tushare_ds, trading_date):
        """Test get_index_monthly for index_monthly table."""
        schema = get_table_schema("index_monthly")
        expected_columns = set(schema.schema.keys()) if schema else None

        try:
            df = tushare_ds.get_index_monthly(TEST_INDEX, start_date=trading_date, end_date=trading_date)
        except NotImplementedError:
            pytest.skip("get_index_monthly not implemented in TushareDataSource")

        if df.empty:
            pytest.skip(f"No index_monthly data for {TEST_INDEX} on {trading_date}")

        assert not df.empty, f"index_monthly returned empty DataFrame for {TEST_INDEX}"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_monthly column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_monthly: {missing}"

    def test_index_weight(self, tushare_ds, trading_date):
        """Test get_index_weight for index_weight table."""
        schema = get_table_schema("index_weight")
        expected_columns = set(schema.schema.keys()) if schema else None

        try:
            df = tushare_ds.get_index_weight(TEST_INDEX, trading_date)
        except NotImplementedError:
            pytest.skip("get_index_weight not implemented in TushareDataSource")

        if df.empty:
            pytest.skip(f"No index_weight data for {TEST_INDEX} on {trading_date}")

        assert not df.empty, f"index_weight returned empty DataFrame for {TEST_INDEX}"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_weight column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_weight: {missing}"

    def test_index_spot(self, tushare_ds):
        """Test get_index_spot for index_spot table."""
        schema = get_table_schema("index_spot")
        expected_columns = set(schema.schema.keys()) if schema else None

        try:
            df = tushare_ds.get_index_spot()
        except NotImplementedError:
            pytest.skip("get_index_spot not implemented in TushareDataSource")

        if df.empty:
            pytest.skip(f"No index_spot data available")

        assert not df.empty, "index_spot returned empty DataFrame"

        if expected_columns:
            actual_columns = set(df.columns)
            missing = expected_columns - actual_columns
            if missing:
                print(f"index_spot column mismatch - missing: {missing}, actual: {actual_columns}")
            assert not missing, f"Missing columns in index_spot: {missing}"
