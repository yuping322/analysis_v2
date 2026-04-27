"""get_market_spot validator 测试"""

import pytest
import pandas as pd

from .validator import (
    validate_date,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_symbol,
    validate_get_market_spot_params,
    validate_get_market_spot_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    MarketSpotValidationError,
    DateFormatError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestValidateDate:
    def test_valid_date(self):
        assert validate_date("2024-01-01", "date") == "2024-01-01"

    def test_none_date(self):
        with pytest.raises(DateFormatError):
            validate_date(None, "date")

    def test_empty_string(self):
        with pytest.raises(DateFormatError):
            validate_date("", "date")

    def test_invalid_format(self):
        with pytest.raises(DateFormatError):
            validate_date("2024/01/01", "date")

    def test_invalid_value(self):
        with pytest.raises(DateFormatError):
            validate_date("2024-13-01", "date")

    def test_non_string(self):
        with pytest.raises(DateFormatError):
            validate_date(20240101, "date")


class TestValidateReturnType:
    def test_valid_dataframe(self):
        df = pd.DataFrame({"name": ["test"], "close": [100.0]})
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    def test_invalid_type(self):
        with pytest.raises(ReturnTypeError):
            validate_return_type({"name": "test"})


class TestValidateRequiredColumns:
    def test_all_columns_present(self):
        df = pd.DataFrame({
            "name": ["test"],
            "close": [100.0],
            "change_pct": [0.05],
            "volume": [1000],
            "amount": [100000],
        })
        validate_required_columns(df)

    def test_missing_columns(self):
        df = pd.DataFrame({"name": ["test"]})
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)


class TestValidateNotAllNan:
    def test_valid_data(self):
        df = pd.DataFrame({
            "name": ["test1", "test2"],
            "close": [100.0, 101.0],
            "change_pct": [0.05, 0.06],
            "volume": [1000, 1100],
            "amount": [100000, 110000],
        })
        validate_not_all_nan(df, ["close", "volume", "amount"])

    def test_all_nan_column(self):
        df = pd.DataFrame({
            "name": ["test1", "test2"],
            "close": [float('nan'), float('nan')],
            "change_pct": [0.05, 0.06],
            "volume": [1000, 1100],
            "amount": [100000, 110000],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["close"])


class TestValidateIndexIsSymbol:
    def test_string_index(self):
        df = pd.DataFrame({"name": ["test"], "close": [100.0]}, index=["000001"])
        validate_index_is_symbol(df)

    def test_non_index(self):
        df = pd.DataFrame({"name": ["test"], "close": [100.0]})
        with pytest.raises(ReturnTypeError):
            validate_index_is_symbol(123)


class TestValidateGetMarketSpotParams:
    def test_valid_params(self):
        result = validate_get_market_spot_params(date="2024-01-01")
        assert result["date"] == "2024-01-01"

    def test_invalid_date(self):
        with pytest.raises(DateFormatError):
            validate_get_market_spot_params(date="invalid")


class TestValidateGetMarketSpotResult:
    def test_valid_result(self):
        df = pd.DataFrame({
            "name": ["test1", "test2"],
            "close": [100.0, 101.0],
            "change_pct": [0.05, 0.06],
            "volume": [1000, 1100],
            "amount": [100000, 110000],
            "market_cap": [1e9, 1.1e9],
            "pe_ratio": [10.0, 11.0],
            "pb_ratio": [1.0, 1.1],
            "turnover_rate": [0.05, 0.06],
        })
        df.index = ["000001", "000002"]
        result = validate_get_market_spot_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_empty_dataframe(self):
        with pytest.raises(EmptyDataError):
            validate_get_market_spot_result(pd.DataFrame())

    def test_missing_columns(self):
        df = pd.DataFrame({"name": ["test"]})
        with pytest.raises(RequiredColumnsError):
            validate_get_market_spot_result(df)


class TestValidateParamsAndResult:
    def test_valid_params_and_result(self):
        params = {"date": "2024-01-01"}
        df = pd.DataFrame({
            "name": ["test"],
            "close": [100.0],
            "change_pct": [0.05],
            "volume": [1000],
            "amount": [100000],
        })
        df.index = ["000001"]
        validate_params_and_result(params, df)


class TestRequiredColumns:
    def test_required_columns_value(self):
        assert REQUIRED_COLUMNS == {"name", "close", "change_pct", "volume", "amount"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
