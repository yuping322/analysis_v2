"""get_bond_yield validator 测试"""

import pytest
import pandas as pd
from pandas import Timestamp

from .validator import (
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_bond_yield_params,
    validate_get_bond_yield_result,
    validate_params,
    validate_result,
    validate_params_and_result,
    BondYieldValidationError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    REQUIRED_COLUMNS,
)


class TestValidateDate:
    def test_valid_date(self):
        assert validate_date("2024-01-01", "start_date") == "2024-01-01"

    def test_none_date(self):
        assert validate_date(None, "start_date") is None

    def test_empty_string(self):
        assert validate_date("", "start_date") is None

    def test_invalid_format(self):
        with pytest.raises(DateFormatError):
            validate_date("2024/01/01", "start_date")

    def test_invalid_value(self):
        with pytest.raises(DateFormatError):
            validate_date("2024-13-01", "start_date")

    def test_non_string(self):
        with pytest.raises(DateFormatError):
            validate_date(20240101, "start_date")


class TestValidateDateRange:
    def test_valid_range(self):
        validate_date_range("2024-01-01", "2024-12-31")

    def test_same_date(self):
        validate_date_range("2024-01-01", "2024-01-01")

    def test_invalid_range(self):
        with pytest.raises(DateRangeError):
            validate_date_range("2024-12-31", "2024-01-01")

    def test_none_dates(self):
        validate_date_range(None, None)


class TestValidateReturnType:
    def test_valid_dataframe(self):
        df = pd.DataFrame({"yield_1y": [0.02]})
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    def test_invalid_type(self):
        with pytest.raises(ReturnTypeError):
            validate_return_type({"yield_1y": 0.02})


class TestValidateRequiredColumns:
    def test_all_columns_present(self):
        df = pd.DataFrame({
            "yield_1y": [0.02],
            "yield_5y": [0.03],
            "yield_10y": [0.04],
            "yield_30y": [0.05],
        })
        validate_required_columns(df)

    def test_missing_columns(self):
        df = pd.DataFrame({"yield_1y": [0.02]})
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)


class TestValidateNotAllNan:
    def test_valid_data(self):
        df = pd.DataFrame({
            "yield_1y": [0.02, 0.03],
            "yield_5y": [0.03, 0.04],
        })
        validate_not_all_nan(df, ["yield_1y", "yield_5y"])

    def test_all_nan_column(self):
        df = pd.DataFrame({
            "yield_1y": [float('nan'), float('nan')],
            "yield_5y": [0.03, 0.04],
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["yield_1y", "yield_5y"])


class TestValidateIndexIsDatetime:
    def test_datetime_index(self):
        df = pd.DataFrame({"yield_1y": [0.02]})
        df.index = pd.DatetimeIndex(["2024-01-01"])
        validate_index_is_datetime(df)

    def test_non_datetime_index(self):
        df = pd.DataFrame({"yield_1y": [0.02]}, index=["2024-01-01"])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)


class TestValidateGetBondYieldParams:
    def test_valid_params(self):
        result = validate_get_bond_yield_params(
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_none_params(self):
        result = validate_get_bond_yield_params()
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_invalid_date_range(self):
        with pytest.raises(DateRangeError):
            validate_get_bond_yield_params(
                start_date="2024-12-31",
                end_date="2024-01-01",
            )


class TestValidateGetBondYieldResult:
    def test_valid_result(self):
        df = pd.DataFrame({
            "yield_1y": [0.02, 0.025],
            "yield_5y": [0.03, 0.035],
            "yield_10y": [0.04, 0.045],
            "yield_30y": [0.05, 0.055],
        })
        df.index = pd.DatetimeIndex(["2024-01-01", "2024-02-01"])
        result = validate_get_bond_yield_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_empty_dataframe(self):
        with pytest.raises(EmptyDataError):
            validate_get_bond_yield_result(pd.DataFrame())

    def test_missing_columns(self):
        df = pd.DataFrame({"yield_1y": [0.02]})
        with pytest.raises(RequiredColumnsError):
            validate_get_bond_yield_result(df)


class TestValidateParamsAndResult:
    def test_valid_params_and_result(self):
        params = {
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
        df = pd.DataFrame({
            "yield_1y": [0.02],
            "yield_5y": [0.03],
            "yield_10y": [0.04],
            "yield_30y": [0.05],
        })
        df.index = pd.DatetimeIndex(["2024-01-01"])
        validate_params_and_result(params, df)


class TestRequiredColumns:
    def test_required_columns_value(self):
        assert REQUIRED_COLUMNS == {"yield_1y", "yield_5y", "yield_10y", "yield_30y"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
