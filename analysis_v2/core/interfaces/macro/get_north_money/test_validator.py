"""get_north_money 验证器测试"""

import pytest
import pandas as pd

from analysis_v2.core.interfaces.macro.get_north_money.validator import (
    NorthMoneyValidationError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_north_money_params,
    validate_get_north_money_result,
    REQUIRED_COLUMNS,
)


class TestValidateDate:
    def test_valid_date(self):
        assert validate_date("2024-01-01", "start_date") == "2024-01-01"

    def test_none_date(self):
        assert validate_date(None, "start_date") is None

    def test_empty_date(self):
        assert validate_date("", "start_date") is None

    def test_invalid_format(self):
        with pytest.raises(DateFormatError):
            validate_date("2024/01/01", "start_date")

    def test_invalid_date_value(self):
        with pytest.raises(DateFormatError):
            validate_date("2024-13-01", "start_date")


class TestValidateDateRange:
    def test_valid_range(self):
        validate_date_range("2024-01-01", "2024-12-31")

    def test_none_dates(self):
        validate_date_range(None, None)

    def test_invalid_range(self):
        with pytest.raises(DateRangeError):
            validate_date_range("2024-12-31", "2024-01-01")


class TestValidateReturnType:
    def test_valid_dataframe(self):
        df = pd.DataFrame({"net_inflow": [1.0]})
        result = validate_return_type(df)
        assert isinstance(result, pd.DataFrame)

    def test_invalid_type(self):
        with pytest.raises(ReturnTypeError):
            validate_return_type("not a dataframe")

    def test_invalid_type_none(self):
        with pytest.raises(ReturnTypeError):
            validate_return_type(None)


class TestValidateRequiredColumns:
    def test_all_columns_present(self):
        df = pd.DataFrame({
            "net_inflow": [1.0],
            "buy_amount": [2.0],
            "sell_amount": [3.0]
        })
        validate_required_columns(df)

    def test_missing_columns(self):
        df = pd.DataFrame({"net_inflow": [1.0]})
        with pytest.raises(RequiredColumnsError):
            validate_required_columns(df)

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        validate_required_columns(df)


class TestValidateNotAllNan:
    def test_valid_data(self):
        df = pd.DataFrame({
            "net_inflow": [1.0, float('nan')],
            "buy_amount": [2.0, 3.0],
            "sell_amount": [4.0, 5.0]
        })
        validate_not_all_nan(df, ["net_inflow", "buy_amount", "sell_amount"])

    def test_all_nan_column(self):
        df = pd.DataFrame({
            "net_inflow": [float('nan'), float('nan')],
            "buy_amount": [1.0, 2.0],
            "sell_amount": [3.0, 4.0]
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["net_inflow", "buy_amount", "sell_amount"])

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["net_inflow"])


class TestValidateIndexIsDatetime:
    def test_datetime_index(self):
        df = pd.DataFrame({
            "net_inflow": [1.0],
            "buy_amount": [2.0],
            "sell_amount": [3.0]
        }, index=pd.DatetimeIndex(["2024-01-01"]))
        validate_index_is_datetime(df)

    def test_non_datetime_index(self):
        df = pd.DataFrame({
            "net_inflow": [1.0],
            "buy_amount": [2.0],
            "sell_amount": [3.0]
        }, index=[0])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)


class TestValidateGetNorthMoneyParams:
    def test_valid_params(self):
        result = validate_get_north_money_params(
            start_date="2024-01-01",
            end_date="2024-12-31"
        )
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_only_start_date(self):
        result = validate_get_north_money_params(start_date="2024-01-01")
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] is None

    def test_no_params(self):
        result = validate_get_north_money_params()
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_invalid_date(self):
        with pytest.raises(DateFormatError):
            validate_get_north_money_params(start_date="invalid")


class TestValidateGetNorthMoneyResult:
    def test_valid_result(self):
        df = pd.DataFrame({
            "net_inflow": [1.0, 2.0],
            "buy_amount": [3.0, 4.0],
            "sell_amount": [5.0, 6.0]
        }, index=pd.DatetimeIndex(["2024-01-01", "2024-01-02"]))

        result = validate_get_north_money_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_empty_result(self):
        with pytest.raises(EmptyDataError):
            validate_get_north_money_result(pd.DataFrame())

    def test_missing_columns(self):
        df = pd.DataFrame({"net_inflow": [1.0]})
        with pytest.raises(RequiredColumnsError):
            validate_get_north_money_result(df)

    def test_invalid_type(self):
        with pytest.raises(ReturnTypeError):
            validate_get_north_money_result("not a dataframe")


class TestRequiredColumns:
    def test_required_columns_defined(self):
        assert REQUIRED_COLUMNS == {
            "net_inflow",
            "buy_amount",
            "sell_amount"
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
