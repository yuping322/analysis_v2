"""get_money_flow 验证器测试"""

import pytest
import pandas as pd
from datetime import datetime

from analysis_v2.core.interfaces.macro.get_money_flow.validator import (
    MoneyFlowValidationError,
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
    validate_symbol,
    validate_date,
    validate_date_range,
    validate_return_type,
    validate_required_columns,
    validate_not_all_nan,
    validate_index_is_datetime,
    validate_get_money_flow_params,
    validate_get_money_flow_result,
    REQUIRED_COLUMNS,
)


class TestValidateSymbol:
    def test_valid_symbol_with_suffix(self):
        assert validate_symbol("000001.XSHE") == "000001"
        assert validate_symbol("600000.SH") == "600000"

    def test_valid_symbol_plain(self):
        assert validate_symbol("000001") == "000001"
        assert validate_symbol("600000") == "600000"

    def test_invalid_type(self):
        with pytest.raises(StockCodeFormatError):
            validate_symbol(123)

    def test_empty_symbol(self):
        with pytest.raises(StockCodeFormatError):
            validate_symbol("")

    def test_invalid_suffix(self):
        with pytest.raises(StockCodeFormatError):
            validate_symbol("000001.INVALID")

    def test_invalid_length(self):
        with pytest.raises(StockCodeFormatError):
            validate_symbol("0001")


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
            "net_inflow_small": [2.0],
            "net_inflow_medium": [3.0],
            "net_inflow_large": [4.0],
            "net_inflow_super": [5.0]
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
            "net_inflow_small": [2.0, 3.0]
        })
        validate_not_all_nan(df, ["net_inflow", "net_inflow_small"])

    def test_all_nan_column(self):
        df = pd.DataFrame({
            "net_inflow": [float('nan'), float('nan')],
            "net_inflow_small": [1.0, 2.0]
        })
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["net_inflow", "net_inflow_small"])

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        with pytest.raises(EmptyDataError):
            validate_not_all_nan(df, ["net_inflow"])


class TestValidateIndexIsDatetime:
    def test_datetime_index(self):
        df = pd.DataFrame({"net_inflow": [1.0]}, index=pd.DatetimeIndex(["2024-01-01"]))
        validate_index_is_datetime(df)

    def test_non_datetime_index(self):
        df = pd.DataFrame({"net_inflow": [1.0]}, index=[0])
        with pytest.raises(ReturnTypeError):
            validate_index_is_datetime(df)


class TestValidateGetMoneyFlowParams:
    def test_valid_params(self):
        result = validate_get_money_flow_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31"
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_only_required_params(self):
        result = validate_get_money_flow_params(symbol="000001")
        assert result["symbol"] == "000001"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_invalid_symbol(self):
        with pytest.raises(StockCodeFormatError):
            validate_get_money_flow_params(symbol="invalid")


class TestValidateGetMoneyFlowResult:
    def test_valid_result(self):
        df = pd.DataFrame({
            "net_inflow": [1.0, 2.0],
            "net_inflow_small": [3.0, 4.0],
            "net_inflow_medium": [5.0, 6.0],
            "net_inflow_large": [7.0, 8.0],
            "net_inflow_super": [9.0, 10.0]
        }, index=pd.DatetimeIndex(["2024-01-01", "2024-01-02"]))

        result = validate_get_money_flow_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_empty_result(self):
        with pytest.raises(EmptyDataError):
            validate_get_money_flow_result(pd.DataFrame())

    def test_missing_columns(self):
        df = pd.DataFrame({"net_inflow": [1.0]})
        with pytest.raises(RequiredColumnsError):
            validate_get_money_flow_result(df)

    def test_invalid_type(self):
        with pytest.raises(ReturnTypeError):
            validate_get_money_flow_result("not a dataframe")


class TestRequiredColumns:
    def test_required_columns_defined(self):
        assert REQUIRED_COLUMNS == {
            "net_inflow",
            "net_inflow_small",
            "net_inflow_medium",
            "net_inflow_large",
            "net_inflow_super"
        }


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
