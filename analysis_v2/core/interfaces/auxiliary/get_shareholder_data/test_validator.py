"""get_shareholder_data validator tests"""

import pytest
import pandas as pd
from datetime import datetime

from analysis_v2.core.interfaces.auxiliary.get_shareholder_data.validator import (
    ShareholderDataValidationError,
    REQUIRED_COLUMNS,
    validate_shareholder_data_params,
    validate_shareholder_data_result,
    validate_params,
    validate_result,
    validate_params_and_result,
)
from analysis_v2.core.interfaces._shared import (
    StockCodeFormatError,
    DateFormatError,
    DateRangeError,
    ReturnTypeError,
    RequiredColumnsError,
    EmptyDataError,
)


class TestValidateShareholderDataParams:
    def test_valid_params_full(self):
        result = validate_shareholder_data_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_valid_params_without_dates(self):
        result = validate_shareholder_data_params(symbol="600000")
        assert result["symbol"] == "600000"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_valid_symbol_without_suffix(self):
        result = validate_shareholder_data_params(symbol="000001")
        assert result["symbol"] == "000001"

    def test_invalid_symbol_type(self):
        with pytest.raises(StockCodeFormatError):
            validate_shareholder_data_params(symbol=123456)

    def test_invalid_symbol_empty(self):
        with pytest.raises(StockCodeFormatError):
            validate_shareholder_data_params(symbol="")

    def test_invalid_symbol_format(self):
        with pytest.raises(StockCodeFormatError):
            validate_shareholder_data_params(symbol="ABCDEF")

    def test_invalid_date_format(self):
        with pytest.raises(DateFormatError):
            validate_shareholder_data_params(
                symbol="000001",
                start_date="2024/01/01",
            )

    def test_invalid_date_range(self):
        with pytest.raises(DateRangeError):
            validate_shareholder_data_params(
                symbol="000001",
                start_date="2024-12-31",
                end_date="2024-01-01",
            )


class TestValidateShareholderDataResult:
    def test_valid_result(self):
        df = pd.DataFrame(
            {
                "num_shareholders": [10000, 11000],
                "num_shareholders_change": [1000, 500],
                "avg_hold_shares": [5000.0, 5200.0],
            },
            index=pd.to_datetime(["2023-12-31", "2024-12-31"]),
        )
        result = validate_shareholder_data_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_invalid_result_type(self):
        with pytest.raises(ReturnTypeError):
            validate_shareholder_data_result([1, 2, 3])

    def test_invalid_result_empty(self):
        with pytest.raises(EmptyDataError):
            validate_shareholder_data_result(pd.DataFrame())

    def test_missing_required_columns(self):
        df = pd.DataFrame(
            {
                "num_shareholders": [10000],
            },
            index=pd.to_datetime(["2023-12-31"]),
        )
        with pytest.raises(RequiredColumnsError):
            validate_shareholder_data_result(df)

    def test_invalid_index_not_datetime(self):
        df = pd.DataFrame(
            {
                "num_shareholders": [10000],
                "num_shareholders_change": [1000],
                "avg_hold_shares": [5000.0],
            },
            index=[0],
        )
        with pytest.raises(ReturnTypeError):
            validate_shareholder_data_result(df)

    def test_all_nan_numeric_columns(self):
        df = pd.DataFrame(
            {
                "num_shareholders": [float('nan'), float('nan')],
                "num_shareholders_change": [float('nan'), float('nan')],
                "avg_hold_shares": [float('nan'), float('nan')],
            },
            index=pd.to_datetime(["2023-12-31", "2024-12-31"]),
        )
        with pytest.raises(EmptyDataError):
            validate_shareholder_data_result(df)


class TestValidateParamsAndResult:
    def test_validate_params_and_result_valid(self):
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
        df = pd.DataFrame(
            {
                "num_shareholders": [11000],
                "num_shareholders_change": [500],
                "avg_hold_shares": [5200.0],
            },
            index=pd.to_datetime(["2024-12-31"]),
        )
        validate_params_and_result(params, df)

    def test_validate_params_and_result_invalid_params(self):
        params = {
            "symbol": "invalid",
        }
        df = pd.DataFrame()
        with pytest.raises(StockCodeFormatError):
            validate_params_and_result(params, df)