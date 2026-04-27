"""get_analyst_forecast validator tests"""

import pytest
import pandas as pd
from datetime import datetime

from analysis_v2.core.interfaces.auxiliary.get_analyst_forecast.validator import (
    AnalystForecastValidationError,
    REQUIRED_COLUMNS,
    validate_analyst_forecast_params,
    validate_analyst_forecast_result,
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


class TestValidateAnalystForecastParams:
    def test_valid_params_full(self):
        result = validate_analyst_forecast_params(
            symbol="000001.XSHE",
            start_date="2024-01-01",
            end_date="2024-12-31",
        )
        assert result["symbol"] == "000001"
        assert result["start_date"] == "2024-01-01"
        assert result["end_date"] == "2024-12-31"

    def test_valid_params_without_dates(self):
        result = validate_analyst_forecast_params(symbol="600000")
        assert result["symbol"] == "600000"
        assert result["start_date"] is None
        assert result["end_date"] is None

    def test_valid_symbol_without_suffix(self):
        result = validate_analyst_forecast_params(symbol="000001")
        assert result["symbol"] == "000001"

    def test_invalid_symbol_type(self):
        with pytest.raises(StockCodeFormatError):
            validate_analyst_forecast_params(symbol=123456)

    def test_invalid_symbol_empty(self):
        with pytest.raises(StockCodeFormatError):
            validate_analyst_forecast_params(symbol="")

    def test_invalid_symbol_format(self):
        with pytest.raises(StockCodeFormatError):
            validate_analyst_forecast_params(symbol="ABCDEF")

    def test_invalid_date_format(self):
        with pytest.raises(DateFormatError):
            validate_analyst_forecast_params(
                symbol="000001",
                start_date="2024/01/01",
            )

    def test_invalid_date_range(self):
        with pytest.raises(DateRangeError):
            validate_analyst_forecast_params(
                symbol="000001",
                start_date="2024-12-31",
                end_date="2024-01-01",
            )


class TestValidateAnalystForecastResult:
    def test_valid_result(self):
        df = pd.DataFrame(
            {
                "year": [2023, 2024],
                "num_analysts": [10, 15],
                "eps_mean": [1.5, 1.8],
                "eps_min": [1.2, 1.5],
                "eps_max": [1.8, 2.0],
            },
            index=pd.to_datetime(["2023-12-31", "2024-12-31"]),
        )
        result = validate_analyst_forecast_result(df)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2

    def test_invalid_result_type(self):
        with pytest.raises(ReturnTypeError):
            validate_analyst_forecast_result([1, 2, 3])

    def test_invalid_result_empty(self):
        with pytest.raises(EmptyDataError):
            validate_analyst_forecast_result(pd.DataFrame())

    def test_missing_required_columns(self):
        df = pd.DataFrame(
            {
                "year": [2023],
                "num_analysts": [10],
            },
            index=pd.to_datetime(["2023-12-31"]),
        )
        with pytest.raises(RequiredColumnsError):
            validate_analyst_forecast_result(df)

    def test_invalid_index_not_datetime(self):
        df = pd.DataFrame(
            {
                "year": [2023],
                "num_analysts": [10],
                "eps_mean": [1.5],
                "eps_min": [1.2],
                "eps_max": [1.8],
            },
            index=[0],
        )
        with pytest.raises(ReturnTypeError):
            validate_analyst_forecast_result(df)

    def test_all_nan_numeric_columns(self):
        df = pd.DataFrame(
            {
                "year": [2023, 2024],
                "num_analysts": [float('nan'), float('nan')],
                "eps_mean": [float('nan'), float('nan')],
                "eps_min": [float('nan'), float('nan')],
                "eps_max": [float('nan'), float('nan')],
            },
            index=pd.to_datetime(["2023-12-31", "2024-12-31"]),
        )
        with pytest.raises(EmptyDataError):
            validate_analyst_forecast_result(df)


class TestValidateParamsAndResult:
    def test_validate_params_and_result_valid(self):
        params = {
            "symbol": "000001.XSHE",
            "start_date": "2024-01-01",
            "end_date": "2024-12-31",
        }
        df = pd.DataFrame(
            {
                "year": [2024],
                "num_analysts": [15],
                "eps_mean": [1.8],
                "eps_min": [1.5],
                "eps_max": [2.0],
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