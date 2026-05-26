"""Tests for factor_batch._data_loaders.

Each loader returns ``dict[str, np.ndarray]`` aligned to ``daily_ref``.
Data source is mocked via ``MagicMock`` — no real network access.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.factor_batch._data_loaders import (
    load_broadcast_columns,
    load_financial_columns,
    load_industry_columns,
    load_valuation_columns,
)


@pytest.fixture
def daily_ref() -> pd.DataFrame:
    """2 symbols x 10 trading days, sorted by (symbol, date)."""
    symbols = ["000001.SZ", "600000.SH"]
    dates = pd.bdate_range("2024-01-02", "2024-01-15")[:10]
    rows = [
        {"date": d, "symbol": sym, "close": 10.0, "volume": 1000000}
        for sym in symbols
        for d in dates
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


@pytest.fixture
def mock_ds() -> MagicMock:
    """DataSource that returns empty data for all endpoints."""
    ds = MagicMock()
    ds.get_financial_batch.return_value = {}
    ds.get_valuation.return_value = pd.DataFrame()
    ds.get_macro_series.return_value = pd.DataFrame()
    ds.get_north_money.return_value = pd.DataFrame()
    ds.get_news_sentiment_daily.return_value = pd.DataFrame()
    ds.get_index_daily.return_value = pd.DataFrame()
    ds.get_industry_classification.return_value = pd.DataFrame()
    return ds


# ── Test load_financial_columns ──


class TestLoadFinancialColumns:
    def test_empty_daily_ref_returns_empty(self, mock_ds):
        result = load_financial_columns(
            ["000001.SZ"],
            None,
            None,
            mock_ds,
            pd.DataFrame(),
        )
        assert result == {}

    def test_empty_symbols_returns_empty(self, daily_ref):
        result = load_financial_columns(
            [],
            None,
            None,
            MagicMock(),
            daily_ref,
        )
        assert result == {}

    def test_returns_empty_dict_when_no_data(self, mock_ds, daily_ref):
        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            mock_ds,
            daily_ref,
        )
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_with_mock_financial_data(self, daily_ref):
        income = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-01-05", "2024-01-10"]),
                "report_date": pd.to_datetime(["2023-12-31", "2024-03-31"]),
                "net_profit": [100.0, 200.0],
            }
        )
        ds = MagicMock()
        ds.get_financial_batch.side_effect = lambda _syms, table, **kwargs: {  # noqa: ARG005
            "income": {"000001.SZ": income, "600000.SH": income},
            "balance": {},
            "cashflow": {},
        }.get(table, {})

        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        assert "income_net_profit" in result
        arr = result["income_net_profit"]
        assert arr.dtype == float
        assert len(arr) == len(daily_ref)

        n = len(daily_ref) // 2
        sym0 = arr[:n]
        assert np.isnan(sym0[0])
        assert sym0[3] == 100.0
        assert sym0[6] == 200.0

    def test_report_month(self, daily_ref):
        income = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-01-05"]),
                "report_date": pd.to_datetime(["2023-12-31"]),
                "net_profit": [100.0],
            }
        )
        ds = MagicMock()
        ds.get_financial_batch.side_effect = lambda _syms, table, **kwargs: {  # noqa: ARG005
            "income": {"000001.SZ": income, "600000.SH": income},
            "balance": {},
            "cashflow": {},
        }.get(table, {})

        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        assert "_report_month" in result
        assert len(result["_report_month"]) == len(daily_ref)
        valid = result["_report_month"][~np.isnan(result["_report_month"])]
        assert np.all(valid == 12.0)

    def test_missing_symbol_returns_nan(self, daily_ref):
        income = pd.DataFrame(
            {
                "pub_date": pd.to_datetime(["2024-01-05"]),
                "net_profit": [100.0],
            }
        )
        ds = MagicMock()
        ds.get_financial_batch.side_effect = lambda _syms, table, **kwargs: {  # noqa: ARG005
            "income": {"000001.SZ": income},
            "balance": {},
            "cashflow": {},
        }.get(table, {})

        result = load_financial_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        if "income_net_profit" in result:
            n = len(daily_ref) // 2
            assert np.all(np.isnan(result["income_net_profit"][n:]))


# ── Test load_valuation_columns ──


class TestLoadValuationColumns:
    def test_empty_daily_ref_returns_empty(self, mock_ds):
        result = load_valuation_columns(
            ["000001.SZ"],
            None,
            None,
            mock_ds,
            pd.DataFrame(),
        )
        assert result == {}

    def test_returns_empty_dict_when_no_data(self, mock_ds, daily_ref):
        result = load_valuation_columns(
            ["000001.SZ"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            mock_ds,
            daily_ref,
        )
        assert isinstance(result, dict)
        assert len(result) == 0

    def test_with_mock_valuation_data(self, daily_ref):
        val = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05", "2024-01-10"]),
                "pe_ttm": [15.0, 16.0],
                "pb": [1.5, 1.6],
            }
        )
        ds = MagicMock()
        ds.get_valuation.return_value = val

        result = load_valuation_columns(
            ["000001.SZ", "600000.SH"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        assert len(result) > 0
        for v in result.values():
            assert isinstance(v, np.ndarray)
            assert len(v) == len(daily_ref)

    def test_fields_filter(self, daily_ref):
        val = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "pe_ttm": [15.0],
                "pb": [1.5],
                "market_cap": [1e10],
            }
        )
        ds = MagicMock()
        ds.get_valuation.return_value = val

        result = load_valuation_columns(
            ["000001.SZ"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
            fields={"pe_ttm"},
        )
        assert set(result.keys()) == {"pe_ttm"}

    def test_valuation_api_returns_none(self, daily_ref):
        ds = MagicMock()
        ds.get_valuation.return_value = None

        result = load_valuation_columns(
            ["000001.SZ"],
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-16"),
            ds,
            daily_ref,
        )
        assert result == {}


# ── Test load_broadcast_columns ──


class TestLoadBroadcastColumns:
    def test_no_flags_returns_empty(self, mock_ds, daily_ref):
        result = load_broadcast_columns(
            [],
            None,
            None,
            mock_ds,
            daily_ref,
        )
        assert result == {}

    def test_empty_daily_ref_returns_empty(self, mock_ds):
        result = load_broadcast_columns(
            [],
            None,
            None,
            mock_ds,
            pd.DataFrame(),
            include_macro=True,
            include_sentiment=True,
        )
        assert result == {}

    def test_include_macro(self, daily_ref):
        ds = MagicMock()
        ds.get_macro_series.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "cpi": [2.5],
                "ppi": [-0.5],
            }
        )

        result = load_broadcast_columns(
            ["000001.SZ"],
            None,
            None,
            ds,
            daily_ref,
            include_macro=True,
        )
        assert "macro_cpi" in result
        assert "macro_ppi" in result
        for v in result.values():
            assert isinstance(v, np.ndarray)
            assert len(v) == len(daily_ref)

    def test_include_sentiment(self, daily_ref):
        ds = MagicMock()
        ds.get_north_money.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "north_net_buy": [100.0],
            }
        )

        result = load_broadcast_columns(
            ["000001.SZ"],
            None,
            None,
            ds,
            daily_ref,
            include_sentiment=True,
        )
        assert "sentiment_north_net_buy" in result

    def test_include_news(self, daily_ref):
        ds = MagicMock()
        ds.get_news_sentiment_daily.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "sentiment_score": [0.5],
            }
        )

        result = load_broadcast_columns(
            ["000001.SZ"],
            None,
            None,
            ds,
            daily_ref,
            include_news=True,
        )
        assert "news_sentiment_score" in result

    def test_include_index(self, daily_ref):
        ds = MagicMock()
        ds.get_index_daily.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "close": [3500.0],
            }
        )

        result = load_broadcast_columns(
            ["000001.SZ"],
            None,
            None,
            ds,
            daily_ref,
            include_index=True,
        )
        ind_cols = [k for k in result if k.startswith("index_")]
        assert len(ind_cols) > 0

    def test_multiple_flags(self, daily_ref):
        ds = MagicMock()
        ds.get_macro_series.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "cpi": [2.5],
            }
        )
        ds.get_north_money.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-05"]),
                "north_net_buy": [100.0],
            }
        )

        result = load_broadcast_columns(
            ["000001.SZ"],
            None,
            None,
            ds,
            daily_ref,
            include_macro=True,
            include_sentiment=True,
        )
        assert "macro_cpi" in result
        assert "sentiment_north_net_buy" in result

    def test_api_exception_caught(self, daily_ref):
        ds = MagicMock()
        ds.get_macro_series.side_effect = ConnectionError("timeout")

        result = load_broadcast_columns(
            [],
            None,
            None,
            ds,
            daily_ref,
            include_macro=True,
        )
        assert result == {}


# ── Test load_industry_columns ──


class TestLoadIndustryColumns:
    def test_empty_daily_ref_returns_empty(self, mock_ds):
        result = load_industry_columns(
            ["000001.SZ"],
            mock_ds,
            pd.DataFrame(),
        )
        assert result == {}

    def test_returns_empty_dict_when_no_data(self, mock_ds, daily_ref):
        result = load_industry_columns(
            ["000001.SZ"],
            mock_ds,
            daily_ref,
        )
        assert result == {}

    def test_with_mock_industry_data(self, daily_ref):
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry": ["银行", "房地产"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"].dtype == object
        assert len(result["industry_name"]) == len(daily_ref)
        assert result["industry_name"][0] == "银行"
        assert result["industry_name"][10] == "房地产"

    def test_one_hot_encoding(self, daily_ref):
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry": ["银行", "非银金融"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        bank_key = "industry_银行"
        nbf_key = "industry_非银金融"
        assert bank_key in result
        assert nbf_key in result
        n = len(daily_ref) // 2
        assert np.all(result[bank_key][:n] == 1.0)
        assert np.all(result[bank_key][n:] == 0.0)
        assert np.all(result[nbf_key][:n] == 0.0)
        assert np.all(result[nbf_key][n:] == 1.0)

    def test_missing_symbol_in_industry_data(self, daily_ref):
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "industry": ["银行"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert result["industry_name"][0] == "银行"
        assert result["industry_name"][10] == ""

    def test_column_naming(self, daily_ref):
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "industry": ["银行"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ"],
            ds,
            daily_ref,
        )
        ind_cols = [k for k in result if k.startswith("industry_")]
        assert len(ind_cols) > 1
        assert "industry_银行" in result

    def test_api_returns_none(self, daily_ref):
        ds = MagicMock()
        ds.get_industry_classification.return_value = None

        result = load_industry_columns(
            ["000001.SZ"],
            ds,
            daily_ref,
        )
        assert result == {}

    def test_industry_l1_column_found_by_name(self, daily_ref):
        """storage.py 风格：列名 industry_l1/industry_l2/...，无 industry 列."""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry_l1": ["银行", "非银金融"],
                "industry_l2": ["股份制银行", "券商"],
                "industry_l3": ["全国性银行", "综合券商"],
                "source": ["em", "em"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"
        assert result["industry_name"][10] == "非银金融"

    def test_industry_prefix_column_found(self, daily_ref):
        """列名包含 industry 前缀（如 industry_code），也能匹配."""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry_code": ["银行", "非银金融"],
                "name": ["平安银行", "中信证券"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"

    def test_no_industry_column_fallback_iloc(self, daily_ref):
        """无 industry 相关列名时，fallback 到前两列."""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "category": ["银行", "非银金融"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"
        assert result["industry_name"][10] == "非银金融"

    def test_industry_column_already_present(self, daily_ref):
        """已有 industry 列名（标准路径），不做任何改写."""
        ds = MagicMock()
        ds.get_industry_classification.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ", "600000.SH"],
                "industry": ["银行", "房地产"],
            }
        )

        result = load_industry_columns(
            ["000001.SZ", "600000.SH"],
            ds,
            daily_ref,
        )
        assert "industry_name" in result
        assert result["industry_name"][0] == "银行"
        assert result["industry_name"][10] == "房地产"
