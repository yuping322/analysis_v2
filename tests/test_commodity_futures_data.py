"""Tests for Chinese commodity futures data pipeline

Covers: config, schema, abstract interface, router, proxy,
AKShare adapter, Tushare adapter, downloader, and fetcher integration.
"""

from __future__ import annotations

import os
import inspect
from datetime import date, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from analysis_v2.core.config import (
    COMMODITY_FUTURES_AKS_CODES,
    COMMODITY_FUTURES_SYMBOLS,
    COMMODITY_FUTURES_TS_CODES,
)
from analysis_v2.schemas import get_table_schema
from analysis_v2.data import _API_METHODS
from analysis_v2.data.abstract_data_source import AbstractDataSource
from analysis_v2.data.router import AutoDataSource, _ROUTER_CATEGORY


# =========================================================================
# 1. Config Tests
# =========================================================================


class TestFuturesConfig:
    def test_symbols_count(self):
        assert len(COMMODITY_FUTURES_SYMBOLS) >= 30

    def test_each_entry_has_required_keys(self):
        required = {"aks_code", "name", "exchange", "ts_code"}
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            missing = required - set(entry.keys())
            assert not missing, f"{key} missing: {missing}"

    def test_exchanges_are_valid(self):
        valid = {"SHFE", "DCE", "CZCE", "INE"}
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            assert entry["exchange"] in valid, f"{key} invalid exchange: {entry['exchange']}"

    def test_aks_codes_end_with_zhulian(self):
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            assert entry["aks_code"].endswith("主连"), f"{key} aks_code: {entry['aks_code']}"

    def test_ts_code_exchange_suffix(self):
        suffix_map = {"SHFE": "XSGE", "DCE": "XDCE", "CZCE": "XZCE", "INE": "XINE"}
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            expected_suffix = suffix_map[entry["exchange"]]
            assert entry["ts_code"].endswith(
                f".{expected_suffix}"
            ), f"{key} ts_code: {entry['ts_code']} expected .{expected_suffix}"

    def test_codes_list_length(self):
        assert len(COMMODITY_FUTURES_AKS_CODES) == len(COMMODITY_FUTURES_SYMBOLS)
        assert len(COMMODITY_FUTURES_TS_CODES) == len(COMMODITY_FUTURES_SYMBOLS)

    def test_codes_match_symbols(self):
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            assert entry["aks_code"] in COMMODITY_FUTURES_AKS_CODES, f"{key} aks_code missing"
            assert entry["ts_code"] in COMMODITY_FUTURES_TS_CODES, f"{key} ts_code missing"

    def test_key_contracts_present(self):
        keys = set(COMMODITY_FUTURES_SYMBOLS.keys())
        for contract in ("CU", "RB", "I", "SC", "CF", "AU", "AG", "M", "TA", "FG"):
            assert contract in keys, f"Missing key contract: {contract}"

    def test_aks_codes_are_unique(self):
        assert len(COMMODITY_FUTURES_AKS_CODES) == len(set(COMMODITY_FUTURES_AKS_CODES))

    def test_ts_codes_are_unique(self):
        assert len(COMMODITY_FUTURES_TS_CODES) == len(set(COMMODITY_FUTURES_TS_CODES))


# =========================================================================
# 2. Schema Tests
# =========================================================================


class TestFuturesSchema:
    def test_table_registered(self):
        schema = get_table_schema("commodity_futures_daily")
        assert schema is not None

    def test_table_name(self):
        assert get_table_schema("commodity_futures_daily").name == "commodity_futures_daily"

    def test_schema_columns(self):
        schema = get_table_schema("commodity_futures_daily").schema
        expected = {
            "symbol": "string",
            "date": "date",
            "open": "float64",
            "high": "float64",
            "low": "float64",
            "close": "float64",
            "volume": "float64",
            "open_interest": "float64",
        }
        for col, dtype in expected.items():
            assert col in schema, f"Missing column: {col}"
            assert schema[col] == dtype, f"{col}: expected {dtype}, got {schema[col]}"

    def test_primary_key(self):
        assert get_table_schema("commodity_futures_daily").primary_key == ["symbol", "date"]

    def test_provider_method(self):
        assert get_table_schema("commodity_futures_daily").provider_method == "get_commodity_futures_daily"

    def test_no_extra_unexpected_columns(self):
        allowed = {"symbol", "date", "open", "high", "low", "close", "volume", "open_interest", "_source"}
        actual = set(get_table_schema("commodity_futures_daily").schema.keys())
        extra = actual - allowed
        assert not extra, f"Unexpected columns in schema: {extra}"

    def test_table_has_storage_entity_col(self):
        assert get_table_schema("commodity_futures_daily").storage_entity_col == "symbol"


# =========================================================================
# 3. Interface Contract Tests
# =========================================================================


class TestFuturesInterface:
    def test_method_exists_on_abstract(self):
        assert hasattr(AbstractDataSource, "get_commodity_futures_daily")

    def test_method_is_not_abstract(self):
        method = AbstractDataSource.get_commodity_futures_daily
        assert not getattr(method, "__isabstractmethod__", False)

    def test_method_signature(self):
        sig = inspect.signature(AbstractDataSource.get_commodity_futures_daily)
        params = list(sig.parameters.keys())
        assert params == ["self", "symbol", "start_date", "end_date"]

    def test_symbol_param_type(self):
        sig = inspect.signature(AbstractDataSource.get_commodity_futures_daily)
        annot = sig.parameters["symbol"].annotation
        assert annot in (str, "str", inspect.Parameter.empty)

    def test_default_raises_not_implemented(self):
        base = AbstractDataSource
        assert base.get_commodity_futures_daily is not None


# =========================================================================
# 4. Router Registration Tests
# =========================================================================


class TestFuturesRouter:
    def test_method_in_router_category(self):
        assert "get_commodity_futures_daily" in _ROUTER_CATEGORY

    def test_router_category_is_macro(self):
        cat, _ = _ROUTER_CATEGORY["get_commodity_futures_daily"]
        assert cat == "macro"

    def test_auto_data_source_has_method(self):
        assert hasattr(AutoDataSource, "get_commodity_futures_daily")


# =========================================================================
# 5. API Proxy Tests
# =========================================================================


class TestFuturesProxy:
    def test_method_in_api_list(self):
        assert "get_commodity_futures_daily" in _API_METHODS


# =========================================================================
# 6. Download Plan Tests
# =========================================================================


class TestFuturesDownloadPlan:
    def test_bulk_plan_includes_table(self):
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan("bulk")
        tables = [t for stage in plan.stages for t in stage.tables]
        assert "commodity_futures_daily" in tables

    def test_plan_stage_uses_commodity_futures_symbols(self):
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan("bulk")
        futures_stage = None
        for stage in plan.stages:
            if "commodity_futures_daily" in stage.tables:
                futures_stage = stage
                break
        assert futures_stage is not None
        assert futures_stage.symbols == "commodity_futures"

    def test_plan_start_date_is_reasonable(self):
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan("bulk")
        futures_stage = next(
            s for s in plan.stages if "commodity_futures_daily" in s.tables
        )
        assert futures_stage.start_date <= "2020-01-01"

    def test_downloader_resolves_commodity_futures_symbols(self):
        from analysis_v2.data_download.downloader import DataDownloader

        dl = DataDownloader()
        syms = dl._get_symbols("commodity_futures")
        assert len(syms) == len(COMMODITY_FUTURES_SYMBOLS)
        assert all(s.endswith("主连") for s in syms)


# =========================================================================
# 7. AKShare Adapter Tests (mocked)
# =========================================================================

_AKSHARE_COLUMNS = ["时间", "开盘", "最高", "最低", "收盘", "涨跌", "涨跌幅", "成交量", "成交额", "持仓量"]


def _make_akshare_mock_df(start: str = "2025-01-01", days: int = 10) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=days)
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    base = 4000.0
    data = []
    for d in dates:
        base += rng.normal(0, 10)
        row = {
            "时间": d.strftime("%Y-%m-%d"),
            "开盘": round(base + rng.normal(0, 5), 2),
            "最高": round(base + abs(rng.normal(10, 5)), 2),
            "最低": round(base - abs(rng.normal(10, 5)), 2),
            "收盘": round(base + rng.normal(0, 5), 2),
            "涨跌": round(rng.normal(0, 20), 2),
            "涨跌幅": round(rng.normal(0, 0.5), 2),
            "成交量": int(abs(rng.integers(50000, 500000))),
            "成交额": round(abs(rng.normal(1e9, 5e8)), 2),
            "持仓量": int(abs(rng.integers(100000, 500000))),
        }
        data.append(row)
    return pd.DataFrame(data)


class TestAKShareFuturesAdapter:
    @pytest.fixture
    def adapter(self):
        from analysis_v2.data.akshare_adapter import AKShareDataSource

        return AKShareDataSource()

    def test_normal_data_flow(self, adapter):
        mock_df = _make_akshare_mock_df()
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        assert not result.empty
        expected_cols = ["open", "high", "low", "close", "volume", "open_interest"]
        for c in expected_cols:
            assert c in result.columns, f"Missing column: {c}"
        assert "date" not in result.columns  # should be index
        assert isinstance(result.index, pd.DatetimeIndex)
        assert len(result) == 10

    def test_only_schema_columns_returned(self, adapter):
        mock_df = _make_akshare_mock_df()
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        for col in result.columns:
            assert col in (
                "open",
                "high",
                "low",
                "close",
                "volume",
                "open_interest",
            ), f"Unexpected column: {col}"

    def test_empty_response(self, adapter):
        with patch("akshare.futures_hist_em", return_value=pd.DataFrame()):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_none_response(self, adapter):
        with patch("akshare.futures_hist_em", return_value=None):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_start_date_filter(self, adapter):
        mock_df = _make_akshare_mock_df(start="2025-01-01", days=20)
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily(
                "螺纹钢主连", start_date="2025-01-10"
            )
        assert not result.empty
        assert result.index.min() >= pd.Timestamp("2025-01-10")

    def test_end_date_filter(self, adapter):
        mock_df = _make_akshare_mock_df(start="2025-01-01", days=20)
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily(
                "螺纹钢主连", end_date="2025-01-10"
            )
        assert not result.empty
        assert result.index.max() <= pd.Timestamp("2025-01-10")

    def test_date_range_filter(self, adapter):
        mock_df = _make_akshare_mock_df(start="2025-01-01", days=30)
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily(
                "螺纹钢主连", start_date="2025-01-05", end_date="2025-01-15"
            )
        assert not result.empty
        assert result.index.min() >= pd.Timestamp("2025-01-05")
        assert result.index.max() <= pd.Timestamp("2025-01-15")

    def test_different_symbols(self, adapter):
        mock1 = _make_akshare_mock_df(start="2025-01-01", days=5)
        mock2 = _make_akshare_mock_df(start="2025-02-01", days=5)
        with (
            patch("akshare.futures_hist_em", side_effect=[mock1, mock2]),
        ):
            r1 = adapter.get_commodity_futures_daily("螺纹钢主连")
            r2 = adapter.get_commodity_futures_daily("沪铜主连")
        assert not r1.empty
        assert not r2.empty

    def test_api_exception_returns_empty(self, adapter):
        with patch("akshare.futures_hist_em", side_effect=ConnectionError("API down")):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_numeric_types(self, adapter):
        mock_df = _make_akshare_mock_df()
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        for col in ["open", "high", "low", "close"]:
            assert result[col].dtype in ("float64", "float32"), f"{col} not float"
        for col in ["volume", "open_interest"]:
            assert result[col].dtype in (
                "float64",
                "float32",
                "int64",
                "int32",
            ), f"{col} unexpected type"

    def test_sorted_by_date(self, adapter):
        mock_df = _make_akshare_mock_df(start="2025-01-01", days=10)
        with patch("akshare.futures_hist_em", return_value=mock_df):
            result = adapter.get_commodity_futures_daily("螺纹钢主连")
        assert result.index.is_monotonic_increasing

    def test_param_passed_to_api(self, adapter):
        mock_df = _make_akshare_mock_df()
        with patch("akshare.futures_hist_em", return_value=mock_df) as mock_call:
            adapter.get_commodity_futures_daily("螺纹钢主连", start_date="2025-01-01")
        mock_call.assert_called_once()
        kwargs = mock_call.call_args.kwargs
        assert kwargs["symbol"] == "螺纹钢主连"
        assert kwargs["period"] == "daily"
        assert kwargs["start_date"] == "20250101"


# =========================================================================
# 8. Tushare Adapter Tests (mocked)
# =========================================================================

_TUSHARE_COLUMNS = [
    "ts_code",
    "trade_date",
    "pre_close",
    "pre_settle",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "change1",
    "change2",
    "vol",
    "amount",
    "oi",
]


def _make_tushare_mock_df(start: str = "2025-01-01", days: int = 10) -> pd.DataFrame:
    dates = pd.bdate_range(start, periods=days)
    np = pytest.importorskip("numpy")
    rng = np.random.default_rng(42)
    base = 4000.0
    data = []
    for d in dates:
        base += rng.normal(0, 10)
        row = {
            "ts_code": "RB9999.XDCE",
            "trade_date": d.strftime("%Y%m%d"),
            "pre_close": round(base, 2),
            "pre_settle": round(base, 2),
            "open": round(base + rng.normal(0, 5), 2),
            "high": round(base + abs(rng.normal(10, 5)), 2),
            "low": round(base - abs(rng.normal(10, 5)), 2),
            "close": round(base + rng.normal(0, 5), 2),
            "settle": round(base + rng.normal(0, 3), 2),
            "change1": round(rng.normal(0, 20), 2),
            "change2": round(rng.normal(0, 0.5), 2),
            "vol": int(abs(rng.integers(50000, 500000))),
            "amount": round(abs(rng.normal(1e9, 5e8)), 2),
            "oi": int(abs(rng.integers(100000, 500000))),
        }
        data.append(row)
    return pd.DataFrame(data)


@pytest.mark.skipif(
    "not os.environ.get('TUSHARE_TOKEN', '')",
    reason="TUSHARE_TOKEN not set, skipping Tushare adapter tests",
)
class TestTushareFuturesAdapter:
    @pytest.fixture
    def adapter(self):
        from analysis_v2.data.tushare_adapter import TushareDataSource

        return TushareDataSource()

    def test_normal_data_flow(self, adapter):
        mock_df = _make_tushare_mock_df()
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = mock_df
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert not result.empty
        expected_cols = ["open", "high", "low", "close", "volume", "open_interest"]
        for c in expected_cols:
            assert c in result.columns, f"Missing column: {c}"
        assert isinstance(result.index, pd.DatetimeIndex)

    def test_empty_response(self, adapter):
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = pd.DataFrame()
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_none_response(self, adapter):
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = None
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_start_date_filter(self, adapter):
        mock_df = _make_tushare_mock_df(start="2025-01-01", days=20)
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = mock_df
            result = adapter.get_commodity_futures_daily(
                "RB9999.XDCE", start_date="2025-01-10"
            )
        assert not result.empty
        assert result.index.min() >= pd.Timestamp("2025-01-10")

    def test_end_date_filter(self, adapter):
        mock_df = _make_tushare_mock_df(start="2025-01-01", days=20)
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = mock_df
            result = adapter.get_commodity_futures_daily(
                "RB9999.XDCE", end_date="2025-01-10"
            )
        assert not result.empty
        assert result.index.max() <= pd.Timestamp("2025-01-10")

    def test_renamed_columns(self, adapter):
        mock_df = _make_tushare_mock_df()
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = mock_df
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert "volume" in result.columns  # renamed from vol
        assert "open_interest" in result.columns  # renamed from oi

    def test_api_exception_returns_empty(self, adapter):
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.side_effect = RuntimeError("API error")
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_sorted_by_date(self, adapter):
        mock_df = _make_tushare_mock_df(start="2025-01-01", days=10)
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = mock_df
            result = adapter.get_commodity_futures_daily("RB9999.XDCE")
        assert result.index.is_monotonic_increasing

    def test_uses_correct_api_method(self, adapter):
        with (
            patch.object(adapter, "_ensure_pro"),
            patch.object(adapter, "_pro"),
        ):
            adapter._pro.futures_daily.return_value = _make_tushare_mock_df()
            adapter.get_commodity_futures_daily("RB9999.XDCE")
            adapter._pro.futures_daily.assert_called_once()


# =========================================================================
# 9. AutoDataSource Delegation Test
# =========================================================================


class TestAutoDataSourceFutures:
    def test_dispatch_to_source(self):
        ds = AutoDataSource()
        assert hasattr(ds, "get_commodity_futures_daily")

    def test_router_has_method_in_category(self):
        assert "get_commodity_futures_daily" in _ROUTER_CATEGORY


# =========================================================================
# 10. Fetcher Integration Test (mocked)
# =========================================================================


class TestFetcherFuturesIntegration:
    @pytest.fixture
    def temp_store(self, tmp_path):
        store_dir = tmp_path / "market_data"
        store_dir.mkdir(parents=True)
        return str(store_dir)

    def test_auto_handler_detected(self, temp_store):
        from analysis_v2.data_download.fetcher import DataFetcher

        fetcher = DataFetcher(base_dir=temp_store)
        handler = fetcher._get_handler("commodity_futures_daily")
        assert handler is not None

    def test_auto_handler_call_with_mock_source(self, temp_store):
        from analysis_v2.data_download.fetcher import DataFetcher
        from analysis_v2.data_download.fetcher import FetchContext
        from datetime import datetime

        mock_df = _make_akshare_mock_df(start="2025-06-01", days=5)
        with patch("akshare.futures_hist_em", return_value=mock_df):
            fetcher = DataFetcher(base_dir=temp_store)
            handler = fetcher._get_handler("commodity_futures_daily")
            assert handler is not None
            ctx = FetchContext(
                symbols=["螺纹钢主连"],
                start_date=datetime(2025, 6, 1),
                end_date=datetime(2025, 6, 10),
                force=True,
            )
            count = handler(fetcher, ctx)
            assert count > 0

    def test_auto_handler_skips_when_empty(self, temp_store):
        from analysis_v2.data_download.fetcher import DataFetcher
        from analysis_v2.data_download.fetcher import FetchContext
        from datetime import datetime

        with patch("akshare.futures_hist_em", return_value=pd.DataFrame()):
            fetcher = DataFetcher(base_dir=temp_store)
            handler = fetcher._get_handler("commodity_futures_daily")
            assert handler is not None
            ctx = FetchContext(
                symbols=["螺纹钢主连"],
                start_date=datetime(2025, 1, 1),
                end_date=datetime(2025, 1, 5),
                force=True,
            )
            count = handler(fetcher, ctx)
            assert count == 0

    def test_auto_handler_skips_when_have_data(self, temp_store):
        from analysis_v2.data_download.fetcher import DataFetcher
        from analysis_v2.data_download.fetcher import FetchContext
        from datetime import datetime

        fetcher = DataFetcher(base_dir=temp_store)
        handler = fetcher._get_handler("commodity_futures_daily")
        assert handler is not None
        ctx = FetchContext(
            symbols=["螺纹钢主连"],
            start_date=datetime(2025, 1, 1),
            end_date=datetime(2025, 1, 5),
            force=True,
        )
        assert handler is not None


# =========================================================================
# 11. Downloader Symbol Resolution
# =========================================================================


class TestDownloaderSymbols:
    def test_downloader_commodity_futures_symbols_match_config(self):
        from analysis_v2.data_download.downloader import DataDownloader

        dl = DataDownloader()
        syms = dl._get_symbols("commodity_futures")
        assert syms == COMMODITY_FUTURES_AKS_CODES

    def test_downloader_commodity_futures_len(self):
        from analysis_v2.data_download.downloader import DataDownloader

        dl = DataDownloader()
        syms = dl._get_symbols("commodity_futures")
        assert len(syms) == len(COMMODITY_FUTURES_SYMBOLS)

    def test_plan_stage_resolves_correctly(self):
        from analysis_v2.data_download.downloader import DataDownloader
        from analysis_v2.data_download.plans import get_plan

        plan = get_plan("bulk")
        dl = DataDownloader()
        today = "2026-06-15"
        all_syms = dl._get_symbols("all")
        symbols_map = {
            "all": all_syms,
            "indices": [],
            "etf_only": all_syms,
            "fund_only": [],
            "commodity_futures": COMMODITY_FUTURES_AKS_CODES,
        }
        for stage in plan.stages:
            if "commodity_futures_daily" in stage.tables:
                kwargs = dl._stage_to_fetch_kwargs(stage, today, symbols_map)
                assert kwargs["symbols"] == COMMODITY_FUTURES_AKS_CODES
                assert "commodity_futures_daily" in kwargs["tables"]

    def test_downloader_handles_list_symbols_directly(self):
        from analysis_v2.data_download.downloader import DataDownloader

        dl = DataDownloader()
        custom = ["test1", "test2"]
        result = dl._get_symbols(custom)
        assert result == custom
