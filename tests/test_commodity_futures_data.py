"""Tests for Chinese commodity futures data pipeline

Covers: config, schema, abstract interface, proxy.

P6-B1（2026-08-07）：原覆盖范围里的 router/downloader/fetcher 相关测试类
（TestFuturesRouter/TestFuturesDownloadPlan/TestAutoDataSourceFutures/
TestFetcherFuturesIntegration/TestDownloaderSymbols）随
router.py/data_download/{downloader,fetcher,plans}.py 一起删除，见
docs/plans/data_v2_migration_plan_20260803.md P6-B1 执行记录。

2026-08-10：AKShare/Tushare adapter 测试类（TestAKShareFuturesAdapter/
TestTushareFuturesAdapter）随 akshare_adapter.py/tushare_adapter.py
按用户指示一并直接删除，不迁移。
"""

from __future__ import annotations

import inspect

import pandas as pd
import pytest

from analysis_v2.core.config import (
    COMMODITY_FUTURES_AKS_CODES,
    COMMODITY_FUTURES_SYMBOLS,
    COMMODITY_FUTURES_TS_CODES,
)
from analysis_v2.schemas import get_table_schema
from analysis_v2.data import _API_METHODS
from analysis_v2.data._mock_base import MockSourceBase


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
            assert entry["exchange"] in valid, (
                f"{key} invalid exchange: {entry['exchange']}"
            )

    def test_aks_codes_end_with_zhulian(self):
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            assert entry["aks_code"].endswith("主连"), (
                f"{key} aks_code: {entry['aks_code']}"
            )

    def test_ts_code_exchange_suffix(self):
        suffix_map = {"SHFE": "XSGE", "DCE": "XDCE", "CZCE": "XZCE", "INE": "XINE"}
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            expected_suffix = suffix_map[entry["exchange"]]
            assert entry["ts_code"].endswith(f".{expected_suffix}"), (
                f"{key} ts_code: {entry['ts_code']} expected .{expected_suffix}"
            )

    def test_codes_list_length(self):
        assert len(COMMODITY_FUTURES_AKS_CODES) == len(COMMODITY_FUTURES_SYMBOLS)
        assert len(COMMODITY_FUTURES_TS_CODES) == len(COMMODITY_FUTURES_SYMBOLS)

    def test_codes_match_symbols(self):
        for key, entry in COMMODITY_FUTURES_SYMBOLS.items():
            assert entry["aks_code"] in COMMODITY_FUTURES_AKS_CODES, (
                f"{key} aks_code missing"
            )
            assert entry["ts_code"] in COMMODITY_FUTURES_TS_CODES, (
                f"{key} ts_code missing"
            )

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
        assert (
            get_table_schema("commodity_futures_daily").name
            == "commodity_futures_daily"
        )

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
        assert get_table_schema("commodity_futures_daily").primary_key == [
            "symbol",
            "date",
        ]

    def test_provider_method(self):
        assert (
            get_table_schema("commodity_futures_daily").provider_method
            == "get_commodity_futures_daily"
        )

    def test_no_extra_unexpected_columns(self):
        allowed = {
            "symbol",
            "date",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "open_interest",
            "_source",
        }
        actual = set(get_table_schema("commodity_futures_daily").schema.keys())
        extra = actual - allowed
        assert not extra, f"Unexpected columns in schema: {extra}"

    def test_table_has_storage_entity_col(self):
        assert (
            get_table_schema("commodity_futures_daily").storage_entity_col == "symbol"
        )


# =========================================================================
# 3. Interface Contract Tests
# =========================================================================


class TestFuturesInterface:
    """商品期货取数方法的签名契约。

    2026-08-13：断言对象从已退役的 `AbstractDataSource` 换成
    `data/_mock_base.py::MockSourceBase`——`get_commodity_futures_daily`
    的签名是从前者逐字搬到后者的，契约内容不变。
    """

    def test_method_exists_on_base(self):
        assert hasattr(MockSourceBase, "get_commodity_futures_daily")

    def test_method_signature(self):
        sig = inspect.signature(MockSourceBase.get_commodity_futures_daily)
        params = list(sig.parameters.keys())
        assert params == ["self", "symbol", "start_date", "end_date"]

    def test_symbol_param_type(self):
        sig = inspect.signature(MockSourceBase.get_commodity_futures_daily)
        annot = sig.parameters["symbol"].annotation
        assert annot in (str, "str", inspect.Parameter.empty)


# =========================================================================
# 5. API Proxy Tests
# =========================================================================


class TestFuturesProxy:
    def test_method_in_api_list(self):
        assert "get_commodity_futures_daily" in _API_METHODS


# =========================================================================
# 7/8. AKShare/Tushare Adapter Tests — 2026-08-10 按用户指示随
# akshare_adapter.py/tushare_adapter.py 一并直接删除，不迁移。
# =========================================================================
