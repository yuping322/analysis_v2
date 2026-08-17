"""
Tests for analysis_v2.signals.fundamental module.

Verifies SignalBase contract: name, signal_type, description (Chinese),
detect() schema (5 columns), empty data handling, and JSON-serializable metadata.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.fundamental import (
    CashFlowQualitySignal,
    EarningsSurpriseSignal,
    FinancialHealthSignal,
    PBRatioSignal,
    PEGSignal,
    PERatioSignal,
    ROEExtremeSignal,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _mock_ds() -> MagicMock:
    """Create a MagicMock data source for testing."""
    return MagicMock()


def _has_chinese(text: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in text)


# =====================================================================
# PEGSignal
# =====================================================================


class TestPEGSignal:
    def test_peg_signal_attributes(self):
        assert PEGSignal.name == "peg_signal"
        assert PEGSignal.signal_type == "fundamental"
        assert _has_chinese(PEGSignal.description)

    def test_peg_signal_detect_schema(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"peg": [0.3, 1.0, 2.5]}, index=dates
        )
        sig = PEGSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "hold"
        assert result["direction"].iloc[2] == "sell"

    def test_peg_signal_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_finance_indicators.return_value = pd.DataFrame()
        sig = PEGSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_peg_signal_metadata_jsonable(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"peg": [0.3]}, index=dates
        )
        sig = PEGSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# PERatioSignal
# =====================================================================


class TestPERatioSignal:
    def test_pe_ratio_signal_attributes(self):
        assert PERatioSignal.name == "pe_percentile"
        assert PERatioSignal.signal_type == "fundamental"
        assert _has_chinese(PERatioSignal.description)

    def test_pe_ratio_signal_detect_schema(self):
        ds = _mock_ds()
        n = 25
        dates = pd.bdate_range("2024-01-02", periods=n)
        pe_values = list(reversed(range(50, 50 + n)))
        ds.get_valuation.return_value = pd.DataFrame({"pe_ttm": pe_values}, index=dates)
        sig = PERatioSignal(lookback=25, data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert not result.empty

    def test_pe_ratio_signal_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_valuation.return_value = pd.DataFrame()
        sig = PERatioSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_pe_ratio_signal_metadata_jsonable(self):
        ds = _mock_ds()
        n = 25
        dates = pd.bdate_range("2024-01-02", periods=n)
        pe_values = list(reversed(range(50, 50 + n)))
        ds.get_valuation.return_value = pd.DataFrame({"pe_ttm": pe_values}, index=dates)
        sig = PERatioSignal(lookback=25, data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# PBRatioSignal
# =====================================================================


class TestPBRatioSignal:
    def test_pb_ratio_signal_attributes(self):
        assert PBRatioSignal.name == "pb_percentile"
        assert PBRatioSignal.signal_type == "fundamental"
        assert _has_chinese(PBRatioSignal.description)

    def test_pb_ratio_signal_detect_schema(self):
        ds = _mock_ds()
        n = 25
        dates = pd.bdate_range("2024-01-02", periods=n)
        pb_values = list(reversed(range(5, 5 + n)))
        ds.get_valuation.return_value = pd.DataFrame({"pb_ttm": pb_values}, index=dates)
        sig = PBRatioSignal(lookback=25, data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert not result.empty

    def test_pb_ratio_signal_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_valuation.return_value = pd.DataFrame()
        sig = PBRatioSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_pb_ratio_signal_metadata_jsonable(self):
        ds = _mock_ds()
        n = 25
        dates = pd.bdate_range("2024-01-02", periods=n)
        pb_values = list(reversed(range(5, 5 + n)))
        ds.get_valuation.return_value = pd.DataFrame({"pb_ttm": pb_values}, index=dates)
        sig = PBRatioSignal(lookback=25, data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-31")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# ROEExtremeSignal
# =====================================================================


class TestROEExtremeSignal:
    def test_roe_signal_attributes(self):
        assert ROEExtremeSignal.name == "roe_signal"
        assert ROEExtremeSignal.signal_type == "fundamental"
        assert _has_chinese(ROEExtremeSignal.description)

    def test_roe_signal_detect_schema(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"roe_pct": [25.0, 10.0, 3.0]}, index=dates
        )
        sig = ROEExtremeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "hold"
        assert result["direction"].iloc[2] == "sell"

    def test_roe_signal_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_finance_indicators.return_value = pd.DataFrame()
        sig = ROEExtremeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_roe_signal_metadata_jsonable(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"roe_pct": [25.0]}, index=dates
        )
        sig = ROEExtremeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# EarningsSurpriseSignal
# =====================================================================


class TestEarningsSurpriseSignal:
    def test_earnings_surprise_attributes(self):
        assert EarningsSurpriseSignal.name == "earnings_surprise"
        assert EarningsSurpriseSignal.signal_type == "fundamental"
        assert _has_chinese(EarningsSurpriseSignal.description)

    def test_earnings_surprise_detect_schema(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"eps": [1.5, 0.5]}, index=dates
        )
        ds.get_analyst_forecast.return_value = pd.DataFrame(
            {"eps_avg": [1.0, 1.0]}, index=dates
        )
        sig = EarningsSurpriseSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "sell"
        assert result.iloc[0]["type"] == "earnings_surprise"

    def test_earnings_surprise_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_finance_indicators.return_value = pd.DataFrame()
        ds.get_analyst_forecast.return_value = pd.DataFrame()
        sig = EarningsSurpriseSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_earnings_surprise_metadata_jsonable(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02"])
        ds.get_finance_indicators.return_value = pd.DataFrame(
            {"eps": [1.5]}, index=dates
        )
        ds.get_analyst_forecast.return_value = pd.DataFrame(
            {"eps_avg": [1.0]}, index=dates
        )
        sig = EarningsSurpriseSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# CashFlowQualitySignal
# =====================================================================


class TestCashFlowQualitySignal:
    def test_cf_quality_attributes(self):
        assert CashFlowQualitySignal.name == "cf_quality"
        assert CashFlowQualitySignal.signal_type == "fundamental"
        assert _has_chinese(CashFlowQualitySignal.description)

    def test_cf_quality_detect_schema(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])

        def fin_side_effect(symbol, stmt_type, freq, report_date, end_date):
            if stmt_type == "cashflow":
                return pd.DataFrame(
                    {"net_operate_cash_flow": [200.0, -50.0]}, index=dates
                )
            if stmt_type == "income":
                return pd.DataFrame({"net_profit": [100.0, 100.0]}, index=dates)
            return pd.DataFrame()

        ds.get_financial.side_effect = fin_side_effect
        sig = CashFlowQualitySignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "sell"

    def test_cf_quality_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_financial.return_value = pd.DataFrame()
        sig = CashFlowQualitySignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_cf_quality_metadata_jsonable(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02"])

        def fin_side_effect(symbol, stmt_type, freq, report_date, end_date):
            if stmt_type == "cashflow":
                return pd.DataFrame({"net_operate_cash_flow": [200.0]}, index=dates)
            if stmt_type == "income":
                return pd.DataFrame({"net_profit": [100.0]}, index=dates)
            return pd.DataFrame()

        ds.get_financial.side_effect = fin_side_effect
        sig = CashFlowQualitySignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# FinancialHealthSignal
# =====================================================================


class TestFinancialHealthSignal:
    def test_fin_health_attributes(self):
        assert FinancialHealthSignal.name == "fin_health"
        assert FinancialHealthSignal.signal_type == "fundamental"
        assert _has_chinese(FinancialHealthSignal.description)

    def test_fin_health_detect_schema(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02", "2024-01-03"])

        def fin_side_effect(symbol, stmt_type, freq, report_date, end_date):
            if stmt_type == "balance":
                return pd.DataFrame(
                    {
                        "total_assets": [1000.0, 1000.0],
                        "total_liabilities": [200.0, 800.0],
                        "current_assets": [500.0, 300.0],
                        "current_liabilities": [100.0, 400.0],
                        "retained_earnings": [300.0, 50.0],
                    },
                    index=dates,
                )
            if stmt_type == "income":
                return pd.DataFrame(
                    {"EBIT": [150.0, 20.0], "revenue": [500.0, 200.0]},
                    index=dates,
                )
            return pd.DataFrame()

        ds.get_financial.side_effect = fin_side_effect
        ds.get_valuation.return_value = pd.DataFrame(
            {"market_cap": [1000.0, 200.0]}, index=dates
        )

        sig = FinancialHealthSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert set(result["direction"].unique()).issubset({"buy", "sell", "hold"})
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "sell"

    def test_fin_health_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_financial.return_value = pd.DataFrame()
        sig = FinancialHealthSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_fin_health_metadata_jsonable(self):
        ds = _mock_ds()
        dates = pd.to_datetime(["2024-01-02"])

        def fin_side_effect(symbol, stmt_type, freq, report_date, end_date):
            if stmt_type == "balance":
                return pd.DataFrame(
                    {
                        "total_assets": [1000.0],
                        "total_liabilities": [200.0],
                        "current_assets": [500.0],
                        "current_liabilities": [100.0],
                        "retained_earnings": [300.0],
                    },
                    index=dates,
                )
            if stmt_type == "income":
                return pd.DataFrame(
                    {"EBIT": [150.0], "revenue": [500.0]},
                    index=dates,
                )
            return pd.DataFrame()

        ds.get_financial.side_effect = fin_side_effect
        ds.get_valuation.return_value = pd.DataFrame(
            {"market_cap": [1000.0]}, index=dates
        )

        sig = FinancialHealthSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-04")
        for meta in result["metadata"]:
            json.dumps(meta)
