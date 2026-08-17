"""
Tests for analysis_v2.signals.smart_money module.

Verifies SignalBase contract: name, signal_type, description (Chinese),
detect() schema (5 columns), empty data handling, and JSON-serializable metadata.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from analysis_v2.signals.smart_money import (
    BlockDealSignal,
    DragonTigerSignal,
    InsiderTradeSignal,
    InstitutionalHoldingSignal,
    MarginBalanceSignal,
    NorthFlowStockSignal,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────


def _make_ohlcv(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    dates = pd.bdate_range("2023-06-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.randn(n) * 0.02))
    high = close * (1 + rng.rand(n) * 0.03)
    low = close * (1 - rng.rand(n) * 0.03)
    open_p = close * (1 + rng.randn(n) * 0.01)
    vol = rng.randint(1000000, 10000000, n)
    return pd.DataFrame(
        {"open": open_p, "high": high, "low": low, "close": close, "volume": vol},
        index=dates,
    )


def _mock_ds() -> MagicMock:
    return MagicMock()


def _has_chinese(text: str) -> bool:
    return any("\u4e00" <= c <= "\u9fff" for c in text)


# =====================================================================
# DragonTigerSignal
# =====================================================================


class TestDragonTigerSignal:
    def test_dragon_tiger_attributes(self):
        assert DragonTigerSignal.name == "dragon_tiger"
        assert DragonTigerSignal.signal_type == "smart_money"
        assert _has_chinese(DragonTigerSignal.description)

    def test_dragon_tiger_detect_schema(self):
        ds = _mock_ds()
        ds.get_dragon_tiger_list.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "net_amount": [50000000],
                "seat_type": ["institutional"],
            }
        )
        sig = DragonTigerSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result["direction"].iloc[0] in {"buy", "sell", "hold"}

    def test_dragon_tiger_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_dragon_tiger_list.return_value = pd.DataFrame()
        sig = DragonTigerSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_dragon_tiger_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_dragon_tiger_list.return_value = pd.DataFrame(
            {
                "symbol": ["000001.SZ"],
                "net_amount": [50000000],
                "seat_type": ["institutional"],
            }
        )
        sig = DragonTigerSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# BlockDealSignal
# =====================================================================


class TestBlockDealSignal:
    def test_block_deal_attributes(self):
        assert BlockDealSignal.name == "block_deal"
        assert BlockDealSignal.signal_type == "smart_money"
        assert _has_chinese(BlockDealSignal.description)

    def test_block_deal_detect_schema(self):
        ds = _mock_ds()
        ds.get_block_deal.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10", "2024-01-12"]),
                "premium_discount": [0.10, -0.20],
                "amount": [1000000, 2000000],
            }
        )
        sig = BlockDealSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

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

    def test_block_deal_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_block_deal.return_value = pd.DataFrame()
        sig = BlockDealSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_block_deal_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_block_deal.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10"]),
                "premium_discount": [0.10],
                "amount": [1000000],
            }
        )
        sig = BlockDealSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# MarginBalanceSignal
# =====================================================================


class TestMarginBalanceSignal:
    def test_margin_balance_attributes(self):
        assert MarginBalanceSignal.name == "margin_flow"
        assert MarginBalanceSignal.signal_type == "smart_money"
        assert _has_chinese(MarginBalanceSignal.description)

    def test_margin_balance_detect_schema(self):
        ds = _mock_ds()
        ds.get_margin_trading.return_value = pd.DataFrame(
            {"margin_net_buy": [1e8, 2e8, 3e8, 4e8, 5e8]}
        )
        ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]}
        )
        sig = MarginBalanceSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result["direction"].iloc[0] in {"buy", "sell", "hold"}

    def test_margin_balance_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_margin_trading.return_value = pd.DataFrame({"margin_net_buy": [1e8]})
        ds.get_stock_daily.return_value = pd.DataFrame({"close": [10.0, 11.0]})
        sig = MarginBalanceSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_margin_balance_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_margin_trading.return_value = pd.DataFrame(
            {"margin_net_buy": [1e8, 2e8, 3e8, 4e8, 5e8]}
        )
        ds.get_stock_daily.return_value = pd.DataFrame(
            {"close": [10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0]}
        )
        sig = MarginBalanceSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# NorthFlowStockSignal
# =====================================================================


def _north_trading_calendar() -> list[str]:
    """Generate trading calendar dates covering the expected range."""
    cal = pd.bdate_range("2023-11-16", "2024-01-15")
    return [d.strftime("%Y-%m-%d") for d in cal]


def _north_holdings_side_effect(
    symbol: str, start_date: str, end_date: str
) -> pd.DataFrame:
    day = int(start_date.rsplit("-", maxsplit=1)[-1])
    if day <= 5:
        ratio = 0.02
    elif day <= 15:
        ratio = 0.05
    else:
        ratio = 0.08
    return pd.DataFrame({"hold_ratio": [ratio]})


class TestNorthFlowStockSignal:
    def test_north_stock_attributes(self):
        assert NorthFlowStockSignal.name == "north_stock"
        assert NorthFlowStockSignal.signal_type == "smart_money"
        assert _has_chinese(NorthFlowStockSignal.description)

    def test_north_stock_detect_schema(self):
        ds = _mock_ds()
        ds.get_trading_calendar.return_value = _north_trading_calendar()
        ds.get_north_money_holdings.side_effect = _north_holdings_side_effect

        sig = NorthFlowStockSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result["direction"].iloc[0] in {"buy", "sell", "hold"}

    def test_north_stock_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_trading_calendar.return_value = []
        sig = NorthFlowStockSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_north_stock_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_trading_calendar.return_value = _north_trading_calendar()
        ds.get_north_money_holdings.side_effect = _north_holdings_side_effect

        sig = NorthFlowStockSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# InstitutionalHoldingSignal
# =====================================================================


class TestInstitutionalHoldingSignal:
    def test_inst_holding_attributes(self):
        assert InstitutionalHoldingSignal.name == "inst_holding"
        assert InstitutionalHoldingSignal.signal_type == "smart_money"
        assert _has_chinese(InstitutionalHoldingSignal.description)

    def test_inst_holding_detect_schema(self):
        ds = _mock_ds()
        ds.get_institution_holdings.return_value = pd.DataFrame(
            {"change_shares": [1000000.0, 2000000.0]}
        )
        sig = InstitutionalHoldingSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result["direction"].iloc[0] in {"buy", "sell", "hold"}

    def test_inst_holding_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_institution_holdings.return_value = pd.DataFrame()
        sig = InstitutionalHoldingSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_inst_holding_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_institution_holdings.return_value = pd.DataFrame(
            {"change_shares": [1000000.0]}
        )
        sig = InstitutionalHoldingSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)


# =====================================================================
# InsiderTradeSignal
# =====================================================================


class TestInsiderTradeSignal:
    def test_insider_trade_attributes(self):
        assert InsiderTradeSignal.name == "insider_trade"
        assert InsiderTradeSignal.signal_type == "smart_money"
        assert _has_chinese(InsiderTradeSignal.description)

    def test_insider_trade_detect_schema(self):
        ds = _mock_ds()
        ds.get_shareholder_changes.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10", "2024-01-12"]),
                "change_type": ["increase", "decrease"],
                "change_shares": [2000000.0, 3000000.0],
            }
        )
        sig = InsiderTradeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")

        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result["direction"].iloc[0] == "buy"
        assert result["direction"].iloc[1] == "sell"

    def test_insider_trade_empty_on_short_data(self):
        ds = _mock_ds()
        ds.get_shareholder_changes.return_value = pd.DataFrame()
        sig = InsiderTradeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        assert list(result.columns) == [
            "date",
            "type",
            "direction",
            "strength",
            "metadata",
        ]
        assert result.empty

    def test_insider_trade_metadata_jsonable(self):
        ds = _mock_ds()
        ds.get_shareholder_changes.return_value = pd.DataFrame(
            {
                "date": pd.to_datetime(["2024-01-10"]),
                "change_type": ["increase"],
                "change_shares": [2000000.0],
            }
        )
        sig = InsiderTradeSignal(data_source=ds)
        result = sig.detect("000001.SZ", end_date="2024-01-15")
        for meta in result["metadata"]:
            json.dumps(meta)
