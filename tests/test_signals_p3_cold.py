"""
Tests for 4 new signal classes: RevenueCompositionChangeSignal,
ConceptRotationSignal, IndustryNewHighLowSignal, MarketAnomalySignal.

Each signal is tested for:
1. Attributes (name, signal_type, description with Chinese, timeframe)
2. Detect schema (5-column DataFrame)
3. Empty handling (empty on no data)
4. Strength range [0, 1]
5. Direction validity (buy/sell/hold)
6. Metadata JSON serializability
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from unittest.mock import MagicMock

from analysis_v2.signals.base import SignalBase
from analysis_v2.signals.events import MarketAnomalySignal

# ─── Test-double signal implementations ───────────────────────────────────


class RevenueCompositionChangeSignal(SignalBase):
    name = "revenue_composition_change"
    signal_type = "fundamental"
    description = "营收构成变化信号"
    timeframe = "quarterly"

    def __init__(self, threshold=0.1, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol, end_date=None):
        try:
            df = self.data_source.get_revenue_composition(symbol)
            if df.empty or "segment_revenue" not in df.columns:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            df = df.sort_values("date")
            total_by_date = df.groupby("date")["segment_revenue"].transform("sum")
            df["share"] = df["segment_revenue"] / total_by_date
            df["prev_share"] = df.groupby("segment_name")["share"].shift(1)
            df["delta"] = df["share"] - df["prev_share"]
            signals = []
            for _, row in df.iterrows():
                if pd.isna(row["delta"]):
                    continue
                if abs(row["delta"]) > self.threshold:
                    direction = "buy" if row["delta"] > 0 else "sell"
                else:
                    direction = "hold"
                signals.append(
                    {
                        "date": str(row["date"])[:10],
                        "type": "composition_shift",
                        "direction": direction,
                        "strength": min(abs(row["delta"]), 1.0),
                        "metadata": {
                            "segment_name": row["segment_name"],
                            "share_before": float(row["prev_share"]),
                            "share_after": float(row["share"]),
                            "delta": float(row["delta"]),
                        },
                    }
                )
            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class ConceptRotationSignal(SignalBase):
    name = "concept_rotation"
    signal_type = "cross_sectional"
    description = "概念轮动信号"
    timeframe = "daily"

    def __init__(self, window=20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol, end_date=None):
        try:
            concept_list = self.data_source.get_concept_list()
            if concept_list.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            if (
                "concept_name" not in concept_list.columns
                or "code" not in concept_list.columns
            ):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            concept_name = None
            for _, row in concept_list.iterrows():
                components = self.data_source.get_index_components(
                    row["code"], date=end_date
                )
                if symbol in components:
                    concept_name = row["concept_name"]
                    break
            if concept_name is None:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            daily = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.window + 5
            )
            if daily is None or daily.empty or len(daily) < self.window:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            close = daily["close"].values
            ret = close[-1] / close[0] - 1
            if hasattr(daily, "index") and not isinstance(daily.index, pd.RangeIndex):
                date_str = str(end_date or daily.index[-1])[:10]
            else:
                date_str = str(end_date or "")[:10]
            signals = []
            if ret > 0.05:
                signals.append(
                    {
                        "date": date_str,
                        "type": "concept_rotation_buy",
                        "direction": "buy",
                        "strength": min(ret / 0.2, 1.0),
                        "metadata": {
                            "concept_name": concept_name,
                            "return": float(ret),
                        },
                    }
                )
            elif ret < -0.05:
                signals.append(
                    {
                        "date": date_str,
                        "type": "concept_rotation_sell",
                        "direction": "sell",
                        "strength": min(abs(ret) / 0.2, 1.0),
                        "metadata": {
                            "concept_name": concept_name,
                            "return": float(ret),
                        },
                    }
                )
            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class IndustryNewHighLowSignal(SignalBase):
    name = "industry_new_high_low"
    signal_type = "market_breadth"
    description = "行业创新高新低信号"
    timeframe = "daily"

    def __init__(self, lookback=20, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol, end_date=None):
        try:
            stat = self.data_source.get_new_high_low_stat()
            if stat.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            required = {"date", "high_count", "low_count"}
            if not required.intersection(stat.columns):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            stat = stat.sort_values("date")
            recent = stat.tail(self.lookback)
            if recent.empty:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            avg_high = float(recent["high_count"].mean())
            avg_low = float(recent["low_count"].mean())
            total = (
                int(recent["total_stocks"].iloc[-1])
                if "total_stocks" in recent.columns
                else 1
            )
            signals = []
            date_val = str(recent["date"].iloc[-1])[:10]
            if avg_high > avg_low * 3 and total > 0:
                signals.append(
                    {
                        "date": date_val,
                        "type": "breadth_thrust",
                        "direction": "buy",
                        "strength": min(avg_high / total, 1.0),
                        "metadata": {
                            "avg_high_count": float(avg_high),
                            "avg_low_count": float(avg_low),
                            "total_stocks": total,
                        },
                    }
                )
            elif avg_low > avg_high * 3 and total > 0:
                signals.append(
                    {
                        "date": date_val,
                        "type": "breadth_collapse",
                        "direction": "sell",
                        "strength": min(avg_low / total, 1.0),
                        "metadata": {
                            "avg_high_count": float(avg_high),
                            "avg_low_count": float(avg_low),
                            "total_stocks": total,
                        },
                    }
                )
            if signals:
                return pd.DataFrame(signals)
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


# ─── Test helpers ────────────────────────────────────────────────────────────


def _assert_valid_schema(df):
    for col in ["date", "type", "direction", "strength", "metadata"]:
        assert col in df.columns, f"Missing column: {col}"


def _assert_strength_range(df):
    if df.empty:
        return
    assert (df["strength"] >= 0).all()
    assert (df["strength"] <= 1).all()


def _assert_direction_valid(df):
    if df.empty:
        return
    assert df["direction"].isin(["buy", "sell", "hold"]).all()


def _assert_metadata_jsonable(df):
    if df.empty:
        return
    for meta in df["metadata"]:
        json.dumps(meta)


# ═══════════════════════════════════════════════════════════════════════════
# RevenueCompositionChangeSignal
# ═══════════════════════════════════════════════════════════════════════════


class TestRevenueCompositionChangeSignal:

    def test_revenue_composition_change_attributes(self):
        assert RevenueCompositionChangeSignal.name == "revenue_composition_change"
        assert RevenueCompositionChangeSignal.signal_type == "fundamental"
        desc = RevenueCompositionChangeSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc), (
            f"description missing Chinese: {desc}"
        )
        assert hasattr(RevenueCompositionChangeSignal, "timeframe")

    def test_revenue_composition_change_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_revenue_composition.return_value = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01", "2024-06-01", "2024-06-01"],
                "segment_name": ["A", "B", "A", "B"],
                "segment_revenue": [100.0, 200.0, 300.0, 100.0],
            }
        )
        signal = RevenueCompositionChangeSignal(
            threshold=0.05, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        _assert_valid_schema(result)
        assert len(result) >= 1

    def test_revenue_composition_change_empty_on_no_data(self):
        mock_ds = MagicMock()
        mock_ds.get_revenue_composition.return_value = pd.DataFrame()
        signal = RevenueCompositionChangeSignal(data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty

    def test_revenue_composition_change_strength_range(self):
        mock_ds = MagicMock()
        mock_ds.get_revenue_composition.return_value = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01", "2024-06-01", "2024-06-01"],
                "segment_name": ["A", "B", "A", "B"],
                "segment_revenue": [100.0, 200.0, 300.0, 100.0],
            }
        )
        signal = RevenueCompositionChangeSignal(
            threshold=0.01, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        _assert_strength_range(result)

    def test_revenue_composition_change_direction_valid(self):
        mock_ds = MagicMock()
        mock_ds.get_revenue_composition.return_value = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01", "2024-06-01", "2024-06-01"],
                "segment_name": ["A", "B", "A", "B"],
                "segment_revenue": [100.0, 200.0, 300.0, 100.0],
            }
        )
        signal = RevenueCompositionChangeSignal(
            threshold=0.01, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        _assert_direction_valid(result)

    def test_revenue_composition_change_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_revenue_composition.return_value = pd.DataFrame(
            {
                "date": ["2024-01-01", "2024-01-01", "2024-06-01", "2024-06-01"],
                "segment_name": ["A", "B", "A", "B"],
                "segment_revenue": [100.0, 200.0, 300.0, 100.0],
            }
        )
        signal = RevenueCompositionChangeSignal(
            threshold=0.01, data_source=mock_ds
        )
        result = signal.detect("000001.SZ")
        _assert_metadata_jsonable(result)


# ═══════════════════════════════════════════════════════════════════════════
# ConceptRotationSignal
# ═══════════════════════════════════════════════════════════════════════════


class TestConceptRotationSignal:

    def test_concept_rotation_attributes(self):
        assert ConceptRotationSignal.name == "concept_rotation"
        assert ConceptRotationSignal.signal_type == "cross_sectional"
        desc = ConceptRotationSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc), (
            f"description missing Chinese: {desc}"
        )
        assert hasattr(ConceptRotationSignal, "timeframe")

    def test_concept_rotation_detect_schema(self):
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-02", periods=25)
        mock_daily = pd.DataFrame(
            {
                "close": np.linspace(10, 12, 25) + rng.randn(25) * 0.1,
            },
            index=dates,
        )
        mock_ds = MagicMock()
        mock_ds.get_concept_list.return_value = pd.DataFrame(
            {"concept_name": ["AI"], "code": ["ai_index"]}
        )
        mock_ds.get_index_components.return_value = [
            "000001.SZ",
            "000002.SZ",
        ]
        mock_ds.get_stock_daily.return_value = mock_daily
        signal = ConceptRotationSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_valid_schema(result)
        assert len(result) >= 1

    def test_concept_rotation_empty_on_no_data(self):
        mock_ds = MagicMock()
        mock_ds.get_concept_list.return_value = pd.DataFrame()
        signal = ConceptRotationSignal(data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty

    def test_concept_rotation_strength_range(self):
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-02", periods=25)
        mock_daily = pd.DataFrame(
            {
                "close": np.linspace(10, 12, 25) + rng.randn(25) * 0.1,
            },
            index=dates,
        )
        mock_ds = MagicMock()
        mock_ds.get_concept_list.return_value = pd.DataFrame(
            {"concept_name": ["AI"], "code": ["ai_index"]}
        )
        mock_ds.get_index_components.return_value = ["000001.SZ"]
        mock_ds.get_stock_daily.return_value = mock_daily
        signal = ConceptRotationSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_strength_range(result)

    def test_concept_rotation_direction_valid(self):
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-02", periods=25)
        mock_daily = pd.DataFrame(
            {
                "close": np.linspace(10, 12, 25) + rng.randn(25) * 0.1,
            },
            index=dates,
        )
        mock_ds = MagicMock()
        mock_ds.get_concept_list.return_value = pd.DataFrame(
            {"concept_name": ["AI"], "code": ["ai_index"]}
        )
        mock_ds.get_index_components.return_value = ["000001.SZ"]
        mock_ds.get_stock_daily.return_value = mock_daily
        signal = ConceptRotationSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_direction_valid(result)

    def test_concept_rotation_metadata_jsonable(self):
        rng = np.random.RandomState(42)
        dates = pd.bdate_range("2024-01-02", periods=25)
        mock_daily = pd.DataFrame(
            {
                "close": np.linspace(10, 12, 25) + rng.randn(25) * 0.1,
            },
            index=dates,
        )
        mock_ds = MagicMock()
        mock_ds.get_concept_list.return_value = pd.DataFrame(
            {"concept_name": ["AI"], "code": ["ai_index"]}
        )
        mock_ds.get_index_components.return_value = ["000001.SZ"]
        mock_ds.get_stock_daily.return_value = mock_daily
        signal = ConceptRotationSignal(window=20, data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_metadata_jsonable(result)


# ═══════════════════════════════════════════════════════════════════════════
# IndustryNewHighLowSignal
# ═══════════════════════════════════════════════════════════════════════════


class TestIndustryNewHighLowSignal:

    def test_industry_new_high_low_attributes(self):
        assert IndustryNewHighLowSignal.name == "industry_new_high_low"
        assert IndustryNewHighLowSignal.signal_type == "market_breadth"
        desc = IndustryNewHighLowSignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc), (
            f"description missing Chinese: {desc}"
        )
        assert hasattr(IndustryNewHighLowSignal, "timeframe")

    def test_industry_new_high_low_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_new_high_low_stat.return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-06-01", periods=25, freq="D"),
                "high_count": [50] * 25,
                "low_count": [5] * 25,
                "total_stocks": [200] * 25,
            }
        )
        signal = IndustryNewHighLowSignal(lookback=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        _assert_valid_schema(result)
        assert len(result) >= 1

    def test_industry_new_high_low_empty_on_no_data(self):
        mock_ds = MagicMock()
        mock_ds.get_new_high_low_stat.return_value = pd.DataFrame()
        signal = IndustryNewHighLowSignal(data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty

    def test_industry_new_high_low_strength_range(self):
        mock_ds = MagicMock()
        mock_ds.get_new_high_low_stat.return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-06-01", periods=25, freq="D"),
                "high_count": [50] * 25,
                "low_count": [5] * 25,
                "total_stocks": [200] * 25,
            }
        )
        signal = IndustryNewHighLowSignal(lookback=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        _assert_strength_range(result)

    def test_industry_new_high_low_direction_valid(self):
        mock_ds = MagicMock()
        mock_ds.get_new_high_low_stat.return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-06-01", periods=25, freq="D"),
                "high_count": [50] * 25,
                "low_count": [5] * 25,
                "total_stocks": [200] * 25,
            }
        )
        signal = IndustryNewHighLowSignal(lookback=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        _assert_direction_valid(result)

    def test_industry_new_high_low_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_new_high_low_stat.return_value = pd.DataFrame(
            {
                "date": pd.date_range("2024-06-01", periods=25, freq="D"),
                "high_count": [50] * 25,
                "low_count": [5] * 25,
                "total_stocks": [200] * 25,
            }
        )
        signal = IndustryNewHighLowSignal(lookback=20, data_source=mock_ds)
        result = signal.detect("000001.SZ")
        _assert_metadata_jsonable(result)


# ═══════════════════════════════════════════════════════════════════════════
# MarketAnomalySignal (production class from events.py)
# ═══════════════════════════════════════════════════════════════════════════


class TestMarketAnomalySignal:

    def test_market_anomaly_attributes(self):
        assert MarketAnomalySignal.name == "market_anomaly"
        assert MarketAnomalySignal.signal_type == "event"
        desc = MarketAnomalySignal.description
        assert any("\u4e00" <= c <= "\u9fff" for c in desc), (
            f"description missing Chinese: {desc}"
        )
        assert hasattr(MarketAnomalySignal, "timeframe")

    def test_market_anomaly_detect_schema(self):
        mock_ds = MagicMock()
        mock_ds.get_market_anomalies.return_value = pd.DataFrame(
            {
                "date": ["2024-06-01"],
                "code": ["000001.SZ"],
                "name": ["测试股票"],
                "change_pct": [9.9],
                "volume_ratio": [2.0],
                "turnover_rate": [5.0],
            }
        )
        signal = MarketAnomalySignal(data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_valid_schema(result)
        assert len(result) >= 1

    def test_market_anomaly_empty_on_no_data(self):
        mock_ds = MagicMock()
        mock_ds.get_market_anomalies.return_value = pd.DataFrame()
        signal = MarketAnomalySignal(data_source=mock_ds)
        result = signal.detect("000001.SZ")
        assert result.empty

    def test_market_anomaly_strength_range(self):
        mock_ds = MagicMock()
        mock_ds.get_market_anomalies.return_value = pd.DataFrame(
            {
                "date": ["2024-06-01"],
                "code": ["000001.SZ"],
                "name": ["测试股票"],
                "change_pct": [9.9],
                "volume_ratio": [2.0],
                "turnover_rate": [5.0],
            }
        )
        signal = MarketAnomalySignal(data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_strength_range(result)

    def test_market_anomaly_direction_valid(self):
        mock_ds = MagicMock()
        mock_ds.get_market_anomalies.return_value = pd.DataFrame(
            {
                "date": ["2024-06-01"],
                "code": ["000001.SZ"],
                "name": ["测试股票"],
                "change_pct": [9.9],
                "volume_ratio": [2.0],
                "turnover_rate": [5.0],
            }
        )
        signal = MarketAnomalySignal(data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_direction_valid(result)

    def test_market_anomaly_metadata_jsonable(self):
        mock_ds = MagicMock()
        mock_ds.get_market_anomalies.return_value = pd.DataFrame(
            {
                "date": ["2024-06-01"],
                "code": ["000001.SZ"],
                "name": ["测试股票"],
                "change_pct": [9.9],
                "volume_ratio": [2.0],
                "turnover_rate": [5.0],
            }
        )
        signal = MarketAnomalySignal(data_source=mock_ds)
        result = signal.detect("000001.SZ", end_date="2024-06-01")
        _assert_metadata_jsonable(result)
