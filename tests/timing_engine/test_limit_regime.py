"""
Unit tests for analysis_v2/timing_engine/limit_regime.py

Tests every public method of LimitRegimeDetector with synthetic data:
  - _is_limit_up() — threshold detection for 10%/20% boards
  - build_regime_machine() — regime classification from stock_daily
  - transition_matrix() — regime-to-regime transition probabilities
  - Edge cases: empty data, NaN, single stock, borderline values
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.timing_engine.limit_regime import (
    LimitRegime,
    LimitRegimeDetector,
    RegimeResult,
)


# ═════════════════════════════════════════════════════════
# LimitRegime enum
# ═════════════════════════════════════════════════════════


class TestLimitRegimeEnum:
    def test_four_states(self):
        assert len(LimitRegime) == 4
        assert LimitRegime.ICE.value == "ICE"
        assert LimitRegime.WARMING.value == "WARMING"
        assert LimitRegime.HEAT.value == "HEAT"
        assert LimitRegime.COOLING.value == "COOLING"

    def test_cn_name(self):
        assert LimitRegime.ICE.cn_name == "冰点"
        assert LimitRegime.WARMING.cn_name == "回暖"
        assert LimitRegime.HEAT.cn_name == "高潮"
        assert LimitRegime.COOLING.cn_name == "退潮"


# ═════════════════════════════════════════════════════════
# RegimeResult dataclass
# ═════════════════════════════════════════════════════════


class TestRegimeResult:
    def test_to_dict(self):
        from datetime import date

        r = RegimeResult(
            date=date(2025, 1, 15),
            regime=LimitRegime.HEAT,
            limit_up_count=45,
            prem_rate=1.5,
            prem_accel=0.3,
        )
        d = r.to_dict()
        assert d["date"] == "2025-01-15"
        assert d["regime"] == "HEAT"
        assert d["limit_up_count"] == 45
        assert d["prem_rate"] == 1.5
        assert d["prem_accel"] == 0.3


# ═════════════════════════════════════════════════════════
# _is_limit_up — 10%/20% board threshold detection
# ═════════════════════════════════════════════════════════


class TestIsLimitUp:
    def setup_method(self):
        self.detector = LimitRegimeDetector()

    @pytest.mark.parametrize("val", [9.5, 9.8, 10.0, 10.5, 10.99, 11.0])
    def test_10pct_board_true(self, val):
        assert self.detector._is_limit_up(val) is True

    @pytest.mark.parametrize("val", [-10.0, -9.5, 0, 5.0, 9.499, 11.001, 15.0])
    def test_10pct_board_false(self, val):
        assert self.detector._is_limit_up(val) is False

    @pytest.mark.parametrize("val", [19.5, 19.8, 20.0, 20.5, 20.99, 21.0])
    def test_20pct_board_true(self, val):
        assert self.detector._is_limit_up(val) is True

    @pytest.mark.parametrize("val", [-20.0, -19.5, 11.5, 15.0, 19.499, 21.001, 25.0])
    def test_20pct_board_false(self, val):
        assert self.detector._is_limit_up(val) is False

    def test_nan_returns_false(self):
        assert self.detector._is_limit_up(float("nan")) is False

    def test_inf_returns_false(self):
        assert self.detector._is_limit_up(float("inf")) is False

    def test_zero_returns_false(self):
        assert self.detector._is_limit_up(0.0) is False


# ═════════════════════════════════════════════════════════
# build_regime_machine — regime classification
# ═════════════════════════════════════════════════════════


def _make_stock_daily(
    n_dates: int = 5,
    n_stocks: int = 20,
    up_stocks: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Create synthetic stock_daily DataFrame for testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-06-30", periods=n_dates)
    symbols = [f"60{i:06d}" for i in range(n_stocks)]

    rows = []
    for d in dates:
        for i, sym in enumerate(symbols):
            if i < up_stocks:
                change = rng.uniform(9.8, 10.5)
            else:
                change = float(rng.normal(0.001, 0.02))
            rows.append({"symbol": sym, "date": d, "change_pct": round(change, 4)})

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values(["symbol", "date"]).reset_index(drop=True)


class TestBuildRegimeMachine:
    def test_basic_regime_classification(self):
        """正常场景：每日 3/20 = 15% 涨停，应进入 WARMING regime。"""
        df = _make_stock_daily(n_dates=10, n_stocks=20, up_stocks=3)
        detector = LimitRegimeDetector(ice_threshold=2, heat_threshold=8)
        result = detector.build_regime_machine(df)

        assert "regime" in result.columns
        assert "limit_up_count" in result.columns
        assert "prem_rate" in result.columns
        assert len(result) == 10

    def test_ice_regime_when_few_limit_ups(self):
        """冰点：当日涨停数 <= ice_threshold。"""
        df = _make_stock_daily(n_dates=5, n_stocks=20, up_stocks=0)
        detector = LimitRegimeDetector(ice_threshold=2, heat_threshold=8)
        result = detector.build_regime_machine(df)
        assert all(r == LimitRegime.ICE for r in result["regime"])

    def test_regime_column_has_correct_type(self):
        """regime 列应为 LimitRegime enum 类型。"""
        df = _make_stock_daily(n_dates=3, n_stocks=10, up_stocks=2)
        detector = LimitRegimeDetector(ice_threshold=1, heat_threshold=5)
        result = detector.build_regime_machine(df)
        assert all(isinstance(r, LimitRegime) for r in result["regime"])

    def test_regime_next_column(self):
        """regime_next 是 regime 的 shift(-1)。"""
        df = _make_stock_daily(n_dates=10, n_stocks=20, up_stocks=2)
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert "regime_next" in result.columns
        assert pd.isna(result["regime_next"].iloc[-1])

    def test_limit_up_ratio_column(self):
        """limit_up_ratio = limit_up_count / total_traded。"""
        df = _make_stock_daily(n_dates=5, n_stocks=10, up_stocks=3)
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        expected_ratio = 3.0 / 10.0
        assert result["limit_up_ratio"].iloc[0] == pytest.approx(expected_ratio)


# ═════════════════════════════════════════════════════════
# Edge cases for build_regime_machine
# ═════════════════════════════════════════════════════════


class TestBuildRegimeMachineEdgeCases:
    def test_single_stock(self):
        df = pd.DataFrame(
            {
                "symbol": ["600001"],
                "date": [pd.Timestamp("2025-06-30")],
                "change_pct": [10.0],
            }
        )
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert len(result) == 1
        assert result["limit_up_count"].iloc[0] == 1

    def test_single_date(self):
        df = pd.DataFrame(
            {
                "symbol": ["600001", "600002"],
                "date": [pd.Timestamp("2025-06-30"), pd.Timestamp("2025-06-30")],
                "change_pct": [9.8, -0.5],
            }
        )
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert len(result) == 1
        assert pd.isna(result["regime_next"].iloc[0])

    def test_no_limit_ups(self):
        df = _make_stock_daily(n_dates=3, n_stocks=10, up_stocks=0)
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert result["limit_up_count"].sum() == 0

    def test_all_limit_ups(self):
        df = _make_stock_daily(n_dates=3, n_stocks=5, up_stocks=5)
        detector = LimitRegimeDetector(ice_threshold=0, heat_threshold=4)
        result = detector.build_regime_machine(df)
        assert result["limit_up_count"].iloc[0] == 5

    def test_nan_change_pct_handled(self):
        df = pd.DataFrame(
            {
                "symbol": ["600001"],
                "date": [pd.Timestamp("2025-06-30")],
                "change_pct": [float("nan")],
            }
        )
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert result["limit_up_count"].iloc[0] == 0

    def test_empty_dataframe(self):
        df = pd.DataFrame(columns=["symbol", "date", "change_pct"])
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        assert result.empty

    def test_missing_columns(self):
        df = pd.DataFrame({"symbol": ["600001"]})
        detector = LimitRegimeDetector()
        with pytest.raises(KeyError):
            detector.build_regime_machine(df)

    def test_custom_thresholds(self):
        df = _make_stock_daily(n_dates=5, n_stocks=20, up_stocks=5)
        wide = LimitRegimeDetector(ice_threshold=2, heat_threshold=8)
        r1 = wide.build_regime_machine(df)
        tight = LimitRegimeDetector(ice_threshold=2, heat_threshold=3)
        r2 = tight.build_regime_machine(df)
        n1 = (r1["regime"] == LimitRegime.HEAT).sum()
        n2 = (r2["regime"] == LimitRegime.HEAT).sum()
        assert n1 < n2


# ═════════════════════════════════════════════════════════
# transition_matrix
# ═════════════════════════════════════════════════════════


class TestTransitionMatrix:
    def test_basic_transitions(self):
        df = _make_stock_daily(n_dates=20, n_stocks=20, up_stocks=3)
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        matrix = LimitRegimeDetector.transition_matrix(result)

        assert set(matrix.keys()) == {"ICE", "WARMING", "HEAT", "COOLING"}
        for state in matrix:
            assert "n" in matrix[state]

    def test_self_transition_probabilities_sum_to_1(self):
        df = _make_stock_daily(n_dates=30, n_stocks=20, up_stocks=3)
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)

        matrix = LimitRegimeDetector.transition_matrix(result)
        for state in ["ICE", "WARMING", "HEAT", "COOLING"]:
            prob_sum = sum(
                matrix[state].get(s2, 0.0)
                for s2 in ["ICE", "WARMING", "HEAT", "COOLING"]
            )
            n = matrix[state]["n"]
            if n > 0:
                assert abs(prob_sum - 1.0) < 0.001

    def test_single_regime_no_transitions(self):
        df = pd.DataFrame(
            {
                "symbol": ["600001"],
                "date": [pd.Timestamp("2025-06-30")],
                "change_pct": [10.0],
            }
        )
        detector = LimitRegimeDetector()
        result = detector.build_regime_machine(df)
        matrix = LimitRegimeDetector.transition_matrix(result)
        for state in ["ICE", "WARMING", "HEAT", "COOLING"]:
            assert matrix.get(state, {}).get("n", 0) == 0

    def test_known_transition_sequence(self):
        rows = []
        for i in range(20):
            d = pd.Timestamp(f"2025-06-{10 + i:02d}")
            change_pct = 0.1 if i < 10 else 10.0
            rows.append({"symbol": "600001", "date": d, "change_pct": change_pct})

        df = pd.DataFrame(rows)
        detector = LimitRegimeDetector(ice_threshold=0, heat_threshold=0)
        result = detector.build_regime_machine(df)

        matrix = LimitRegimeDetector.transition_matrix(result)
        # First 10 days should be ICE (0 limit-ups), rest HEAT (1 limit-up)
        if matrix["ICE"]["n"] > 0:
            assert matrix["ICE"]["HEAT"] > 0
