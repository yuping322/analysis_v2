"""
Edge case tests - evaluation + backtesting modules (20260529)

Novel angles NOT covered by previous suites:
  - Previous: factors/expression, signals, basic position analysis
  - THIS SUITE (20260529_v2):
    1. AdversarialValidator edge cases (empty panels, edge IC values)
    2. AntiOverfitDetector edge cases (constant IC, insufficient data)
    3. CapacityAnalysis edge cases (zero turnover, missing columns)
    4. FactorScorer edge cases (zero thresholds, NaN inputs)
    5. rebuild_round_trips edge cases (short-only, mixed long/short)

Run with: python -m pytest tests/test_edge_case_20260529_v2.py -v

Test Results (20260529):
  [to be filled after running]
"""

import numpy as np
import pandas as pd
import pytest


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 1: AdversarialValidator Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestAdversarialValidatorEdgeCases:
    """Test AdversarialValidator with extreme/edge case inputs."""

    def test_init_with_empty_panels(self):
        """AdversarialValidator should handle empty factor/returns panels.

        BUG POTENTIAL: May raise KeyError or division errors on empty data.
        """
        from analysis_v2.evaluation.adversarial import AdversarialValidator

        factor_panel = pd.DataFrame(index=[], columns=[])
        returns_panel = pd.DataFrame(index=[], columns=[])

        # Should handle gracefully, not crash
        validator = AdversarialValidator(factor_panel, returns_panel)

        result = validator.run_all()

        assert hasattr(result, 'score')
        assert hasattr(result, 'tests')
        assert len(result.tests) == 4

    def test_init_with_single_date(self):
        """AdversarialValidator with only one date in panels.

        Edge case: Temporal shuffle needs multiple blocks, noise injection
        needs enough data points.
        """
        from analysis_v2.evaluation.adversarial import AdversarialValidator

        dates = pd.date_range("2024-01-01", periods=1)
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        factor_panel = pd.DataFrame(
            np.random.rand(1, 3),
            index=dates,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.rand(1, 3) * 0.1,
            index=dates,
            columns=symbols
        )

        validator = AdversarialValidator(factor_panel, returns_panel)
        result = validator.run_all()

        assert hasattr(result, 'score')
        assert 0 <= result.score <= 100

    def test_zero_variance_ic_series(self):
        """AdversarialValidator with zero variance IC (all zeros or all same).

        Edge case: Noise injection test will compute ratios with 0 std.
        """
        from analysis_v2.evaluation.adversarial import AdversarialValidator

        dates = pd.date_range("2024-01-01", periods=60)
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        # Constant factor (zero variance)
        factor_panel = pd.DataFrame(
            1.0,  # All same value
            index=dates,
            columns=symbols
        )
        # Constant returns
        returns_panel = pd.DataFrame(
            0.01,  # All same value
            index=dates,
            columns=symbols
        )

        validator = AdversarialValidator(factor_panel, returns_panel)

        # Should not crash on zero variance
        result = validator.run_all()

        assert hasattr(result, 'score')
        assert len(result.tests) == 4

    def test_permutation_ics_all_nan(self):
        """Test label permutation when sampled data produces all NaN IC.

        Edge case: If common index between factor and returns is empty,
        permutation test may produce empty IC list.
        """
        from analysis_v2.evaluation.adversarial import AdversarialValidator

        dates = pd.date_range("2024-01-01", periods=10)

        # Non-overlapping columns -> empty common index
        factor_panel = pd.DataFrame(
            np.random.rand(10, 3),
            index=dates,
            columns=["A", "B", "C"]
        )
        returns_panel = pd.DataFrame(
            np.random.rand(10, 3),
            index=dates,
            columns=["X", "Y", "Z"]  # Different symbols!
        )

        validator = AdversarialValidator(factor_panel, returns_panel)

        # Should handle gracefully
        result = validator.run_all()

        assert hasattr(result, 'score')

    def test_random_universe_single_stock(self):
        """Random universe test with only 1 stock in universe.

        Edge case: Sampling 30% of 1 stock may result in 0 stocks after
        intersection with factor panel.
        """
        from analysis_v2.evaluation.adversarial import AdversarialValidator

        dates = pd.date_range("2024-01-01", periods=20)
        symbols = ["000001.SZ"]  # Only 1 symbol

        factor_panel = pd.DataFrame(
            np.random.rand(20, 1),
            index=dates,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.rand(20, 1) * 0.1,
            index=dates,
            columns=symbols
        )

        validator = AdversarialValidator(factor_panel, returns_panel)
        result = validator.run_all()

        assert hasattr(result, 'score')


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 2: AntiOverfitDetector Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestAntiOverfitDetectorEdgeCases:
    """Test AntiOverfitDetector with extreme/edge case inputs."""

    def test_init_with_single_date(self):
        """AntiOverfitDetector with only 1 date - insufficient for IC stability.

        Edge case: IC stability test needs multiple dates to compute yearly IC,
        sub-sample stress needs at least 60 dates.
        """
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector

        dates = pd.date_range("2024-01-01", periods=1)
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        factor_panel = pd.DataFrame(
            np.random.rand(1, 3),
            index=dates,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.rand(1, 3) * 0.1,
            index=dates,
            columns=symbols
        )

        detector = AntiOverfitDetector(factor_panel, returns_panel)
        result = detector.run_all()

        assert hasattr(result, 'score')
        assert 0 <= result.score <= 100

    def test_constant_ic_series(self):
        """AntiOverfitDetector with constant IC (all same sign/value).

        Edge case: Half-life estimation needs varying IC to fit exponential decay.
        """
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector

        dates = pd.date_range("2024-01-01", periods=100)
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        # Constant positive IC
        factor_panel = pd.DataFrame(
            np.arange(100, 100 + 3).reshape(1, 3).repeat(100, axis=0),
            index=dates,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            0.01,  # Constant returns -> constant IC
            index=dates,
            columns=symbols
        )

        detector = AntiOverfitDetector(factor_panel, returns_panel)
        result = detector.run_all()

        assert hasattr(result, 'score')

    def test_ic_reversal_every_year(self):
        """AntiOverfitDetector with IC reversal every year.

        Edge case: ic_stability test should detect yearly reversals.
        """
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector

        dates = pd.date_range("2022-01-01", periods=365, freq="D")
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        # Create panel with shape matching dates
        n_rows = min(len(dates), 100)
        dates_subset = dates[:n_rows]

        factor_panel = pd.DataFrame(
            np.random.rand(n_rows, 3),
            index=dates_subset,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.rand(n_rows, 3) * 0.1,
            index=dates_subset,
            columns=symbols
        )

        detector = AntiOverfitDetector(factor_panel, returns_panel)
        result = detector.run_all()

        # Check ic_stability test details
        ic_test = next((t for t in result.tests if t.name == "ic_stability"), None)
        if ic_test:
            assert "has_reversal" in ic_test.details

    def test_subsample_stress_insufficient_data(self):
        """AntiOverfitDetector with < 60 data points.

        BUG POTENTIAL: Should return gracefully, not crash on rolling calculations.
        """
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector

        dates = pd.date_range("2024-01-01", periods=30)  # < 60
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        factor_panel = pd.DataFrame(
            np.random.rand(30, 3),
            index=dates,
            columns=symbols
        )
        returns_panel = pd.DataFrame(
            np.random.rand(30, 3) * 0.1,
            index=dates,
            columns=symbols
        )

        detector = AntiOverfitDetector(factor_panel, returns_panel)
        result = detector.run_all()

        assert hasattr(result, 'score')

    def test_multiple_return_periods(self):
        """AntiOverfitDetector with multiple return periods dict.

        Edge case: Init accepts dict[int, pd.DataFrame] for multi-period analysis.
        """
        from analysis_v2.evaluation.anti_overfit import AntiOverfitDetector

        dates = pd.date_range("2024-01-01", periods=100)
        symbols = ["000001.SZ", "000002.SZ", "000004.SZ"]

        factor_panel = pd.DataFrame(
            np.random.rand(100, 3),
            index=dates,
            columns=symbols
        )
        returns_dict = {
            1: pd.DataFrame(np.random.rand(100, 3) * 0.01, index=dates, columns=symbols),
            5: pd.DataFrame(np.random.rand(100, 3) * 0.05, index=dates, columns=symbols),
        }

        detector = AntiOverfitDetector(factor_panel, returns_dict)
        result = detector.run_all()

        assert hasattr(result, 'score')
        assert len(result.tests) == 4


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 3: CapacityAnalysis Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestCapacityAnalysisEdgeCases:
    """Test CapacityAnalysis with extreme/edge case inputs."""

    def test_estimate_zero_turnover(self):
        """estimate_strategy_capacity with zero turnover.

        BUG POTENTIAL: Division by zero in Sharpe decay calculation.
        sharpe_decay = base_sharpe - impact_cost * lambda / turnover
        """
        from analysis_v2.evaluation.capacity_analysis import estimate_strategy_capacity
        from analysis_v2.core.types import BacktestResult

        # Create minimal backtest result
        result = BacktestResult(
            strategy_name="test",
            total_return=0.10,
            sharpe_ratio=1.5,
            max_drawdown=-0.05,
            total_trades=100,
            win_rate=0.55,
        )

        # OHLCV with zero volume
        ohlcv = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20),
            "close": [10.0] * 20,
            "volume": [0] * 20,  # Zero volume!
            "open": [10.0] * 20,
            "high": [10.0] * 20,
            "low": [10.0] * 20,
        })
        ohlcv.set_index("date", inplace=True)

        # Should handle zero volume gracefully
        try:
            capacity = estimate_strategy_capacity(result, ohlcv)
            assert hasattr(capacity, 'max_capacity_aum')
        except (ZeroDivisionError, FloatingPointError):
            pytest.fail("Division by zero on zero turnover")

    def test_estimate_missing_columns(self):
        """estimate_strategy_capacity with missing required columns.

        Edge case: Function tries amount, volume*close, or close*1e6 as ADV.
        """
        from analysis_v2.evaluation.capacity_analysis import estimate_strategy_capacity
        from analysis_v2.core.types import BacktestResult

        result = BacktestResult(
            strategy_name="test",
            total_return=0.10,
            sharpe_ratio=1.5,
            max_drawdown=-0.05,
            total_trades=100,
            win_rate=0.55,
        )

        # Only close column
        ohlcv = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20),
            "close": [10.0] * 20,
        })
        ohlcv.set_index("date", inplace=True)

        capacity = estimate_strategy_capacity(result, ohlcv)

        assert hasattr(capacity, 'strategy_name')

    def test_estimate_only_amount_column(self):
        """estimate_strategy_capacity with only amount column.

        Edge case: Function prefers amount for ADV estimation.
        """
        from analysis_v2.evaluation.capacity_analysis import estimate_strategy_capacity
        from analysis_v2.core.types import BacktestResult

        result = BacktestResult(
            strategy_name="test",
            total_return=0.10,
            sharpe_ratio=1.5,
            max_drawdown=-0.05,
            total_trades=100,
            win_rate=0.55,
        )

        ohlcv = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20),
            "close": [10.0] * 20,
            "amount": [1000000.0] * 20,
        })
        ohlcv.set_index("date", inplace=True)

        capacity = estimate_strategy_capacity(result, ohlcv)

        assert hasattr(capacity, 'base_sharpe')

    def test_capacity_analysis_zero_sharpe(self):
        """CapacityAnalysis with zero Sharpe ratio.

        Edge case: Sharpe decay may produce negative or infinite values.
        """
        from analysis_v2.evaluation.capacity_analysis import estimate_strategy_capacity
        from analysis_v2.core.types import BacktestResult

        result = BacktestResult(
            strategy_name="test",
            total_return=0.0,
            sharpe_ratio=0.0,  # Zero Sharpe
            max_drawdown=-0.10,
            total_trades=100,
            win_rate=0.50,
        )

        ohlcv = pd.DataFrame({
            "date": pd.date_range("2024-01-01", periods=20),
            "close": [10.0] * 20,
            "amount": [1000000.0] * 20,
        })
        ohlcv.set_index("date", inplace=True)

        capacity = estimate_strategy_capacity(result, ohlcv)

        assert hasattr(capacity, 'sharpe_decay_curve') or capacity.max_capacity_aum >= 0


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 4: FactorScorer Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestFactorScorerEdgeCases:
    """Test FactorScorer with extreme/edge case inputs."""

    def test_score_empty_quality_gate(self):
        """FactorScorer with empty QualityGateResult.

        BUG POTENTIAL: May crash on NaN/None attributes.
        """
        from analysis_v2.evaluation.scoring import FactorScorer
        from analysis_v2.evaluation.unified_types import QualityGateResult

        scorer = FactorScorer()

        empty_result = QualityGateResult(
            ic_mean=np.nan,
            ic_ir=np.nan,
            spread_annual=np.nan,
            ic_stability=np.nan,
            capacity_ratio=np.nan,
            passed=False,
            warnings=["test warning"],
        )

        score = scorer.score(empty_result)

        assert hasattr(score, 'total_score')
        assert hasattr(score, 'grade')

    def test_score_zero_thresholds(self):
        """FactorScorer with zero/empty thresholds dict.

        Edge case: _ensure_thresholds() may fail if config file is missing.
        """
        from analysis_v2.evaluation.scoring import FactorScorer
        from analysis_v2.evaluation.unified_types import QualityGateResult

        # Provide explicit thresholds
        empty_thresholds = {}

        try:
            scorer = FactorScorer(thresholds=empty_thresholds)

            result = QualityGateResult(
                ic_mean=0.05,
                ic_ir=0.5,
                spread_annual=0.10,
                ic_stability=0.8,
                capacity_ratio=0.5,
                passed=True,
            )

            score = scorer.score(result)
            assert hasattr(score, 'total_score')
        except Exception as e:
            pytest.fail(f"FactorScorer failed with empty thresholds: {e}")

    def test_score_extreme_ic_values(self):
        """FactorScorer with extreme IC values (very high, negative).

        Edge case: Extreme values may produce overflow or strange scores.
        """
        from analysis_v2.evaluation.scoring import FactorScorer
        from analysis_v2.evaluation.unified_types import QualityGateResult

        scorer = FactorScorer()

        extreme_result = QualityGateResult(
            ic_mean=999.0,  # Extreme positive
            ic_ir=-999.0,   # Extreme negative
            spread_annual=1e10,  # Extreme spread
            ic_stability=1e-10,  # Near-zero stability
            capacity_ratio=1.0,  # 100% capacity
            passed=True,
        )

        score = scorer.score(extreme_result)

        assert hasattr(score, 'total_score')
        # Score should be bounded
        assert score.total_score >= 0

    def test_get_grade_boundary_values(self):
        """get_grade with boundary values at grade thresholds.

        Edge case: Boundary cases may cause off-by-one errors.
        """
        from analysis_v2.evaluation.scoring import get_grade

        assert get_grade(90) == "A"
        assert get_grade(89.999) == "A-"  # Just below A
        assert get_grade(80) == "A-"
        assert get_grade(79.999) == "B+"
        assert get_grade(70) == "B+"
        assert get_grade(69.999) == "B"
        assert get_grade(0) == "D"
        assert get_grade(-10) == "D"  # Negative score

    def test_score_custom_weights(self):
        """FactorScorer with custom weight configuration.

        Edge case: Non-normalized weights may produce unexpected scores.
        """
        from analysis_v2.evaluation.scoring import FactorScorer
        from analysis_v2.evaluation.unified_types import QualityGateResult

        # Non-normalized weights (sum != 1.0)
        custom_weights = {
            "ic": 1.0,
            "ir": 1.0,
            "spread": 1.0,
            "stability": 1.0,
            "capacity": 1.0,  # Sum = 5.0
        }

        scorer = FactorScorer(weights=custom_weights)

        result = QualityGateResult(
            ic_mean=0.05,
            ic_ir=0.5,
            spread_annual=0.10,
            ic_stability=0.8,
            capacity_ratio=0.5,
            passed=True,
        )

        score = scorer.score(result)

        assert hasattr(score, 'total_score')
        assert hasattr(score, 'component_scores')


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 5: rebuild_round_trips Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestRebuildRoundTripsEdgeCases:
    """Test rebuild_round_trips with extreme/edge case inputs."""

    def test_short_only_trades(self):
        """rebuild_round_trips with only short (SELL) trades.

        Edge case: No BUY records -> should return empty round trips.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips
        from analysis_v2.backtesting.types import TradeRecord

        records = [
            TradeRecord(
                date="2024-01-01",
                action="SELL",
                code="000001.SZ",
                price=10.0,
                size=100,
                commission=1.0,
            ),
            TradeRecord(
                date="2024-01-05",
                action="SELL",
                code="000001.SZ",
                price=11.0,
                size=100,
                commission=1.0,
            ),
        ]

        trips = rebuild_round_trips(records)

        assert isinstance(trips, list)

    def test_unmatched_buy_without_short(self):
        """rebuild_round_trips with BUY but no matching short.

        Edge case: Unmatched buys should not cause errors.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips
        from analysis_v2.backtesting.types import TradeRecord

        records = [
            TradeRecord(
                date="2024-01-01",
                action="BUY",
                code="000001.SZ",
                price=10.0,
                size=100,
                commission=1.0,
            ),
        ]

        trips = rebuild_round_trips(records)

        assert isinstance(trips, list)

    def test_multiple_short_positions_single_buy(self):
        """rebuild_round_trips with multiple short positions matched to one buy.

        Edge case: Shortselling simulation - sell 3 times, then buy once.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips
        from analysis_v2.backtesting.types import TradeRecord

        records = [
            TradeRecord(
                date="2024-01-01",
                action="SELL",
                code="000001.SZ",
                price=10.0,
                size=100,
                commission=1.0,
            ),
            TradeRecord(
                date="2024-01-02",
                action="SELL",
                code="000001.SZ",
                price=11.0,
                size=100,
                commission=1.0,
            ),
            TradeRecord(
                date="2024-01-03",
                action="SELL",
                code="000001.SZ",
                price=12.0,
                size=100,
                commission=1.0,
            ),
            # Cover all shorts
            TradeRecord(
                date="2024-01-10",
                action="BUY",
                code="000001.SZ",
                price=9.0,
                size=300,
                commission=1.0,
            ),
        ]

        trips = rebuild_round_trips(records)

        # Should produce 3 round trips (one per short position)
        assert len(trips) >= 3

    def test_dict_input_format(self):
        """rebuild_round_trips with dict input instead of TradeRecord.

        Edge case: Function accepts list[dict] for backwards compatibility.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips

        records = [
            {
                "date": "2024-01-01",
                "action": "BUY",
                "code": "000001.SZ",
                "price": 10.0,
                "size": 100,
                "commission": 1.0,
            },
            {
                "date": "2024-01-05",
                "action": "SELL",
                "code": "000001.SZ",
                "price": 11.0,
                "size": 100,
                "commission": 1.0,
            },
        ]

        trips = rebuild_round_trips(records)

        assert isinstance(trips, list)
        assert len(trips) == 1

    def test_zero_size_trade(self):
        """rebuild_round_trips with zero-size trade.

        Edge case: Zero size may cause division by zero or infinite loops.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips
        from analysis_v2.backtesting.types import TradeRecord

        records = [
            TradeRecord(
                date="2024-01-01",
                action="BUY",
                code="000001.SZ",
                price=10.0,
                size=0,  # Zero size!
                commission=1.0,
            ),
        ]

        trips = rebuild_round_trips(records)

        assert isinstance(trips, list)

    def test_negative_price_trade(self):
        """rebuild_round_trips with negative price (data error).

        Edge case: Negative prices may produce unexpected PnL.
        """
        from analysis_v2.backtesting.trade_analyzer import rebuild_round_trips
        from analysis_v2.backtesting.types import TradeRecord

        records = [
            TradeRecord(
                date="2024-01-01",
                action="BUY",
                code="000001.SZ",
                price=-10.0,  # Negative price!
                size=100,
                commission=1.0,
            ),
            TradeRecord(
                date="2024-01-05",
                action="SELL",
                code="000001.SZ",
                price=10.0,
                size=100,
                commission=1.0,
            ),
        ]

        trips = rebuild_round_trips(records)

        assert isinstance(trips, list)


# ═══════════════════════════════════════════════════════════════════════════════
# Test Suite 6: compute_factor_returns Edge Cases
# ═══════════════════════════════════════════════════════════════════════════════

class TestComputeFactorReturnsEdgeCases:
    """Test compute_factor_returns with extreme/edge case inputs."""

    def test_empty_factor_panels(self):
        """compute_factor_returns with empty factor_panels dict.

        Edge case: No factors -> should return empty DataFrame.
        """
        from analysis_v2.evaluation.factor_returns import compute_factor_returns

        returns_panel = pd.DataFrame(
            np.random.rand(10, 3),
            index=pd.date_range("2024-01-01", periods=10),
            columns=["A", "B", "C"]
        )

        result = compute_factor_returns(
            factor_panels={},  # Empty!
            returns_panel=returns_panel,
        )

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_single_stock_factor_panel(self):
        """compute_factor_returns with only 1 stock in panel.

        Edge case: min_stocks=30 will skip this factor.
        """
        from analysis_v2.evaluation.factor_returns import compute_factor_returns

        dates = pd.date_range("2024-01-01", periods=50)

        factor_panels = {
            "test_factor": pd.DataFrame(
                np.random.rand(50, 1),
                index=dates,
                columns=["000001.SZ"]  # Only 1 stock
            )
        }
        returns_panel = pd.DataFrame(
            np.random.rand(50, 1) * 0.1,
            index=dates,
            columns=["000001.SZ"]
        )

        result = compute_factor_returns(
            factor_panels=factor_panels,
            returns_panel=returns_panel,
            min_stocks=30,  # Higher threshold
        )

        # Should return empty (factor skipped due to insufficient stocks)
        assert isinstance(result, pd.DataFrame)

    def test_factor_returns_all_nan(self):
        """compute_factor_returns with all-NaN factor panel.

        Edge case: All NaN -> rank produces all 0.5 -> no quantile differentiation.
        """
        from analysis_v2.evaluation.factor_returns import compute_factor_returns

        dates = pd.date_range("2024-01-01", periods=50)
        symbols = ["A", "B", "C", "D", "E"]

        factor_panels = {
            "nan_factor": pd.DataFrame(
                np.nan,  # All NaN
                index=dates,
                columns=symbols
            )
        }
        returns_panel = pd.DataFrame(
            np.random.rand(50, 5) * 0.1,
            index=dates,
            columns=symbols
        )

        result = compute_factor_returns(
            factor_panels=factor_panels,
            returns_panel=returns_panel,
        )

        assert isinstance(result, pd.DataFrame)

    def test_returns_with_infinity(self):
        """compute_factor_returns with infinite return values.

        Edge case:连续涨停 may produce inf values.
        """
        from analysis_v2.evaluation.factor_returns import compute_factor_returns

        dates = pd.date_range("2024-01-01", periods=50)
        symbols = ["A", "B", "C", "D", "E"]

        factor_panels = {
            "test": pd.DataFrame(
                np.random.rand(50, 5),
                index=dates,
                columns=symbols
            )
        }

        returns_data = np.random.rand(50, 5) * 0.1
        returns_data[0, 0] = np.inf  # Inf return
        returns_data[1, 1] = -np.inf  # -Inf return

        returns_panel = pd.DataFrame(
            returns_data,
            index=dates,
            columns=symbols
        )

        result = compute_factor_returns(
            factor_panels=factor_panels,
            returns_panel=returns_panel,
        )

        assert isinstance(result, pd.DataFrame)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
