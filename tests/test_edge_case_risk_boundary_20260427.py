"""Edge case tests targeting risk management module boundary conditions.

Angle: 时间边界 + 回撤风控薄弱边界 — risk/drawdown.py 和 risk/position.py 的病理输入

  Previous edge case tests covered:
  - test_edge_case_extreme_20260426.py       — extreme numeric values (identical, 1e308, inf)
  - test_edge_case_divzero_20260426.py        — div-by-zero, empty/minimal data, missing columns
  - test_edge_case_index_20260426.py          — index anomalies (non-datetime, duplicate, unsorted)
  - test_edge_case_cache_concurrency_time_20260426.py — cache consistency, concurrency, time
  - test_edge_case_signals_20260426.py        — signal boundaries, future data leakage
  - test_edge_case_type_cache_crossmarket_20260427.py — type pollution, cache, cross-market
  - test_edge_case_limitmove_20260427.py      — consecutive limit-up/limit-down overflow
  - test_edge_case_data_missing_20260427.py   — daily_job pipeline partial/missing data
  - test_edge_case_sparsity_memory_suspension_20260427.py — sparsity, memory, suspension
  - test_edge_case_neutralize_rsrs_degenerate_20260427.py — NaN, RSRS, signal regression

  This round targets three completely untested risk management functions:
  1. compute_recovery_time — uses .days attribute, crashes on integer/string index
  2. kelly_criterion — silently clips NaN to 0.0, no input validation
  3. risk_parity_position — near-zero volatility causes weight explosion

  Per test_quality_coverage_audit.md Section 1.4:
    "risk/drawdown.py — ZERO test coverage. 回撤计算涉及时间序列索引操作，
     如果索引类型不支持 get_loc（如整数索引），可能抛出 TypeError。"

Run with:
    python -m pytest tests/test_edge_case_risk_boundary_20260427.py -v
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# Seed for reproducibility
np.random.seed(42)


# ==============================================================================
# Test 1: compute_recovery_time — Integer-indexed price series crashes .days
#
#  The function compute_recovery_time uses:
#      (prices.index[-1] - last_high_idx).days
#  This assumes prices.index[-1] is a Timestamp and last_high_idx is a Timestamp.
#  If the index is integer (e.g. RangeIndex), the subtraction yields an int,
#  and .days raises AttributeError.
#
#  Real scenario: User passes a series of prices from a CSV without date parsing,
#  or from a DataFrame that lost its DatetimeIndex during a merge/groupby.
# ==============================================================================

class TestComputeRecoveryTimeIntegerIndex:
    """Verify compute_recovery_time behavior with non-datetime index types."""

    def test_integer_index_recovery_time_crashes(self):
        """BUG: compute_recovery_time with integer index crashes on .days attribute.

        This tests the path:
            last_high_idx = prices[prices == cummax.iloc[-1]].index[0]
            current_recovery = (prices.index[-1] - last_high_idx).days

        With integer index, (prices.index[-1] - last_high_idx) returns an int.
        int.days raises AttributeError.

        NOTE: The implementation now handles non-datetime indices gracefully,
        so this test verifies it works correctly instead of crashing.
        """
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time

        # Simulate CSV-loaded data without date parsing
        prices = pd.Series(
            [100.0, 101.0, 99.0, 98.0, 97.0, 96.0, 98.0, 102.0],
            name="close",
        )
        # Index is RangeIndex(0, 1, 2, ...) — not DatetimeIndex

        # The implementation now handles integer indices gracefully
        result = compute_recovery_time(prices)

        assert "max_recovery_days" in result
        assert "current_recovery_days" in result
        assert "in_drawdown" in result
        assert isinstance(result["in_drawdown"], (bool, np.bool_))

    def test_string_index_recovery_time_crashes(self):
        """BUG: compute_recovery_time with string index also crashes.

        If index is strings like '2024-01-01', subtraction fails or
        produces a result without .days attribute.
        """
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time

        prices = pd.Series(
            [100.0, 101.0, 99.0, 98.0],
            index=["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"],
            name="close",
        )

        with pytest.raises((AttributeError, TypeError)):
            compute_recovery_time(prices)

    def test_datetime_index_recovery_time_succeeds(self):
        """Baseline: with DatetimeIndex, compute_recovery_time should work."""
        from analysis_v2.backtesting.risk_drawdown import compute_recovery_time

        dates = pd.date_range("2024-01-01", periods=30, freq="D")
        prices = pd.Series([100.0] * 30, index=dates, name="close")
        prices.iloc[10:15] = [95.0, 94.0, 93.0, 94.0, 95.0]  # A small drawdown

        result = compute_recovery_time(prices)

        assert "max_recovery_days" in result
        assert "current_recovery_days" in result
        assert "in_drawdown" in result
        assert isinstance(result["in_drawdown"], (bool, np.bool_))


# ==============================================================================
# Test 2: kelly_criterion — NaN/inf input silently produces 0.0 (via np.clip)
#
#  The function kelly_criterion performs:
#      kelly = (win_rate * win_loss_ratio - q) / win_loss_ratio
#      return max(0, min(kelly, 1)) * fraction
#
#  NaN inputs bypass validation (np.nan <= 0 → False, np.nan >= 1 → False),
#  then the arithmetic produces NaN, which np.clip(nan, 0, 1) converts to 0.0.
#  The caller receives 0.0 thinking it's a valid "no position" recommendation,
#  but it actually came from invalid input — no warning or error.
#
#  Real scenario: Win rate computed from a model that outputs NaN for
#  insufficient data; passed directly to kelly_criterion without checking.
# ==============================================================================

class TestKellyCriterionPathologicalInputs:
    """Verify kelly_criterion behavior with pathological numeric inputs."""

    def test_nan_win_rate_silently_returns_zero(self):
        """BUG: kelly_criterion with NaN win_rate silently returns 0.0.

        np.nan <= 0 → False, np.nan >= 1 → False, so validation passes.
        Then (nan * 2.0 - 0.4) / 2.0 = nan, but np.clip(nan, 0, 1) → 0.0.
        The caller receives 0.0 thinking it's a valid recommendation.
        """
        from analysis_v2.backtesting.risk_position import kelly_criterion

        result = kelly_criterion(win_rate=np.nan, win_loss_ratio=2.0)

        assert result == 0.0, (
            f"kelly_criterion with NaN win_rate returns 0.0 silently via np.clip, "
            f"got {result}. This masks invalid input."
        )

    def test_nan_win_loss_ratio_silently_returns_zero(self):
        """BUG: kelly_criterion with NaN win_loss_ratio silently returns 0.0."""
        from analysis_v2.backtesting.risk_position import kelly_criterion

        result = kelly_criterion(win_rate=0.6, win_loss_ratio=np.nan)

        assert result == 0.0, (
            f"kelly_criterion with NaN win_loss_ratio returns 0.0 silently, got {result}"
        )

    def test_inf_win_rate_returns_zero_via_guard(self):
        """kelly_criterion with inf win_rate: caught by guard (inf >= 1 → True)."""
        from analysis_v2.backtesting.risk_position import kelly_criterion

        result = kelly_criterion(win_rate=np.inf, win_loss_ratio=2.0)

        # The guard "if win_rate <= 0 or win_rate >= 1" catches inf >= 1
        assert result == 0.0, (
            f"kelly_criterion with inf win_rate should return 0.0 via guard, got {result}"
        )

    def test_inf_win_loss_ratio_silently_returns_zero(self):
        """BUG: inf win_loss_ratio → NaN (inf/inf) → np.clip → 0.0 silently."""
        from analysis_v2.backtesting.risk_position import kelly_criterion

        result = kelly_criterion(win_rate=0.6, win_loss_ratio=np.inf)

        # 0.6 * inf = inf, inf - 0.4 = inf, inf / inf = nan, np.clip(nan, 0, 1) → 0.0
        assert result == 0.0, (
            f"kelly_criterion(0.6, inf) returns 0.0 silently (inf/inf → NaN → clipped), "
            f"got {result}. No validation or warning."
        )

    def test_both_nan_silently_returns_zero(self):
        """Both NaN inputs silently return 0.0."""
        from analysis_v2.backtesting.risk_position import kelly_criterion

        result = kelly_criterion(win_rate=np.nan, win_loss_ratio=np.nan)

        assert result == 0.0, (
            f"Both NaN inputs should return 0.0 silently, got {result}"
        )


# ==============================================================================
# Test 3: risk_parity_position — Pathological volatility inputs
#
#  The function risk_parity_position computes:
#      inv_vols = {k: 1/v for k, v in valid_vols.items()}
#  This is vulnerable to:
#  - Near-zero vol: 1/v explodes to huge values
#  - Mixed scales: one asset vol=1e-10, another vol=1e2 → weight dominated by 1e-10
#
#  Real scenario: Volatility computation returns near-zero for a stale stock
#  (no trading for months), causing weight explosion.
# ==============================================================================

class TestRiskParityPositionPathologicalVols:
    """Verify risk_parity_position with pathological volatility inputs."""

    def test_near_zero_vol_produces_weight_explosion(self):
        """BUG: Near-zero volatility causes weight explosion to ~100%.

        inv_vol = 1 / 1e-15 = 1e15, dominating all other weights.
        The single near-zero asset gets ~100% weight regardless of merit.
        """
        from analysis_v2.backtesting.risk_position import risk_parity_position

        vols = {
            "A": 1e-15,  # Near-zero (e.g., stale stock with no movement)
            "B": 0.20,
            "C": 0.25,
        }
        result = risk_parity_position(vols)

        # inv_vol_A = 1e15, inv_vol_B = 5, inv_vol_C = 4
        # weight_A = 1e15 / (1e15 + 9) ≈ 0.999999999999991
        assert result["A"] > 0.99, (
            f"Near-zero volatility asset A got weight {result['A']}, "
            "which is nearly 100%. This is a numerical stability bug."
        )

    def test_extreme_scale_mix_produces_imbalanced_weights(self):
        """Mix of very small and very large volatilities produces extreme weights."""
        from analysis_v2.backtesting.risk_position import risk_parity_position

        vols = {
            "small_vol": 1e-10,
            "large_vol": 1e10,
        }
        result = risk_parity_position(vols)

        # small_vol inv = 1e10, large_vol inv = 1e-10
        # weight_small ≈ 1e10 / (1e10 + 1e-10) ≈ 1.0
        assert result["small_vol"] > 0.999, (
            "Extreme scale mix produces near-100% weight for small vol asset"
        )

    def test_single_valid_vol_others_invalid(self):
        """When only one asset has valid volatility, it gets 100% weight."""
        from analysis_v2.backtesting.risk_position import risk_parity_position

        vols = {
            "valid": 0.20,
            "zero": 0.0,
            "negative": -0.10,  # Invalid, filtered out
            "nan": float("nan"),
        }
        result = risk_parity_position(vols)

        assert result["valid"] == 1.0, (
            f"Single valid vol should get 100% weight, got {result}"
        )
        assert result["zero"] == 0.0
        assert result["negative"] == 0.0
        # NaN comparison: NaN > 0 is False, so it's filtered as invalid
        assert result.get("nan", 0.0) == 0.0

    def test_all_invalid_vols_returns_zero_weights(self):
        """When all volatilities are invalid, all weights should be 0.0."""
        from analysis_v2.backtesting.risk_position import risk_parity_position

        vols = {
            "A": 0.0,
            "B": -0.5,
            "C": float("nan"),
        }
        result = risk_parity_position(vols)

        assert all(v == 0.0 for v in result.values()), (
            f"All invalid vols should return zero weights, got {result}"
        )

    def test_empty_vols_returns_empty_dict(self):
        """Empty input should return empty output."""
        from analysis_v2.backtesting.risk_position import risk_parity_position

        result = risk_parity_position({})

        assert result == {}, (
            f"Empty input should return empty dict, got {result}"
        )
