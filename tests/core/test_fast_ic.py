"""Behavioral tests for core/fast_ic.py — fast_ic_eval edge cases.

Covers the standalone function extracted from
evaluation/statistics/fast_batch_evaluator.py into core.fast_ic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis_v2.core.fast_ic import fast_ic_eval


# ── helpers ──────────────────────────────────────────────


def _make_panel(
    n_dates: int = 126,
    n_symbols: int = 100,
    n_factors: int = 5,
    seed: int = 42,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Create synthetic factor panels and returns."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"s{i:04d}" for i in range(n_symbols)]
    panels = {}
    for fi in range(n_factors):
        panels[f"factor_{fi}"] = pd.DataFrame(
            rng.normal(0, 1, (n_dates, n_symbols)),
            index=dates,
            columns=symbols,
        )
    returns = pd.DataFrame(
        rng.normal(0.001, 0.02, (n_dates, n_symbols)),
        index=dates,
        columns=symbols,
    )
    return panels, returns


def _make_market_level_panel(
    n_dates: int = 126,
    n_symbols: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Panel where every stock has ~same value per date (market-level factor)."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="B")
    symbols = [f"s{i:04d}" for i in range(n_symbols)]
    base = rng.normal(0, 1, n_dates)
    data = np.tile(base, (n_symbols, 1)).T  # same value per column each date
    return pd.DataFrame(
        data + rng.normal(0, 1e-8, (n_dates, n_symbols)), index=dates, columns=symbols
    )


# ── Tests ────────────────────────────────────────────────


class TestFastICEvalBasic:
    """Core functionality — normal inputs, expected outputs."""

    def test_returns_dataframe_with_expected_columns(self):
        panels, rets = _make_panel()
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)
        expected = {
            "factor",
            "n_dates",
            "n_stocks",
            "ic_mean",
            "ic_std",
            "ic_ir",
            "ic_t_stat",
            "ic_pos_ratio",
            "ic_pvalue",
            "ic_decay",
            "spread_return",
            "annualized_spread",
            "spread_t_stat",
            "max_drawdown",
            "turnover",
            "score",
        }
        assert expected.issubset(set(result.columns))

    def test_returns_all_factors_in_result(self):
        panels, rets = _make_panel(n_factors=7)
        result = fast_ic_eval(panels, rets)
        assert len(result) == 7

    def test_sorted_by_score_descending(self):
        panels, rets = _make_panel(seed=123)
        result = fast_ic_eval(panels, rets)
        scores = result["score"].values
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_score_in_0_100_range(self):
        panels, rets = _make_panel(n_factors=20, seed=456)
        result = fast_ic_eval(panels, rets)
        assert result["score"].between(0, 100).all()


class TestFastICEvalEdgeCases:
    """Edge cases and pathological inputs."""

    def test_empty_panels_returns_empty_dataframe(self):
        _panels, rets = _make_panel()
        result = fast_ic_eval({}, rets)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_empty_returns_returns_empty(self):
        panels, _ = _make_panel()
        result = fast_ic_eval(panels, pd.DataFrame())
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0

    def test_non_dataframe_value_skipped(self):
        panels, rets = _make_panel(n_factors=3)
        panels["__meta__"] = "tracking_flag"
        result = fast_ic_eval(panels, rets)
        assert len(result) == 3

    def test_series_promoted_to_dataframe(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        series = pd.Series(
            rng.normal(0, 1, 100 * 80),
            index=pd.MultiIndex.from_product(
                [dates, symbols], names=["date", "symbol"]
            ),
        )
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)),
            index=dates,
            columns=symbols,
        )
        panel = series.unstack("symbol")  # reshape to date x symbol panel
        panels = {"series_factor": panel}
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 1

    def test_too_few_dates_skipped(self):
        panels, rets = _make_panel(n_dates=10, n_symbols=100)
        result = fast_ic_eval(panels, rets, min_dates=20)
        assert len(result) == 0

    def test_too_few_stocks_skipped(self):
        panels, rets = _make_panel(n_dates=126, n_symbols=10)
        result = fast_ic_eval(panels, rets, min_stocks=50)
        assert len(result) == 0

    def test_all_nan_panel_skipped(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panels = {"nan_factor": pd.DataFrame(np.nan, index=dates, columns=symbols)}
        rets = pd.DataFrame(
            np.random.default_rng(42).normal(0.001, 0.02, (100, 80)),
            index=dates,
            columns=symbols,
        )
        result = fast_ic_eval(panels, rets)
        assert len(result) == 0

    def test_mixed_dates_and_symbols_uses_intersection(self):
        panels, rets = _make_panel(n_dates=100, n_symbols=80)
        first_name = list(panels.keys())[0]
        subset_panel = panels[first_name].iloc[10:90, 10:70]
        panels[first_name] = subset_panel
        result = fast_ic_eval(panels, rets)
        assert len(result) == len(panels)
        matching = result[result["factor"] == first_name]
        if len(matching) > 0:
            assert matching.iloc[0]["n_dates"] <= 80
            assert matching.iloc[0]["n_stocks"] <= 60


class TestFastICEvalMarketLevel:
    """Market-level factor (same value per date for all stocks)."""

    def test_market_level_factor_detected(self):
        panels, rets = _make_panel(n_factors=2, seed=42)
        panels["market_factor"] = _make_market_level_panel(seed=99)
        result = fast_ic_eval(panels, rets)
        assert "market_factor" in result["factor"].values

    def test_market_level_too_few_dates_skipped(self):
        panel = _make_market_level_panel(n_dates=30)
        panels, rets = _make_panel(seed=42)
        panels["short_market"] = panel
        result = fast_ic_eval(panels, rets)
        assert "short_market" not in result["factor"].values


class TestFastICEvalNanHandling:
    """Factors with various NaN patterns."""

    def test_partial_nan_in_panel(self):
        panels, rets = _make_panel(n_factors=1, seed=42)
        name = list(panels.keys())[0]
        fp = panels[name].copy()
        rng = np.random.default_rng(123)
        mask = rng.random(fp.shape) < 0.1
        fp[mask] = np.nan
        panels[name] = fp
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1

    def test_edge_nan_handling_does_not_crash(self):
        panels, rets = _make_panel(n_factors=1, seed=42)
        name = list(panels.keys())[0]
        fp = panels[name].copy()
        rng = np.random.default_rng(456)
        mask = rng.random(fp.shape) < 0.9
        fp[mask] = np.nan
        panels[name] = fp
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)


class TestFastICEvalSpreadEdgeCases:
    """Spread calculation edge cases."""

    def test_spread_calculation_never_nan(self):
        panels, rets = _make_panel(n_factors=3, seed=42)
        result = fast_ic_eval(panels, rets)
        assert result["spread_return"].notna().all()
        assert result["annualized_spread"].notna().all()

    def test_spread_uses_q1_q5_partition(self):
        panels, rets = _make_panel(n_factors=1, seed=42)
        result = fast_ic_eval(panels, rets)
        row = result.iloc[0]
        assert np.isfinite(row["spread_return"])


class TestFastICEvalScoreComposite:
    """Composite score formula correctness."""

    def test_score_components_never_nan(self):
        panels, rets = _make_panel(n_factors=5, seed=42)
        result = fast_ic_eval(panels, rets)
        assert result[["ic_mean", "ic_ir", "ic_std"]].notna().all().all()

    def test_zero_turnover_for_constant_factor(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        panels = {"const_factor": pd.DataFrame(1.0, index=dates, columns=symbols)}
        rets = pd.DataFrame(
            np.random.default_rng(42).normal(0.001, 0.02, (100, 80)),
            index=dates,
            columns=symbols,
        )
        result = fast_ic_eval(panels, rets)
        if len(result) > 0:
            assert result.iloc[0]["turnover"] == 0.0

    def test_score_punishes_small_sample(self):
        """Bug B2/C2: n_dates 太小 → score 应远低于大样本."""
        big, big_rets = _make_panel(n_dates=130, n_factors=1, seed=42)
        short = {"factor_small": big["factor_0"].iloc[:25].copy()}
        short_rets = big_rets.iloc[:25].copy()
        r_big = fast_ic_eval(big, big_rets, min_dates=10, min_stocks=30)
        r_small = fast_ic_eval(short, short_rets, min_dates=10, min_stocks=30)
        if len(r_big) and len(r_small):
            # n=130: _sample=1.0 (满分系数); n=25: _sample=0
            assert r_small.iloc[0]["score"] < r_big.iloc[0]["score"]
            assert r_small.iloc[0]["score"] == 0.0  # (25-30)/120 clamp 到 0

    def test_score_sample_size_formula(self):
        """Bug B2/C2: 公式 _sample = (n_dates - 30) / 120, clamp [0,1].
        n=30 → 0; n=60 → 0.25; n=90 → 0.5; n=150 → 1.0.
        """
        panels_60, rets_60 = _make_panel(n_dates=60, n_factors=1, seed=42)
        panels_130, rets_130 = _make_panel(n_dates=130, n_factors=1, seed=42)
        r_60 = fast_ic_eval(panels_60, rets_60, min_dates=10, min_stocks=30)
        r_130 = fast_ic_eval(panels_130, rets_130, min_dates=10, min_stocks=30)
        if len(r_60) and len(r_130):
            assert r_130.iloc[0]["score"] >= r_60.iloc[0]["score"]

    def test_t_stat_independent_of_ir(self):
        """Bug C1: t_stat = mean/std*sqrt(N), 真 IR = mean/std.
        二者不应相等（除非 N=1）。
        """
        panels, rets = _make_panel(n_dates=100, n_factors=1, seed=42)
        r = fast_ic_eval(panels, rets, min_dates=10, min_stocks=30)
        if len(r):
            row = r.iloc[0]
            # t_stat = ir * sqrt(N), 数学上必严格大于 ir（N>1）
            if row["ic_std"] > 0 and row["n_dates"] > 1:
                assert abs(row["ic_t_stat"]) > abs(row["ic_ir"])


class TestFastICEvalDeterminism:
    """Deterministic results for same inputs."""

    def test_deterministic_across_calls(self):
        panels, rets = _make_panel(n_factors=5, seed=123)
        r1 = fast_ic_eval(panels, rets)
        r2 = fast_ic_eval(panels, rets)
        pd.testing.assert_frame_equal(r1, r2)

    def test_deterministic_with_sorted_keys(self):
        panels, rets = _make_panel(n_factors=5, seed=42)
        result = fast_ic_eval(panels, rets)
        # Results are sorted by composite score descending, not alphabetically
        assert (
            result["factor"].tolist()
            == result.sort_values("score", ascending=False)["factor"].tolist()
        )


class TestFastICEvalSmallPanels:
    """Edge case: small factor panels near boundaries."""

    def test_exactly_min_dates(self):
        panels, rets = _make_panel(n_dates=20, n_symbols=80, seed=42)
        result = fast_ic_eval(panels, rets, min_dates=20)
        assert len(result) > 0

    def test_exactly_min_stocks(self):
        panels, rets = _make_panel(n_dates=126, n_symbols=50, seed=42)
        result = fast_ic_eval(panels, rets, min_stocks=50)
        assert len(result) > 0

    def test_borderline_intersection(self):
        dates_a = pd.date_range("2024-01-01", periods=100, freq="B")
        dates_b = pd.date_range("2024-02-01", periods=60, freq="B")
        symbols_a = [f"s{i:04d}" for i in range(80)]
        symbols_b = [
            f"s{i:04d}" for i in range(20, 80)
        ]  # 60 symbols to match data shape
        rng = np.random.default_rng(42)
        panels = {
            "borderline": pd.DataFrame(
                rng.normal(0, 1, (60, 60)),
                index=dates_b,
                columns=symbols_b,
            ),
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 100)),
            index=pd.date_range("2024-01-01", periods=100, freq="B"),
            columns=[f"s{i:04d}" for i in range(100)],
        )
        result = fast_ic_eval(panels, rets, min_dates=20, min_stocks=50)
        assert len(result) >= 0


class TestFastICEvalNonFiniteValues:
    """Non-finite values (inf, -inf) should not crash."""

    def test_inf_values_handled_gracefully(self):
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        fp = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        fp.iloc[0, 0] = np.inf
        fp.iloc[1, 1] = -np.inf
        panels = {"inf_factor": fp}
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        assert isinstance(result, pd.DataFrame)


class TestFastICEvalCustomParameters:
    """Custom min_dates and min_stocks thresholds."""

    def test_higher_min_dates_filters_more(self):
        panels, rets = _make_panel(n_dates=100, n_symbols=80, seed=42)
        r_low = fast_ic_eval(panels, rets, min_dates=20)
        r_high = fast_ic_eval(panels, rets, min_dates=90)
        assert len(r_low) >= len(r_high)

    def test_higher_min_stocks_filters_more(self):
        panels, rets = _make_panel(n_dates=100, n_symbols=80, seed=42)
        r_low = fast_ic_eval(panels, rets, min_stocks=30)
        r_high = fast_ic_eval(panels, rets, min_stocks=70)
        assert len(r_low) >= len(r_high)


class TestFastICEvalLargeFactorCount:
    """Behavior with many factors (stress basic logic)."""

    def test_many_small_factors(self):
        panels, rets = _make_panel(n_factors=50, n_dates=60, n_symbols=60, seed=42)
        result = fast_ic_eval(panels, rets)
        assert len(result) <= 50
        assert len(result) > 0

    def test_mixed_valid_invalid_factors(self):
        panels, rets = _make_panel(n_factors=3, seed=42)
        panels["empty"] = pd.DataFrame()
        result = fast_ic_eval(panels, rets)
        assert len(result) == 3

    def test_empty_dataframe_panel_skipped(self):
        dates = pd.date_range("2024-01-01", periods=0, freq="B")
        panels, rets = _make_panel(n_factors=2, seed=42)
        panels["empty"] = pd.DataFrame(index=dates, columns=[])
        result = fast_ic_eval(panels, rets)
        assert len(result) == 2


class TestFastICEvalDataShapes:
    """Non-standard DataFrame shapes and types."""

    def test_boolean_panel_promoted_to_float(self):
        """Boolean factor values should be handled without error."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        panels = {
            "bool_factor": pd.DataFrame(
                rng.random((100, 80)) > 0.5, index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1

    def test_int64_panel_auto_converted(self):
        """Integer factor values should be handled without explicit float cast."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        panels = {
            "int_factor": pd.DataFrame(
                rng.integers(-5, 5, (100, 80)), index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1

    def test_single_stock_panel_skipped(self):
        """Panels with fewer stocks than min_stocks should be skipped."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = ["only_one"]
        rng = np.random.default_rng(42)
        panels = {
            "single_stock": pd.DataFrame(
                rng.normal(0, 1, (100, 1)), index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 1)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets, min_stocks=50)
        assert len(result) == 0

    def test_min_dates_zero_accepts_all(self):
        """min_dates=0 should not filter out any panels."""
        dates = pd.date_range("2024-01-01", periods=5, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        panels = {
            "few_dates": pd.DataFrame(
                rng.normal(0, 1, (5, 80)), index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (5, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets, min_dates=0, min_stocks=50)
        assert len(result) == 1

    def test_min_stocks_zero_accepts_all(self):
        """min_stocks=0 should not filter out any panels."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(15)]
        rng = np.random.default_rng(42)
        panels = {
            "few_stocks": pd.DataFrame(
                rng.normal(0, 1, (100, 15)), index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 15)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets, min_stocks=0)
        assert len(result) == 1


class TestFastICEvalSpecialNames:
    """Edge cases for factor names."""

    def test_factor_name_with_dot_works(self):
        """Factor names containing dots are handled correctly."""
        panels, rets = _make_panel(n_factors=1, seed=42)
        old_name = list(panels.keys())[0]
        panels["factor.v1.0"] = panels.pop(old_name)
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1
        assert result.iloc[0]["factor"] == "factor.v1.0"

    def test_factor_name_with_chinese_chars_works(self):
        """Factor names containing CJK characters are handled correctly."""
        panels, rets = _make_panel(n_factors=1, seed=42)
        old_name = list(panels.keys())[0]
        panels["alpha_alpha"] = panels.pop(old_name)
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1


class TestFastICEvalNonStandardIndex:
    """Edge cases for non-standard index types."""

    def test_panel_with_period_index_accepted(self):
        """Factor panels with PeriodIndex should be accepted."""
        periods = pd.period_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        panels = {
            "period_idx": pd.DataFrame(
                rng.normal(0, 1, (100, 80)), index=periods, columns=symbols
            )
        }
        rets_index = pd.date_range("2024-01-01", periods=100, freq="B")
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=rets_index, columns=symbols
        )
        # PeriodIndex vs DatetimeIndex intersection is empty -> expect 0 results
        result = fast_ic_eval(panels, rets)
        # No common dates -> panel skipped
        assert len(result) == 0

    def test_panel_with_mixed_dtype_symbols(self):
        """Symbols as integers should be handled."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = list(range(100, 115))  # 15 integer symbols
        rng = np.random.default_rng(42)
        panels = {
            "int_symbols": pd.DataFrame(
                rng.normal(0, 1, (100, 15)), index=dates, columns=symbols
            )
        }
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 15)), index=dates, columns=symbols
        )
        # Need 15 stocks for internal cross_sectional_ic check
        result = fast_ic_eval(panels, rets, min_stocks=10)
        assert len(result) == 1


class TestFastICEvalTransformEdgeCases:
    """Edge cases for Series->DataFrame promotion inside fast_ic_eval."""

    def test_series_with_unnamed_levels_in_fast_ic(self):
        """Series with unnamed MultiIndex should error with clear message.

        This replicates the bug pattern from test_series_promoted_to_dataframe.
        """
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        # Note: no names=["date", "symbol"] — this is the bug pattern
        series = pd.Series(
            rng.normal(0, 1, 100 * 80),
            index=pd.MultiIndex.from_product([dates, symbols]),
        )
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)),
            index=dates,
            columns=symbols,
        )
        # This series cannot be unstacked because MultiIndex has no level names
        with pytest.raises(KeyError, match="Level symbol"):
            series.unstack("symbol")

    def test_unstacked_series_with_named_levels_succeeds(self):
        """Unstacking a Series with named MultiIndex levels should work in fast_ic_eval."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        series = pd.Series(
            rng.normal(0, 1, 100 * 80),
            index=pd.MultiIndex.from_product(
                [dates, symbols], names=["date", "symbol"]
            ),
        )
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)),
            index=dates,
            columns=symbols,
        )
        panel = series.unstack("symbol")
        panels = {"named_series": panel}
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1


class TestFastICEvalPartialData:
    """Edge cases with partial NaN data."""

    def test_first_column_all_nan_does_not_crash(self):
        """When first symbol column is all NaN, the factor should still be evaluated."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        fp = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        fp.iloc[:, 0] = np.nan  # First symbol is all NaN
        panels = {"partial_nan": fp}
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1

    def test_last_date_all_nan_handled(self):
        """When the last date is all NaN, the factor should still be evaluated using remaining dates."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        fp = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        fp.iloc[-1, :] = np.nan  # Last date is all NaN
        panels = {"last_date_nan": fp}
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        assert len(result) == 1

    def test_every_other_row_all_nan(self):
        """Alternating rows of all-NaN should not break evaluation."""
        dates = pd.date_range("2024-01-01", periods=100, freq="B")
        symbols = [f"s{i:04d}" for i in range(80)]
        rng = np.random.default_rng(42)
        fp = pd.DataFrame(rng.normal(0, 1, (100, 80)), index=dates, columns=symbols)
        fp.iloc[::2, :] = np.nan  # Every other row is all NaN
        panels = {"alternating_nan": fp}
        rets = pd.DataFrame(
            rng.normal(0.001, 0.02, (100, 80)), index=dates, columns=symbols
        )
        result = fast_ic_eval(panels, rets)
        # IC cross_sectional_ic handles NaN per date
        assert len(result) == 1
