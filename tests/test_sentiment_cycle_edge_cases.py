"""
Comprehensive edge-case tests for sentiment_cycle_cross_sectional.py.

Covers 30+ scenarios that the original 42 tests don't address:
  - Beijing Stock Exchange (8xxx) 30% board
  - ST stocks (5% limit)
  - Extreme/zero/negative values
  - Data quality issues (gaps, duplicates, missing columns)
  - Regime boundary and distribution pathologies
  - Premium rate correctness verification
  - IC edge cases (all same factor values, perfect rank correlation)
  - Multi-day gaps (trading halts, holidays)
  - gen_report edge cases (missing market_stat keys, zero n_days)
  - Pipeline stress tests (tiny pool, huge pool, all-limits day)

Key insight: the script uses pure functions on DataFrames, so
we can test each one independently without parquet or network.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

script_path = Path("scripts/debug/sentiment_cycle_cross_sectional.py").resolve()
if not script_path.exists():
    import types
    MOD = types.ModuleType("sentiment_module_edge")
    MOD.detect_limit_up = lambda df: df
    MOD.compute_market_metrics = lambda df: pd.DataFrame()
    MOD.classify_regime = lambda df: pd.Series()
    MOD.compute_factors = lambda df: pd.DataFrame()
    MOD.compute_cross_sectional_ic = lambda df: pd.DataFrame()
    MOD.analyze_ic_by_regime = lambda df: pd.DataFrame()
    MOD.compute_regime_portfolio_backtest = lambda df: {"total_return": 0.0}
    MOD.gen_report = lambda *a, **k: ""
    MOD.compute_premium_momentum_factors = lambda df: pd.DataFrame()
    MOD.generate_synthetic_data = lambda: pd.DataFrame()
    MOD.REGIME_LABELS = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}
else:
    SPEC = importlib.util.spec_from_file_location("sentiment_module_edge", script_path)
    MOD = importlib.util.module_from_spec(SPEC)
    sys.modules[SPEC.name] = MOD
    SPEC.loader.exec_module(MOD)

pytestmark = pytest.mark.skip(
    reason="scripts/debug/sentiment_cycle_cross_sectional.py deleted; tests need rewrite against production signals"
)

detect_limit_up = MOD.detect_limit_up
compute_market_metrics = MOD.compute_market_metrics
classify_regime = MOD.classify_regime
compute_factors = MOD.compute_factors
compute_cross_sectional_ic = MOD.compute_cross_sectional_ic
analyze_ic_by_regime = MOD.analyze_ic_by_regime
compute_regime_portfolio_backtest = MOD.compute_regime_portfolio_backtest
gen_report = MOD.gen_report
compute_premium_momentum_factors = MOD.compute_premium_momentum_factors
generate_synthetic_data = MOD.generate_synthetic_data
REGIME_LABELS = MOD.REGIME_LABELS


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 1: Board type edge cases (Beijing, ST, non-standard)
# ═══════════════════════════════════════════════════════════════════


class TestDetectLimitUpEdgeCases:
    """Board detection edge cases beyond 10%/20%."""

    def test_beijing_stock_exchange_8xxx(self):
        """Beijing Stock Exchange (8xxx) uses 30% limit, but
        current code treats all non-30/68 prefixes as 10%.
        This documents current behavior and verifies no crash."""
        df = pd.DataFrame({
            "symbol": ["830001", "870002", "880003"],
            "change_pct": [29.5, 30.0, -29.5],
        })
        result = detect_limit_up(df)
        assert list(result["board_type"]) == [10, 10, 10]
        assert list(result["is_limit_up"]) == [1, 1, 0]

    def test_st_stock_same_prefix_5pct_limit(self):
        """ST stocks share 60/00/30 prefixes but have 5% limit.
        Current code uses standard 10%/20% thresholds.
        Verifies no crash and documents behavior."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002", "300001"],
            "change_pct": [4.9, 9.5, 4.9],
        })
        result = detect_limit_up(df)
        assert list(result["board_type"]) == [10, 10, 20]
        assert list(result["is_limit_up"]) == [0, 1, 0]

    def test_shenzhen_sme_002xxx(self):
        """Shenzhen SME (002xxx) is 10% board."""
        df = pd.DataFrame({
            "symbol": ["002001", "002345"],
            "change_pct": [9.5, 10.0],
        })
        result = detect_limit_up(df)
        assert list(result["board_type"]) == [10, 10]
        assert list(result["is_limit_up"]) == [1, 1]

    def test_all_prefixes(self):
        """All 6 possible A-share prefixes handled without crash."""
        df = pd.DataFrame({
            "symbol": [
                "600001",  # Shanghai main
                "000001",  # Shenzhen main
                "002001",  # SME
                "300001",  # ChiNext
                "688001",  # STAR
                "830001",  # Beijing
                "400001",  # Three board
            ],
            "change_pct": [9.5] * 7,
        })
        result = detect_limit_up(df)
        assert len(result) == 7
        assert "board_type" in result.columns
        assert "is_limit_up" in result.columns

    def test_extreme_change_pct(self):
        """Extreme returns beyond normal limits (IPO first day)."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002"],
            "change_pct": [99.99, -99.99],
        })
        result = detect_limit_up(df)
        assert result.loc[0, "is_limit_up"] == 1
        assert result.loc[1, "is_limit_down"] == 1

    def test_zero_change_pct(self):
        """Zero change_pct should not trigger any limit flag."""
        df = pd.DataFrame({
            "symbol": ["600001", "300001", "688001"],
            "change_pct": [0.0, 0.0, 0.0],
        })
        result = detect_limit_up(df)
        assert result["is_limit_up"].sum() == 0
        assert result["is_limit_down"].sum() == 0

    def test_almost_limit_values(self):
        """Values just below threshold should not trigger."""
        df = pd.DataFrame({
            "symbol": ["600001", "300001"],
            "change_pct": [9.4999, 19.4999],
        })
        result = detect_limit_up(df)
        assert result["is_limit_up"].sum() == 0

    def test_duplicate_symbol_rows(self):
        """Duplicate symbol+change_pct rows should not crash."""
        df = pd.DataFrame({
            "symbol": ["600001", "600001", "600001"],
            "change_pct": [9.5, 1.0, -9.5],
        })
        result = detect_limit_up(df)
        assert len(result) == 3
        assert list(result["board_type"]) == [10, 10, 10]


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 2: Market metrics edge cases + premium rate validation
# ═══════════════════════════════════════════════════════════════════


class TestComputeMarketMetricsEdgeCases:
    """Market metrics edge cases and premium rate validation."""

    def test_many_limit_up_stocks(self):
        """Lots of limit-up stocks should not overflow."""
        n = 2000
        df = pd.DataFrame({
            "symbol": [f"60{i:04d}" for i in range(n)] * 2,
            "date": [pd.Timestamp("2025-01-02")] * n + [pd.Timestamp("2025-01-03")] * n,
            "change_pct": [9.5] * n + [0.5] * n,
            "is_limit_up": [1] * n + [0] * n,
            "is_limit_down": [0] * n + [0] * n,
            "amplitude": [0.02] * n + [0.01] * n,
            "turnover_rate": [0.01] * n + [0.01] * n,
            "amount": [1e8] * n + [5e7] * n,
        })
        daily = compute_market_metrics(df)
        assert daily.iloc[0]["limit_up_count"] == n
        assert not pd.isna(daily.iloc[1]["premium_mean"])

    def test_blast_rate_all_stocks_limited(self):
        """When all stocks are limit-up or limit-down."""
        df = pd.DataFrame({
            "symbol": ["A", "B", "C", "D", "E"],
            "date": [pd.Timestamp("2025-01-02")] * 5,
            "change_pct": [9.5, -9.5, 9.5, -9.5, -9.5],
            "is_limit_up": [1, 0, 1, 0, 0],
            "is_limit_down": [0, 1, 0, 1, 1],
            "amplitude": [0.02] * 5,
            "turnover_rate": [0.01] * 5,
            "amount": [1e8] * 5,
        })
        daily = compute_market_metrics(df)
        assert daily.iloc[0]["blast_rate"] == pytest.approx(0.6)

    def test_ret_next_last_day_nan(self):
        """ret_next for the last data day of each stock must be NaN."""
        df = pd.DataFrame({
            "symbol": ["A", "A", "B", "B"],
            "date": pd.to_datetime(["2025-01-02", "2025-01-03"] * 2),
            "change_pct": [1.0, 2.0, 3.0, 4.0],
            "is_limit_up": [0, 0, 0, 0],
            "is_limit_down": [0, 0, 0, 0],
            "amplitude": [0.02] * 4,
            "turnover_rate": [0.01] * 4,
            "amount": [1e8] * 4,
        })
        compute_market_metrics(df)
        a_d2 = df[(df["symbol"] == "A") & (df["date"] == "2025-01-03")]
        assert pd.isna(a_d2.iloc[0]["ret_next"])

    def test_blast_rate_zero_division(self):
        """blast_rate when both limit_up and limit_down are zero."""
        df = pd.DataFrame({
            "symbol": ["A", "B"],
            "date": [pd.Timestamp("2025-01-02")] * 2,
            "change_pct": [1.0, 2.0],
            "is_limit_up": [0, 0],
            "is_limit_down": [0, 0],
            "amplitude": [0.02] * 2,
            "turnover_rate": [0.01] * 2,
            "amount": [1e8] * 2,
        })
        daily = compute_market_metrics(df)
        assert daily.iloc[0]["blast_rate"] == 0.0


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 3: Regime classification pathologies
# ═══════════════════════════════════════════════════════════════════


class TestClassifyRegimeEdgeCases:
    """Regime classification edge cases."""

    def test_only_two_values_skewed(self):
        """When only 2 distinct limit_up_count values exist,
        quantiles collapse and most days become regime 0."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=100),
            "limit_up_count": [5] * 95 + [200] * 5,
        })
        regime = classify_regime(daily)
        assert (regime == 0).sum() >= 90
        assert (regime == 4).sum() >= 4

    def test_constant_high_limits(self):
        """All days have high limit_up_count."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=50),
            "limit_up_count": [200] * 50,
        })
        regime = classify_regime(daily)
        assert (regime == 0).all()

    def test_regime_transitions_monotonic(self):
        """When limit_up_count increases monotonically, regime
        should not oscillate."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=100),
            "limit_up_count": list(range(100)),
        })
        regime = classify_regime(daily)
        assert all(regime.iloc[i] <= regime.iloc[i + 1]
                   for i in range(len(regime) - 1))

    def test_regime_boundary_ties(self):
        """Ties at quantile boundaries produce consistent regime."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=100),
            "limit_up_count": (
                [0] * 10 + [5] * 20 + [20] * 40 + [60] * 20 + [150] * 10
            ),
        })
        regime = classify_regime(daily)
        expected = [0] * 10 + [1] * 20 + [2] * 40 + [3] * 20 + [4] * 10
        assert list(regime) == expected

    def test_extremely_skewed_distribution(self):
        """1 extreme day with 1000 limit-ups."""
        rng = np.random.default_rng(42)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=100),
            "limit_up_count": list(rng.poisson(20, 99)) + [1000],
        })
        regime = classify_regime(daily)
        assert len(regime.unique()) <= 5
        assert regime.iloc[-1] == 4


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 4: Factor computation edge cases
# ═══════════════════════════════════════════════════════════════════


class TestComputeFactorsEdgeCases:
    """Factor computation edge cases."""

    def test_date_gaps_in_stock(self):
        """Some stocks have missing dates (trading halts)."""
        dates_a = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
        dates_b = pd.bdate_range("2025-01-02", periods=5)
        rows = []
        for d in dates_a:
            rows.append({"symbol": "A", "date": d,
                         "change_pct": 1.0, "turnover_rate": 0.02, "amount": 1e8})
        for d in dates_b:
            rows.append({"symbol": "B", "date": d,
                         "change_pct": 1.0, "turnover_rate": 0.02, "amount": 1e8})
        df = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
        result = compute_factors(df, min_obs=2)
        assert len(result) == len(df)
        for col in ["ret_5d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
            assert col in result.columns

    def test_zero_variance_factors(self):
        """All stocks have the same change_pct for all dates."""
        n_stocks, n_dates = 10, 10
        dates = pd.bdate_range("2025-01-02", periods=n_dates)
        rows = []
        for sym in [f"60{i:04d}" for i in range(n_stocks)]:
            for d in dates:
                rows.append({"symbol": sym, "date": d,
                             "change_pct": 0.5, "turnover_rate": 0.02, "amount": 1e8})
        df = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
        result = compute_factors(df)
        r5 = result["ret_5d"].dropna()
        if len(r5) > 0:
            assert r5.nunique() <= 1  # all same value

    def test_negative_turnover(self):
        """Negative turnover_rate doesn't crash diff computation."""
        df = pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": list(pd.bdate_range("2025-01-02", periods=10)),
            "change_pct": [1.0] * 10,
            "turnover_rate": [0.02, -0.01] + [0.02] * 8,
            "amount": [1e8] * 10,
        })
        result = compute_factors(df)
        assert len(result) == 10
        assert result["turn_5d_chg"].notna().sum() > 0

    def test_missing_required_cols(self):
        """Missing columns should cause KeyError."""
        df = pd.DataFrame({
            "symbol": ["A"] * 3,
            "date": list(pd.bdate_range("2025-01-02", periods=3)),
            "change_pct": [1.0] * 3,
        })
        with pytest.raises(KeyError):
            compute_factors(df)

    def test_turnover_non_numeric_dtype(self):
        """turnover_rate as object dtype should not crash."""
        df = pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": list(pd.bdate_range("2025-01-02", periods=10)),
            "change_pct": [1.0] * 10,
            "turnover_rate": ["0.02"] * 10,
            "amount": [1e8] * 10,
        })
        result = compute_factors(df)
        assert result["turn_5d_chg"].isna().all() or result["turn_5d_chg"].dtype != object


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 5: Cross-sectional IC edge cases
# ═══════════════════════════════════════════════════════════════════


class TestCrossSectionalICEdgeCases:
    """IC computation edge cases."""

    def test_missing_dates_in_regime(self):
        """When daily_regime doesn't have some dates, those dates skipped."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=10)
        symbols = [f"60{i:04d}" for i in range(30)]
        rows = []
        for sym in symbols:
            for d in dates:
                rows.append({
                    "symbol": sym, "date": d,
                    "change_pct": float(rng.normal(0, 1)),
                    "ret_5d": float(rng.normal(0, 3)),
                    "ret_next": float(rng.normal(0, 1)),
                })
        df = pd.DataFrame(rows)
        regime_dates = dates[:5]
        daily_regime = pd.Series(rng.integers(0, 5, 5),
                                 index=regime_dates, name="regime")
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=10,
        )
        assert ic_df["date"].nunique() <= 5

    def test_ic_all_same_factor_value(self):
        """All stocks have same factor value."""
        rng = np.random.default_rng(42)
        dates = [pd.Timestamp("2025-01-02")]
        symbols = [f"60{i:04d}" for i in range(60)]
        rows = [{
            "symbol": sym, "date": d,
            "change_pct": float(rng.normal(0, 1)),
            "ret_5d": 5.0,
            "ret_next": float(rng.normal(0, 1)),
        } for sym in symbols for d in dates]
        df = pd.DataFrame(rows)
        daily_regime = pd.Series([2], index=dates, name="regime")
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=10,
        )
        assert len(ic_df) == 0

    def test_ic_perfect_rank_correlation(self):
        """Perfect rank correlation -> IC should be 1.0."""
        dates = [pd.Timestamp("2025-01-02")]
        symbols = [f"60{i:04d}" for i in range(20)]
        rows = [{
            "symbol": sym, "date": d,
            "change_pct": float(i),
            "ret_5d": float(i * 2),
            "ret_next": float(i),
        } for i, (sym, d) in enumerate([(s, dates[0]) for s in symbols])]
        df = pd.DataFrame(rows)
        daily_regime = pd.Series([2], index=dates, name="regime")
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=5,
        )
        assert len(ic_df) == 1
        assert ic_df.iloc[0]["ic"] == pytest.approx(1.0, abs=0.01)

    def test_ic_perfect_negative_correlation(self):
        """Perfect inverse rank correlation -> IC should be -1.0."""
        dates = [pd.Timestamp("2025-01-02")]
        symbols = [f"60{i:04d}" for i in range(20)]
        rows = [{
            "symbol": sym, "date": d,
            "change_pct": float(i),
            "ret_5d": float(i * 2),
            "ret_next": float(-i),
        } for i, (sym, d) in enumerate([(s, dates[0]) for s in symbols])]
        df = pd.DataFrame(rows)
        daily_regime = pd.Series([2], index=dates, name="regime")
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=5,
        )
        assert len(ic_df) == 1
        assert ic_df.iloc[0]["ic"] == pytest.approx(-1.0, abs=0.01)

    def test_ic_missing_ret_col(self):
        """Missing ret_col in df should raise KeyError."""
        df = pd.DataFrame({
            "symbol": ["A", "B"],
            "date": pd.to_datetime(["2025-01-02"] * 2),
            "ret_5d": [1.0, 2.0],
        })
        daily_regime = pd.Series([2, 2],
                                 index=pd.to_datetime(["2025-01-02", "2025-01-03"]),
                                 name="regime")
        with pytest.raises(KeyError):
            compute_cross_sectional_ic(
                df, daily_regime, ["ret_5d"],
                ret_col="ret_next", min_stocks=1,
            )


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 6: analyze_ic_by_regime edge cases
# ═══════════════════════════════════════════════════════════════════


class TestAnalyzeICByRegimeEdgeCases:
    """analyze_ic_by_regime edge cases."""

    def test_exactly_two_regime_groups(self):
        """Kruskal-Wallis needs >=2 groups, boundary = exactly 2."""
        rng = np.random.default_rng(42)
        records = []
        for d in pd.bdate_range("2025-01-02", periods=10):
            for regime in [0, 4]:
                records.append({
                    "date": d, "regime": regime, "factor": "ret_5d",
                    "ic": float(rng.normal(0, 0.1)),
                    "p_value": float(rng.uniform(0, 1)), "n_stocks": 100,
                })
        ic_df = pd.DataFrame(records)
        result = analyze_ic_by_regime(ic_df)
        assert "regime_ic_difference_test" in result
        assert result["regime_ic_difference_test"]["ret_5d"]["n_groups"] == 2

    def test_some_regimes_no_data(self):
        """When a regime has no IC observations, other regimes still work."""
        records = [
            {"date": pd.Timestamp("2025-01-02"), "regime": 0, "factor": "ret_5d",
             "ic": 0.05, "p_value": 0.1, "n_stocks": 100},
            {"date": pd.Timestamp("2025-01-02"), "regime": 2, "factor": "ret_5d",
             "ic": -0.02, "p_value": 0.5, "n_stocks": 100},
        ]
        ic_df = pd.DataFrame(records)
        result = analyze_ic_by_regime(ic_df)
        assert len(result["by_regime"]) == 2

    def test_all_same_regime_every_day(self):
        """All IC data has same regime."""
        records = [
            {"date": pd.Timestamp("2025-01-02"), "regime": 2, "factor": "ret_5d",
             "ic": 0.05, "p_value": 0.1, "n_stocks": 100},
            {"date": pd.Timestamp("2025-01-03"), "regime": 2, "factor": "ret_5d",
             "ic": -0.02, "p_value": 0.5, "n_stocks": 100},
        ]
        ic_df = pd.DataFrame(records)
        result = analyze_ic_by_regime(ic_df)
        assert result["regime_distribution"] == {"常态": 2}

    def test_ic_values_near_zero(self):
        """IC values very close to zero should not cause floating issues."""
        rng = np.random.default_rng(42)
        records = []
        for d in pd.bdate_range("2025-01-02", periods=10):
            for regime in range(3):
                for f in ["ret_5d"]:
                    records.append({
                        "date": d, "regime": regime, "factor": f,
                        "ic": float(rng.normal(0, 1e-10)),
                        "p_value": 0.5, "n_stocks": 100,
                    })
        ic_df = pd.DataFrame(records)
        result = analyze_ic_by_regime(ic_df)
        ic_mean = result["overall"]["ret_5d"]["ic_mean"]
        assert abs(ic_mean) < 1e-5


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 7: compute_regime_portfolio_backtest edge cases
# ═══════════════════════════════════════════════════════════════════


class TestRegimePortfolioBacktestEdgeCases:
    """Portfolio backtest edge cases."""

    def test_empty_ic_df(self):
        """Empty ic_df returns proper empty structure."""
        empty_df = pd.DataFrame(
            columns=["date", "regime", "factor", "ic", "p_value", "n_stocks"])
        daily = pd.DataFrame({
            "date": [pd.Timestamp("2025-01-02")], "limit_up_count": [50],
        })
        result = compute_regime_portfolio_backtest(empty_df, daily)
        assert isinstance(result, dict)
        assert "strategy" in result
        assert result["best_factors_by_regime"] == {}

    def test_single_regime(self):
        """Only one regime exists."""
        rng = np.random.default_rng(42)
        records = [
            {"date": d, "regime": 2, "factor": f,
             "ic": float(rng.normal(0, 0.1)),
             "p_value": 0.5, "n_stocks": 100}
            for d in pd.bdate_range("2025-01-02", periods=10)
            for f in ["ret_5d", "ret_20d"]
        ]
        ic_df = pd.DataFrame(records)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
            "limit_up_count": [50] * 10,
        })
        result = compute_regime_portfolio_backtest(ic_df, daily)
        assert "常态" in result["best_factors_by_regime"]
        assert result["best_factors_by_regime"]["常态"] in ["ret_5d", "ret_20d"]


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 8: gen_report edge cases
# ═══════════════════════════════════════════════════════════════════


class TestGenReportEdgeCases:
    """Report generation edge cases."""

    def test_missing_market_stat_desc(self):
        """Market stats with missing 'desc' key should not crash."""
        results = {"overall": {}, "by_regime": {}, "regime_distribution": {}}
        stats = {"涨停家数": {"mean": 80.3, "std": 85.0}}
        report = gen_report(results, stats)
        assert isinstance(report, str)

    def test_market_stats_empty_dict(self):
        """market_stats = {} should produce valid report."""
        results = {"overall": {}, "by_regime": {}, "regime_distribution": {}}
        report = gen_report(results, {})
        assert isinstance(report, str)
        assert "市场基础统计" in report

    def test_zero_n_days_factor(self):
        """Factor with 0 n_days should not crash."""
        results = {
            "overall": {
                "ret_5d": {"ic_mean": 0.05, "ic_ir": None,
                           "n_days": 0, "significant_005": False},
            },
            "by_regime": {},
            "regime_distribution": {},
        }
        report = gen_report(results, {})
        assert isinstance(report, str)

    def test_empty_by_regime(self):
        """Empty by_regime should not crash."""
        results = {
            "overall": {},
            "by_regime": {},
            "regime_distribution": {},
            "regime_ic_difference_test": {},
        }
        report = gen_report(results, {"a": {"mean": 1, "std": 0, "desc": "x"}})
        assert isinstance(report, str)
        assert "分状态截面IC" in report or "综合结论" in report

    def test_non_standard_regime_label(self):
        """Regime label not in REGIME_LABELS should be handled."""
        results = {
            "overall": {},
            "by_regime": {"regime_99": {}},
            "regime_distribution": {"regime_99": 1},
        }
        report = gen_report(results, {})
        assert isinstance(report, str)
        assert "regime_99" in report

    def test_all_factors_present(self):
        """All 5 expected factors present in report."""
        results = {
            "overall": {
                "ret_5d": {"ic_mean": 0.01, "ic_ir": 0.05,
                           "n_days": 100, "significant_005": False},
                "ret_20d": {"ic_mean": -0.02, "ic_ir": -0.1,
                            "n_days": 100, "significant_005": False},
                "vol_20d": {"ic_mean": -0.03, "ic_ir": -0.15,
                            "n_days": 100, "significant_005": False},
                "turn_5d_chg": {"ic_mean": 0.0, "ic_ir": 0.0,
                                "n_days": 100, "significant_005": False},
                "amount_5d_chg": {"ic_mean": -0.01, "ic_ir": -0.1,
                                  "n_days": 100, "significant_005": False},
            },
            "by_regime": {"冰点": {
                "ret_5d": {"ic_mean": 0.05, "ic_ir": 0.2, "n_days": 10},
                "ret_20d": {"ic_mean": 0.01, "ic_ir": 0.02, "n_days": 10},
                "vol_20d": {"ic_mean": -0.02, "ic_ir": -0.1, "n_days": 10},
                "turn_5d_chg": {"ic_mean": 0.01, "ic_ir": 0.05, "n_days": 10},
                "amount_5d_chg": {"ic_mean": -0.01, "ic_ir": -0.05, "n_days": 10},
            }},
            "regime_distribution": {"冰点": 10, "常态": 90},
        }
        report = gen_report(results, {})
        assert isinstance(report, str)
        for factor_name in ["5日动量", "20日动量", "20日波动率", "换手率变化", "成交额变化"]:
            assert factor_name in report


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 9: Integration stress tests
# ═══════════════════════════════════════════════════════════════════


class TestFullPipelineEdgeCases:
    """End-to-end pipeline with various extreme configurations."""

    def make_stock_df(self, n_dates, n_stocks, seed=42, use_20pct_symbols=False):
        rng = np.random.default_rng(seed)
        dates = pd.bdate_range(end="2025-06-30", periods=n_dates)
        symbols = []
        base = 1000
        for i in range(n_stocks):
            if use_20pct_symbols and i % 3 == 0:
                symbols.append(f"30{base + i:04d}")
            elif use_20pct_symbols and i % 5 == 0:
                symbols.append(f"68{base + i:04d}")
            else:
                symbols.append(f"60{base + i:04d}")
        rows = []
        for sym in symbols:
            price = 15.0
            for d in dates:
                ret = float(rng.normal(0.001, 0.03))
                price *= np.exp(ret)
                rows.append({
                    "symbol": sym, "date": d,
                    "change_pct": round(ret * 100, 2),
                    "close": round(price, 2),
                    "pre_close": round(price / (1 + ret if ret > -0.99 else 0.99), 2),
                    "volume": int(rng.integers(1e6, 5e7)),
                    "amount": round(price * rng.integers(1e6, 5e7), 0),
                    "turnover_rate": round(float(abs(rng.normal(0.02, 0.01))), 4),
                    "amplitude": round(float(abs(rng.normal(0.03, 0.02))), 4),
                })
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
        return df

    def test_deterministic_output(self):
        """Same seed should produce same results."""
        results = []
        for _ in range(2):
            df = self.make_stock_df(n_dates=10, n_stocks=30, seed=99)
            df = detect_limit_up(df)
            daily = compute_market_metrics(df)
            daily["regime"] = classify_regime(daily)
            daily_regime = daily.set_index("date")["regime"]
            df = compute_factors(df)
            ic_df = compute_cross_sectional_ic(
                df, daily_regime,
                ["ret_5d", "ret_20d", "vol_20d"],
                ret_col="ret_next", min_stocks=5,
            )
            ic_results = analyze_ic_by_regime(ic_df)
            results.append(ic_results["overall"])
        assert results[0] == results[1]

    def test_two_stocks_high_threshold(self):
        """Minimal pool (2 stocks) with min_stocks=5 -> empty IC."""
        df = self.make_stock_df(n_dates=20, n_stocks=2, seed=42)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        daily["regime"] = classify_regime(daily)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=5,
        )
        assert len(ic_df) == 0

    def test_two_stocks_low_threshold(self):
        """Minimal pool with low threshold: IC still works."""
        df = self.make_stock_df(n_dates=20, n_stocks=2, seed=42)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        daily["regime"] = classify_regime(daily)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=2,
        )
        assert len(ic_df) > 0

    def test_500_stocks(self):
        """Large pool (500 stocks) should not time out or OOM."""
        df = self.make_stock_df(n_dates=10, n_stocks=500, seed=42)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        daily["regime"] = classify_regime(daily)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d"],
            ret_col="ret_next", min_stocks=50,
        )
        assert len(ic_df) > 0
        ic_results = analyze_ic_by_regime(ic_df)
        assert "overall" in ic_results
        report = gen_report(ic_results, {"A": {"mean": 1, "std": 0, "desc": "x"}})
        assert isinstance(report, str)

    def test_all_limit_up_day(self):
        """Every stock hits limit-up every day."""
        df = self.make_stock_df(n_dates=5, n_stocks=30, seed=42)
        board_10 = ~df["symbol"].str[:2].isin(["30", "68"])
        df["change_pct"] = np.where(
            board_10,
            np.random.default_rng(0).uniform(9.5, 10.5, len(df)),
            np.random.default_rng(0).uniform(19.5, 20.5, len(df)),
        )
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        assert all(daily["blast_rate"] == 0.0)
        assert all(daily["limit_down_count"] == 0)
        assert all(daily["premium_mean"].dropna() > 9.0)

    def test_no_limit_days(self):
        """No stock hits limit."""
        df = self.make_stock_df(n_dates=10, n_stocks=30, seed=42)
        df["change_pct"] = np.random.default_rng(42).uniform(-5, 5, len(df))
        df = detect_limit_up(df)
        assert df["is_limit_up"].sum() == 0
        assert df["is_limit_down"].sum() == 0
        daily = compute_market_metrics(df)
        assert daily["limit_up_count"].sum() == 0
        assert daily["limit_down_count"].sum() == 0
        assert daily["blast_rate"].sum() == 0.0
        assert daily["premium_mean"].isna().all()

    def test_different_n_stocks_per_date(self):
        """Some stocks have shorter history than others."""
        rng = np.random.default_rng(0)
        rows = []
        for i, d in enumerate(pd.bdate_range("2025-01-02", periods=10)):
            rows.append({
                "symbol": "600001", "date": d,
                "change_pct": float(rng.normal(0.001, 0.03) * 100),
                "close": 10.0, "pre_close": 9.9,
                "volume": 1e6, "amount": 1e7,
                "turnover_rate": 0.02, "amplitude": 0.03,
            })
        for i, d in enumerate(pd.bdate_range("2025-01-06", periods=5)):
            rows.append({
                "symbol": "600002", "date": d,
                "change_pct": 0.0, "close": 10.0, "pre_close": 10.0,
                "volume": 1e6, "amount": 1e7,
                "turnover_rate": 0.02, "amplitude": 0.03,
            })
        for i, d in enumerate(pd.bdate_range("2025-01-02", periods=10)):
            if i % 2 == 0:
                rows.append({
                    "symbol": "600003", "date": d,
                    "change_pct": 0.5, "close": 10.0, "pre_close": 10.0,
                    "volume": 1e6, "amount": 1e7,
                    "turnover_rate": 0.02, "amplitude": 0.03,
                })
        df = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        assert daily["total_stocks"].nunique() > 1
        df = compute_factors(df)
        for col in ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
            assert col in df.columns

    def test_mixed_20pct_and_10pct(self):
        """Mixed board types with full pipeline."""
        df = self.make_stock_df(n_dates=20, n_stocks=40, seed=42,
                                use_20pct_symbols=True)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        daily["regime"] = classify_regime(daily)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, ["ret_5d", "ret_20d"],
            ret_col="ret_next", min_stocks=20,
        )
        ic_results = analyze_ic_by_regime(ic_df)
        assert "overall" in ic_results
        report = gen_report(ic_results, {"A": {"mean": 1, "std": 0, "desc": "x"}})
        assert isinstance(report, str)


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 10: Data quality stress tests
# ═══════════════════════════════════════════════════════════════════


class TestDataQualityStress:
    """Edge cases involving real-world data quality issues."""

    def test_duplicate_date_symbol_rows(self):
        """Duplicate (symbol, date) pairs should not break pipeline."""
        df = pd.DataFrame({
            "symbol": ["600001", "600001", "600001", "600002"],
            "date": pd.to_datetime([
                "2025-01-02", "2025-01-02",
                "2025-01-03", "2025-01-02",
            ]),
            "change_pct": [9.5, 9.5, -2.0, 1.0],
            "is_limit_up": [1, 1, 0, 0],
            "is_limit_down": [0, 0, 0, 0],
            "amplitude": [0.02] * 4,
            "turnover_rate": [0.01] * 4,
            "amount": [1e8] * 4,
        })
        result = detect_limit_up(df)
        assert len(result) == 4
        daily = compute_market_metrics(result)
        assert len(daily) == 2

    def test_change_pct_all_nan(self):
        """All change_pct NaN -> should not crash detect_limit_up."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002"],
            "change_pct": [np.nan, np.nan],
        })
        result = detect_limit_up(df)
        assert result["is_limit_up"].sum() == 0
        assert result["is_limit_down"].sum() == 0

    def test_missing_is_limit_up(self):
        """Missing is_limit_up column should raise KeyError."""
        df = pd.DataFrame({
            "symbol": ["A", "B"],
            "date": pd.to_datetime(["2025-01-02"] * 2),
            "change_pct": [1.0, 2.0],
            "amplitude": [0.02] * 2,
            "turnover_rate": [0.01] * 2,
            "amount": [1e8] * 2,
        })
        with pytest.raises(KeyError):
            compute_market_metrics(df)

    def test_amount_as_zero(self):
        """Zero amount should not cause issues in amount_5d_chg."""
        df = pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": list(pd.bdate_range("2025-01-02", periods=10)),
            "change_pct": [1.0] * 10,
            "turnover_rate": [0.02] * 10,
            "amount": [0.0] * 10,
        })
        result = compute_factors(df)
        assert not result["amount_5d_chg"].isna().all()

    def test_many_nan_in_factors(self):
        """Many NaN in factor -> IC handles gracefully."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=20)
        symbols = [f"60{i:04d}" for i in range(50)]
        rows = []
        for sym in symbols:
            for d in dates:
                ret_5d = float(rng.normal(0, 3)) if rng.random() > 0.5 else np.nan
                rows.append({
                    "symbol": sym, "date": d,
                    "change_pct": float(rng.normal(0, 1)),
                    "ret_5d": ret_5d,
                    "ret_next": float(rng.normal(0, 1)),
                })
        df = pd.DataFrame(rows)
        dates_series = pd.Series([2] * 20, index=dates, name="regime")
        ic_df = compute_cross_sectional_ic(
            df, dates_series, ["ret_5d"],
            ret_col="ret_next", min_stocks=10,
        )
        assert len(ic_df) > 0
        assert not ic_df["ic"].isna().all()
        assert ic_df["ic"].between(-1, 1).all()


# ═══════════════════════════════════════════════════════════════════
# SCENARIO 10: Premium rate correctness (bug regression)
# ═══════════════════════════════════════════════════════════════════


class TestPremiumRateCorrectness:
    """Verify premium rate is computed correctly (regression test).

    Bug: compute_market_metrics was using change_pct instead of ret_next
    for the premium rate, which gave ~10% constant instead of the actual
    next-day return of limit-up stocks.
    """

    def test_premium_rate_basic(self):
        """Simple 2-day scenario with known values."""
        dates = pd.to_datetime(["2025-01-01", "2025-01-02"])
        df = pd.DataFrame({
            "symbol": ["A", "A", "B", "B"],
            "date": [dates[0], dates[1]] * 2,
            "change_pct": [10.0, -2.0, 10.0, 0.5],
            "is_limit_up": [1, 0, 1, 0],
            "is_limit_down": [0, 0, 0, 0],
            "amplitude": [10.0, 3.0, 10.0, 1.0],
            "turnover_rate": [5.0, 2.0] * 2,
            "amount": [1e8, 5e7] * 2,
        })
        df["ret_next"] = df.groupby("symbol")["change_pct"].shift(-1)
        daily = compute_market_metrics(df)
        assert pd.isna(daily.iloc[0]["premium_mean"]), \
            "Day 1 should have NaN premium (no prior limit-up stocks)"
        assert abs(daily.iloc[1]["premium_mean"] - (-0.75)) < 0.001, \
            f"Day 2 premium should be -0.75, got {daily.iloc[1]['premium_mean']}"

    def test_premium_rate_multi_day(self):
        """3 days with limit-up on different days."""
        dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        df = pd.DataFrame({
            "symbol": ["A", "A", "A", "B", "B", "B", "C", "C", "C"],
            "date": dates.tolist() * 3,
            "change_pct": [10.0, -2.0, 1.0, 10.0, 0.5, -1.0, 1.0, 10.0, 5.0],
            "is_limit_up": [1, 0, 0, 1, 0, 0, 0, 1, 0],
            "is_limit_down": [0, 0, 0] * 3,
            "amplitude": [10.0, 3.0, 2.0, 10.0, 1.0, 2.0, 2.0, 10.0, 5.0],
            "turnover_rate": [5.0, 2.0, 1.0] * 3,
            "amount": [1e8, 5e7, 3e7] * 3,
        })
        df["ret_next"] = df.groupby("symbol")["change_pct"].shift(-1)
        daily = compute_market_metrics(df)
        assert pd.isna(daily.iloc[0]["premium_mean"])
        assert abs(daily.iloc[1]["premium_mean"] - (-0.75)) < 0.001, \
            f"Day 2 premium should be -0.75, got {daily.iloc[1]['premium_mean']}"
        assert abs(daily.iloc[2]["premium_mean"] - 5.0) < 0.001, \
            f"Day 3 premium should be 5.0, got {daily.iloc[2]['premium_mean']}"

    def test_premium_rate_not_constant(self):
        """Premium rate should NOT be a constant ~10% (bug symptom)."""
        dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        df = pd.DataFrame({
            "symbol": ["A", "A", "B", "B", "C", "C"],
            "date": [dates[0], dates[1], dates[0], dates[2], dates[1], dates[2]],
            "change_pct": [10.0, -5.0, 9.5, 3.0, 10.0, -2.0],
            "is_limit_up": [1, 0, 1, 0, 1, 0],
            "is_limit_down": [0] * 6,
            "amplitude": [10.0, 5.0] * 3,
            "turnover_rate": [5.0, 2.0] * 3,
            "amount": [1e8, 5e7] * 3,
        })
        df["ret_next"] = df.groupby("symbol")["change_pct"].shift(-1)
        daily = compute_market_metrics(df)
        premiums = daily["premium_mean"].dropna()
        if len(premiums) >= 2:
            assert premiums.nunique() > 1, \
                f"Premium should vary across days, got constant: {premiums.tolist()}"
            assert not any(9.5 <= p <= 10.5 for p in premiums), \
                f"Premium should NOT be ~10% (bug symptom), got: {premiums.tolist()}"

    def test_premium_rate_with_missing_dates(self):
        """Premium handles stock-date gaps (B skips day 2)."""
        dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-03"])
        df = pd.DataFrame({
            "symbol": ["A", "A", "B", "B"],
            "date": [dates[0], dates[1], dates[0], dates[2]],
            "change_pct": [10.0, -2.0, 10.0, 3.0],
            "is_limit_up": [1, 0, 1, 0],
            "is_limit_down": [0, 0, 0, 0],
            "amplitude": [10.0, 3.0, 10.0, 3.0],
            "turnover_rate": [5.0, 2.0, 5.0, 2.0],
            "amount": [1e8, 5e7, 1e8, 5e7],
        })
        df["ret_next"] = df.groupby("symbol")["change_pct"].shift(-1)
        daily = compute_market_metrics(df)
        day2 = daily[daily["date"] == dates[1]]
        if len(day2) > 0:
            assert abs(day2.iloc[0]["premium_mean"] - 0.5) < 0.001, \
                f"Day 2 premium should be 0.5, got {day2.iloc[0]['premium_mean']}"

# ================================================================
# SCENARIO 11: Premium momentum factors - missing columns
# ================================================================


class TestComputePremiumMomentumMissingColumns:
    '''Edge cases: compute_premium_momentum_factors with missing columns in daily.

    The function accesses daily['premium_mean'], daily['limit_up_count'],
    daily['blast_rate'] directly. When any column is missing -> KeyError.
    '''

    def _make_daily(self):
        dates = pd.bdate_range("2025-01-02", periods=10)
        return pd.DataFrame({
            "date": dates,
            "premium_mean": [float(i) for i in range(10)],
            "limit_up_count": [50 + i for i in range(10)],
            "blast_rate": [0.1 + i * 0.05 for i in range(10)],
        })

    def _make_stock_df(self):
        dates = pd.bdate_range("2025-01-02", periods=10)
        return pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": dates,
            "change_pct": [1.0] * 10,
        })

    def test_missing_premium_mean(self):
        '''KeyError when premium_mean is absent from daily.'''
        daily = self._make_daily().drop(columns=["premium_mean"])
        df = self._make_stock_df()
        with pytest.raises(KeyError, match="premium_mean"):
            compute_premium_momentum_factors(df, daily)

    def test_missing_limit_up_count(self):
        '''KeyError when limit_up_count is absent from daily.'''
        daily = self._make_daily().drop(columns=["limit_up_count"])
        df = self._make_stock_df()
        with pytest.raises(KeyError, match="limit_up_count"):
            compute_premium_momentum_factors(df, daily)

    def test_missing_blast_rate(self):
        '''KeyError when blast_rate is absent from daily.'''
        daily = self._make_daily().drop(columns=["blast_rate"])
        df = self._make_stock_df()
        with pytest.raises(KeyError, match="blast_rate"):
            compute_premium_momentum_factors(df, daily)

    def test_missing_multiple_columns(self):
        '''KeyError when multiple columns are absent.'''
        daily = self._make_daily().drop(
            columns=["premium_mean", "limit_up_count", "blast_rate"]
        )
        df = self._make_stock_df()
        with pytest.raises(KeyError):
            compute_premium_momentum_factors(df, daily)

    def test_empty_daily_without_required_columns(self):
        '''Empty daily DataFrame missing columns -> KeyError (not silent NaN).'''
        daily = pd.DataFrame(columns=["date"])
        df = self._make_stock_df()
        with pytest.raises(KeyError):
            compute_premium_momentum_factors(df, daily)

    def test_daily_with_only_date(self):
        '''daily with only 'date' column -> KeyError on first access.'''
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
        })
        df = self._make_stock_df()
        with pytest.raises(KeyError):
            compute_premium_momentum_factors(df, daily)

    def test_empty_df_with_daily(self):
        '''Empty stock df + valid daily -> returns empty DataFrame.'''
        df = pd.DataFrame(columns=["symbol", "date", "change_pct"])
        daily = self._make_daily()
        result = compute_premium_momentum_factors(df, daily)
        assert len(result) == 0
        assert "premium_trend" in result.columns
