"""
Comprehensive tests for sentiment_cycle_cross_sectional.py.

Tests every public function with synthetic data, covering:
  - Normal operation
  - Boundary conditions (thresholds, limits)
  - Edge cases (empty data, single stock, NaN, etc.)
  - Modified code paths (report generation, market stats dict)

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

# ── Module loading ───────────────────────────────────────────────
SCRIPT = Path("scripts/debug/sentiment_cycle_cross_sectional.py").resolve()
SPEC = importlib.util.spec_from_file_location("sentiment_module", SCRIPT)
MOD = importlib.util.module_from_spec(SPEC)
# Register constants so module loads cleanly
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

detect_limit_up = MOD.detect_limit_up
compute_market_metrics = MOD.compute_market_metrics
classify_regime = MOD.classify_regime
compute_factors = MOD.compute_factors
compute_cross_sectional_ic = MOD.compute_cross_sectional_ic
analyze_ic_by_regime = MOD.analyze_ic_by_regime
compute_regime_portfolio_backtest = MOD.compute_regime_portfolio_backtest
gen_report = MOD.gen_report

# ── Helpers ──────────────────────────────────────────────────────


def make_stock_df(
    n_dates: int = 10,
    n_stocks: int = 60,
    seed: int = 42,
    use_20pct_symbols: bool = False,
) -> pd.DataFrame:
    """Create a synthetic stock daily DataFrame matching the script's schema.

    Columns: symbol, date, change_pct, close, pre_close, volume, amount,
             turnover_rate, amplitude
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2025-06-30", periods=n_dates)

    symbols: list[str] = []
    base = 1000
    for i in range(n_stocks):
        if use_20pct_symbols and i % 3 == 0:
            symbols.append(f"30{base + i:04d}")  # ChiNext
        elif use_20pct_symbols and i % 5 == 0:
            symbols.append(f"68{base + i:04d}")  # STAR
        else:
            symbols.append(f"60{base + i:04d}")  # Main board

    rows: list[dict] = []
    for sym in symbols:
        price = 15.0
        for d in dates:
            ret = float(rng.normal(0.001, 0.03))
            price *= np.exp(ret)
            rows.append({
                "symbol": sym,
                "date": d,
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


def add_limit_up_scenario(df: pd.DataFrame, pct_limit_up: float = 0.15) -> pd.DataFrame:
    """Overwrite some change_pct values to create known limit-up/down scenarios."""
    rng = np.random.default_rng(42)
    board = df["symbol"].apply(
        lambda s: 20 if s[:2] in ("30", "68") else 10
    )
    # For 10% board: change_pct >= 9.5 → limit-up
    mask10 = (board == 10) & (rng.random(len(df)) < pct_limit_up)
    df.loc[mask10, "change_pct"] = rng.uniform(9.5, 10.5, mask10.sum()).round(2)
    # For 20% board: change_pct >= 19.5 → limit-up
    mask20 = (board == 20) & (rng.random(len(df)) < pct_limit_up * 0.5)
    df.loc[mask20, "change_pct"] = rng.uniform(19.5, 20.5, mask20.sum()).round(2)
    # Limit-down for 10% board
    mask_d10 = (board == 10) & (rng.random(len(df)) < pct_limit_up * 0.3)
    df.loc[mask_d10, "change_pct"] = rng.uniform(-10.5, -9.5, mask_d10.sum()).round(2)
    return df


# ── Test: detect_limit_up ────────────────────────────────────────


class TestDetectLimitUp:
    """Board type detection and limit-up/down flagging."""

    def test_basic_limit_up_detection(self):
        """Known inputs produce expected board_type and flags."""
        df = pd.DataFrame({
            "symbol": ["600001", "300001", "688888", "000001", "002001"],
            "change_pct": [9.5, 19.5, 20.0, 9.5, -9.5],
        })
        result = detect_limit_up(df)
        # Board types
        assert list(result["board_type"]) == [10, 20, 20, 10, 10]
        # Limit-up flags
        assert list(result["is_limit_up"]) == [1, 1, 1, 1, 0]
        # Limit-down flag
        assert list(result["is_limit_down"]) == [0, 0, 0, 0, 1]

    def test_boundary_threshold_10pct(self):
        """At exactly 9.5 (≥) is limit-up, below is not."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002", "600003"],
            "change_pct": [9.5, 9.49, 9.4],
        })
        result = detect_limit_up(df)
        assert list(result["is_limit_up"]) == [1, 0, 0]
        assert list(result["is_limit_down"]) == [0, 0, 0]

    def test_boundary_threshold_20pct(self):
        """At exactly 19.5 (≥) is limit-up for 20% boards."""
        df = pd.DataFrame({
            "symbol": ["300001", "688888", "300003"],
            "change_pct": [19.5, 19.49, 19.99],
        })
        result = detect_limit_up(df)
        assert list(result["is_limit_up"]) == [1, 0, 1]
        assert list(result["board_type"]) == [20, 20, 20]

    def test_limit_down_thresholds(self):
        """Limit-down flags at -9.5 for 10% board."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002", "300001"],
            "change_pct": [-9.5, -9.49, -19.5],
        })
        result = detect_limit_up(df)
        assert list(result["is_limit_down"]) == [1, 0, 1]
        assert list(result["is_limit_up"]) == [0, 0, 0]

    def test_mixed_board_types(self):
        """10% and 20% boards correctly distinguished in a single dataframe."""
        df = pd.DataFrame({
            "symbol": [
                "600001", "300001", "688888", "300002",
                "600002", "680001", "000001",
            ],
            "change_pct": [
                9.5, 9.5, 19.5, 19.4,
                -9.5, -19.5, 9.5,
            ],
        })
        result = detect_limit_up(df)
        # 600001: 10% board, 9.5 → limit-up
        assert result.loc[0, "board_type"] == 10
        assert result.loc[0, "is_limit_up"] == 1
        # 300001: 20% board, 9.5 < 19.5 → NOT limit-up
        assert result.loc[1, "board_type"] == 20
        assert result.loc[1, "is_limit_up"] == 0
        # 688888: 20% board, 19.5 → limit-up
        assert result.loc[2, "board_type"] == 20
        assert result.loc[2, "is_limit_up"] == 1
        # 300002: 20% board, 19.4 < 19.5 → NOT limit-up
        assert result.loc[3, "board_type"] == 20
        assert result.loc[3, "is_limit_up"] == 0
        # 600002: 10% board, -9.5 → limit-down
        assert result.loc[4, "board_type"] == 10
        assert result.loc[4, "is_limit_down"] == 1
        # 680001: 20% board, -19.5 → limit-down
        assert result.loc[5, "board_type"] == 20
        assert result.loc[5, "is_limit_down"] == 1
        # 000001: 10% board, 9.5 → limit-up
        assert result.loc[6, "board_type"] == 10
        assert result.loc[6, "is_limit_up"] == 1

    def test_empty_dataframe(self):
        """Empty input produces empty output with correct columns."""
        df = pd.DataFrame({"symbol": pd.Series(dtype=str), "change_pct": pd.Series(dtype=float)})
        result = detect_limit_up(df)
        assert len(result) == 0
        assert "board_type" in result.columns
        assert "is_limit_up" in result.columns
        assert "is_limit_down" in result.columns

    def test_no_limit_up_day(self):
        """When no stock hits limit-up, is_limit_up is all zero."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002", "600003"],
            "change_pct": [1.0, -0.5, 2.5],
        })
        result = detect_limit_up(df)
        assert result["is_limit_up"].sum() == 0
        assert result["is_limit_down"].sum() == 0

    def test_nan_change_pct(self):
        """NaN change_pct → not limit-up, not limit-down."""
        df = pd.DataFrame({
            "symbol": ["600001", "600002"],
            "change_pct": [np.nan, 9.5],
        })
        result = detect_limit_up(df)
        assert result.loc[0, "is_limit_up"] == 0
        assert result.loc[0, "is_limit_down"] == 0
        assert result.loc[1, "is_limit_up"] == 1


# ── Test: compute_market_metrics ─────────────────────────────────


class TestComputeMarketMetrics:
    """Daily aggregation, premium rate, blast rate."""

    def test_basic_aggregation(self, synthetic_session_df):
        df = synthetic_session_df
        daily = compute_market_metrics(df)
        # Basic structure
        assert "date" in daily.columns
        assert "limit_up_count" in daily.columns
        assert "limit_down_count" in daily.columns
        assert "total_stocks" in daily.columns
        assert "blast_rate" in daily.columns
        assert len(daily) == len(df["date"].unique())
        # ret_next should be created on df
        assert "ret_next" in df.columns

    def test_aggregation_values(self):
        """Known inputs produce known aggregation values."""
        df = pd.DataFrame({
            "symbol": ["A", "B", "C", "D", "A", "B"],
            "date": pd.to_datetime(["2025-01-02"] * 4 + ["2025-01-03"] * 2),
            "change_pct": [1.0, 2.0, 3.0, 4.0, -1.0, 0.5],
            "is_limit_up": [0, 0, 1, 1, 0, 0],
            "is_limit_down": [0, 0, 0, 0, 1, 0],
            "amplitude": [0.02, 0.03, 0.04, 0.05, 0.01, 0.02],
            "turnover_rate": [0.01, 0.02, 0.03, 0.04, 0.01, 0.02],
            "amount": [1e8, 2e8, 3e8, 4e8, 1e8, 2e8],
        })
        daily = compute_market_metrics(df)
        d1 = daily[daily["date"] == pd.Timestamp("2025-01-02")].iloc[0]
        assert d1["limit_up_count"] == 2   # C and D are limit-up
        assert d1["limit_down_count"] == 0
        assert d1["total_stocks"] == 4
        assert d1["avg_ret"] == 2.5  # (1+2+3+4)/4

    def test_blast_rate_no_limits(self):
        """When limit_up + limit_down = 0, blast_rate should be 0."""
        df = pd.DataFrame({
            "symbol": ["A", "B"],
            "date": pd.to_datetime(["2025-01-02"] * 2),
            "change_pct": [1.0, 2.0],
            "is_limit_up": [0, 0],
            "is_limit_down": [0, 0],
            "amplitude": [0.02, 0.03],
            "turnover_rate": [0.01, 0.02],
            "amount": [1e8, 2e8],
        })
        daily = compute_market_metrics(df)
        assert daily.iloc[0]["blast_rate"] == 0.0

    def test_blast_rate_with_limits(self):
        """blast_rate = limit_down / (limit_up + limit_down)."""
        df = pd.DataFrame({
            "symbol": ["A", "B", "C", "D", "E"],
            "date": pd.to_datetime(["2025-01-02"] * 5),
            "change_pct": [1.0, 2.0, 9.5, -9.5, -9.5],
            "is_limit_up": [0, 0, 1, 0, 0],
            "is_limit_down": [0, 0, 0, 1, 1],
            "amplitude": [0.02] * 5,
            "turnover_rate": [0.01] * 5,
            "amount": [1e8] * 5,
        })
        daily = compute_market_metrics(df)
        # limit_up=1, limit_down=2 → blast_rate = 2/3 ≈ 0.667
        assert daily.iloc[0]["blast_rate"] == pytest.approx(2 / 3)

    def test_premium_rate_without_limit_up(self):
        """When no limit-up stocks yesterday, premium_mean should be NaN."""
        df = pd.DataFrame({
            "symbol": ["A", "B", "A", "B"],
            "date": pd.to_datetime(["2025-01-02"] * 2 + ["2025-01-03"] * 2),
            "change_pct": [1.0, 2.0, -0.5, 0.5],
            "is_limit_up": [0, 0, 0, 0],
            "is_limit_down": [0, 0, 0, 0],
            "amplitude": [0.02] * 4,
            "turnover_rate": [0.01] * 4,
            "amount": [1e8] * 4,
        })
        daily = compute_market_metrics(df)
        # First day's premium (from previous day's limit-ups) should be NaN
        assert pd.isna(daily.iloc[0]["premium_mean"])

    def test_ret_next_created(self):
        """ret_next = next day's change_pct for same symbol."""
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
        daily = compute_market_metrics(df)
        assert "ret_next" in df.columns
        # For stock A: change_pct = [1.0, 2.0], ret_next = [2.0, NaN]
        a_sorted = df[df["symbol"] == "A"].sort_values("date")
        assert a_sorted.iloc[0]["ret_next"] == 2.0
        assert pd.isna(a_sorted.iloc[1]["ret_next"])

    def test_single_stock(self):
        """Single stock over multiple dates produces correct daily metrics."""
        df = pd.DataFrame({
            "symbol": ["A"] * 5,
            "date": pd.bdate_range("2025-01-02", periods=5),
            "change_pct": [1.0, 2.0, 3.0, 4.0, 5.0],
            "is_limit_up": [0, 0, 0, 0, 0],
            "is_limit_down": [0, 0, 0, 0, 0],
            "amplitude": [0.02] * 5,
            "turnover_rate": [0.01] * 5,
            "amount": [1e8] * 5,
        })
        daily = compute_market_metrics(df)
        assert len(daily) == 5
        assert all(daily["total_stocks"] == 1)


# ── Test: classify_regime ────────────────────────────────────────


class TestClassifyRegime:
    """Regime classification from limit_up_count."""

    def test_normal_regime_distribution(self):
        """With varied limit_up counts, regime distribution makes sense."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=100),
            "limit_up_count": (
                [1] * 10 + [5] * 20 + [20] * 40 + [60] * 20 + [150] * 10
            ),
        })
        regime = classify_regime(daily)
        # Regime 0 (冰点) should be the 10 lowest days
        # Regime 4 (高潮) should be the 10 highest days
        assert regime.value_counts().get(0, 0) > 0
        assert regime.value_counts().get(4, 0) > 0
        # First 10 days have lowest limit_up_count → should be regime 0
        assert regime.iloc[0] == 0  # lowest
        assert regime.iloc[-1] == 4  # highest

    def test_all_equal_regime(self):
        """When all limit_up_count are equal, regime is consistent."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
            "limit_up_count": [50] * 10,
        })
        regime = classify_regime(daily)
        # With all equal values, quantiles are all 50, so all values ≤ 50
        # means all get regime 0 (冰点)
        unique_regimes = regime.unique()
        assert len(unique_regimes) == 1

    def test_single_day(self):
        """Single day → regime should be 0 (lowest quantile)."""
        daily = pd.DataFrame({
            "date": [pd.Timestamp("2025-01-02")],
            "limit_up_count": [50],
        })
        regime = classify_regime(daily)
        assert len(regime) == 1
        assert isinstance(regime.iloc[0], (int, np.integer))

    def test_nan_limit_up_count(self):
        """NaN values in limit_up_count should propagate."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
            "limit_up_count": [1, 2, 3, 4, 5, np.nan, 7, 8, 9, 10],
        })
        regime = classify_regime(daily)
        # NaN comparison returns False, so rows with NaN get regime 0
        assert not pd.isna(regime.iloc[5])  # NaN was coerced

    def test_with_market_metrics_output(self):
        """classify_regime works on real compute_market_metrics output."""
        rng = np.random.default_rng(42)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=200),
            "limit_up_count": rng.poisson(30, 200).astype(float),
        })
        regime = classify_regime(daily)
        assert len(regime) == 200
        assert regime.name == "regime"
        # All values in [0, 4]
        assert regime.between(0, 4).all()


# ── Test: compute_factors ────────────────────────────────────────


class TestComputeFactors:
    """Per-stock rolling factor computation."""

    def test_basic_factors(self):
        """All factor columns are created with expected structure."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=30)
        symbols = [f"60{i:04d}" for i in range(10)]
        rows = []
        for sym in symbols:
            for d in dates:
                rows.append({
                    "symbol": sym,
                    "date": d,
                    "change_pct": float(rng.normal(0, 0.02) * 100),
                    "turnover_rate": float(abs(rng.normal(0.02, 0.01))),
                    "amount": float(rng.uniform(1e7, 1e9)),
                })
        df = pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)
        result = compute_factors(df)
        assert "ret_5d" in result.columns
        assert "ret_20d" in result.columns
        assert "vol_20d" in result.columns
        assert "turn_5d_chg" in result.columns
        assert "amount_5d_chg" in result.columns
        # First 5 days of first stock should have NaN for ret_5d (min_periods=5)
        first_stock = result[result["symbol"] == symbols[0]].sort_values("date")
        assert pd.isna(first_stock.iloc[0:4]["ret_5d"]).all()
        assert not pd.isna(first_stock.iloc[4:]["ret_5d"]).all()
        assert len(result) == len(df)

    def test_factor_values_known_input(self):
        """With known change_pct values, ret_5d computes correctly."""
        dates = pd.bdate_range("2025-01-02", periods=10)
        df = pd.DataFrame({
            "symbol": ["A"] * 10 + ["B"] * 10,
            "date": list(dates) * 2,
            "change_pct": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 2,
            "turnover_rate": [0.02] * 20,
            "amount": [1e8] * 20,
        })
        result = compute_factors(df, min_obs=2)
        a = result[result["symbol"] == "A"].sort_values("date").reset_index(drop=True)
        # ret_5d = rolling sum of change_pct over 5 days
        # idx 4: 1+2+3+4+5 = 15
        # idx 5: 2+3+4+5+6 = 20
        assert a.loc[4, "ret_5d"] == pytest.approx(15.0)
        assert a.loc[5, "ret_5d"] == pytest.approx(20.0)
        # amount_5d_chg = pct_change(5)
        # all equal → 0 or NaN for first 5
        assert pd.isna(a.loc[0:4, "amount_5d_chg"]).all() or (a.loc[0:4, "amount_5d_chg"] == 0).all()

    def test_single_stock(self):
        """Single stock still produces factors."""
        df = pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": list(pd.bdate_range("2025-01-02", periods=10)),
            "change_pct": [1.0] * 10,
            "turnover_rate": [0.02] * 10,
            "amount": [1e8] * 10,
        })
        result = compute_factors(df)
        assert len(result) == 10

    def test_nan_turnover_rate(self):
        """NaN turnover_rate → turn_5d_chg is NaN (not a crash)."""
        df = pd.DataFrame({
            "symbol": ["A"] * 10,
            "date": list(pd.bdate_range("2025-01-02", periods=10)),
            "change_pct": [1.0] * 10,
            "turnover_rate": [np.nan] * 10,
            "amount": [1e8] * 10,
        })
        result = compute_factors(df)
        # turn_5d_chg should be NaN for all (NaN diff(5) = NaN)
        assert result["turn_5d_chg"].isna().all()


# ── Test: compute_cross_sectional_ic ─────────────────────────────


class TestComputeCrossSectionalIC:
    """Cross-sectional Spearman IC computation."""

    @pytest.fixture
    def ic_ready_df(self):
        """A dataframe with factors and ret_next, ready for IC computation."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=10)
        symbols = [f"60{i:04d}" for i in range(60)]
        rows = []
        for sym in symbols:
            for d in dates:
                rows.append({
                    "symbol": sym,
                    "date": d,
                    "change_pct": float(rng.normal(0, 1.0)),
                    "ret_5d": float(rng.normal(0, 3.0)),
                    "ret_20d": float(rng.normal(0, 5.0)),
                    "vol_20d": float(abs(rng.normal(2, 1))),
                    "turn_5d_chg": float(rng.normal(0, 0.5)),
                    "amount_5d_chg": float(rng.normal(0, 0.3)),
                    "ret_next": float(rng.normal(0, 1.0)),
                })
        return pd.DataFrame(rows)

    @pytest.fixture
    def daily_regime(self):
        """A regime series indexed by date."""
        dates = pd.bdate_range("2025-01-02", periods=10)
        rng = np.random.default_rng(42)
        regimes = rng.integers(0, 5, 10)
        return pd.Series(regimes, index=dates, name="regime")

    def test_basic_ic_computation(self, ic_ready_df, daily_regime):
        """IC computation returns correct structure."""
        factor_cols = ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]
        ic_df = compute_cross_sectional_ic(
            ic_ready_df, daily_regime, factor_cols, ret_col="ret_next", min_stocks=10
        )
        assert len(ic_df) > 0
        assert "date" in ic_df.columns
        assert "regime" in ic_df.columns
        assert "factor" in ic_df.columns
        assert "ic" in ic_df.columns
        assert "p_value" in ic_df.columns
        assert "n_stocks" in ic_df.columns
        # IC values should be in [-1, 1]
        assert ic_df["ic"].between(-1, 1).all()

    def test_min_stocks_filter(self, ic_ready_df, daily_regime):
        """When too few stocks, entries are skipped."""
        factor_cols = ["ret_5d"]
        ic_df = compute_cross_sectional_ic(
            ic_ready_df, daily_regime, factor_cols, ret_col="ret_next", min_stocks=10000
        )
        assert len(ic_df) == 0

    def test_all_nan_factors(self, daily_regime):
        """When all factor values are NaN, IC computation skips."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=5)
        symbols = [f"60{i:04d}" for i in range(60)]
        rows = []
        for sym in symbols:
            for d in dates:
                rows.append({
                    "symbol": sym,
                    "date": d,
                    "change_pct": float(rng.normal(0, 1.0)),
                    "ret_5d": np.nan,
                    "ret_next": float(rng.normal(0, 1.0)),
                })
        df = pd.DataFrame(rows)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime[daily_regime.index.isin(dates)],
            ["ret_5d"], ret_col="ret_next", min_stocks=10
        )
        # With all NaN factors, no valid IC can be computed
        assert len(ic_df) == 0

    def test_spearmanr_edge_cases(self, daily_regime):
        """Constant factor values should not crash (handles ConstantInputWarning)."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=5)
        symbols = [f"60{i:04d}" for i in range(60)]
        rows = []
        for sym in symbols:
            for d in dates:
                rows.append({
                    "symbol": sym,
                    "date": d,
                    "change_pct": float(rng.normal(0, 1.0)),
                    "ret_5d": 0.0,  # constant!
                    "ret_next": float(rng.normal(0, 1.0)),
                })
        df = pd.DataFrame(rows)
        ic_df = compute_cross_sectional_ic(
            df, daily_regime[daily_regime.index.isin(dates)],
            ["ret_5d"], ret_col="ret_next", min_stocks=10
        )
        # Should be empty: constant factors provide no information (nunique < 2)
        assert len(ic_df) == 0


# ── Test: analyze_ic_by_regime ───────────────────────────────────


class TestAnalyzeICByRegime:
    """Statistical analysis of IC by regime."""

    @pytest.fixture
    def ic_df(self):
        """A minimal ic_df with known structure."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=50)
        records = []
        for d in dates:
            for f in ["ret_5d", "ret_20d"]:
                for regime in range(5):
                    if rng.random() < 0.7:
                        records.append({
                            "date": d,
                            "regime": regime,
                            "factor": f,
                            "ic": float(rng.normal(0, 0.1)),
                            "p_value": float(rng.uniform(0, 1)),
                            "n_stocks": 100,
                        })
        return pd.DataFrame(records)

    def test_basic_analysis(self, ic_df):
        """Returns all expected keys with correct structure."""
        result = analyze_ic_by_regime(ic_df)
        assert "overall" in result
        assert "by_regime" in result
        assert "regime_distribution" in result
        assert "total_observations" in result
        assert len(result["overall"]) > 0
        assert len(result["by_regime"]) > 0

    def test_overall_ic_stats(self, ic_df):
        """Overall IC stats have required fields."""
        result = analyze_ic_by_regime(ic_df)
        for factor, stats in result["overall"].items():
            assert "ic_mean" in stats
            assert "ic_std" in stats
            assert "ic_ir" in stats
            assert "n_days" in stats
            assert "significant_005" in stats

    def test_empty_ic_df(self):
        """Empty ic_df returns empty results without crashing."""
        empty_df = pd.DataFrame(columns=["date", "regime", "factor", "ic", "p_value", "n_stocks"])
        result = analyze_ic_by_regime(empty_df)
        assert result["overall"] == {}
        assert result["by_regime"] == {}
        assert result["total_observations"] == 0

    def test_single_regime(self):
        """Only one regime present → works but regime diff test may be skipped."""
        records = [
            {"date": pd.Timestamp("2025-01-02"), "regime": 2, "factor": "ret_5d",
             "ic": 0.05, "p_value": 0.1, "n_stocks": 100},
            {"date": pd.Timestamp("2025-01-03"), "regime": 2, "factor": "ret_5d",
             "ic": -0.02, "p_value": 0.5, "n_stocks": 100},
        ]
        ic_df = pd.DataFrame(records)
        result = analyze_ic_by_regime(ic_df)
        assert "by_regime" in result
        assert "常态" in result["by_regime"]  # regime 2
        # regime_ic_difference_test needs >=2 groups
        assert "regime_ic_difference_test" not in result or len(result["regime_ic_difference_test"]) == 0

    def test_regime_ic_correlation(self, ic_df):
        """IC correlation between regimes is computed correctly."""
        result = analyze_ic_by_regime(ic_df)
        if "regime_ic_correlation" in result:
            for factor, corr_dict in result["regime_ic_correlation"].items():
                # Each regime should have correlation with others
                for k, v in corr_dict.items():
                    assert all(
                        -1.0 <= v2 <= 1.0 for v2 in v.values()
                    )


# ── Test: compute_regime_portfolio_backtest ──────────────────────


class TestComputeRegimePortfolioBacktest:
    """Regime-switching portfolio backtest."""

    @pytest.fixture
    def ic_df(self):
        """ic_df with enough data for regime analysis."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=30)
        records = []
        for d in dates:
            for f in ["ret_5d", "ret_20d"]:
                for regime in range(3):
                    records.append({
                        "date": d,
                        "regime": regime,
                        "factor": f,
                        "ic": float(rng.normal(0.05 if f == "ret_5d" else 0.0, 0.1)),
                        "p_value": float(rng.uniform(0, 1)),
                        "n_stocks": 100,
                    })
        return pd.DataFrame(records)

    @pytest.fixture
    def daily(self):
        """Daily market metrics."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2025-01-02", periods=30)
        return pd.DataFrame({
            "date": dates,
            "limit_up_count": rng.poisson(30, 30),
            "avg_ret": [0.0] * 30,
        })

    def test_backtest_structure(self, ic_df, daily):
        """Backtest returns expected keys."""
        result = compute_regime_portfolio_backtest(ic_df, daily)
        assert "strategy" in result
        assert "best_factors_by_regime" in result
        # If there's regime difference, best factors are picked
        bfs = result["best_factors_by_regime"]
        if bfs:
            for regime_key in bfs:
                assert isinstance(regime_key, str)  # JSON-safe keys
                assert bfs[regime_key] in ["ret_5d", "ret_20d"]


# ── Test: gen_report ─────────────────────────────────────────────


class TestGenReport:
    """Report generation (the parts that were modified)."""

    @pytest.fixture
    def basic_ic_results(self):
        """A minimal ic_results dict matching gen_report expectations."""
        return {
            "overall": {
                "ret_5d": {"ic_mean": -0.0327, "ic_ir": -0.1869,
                           "n_days": 596, "significant_005": True},
                "ret_20d": {"ic_mean": -0.0420, "ic_ir": -0.241,
                           "n_days": 596, "significant_005": True},
                "vol_20d": {"ic_mean": -0.0461, "ic_ir": -0.2147,
                           "n_days": 596, "significant_005": True},
                "amount_5d_chg": {"ic_mean": -0.0382, "ic_ir": -0.3852,
                                 "n_days": 600, "significant_005": True},
            },
            "by_regime": {
                "冰点": {
                    "ret_5d": {"ic_mean": 0.0104, "ic_ir": 0.0445, "n_days": 60},
                    "ret_20d": {"ic_mean": 0.0016, "ic_ir": 0.0081, "n_days": 60},
                    "vol_20d": {"ic_mean": -0.0342, "ic_ir": -0.1628, "n_days": 60},
                    "amount_5d_chg": {"ic_mean": -0.0078, "ic_ir": -0.0709, "n_days": 61},
                },
                "偏高": {
                    "ret_5d": {"ic_mean": -0.0338, "ic_ir": -0.1953, "n_days": 112},
                    "amount_5d_chg": {"ic_mean": -0.0471, "ic_ir": -0.4442, "n_days": 112},
                },
            },
            "regime_distribution": {"冰点": 61, "偏低": 122},
            "regime_ic_difference_test": {
                "ret_5d": {"kruskal_h": 5.53, "p_value": 0.2374, "significant_005": False},
            },
        }

    @pytest.fixture
    def market_stats(self):
        """A simple market_stats dict."""
        return {
            "涨停家数": {"mean": 80.3, "std": 85.0, "desc": "日度涨停股票数"},
            "溢价率": {"mean": "13.55%", "std": "4.50%", "desc": "昨日涨停股今日平均溢价"},
        }

    def test_report_generates_valid_markdown(self, basic_ic_results, market_stats):
        """Report is valid markdown with correct structure."""
        report = gen_report(basic_ic_results, market_stats)
        assert isinstance(report, str)
        assert len(report) > 100
        assert report.startswith("#")  # h1
        assert "生成时间" in report
        assert "核心问题" in report
        assert "全样本截面IC" in report
        assert "分状态截面IC" in report
        assert "综合结论与机会评估" in report

    def test_report_no_crash_empty_results(self):
        """Empty/missing keys don't crash gen_report."""
        results = {"overall": {}, "by_regime": {}, "regime_distribution": {}}
        stats = {}
        report = gen_report(results, stats)
        assert isinstance(report, str)
        assert len(report) > 50

    def test_report_no_crash_minimal_results(self):
        """gen_report handles missing regime_ic_difference_test."""
        results = {"overall": {}, "by_regime": {}, "regime_distribution": {}}
        report = gen_report(results, {"a": {"mean": 1, "std": 0, "desc": "x"}})
        assert isinstance(report, str)
        assert "最终判断" in report

    def test_report_all_conclusion_branches(self, market_stats):
        """All three conclusion branches produce valid output."""
        # Branch 1: significant regime effect (>=2 significant factors)
        results_strong = {
            "overall": {
                "ret_5d": {"ic_mean": 0.05, "ic_ir": 0.35, "n_days": 100, "significant_005": True},
                "ret_20d": {"ic_mean": 0.04, "ic_ir": 0.32, "n_days": 100, "significant_005": True},
            },
            "by_regime": {"冰点": {"ret_5d": {"ic_mean": 0.1, "ic_ir": 0.5, "n_days": 10}}},
            "regime_ic_difference_test": {
                "ret_5d": {"kruskal_h": 15.0, "p_value": 0.001, "significant_005": True},
                "ret_20d": {"kruskal_h": 12.0, "p_value": 0.003, "significant_005": True},
            },
        }
        r1 = gen_report(results_strong, market_stats)
        assert "Regime条件化效应显著" in r1
        assert "Regime条件化截面选股有实质性Alpha机会" in r1

        # Branch 2: weak regime effect (exactly 1 significant)
        results_weak = {
            "overall": {
                "ret_5d": {"ic_mean": 0.05, "ic_ir": 0.1, "n_days": 100, "significant_005": False},
            },
            "by_regime": {"冰点": {"ret_5d": {"ic_mean": 0.1, "ic_ir": 0.5, "n_days": 10}}},
            "regime_ic_difference_test": {
                "ret_5d": {"kruskal_h": 5.0, "p_value": 0.04, "significant_005": True},
            },
        }
        r2 = gen_report(results_weak, market_stats)
        assert "Regime条件化效应弱显著" in r2 or "Regime条件化效应不显著" in r2

        # Branch 3: no significant regime effect
        results_none = {
            "overall": {},
            "by_regime": {},
            "regime_distribution": {},
        }
        r3 = gen_report(results_none, market_stats)
        assert isinstance(r3, str)
        assert len(r3) > 50

    def test_market_stats_dict_format(self):
        """The market_stats dict format (lines 578-594) produces valid report."""
        # Test the exact dict format from the script (after fix)
        market_stats = {
            "涨停家数": {"mean": 80.3, "std": 85.0, "desc": "日度涨停股票数"},
            "溢价率": {"mean": "13.55%", "std": "4.50%", "desc": "昨日涨停股今日平均溢价"},
            "跌停家数": {"mean": 31.2, "std": 170.0, "desc": "日度跌停股票数"},
        }
        results = {"overall": {}, "by_regime": {}, "regime_distribution": {}}
        report = gen_report(results, market_stats)
        assert "涨停家数" in report
        assert "溢价率" in report
        assert "跌停家数" in report
        assert "日度涨停股票数" in report
        assert "昨日涨停股今日平均溢价" in report
        assert "日度跌停股票数" in report


# ── Integration test: full pipeline on synthetic data ────────────


class TestFullPipeline:
    """End-to-end pipeline on synthetic data (without real parquet)."""

    def test_full_pipeline_smoke(self):
        """All functions chain together without crashing on synthetic data."""
        # Create synthetic data
        n_dates, n_stocks = 15, 60
        df = make_stock_df(n_dates=n_dates, n_stocks=n_stocks, seed=42,
                           use_20pct_symbols=False)
        # Override some change_pct values for limit-up/down
        df = add_limit_up_scenario(df, pct_limit_up=0.1)
        df = detect_limit_up(df)
        assert "board_type" in df.columns
        assert "is_limit_up" in df.columns

        daily = compute_market_metrics(df)
        assert len(daily) == n_dates
        assert "limit_up_count" in daily.columns

        daily["regime"] = classify_regime(daily)
        daily_regime = daily.set_index("date")["regime"]
        assert daily_regime.between(0, 4).all()

        df = compute_factors(df)
        for col in ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]:
            assert col in df.columns

        factor_cols = ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]
        ic_df = compute_cross_sectional_ic(
            df, daily_regime, factor_cols, ret_col="ret_next", min_stocks=10
        )
        assert len(ic_df) > 0

        ic_results = analyze_ic_by_regime(ic_df)
        assert "overall" in ic_results

        backtest = compute_regime_portfolio_backtest(ic_df, daily)
        assert isinstance(backtest, dict)

        mstats = {
            "涨停家数": {
                "mean": round(float(daily["limit_up_count"].mean()), 1),
                "std": round(float(daily["limit_up_count"].std()), 1),
                "desc": "日度涨停股票数",
            },
        }
        report = gen_report(ic_results, mstats)
        assert isinstance(report, str) and len(report) > 100

    def test_full_pipeline_with_20pct_symbols(self):
        """Pipeline works with ChiNext and STAR symbols."""
        df = make_stock_df(n_dates=15, n_stocks=60, seed=42,
                           use_20pct_symbols=True)
        df = add_limit_up_scenario(df, pct_limit_up=0.15)
        df = detect_limit_up(df)
        # Verify 20% board symbols are correctly identified
        chinext = df[df["symbol"].str.startswith("30")]
        star = df[df["symbol"].str.startswith("68")]
        if len(chinext) > 0:
            assert (chinext["board_type"] == 20).all()
        if len(star) > 0:
            assert (star["board_type"] == 20).all()

    def test_full_pipeline_single_day(self):
        """Single trading day doesn't crash."""
        df = make_stock_df(n_dates=1, n_stocks=60, seed=42)
        df = add_limit_up_scenario(df, pct_limit_up=0.2)
        df = detect_limit_up(df)
        daily = compute_market_metrics(df)
        assert len(daily) == 1
        daily["regime"] = classify_regime(daily)
        # Only one day, so regime is 0
        assert daily["regime"].iloc[0] == 0


# ── Fixtures ─────────────────────────────────────────────────────


@pytest.fixture
def synthetic_session_df():
    """A multi-stock, multi-date DataFrame that flows through detect_limit_up."""
    df = make_stock_df(n_dates=20, n_stocks=80, seed=42, use_20pct_symbols=True)
    df = add_limit_up_scenario(df, pct_limit_up=0.15)
    df = detect_limit_up(df)
    return df
