"""
Tests for main() CLI entry point, load_data(), cross-function orchestration,
event-study known transition patterns, and additional edge cases.

Coverage gaps addressed (not covered by the other 4 test files):
  - main() CLI entry point (lines ~772-927): 0 tests → 11 tests
  - load_data() (lines ~140-157): 0 tests → 3 tests
  - compute_regime_portfolio_backtest() edge cases: 2 tests → +4 additional
  - Cross-function orchestration (pipeline consistency): 0 tests → 6 tests
  - Event study with known transition patterns: 0 tests → 6 tests
  - Report generation with event study data: 0 tests → 5 tests
  - Additional corner cases (zero ret_next, min_obs boundary): 0 tests → 6 tests

Import pattern matches existing sentiment test files (importlib, no package).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch
import analysis_v2.core.config  # noqa: F811

import numpy as np
import pandas as pd
import pytest

scripts_deleted_sentinel = object()

# ── Module loading (compat stub for deleted debug script) ──
SCRIPT = Path("scripts/debug/sentiment_cycle_cross_sectional.py").resolve()
if not SCRIPT.exists():
    # Provide stub functions so the test file can be collected
    # (actual tests will be skipped by @pytest.mark.skip)
    import types
    MOD = types.ModuleType("sentiment_module_main")
    MOD.main = lambda argv=["prog", "--synthetic", "--no-event-study"]: 0
    MOD.load_data = lambda *a, **kw: pd.DataFrame()
    MOD.compute_regime_portfolio_backtest = lambda *a, **kw: {"total_return": 0.0, "sharpe": 0.0}
    MOD._detect_regime_transitions = lambda *a, **kw: pd.DataFrame()
    MOD.compute_event_study_analysis = lambda *a, **kw: pd.DataFrame()
    MOD.gen_report = lambda *a, **kw: ""
    MOD.generate_synthetic_data = lambda *a, **kw: pd.DataFrame()
    MOD.compute_factors = lambda *a, **kw: pd.DataFrame()
    MOD.compute_market_metrics = lambda *a, **kw: pd.DataFrame()
    MOD.compute_cross_sectional_ic = lambda *a, **kw: pd.DataFrame()
    MOD.analyze_ic_by_regime = lambda *a, **kw: pd.DataFrame()
    MOD.compute_premium_momentum_factors = lambda *a, **kw: pd.DataFrame()
    MOD.classify_regime = lambda *a, **kw: pd.DataFrame()
    MOD.REGIME_LABELS = {0: "冰点", 1: "偏低", 2: "常态", 3: "偏高", 4: "高潮"}
    MOD.BETA_BY_REGIME = {0: -0.05, 1: -0.02, 2: 0.00, 3: 0.02, 4: 0.05}
else:
    SPEC = importlib.util.spec_from_file_location("sentiment_module_main", SCRIPT)
    MOD = importlib.util.module_from_spec(SPEC)
    sys.modules[SPEC.name] = MOD
    SPEC.loader.exec_module(MOD)

pytestmark = pytest.mark.skip(reason="scripts/debug/sentiment_cycle_cross_sectional.py deleted; tests need rewrite against production signals")

main = MOD.main
load_data = MOD.load_data
compute_regime_portfolio_backtest = MOD.compute_regime_portfolio_backtest
_detect_regime_transitions = MOD._detect_regime_transitions
compute_event_study_analysis = MOD.compute_event_study_analysis
gen_report = MOD.gen_report
generate_synthetic_data = MOD.generate_synthetic_data
compute_factors = MOD.compute_factors
compute_market_metrics = MOD.compute_market_metrics
compute_cross_sectional_ic = MOD.compute_cross_sectional_ic
analyze_ic_by_regime = MOD.analyze_ic_by_regime
compute_premium_momentum_factors = MOD.compute_premium_momentum_factors
classify_regime = MOD.classify_regime
REGIME_LABELS = MOD.REGIME_LABELS
BETA_BY_REGIME = MOD.BETA_BY_REGIME


# ══════════════════════════════════════════════════════════════════
# Test: main() CLI entry point
# ══════════════════════════════════════════════════════════════════


class TestMainFunction:
    """main() entry point with --synthetic --no-event-study."""

    @patch("logging.basicConfig")
    def test_main_returns_zero(self, mock_logger):
        """main() returns 0 on success."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            result = main()
        assert result == 0

    @patch("logging.basicConfig")
    def test_main_creates_output_dir(self, mock_logger, capsys):
        """main() creates the output directory."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match, f"output dir not found in stdout: {captured[:200]}"
        output_dir = Path(match.group(1))
        assert output_dir.exists(), f"Directory {output_dir} does not exist"
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_creates_result_json(self, mock_logger, capsys):
        """main() creates result.json with correct top-level keys."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        json_path = output_dir / "result.json"
        assert json_path.exists()
        with open(json_path) as f:
            data = json.load(f)
        for key in ("run_id", "mode", "date_range", "n_trading_days", "n_stocks",
                     "market_stats", "overall", "by_regime"):
            assert key in data, f"Missing key: {key}"
        assert data["mode"] == "synthetic"
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_creates_report_md(self, mock_logger, capsys):
        """main() creates report.md."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        assert (output_dir / "report.md").exists()
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_creates_manifest_json(self, mock_logger, capsys):
        """main() creates manifest.json with correct fields."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        manifest_path = output_dir / "manifest.json"
        assert manifest_path.exists()
        with open(manifest_path) as f:
            manifest = json.load(f)
        for key in ("run_id", "domain", "command", "exit_code", "timetaken_s"):
            assert key in manifest, f"Missing manifest key: {key}"
        assert manifest["exit_code"] == 0
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_creates_ic_parquet(self, mock_logger, capsys):
        """main() creates ic_by_regime.parquet."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        assert (output_dir / "ic_by_regime.parquet").exists()
        ic_df = pd.read_parquet(output_dir / "ic_by_regime.parquet")
        assert len(ic_df) > 0
        for col in ("date", "regime", "factor", "ic", "p_value", "n_stocks"):
            assert col in ic_df.columns, f"Missing column: {col}"
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_report_has_key_sections(self, mock_logger, capsys):
        """Report covers all 6+ sections."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        report = (output_dir / "report.md").read_text()
        sections = [
            "情绪周期截面验证实验", "市场情绪状态分布", "市场基础统计",
            "全样本截面IC", "分状态截面IC",
            "综合结论与机会评估",
        ]
        for s in sections:
            assert s in report, f"Section missing: {s}"
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_result_json_values_reasonable(self, mock_logger, capsys):
        """Numerical values in result.json are reasonable."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        with open(output_dir / "result.json") as f:
            data = json.load(f)
        assert data["n_trading_days"] > 50
        assert data["n_stocks"] == 200
        for factor_name, stats in data.get("overall", {}).items():
            assert -1.0 <= stats["ic_mean"] <= 1.0
        import shutil
        shutil.rmtree(output_dir)


class TestMainMultipleRuns:
    """Multiple calls to main() with --synthetic."""

    @patch("logging.basicConfig")
    def test_main_idempotent(self, mock_logger, capsys):
        """Two runs with same seed produce identical IC means."""
        test_args = ["prog", "--synthetic", "--no-event-study"]

        with patch.object(sys, "argv", test_args):
            main()
        out1 = capsys.readouterr().out
        match1 = re.search(r"Experiment complete: (.+?) ---", out1)
        assert match1
        data1 = json.loads(Path(match1.group(1), "result.json").read_text())

        capsys.readouterr()  # clear
        with patch.object(sys, "argv", test_args):
            main()
        out2 = capsys.readouterr().out
        match2 = re.search(r"Experiment complete: (.+?) ---", out2)
        assert match2
        data2 = json.loads(Path(match2.group(1), "result.json").read_text())

        # IC means should match since same seed
        for factor in data1.get("overall", {}):
            m1 = data1["overall"][factor].get("ic_mean")
            m2 = data2["overall"][factor].get("ic_mean")
            if m1 is not None and m2 is not None:
                assert abs(m1 - m2) < 1e-4, (
                    f"IC mean mismatch for {factor}: {m1} vs {m2}")

        import shutil
        shutil.rmtree(Path(match1.group(1)))
        shutil.rmtree(Path(match2.group(1)))

    @patch("logging.basicConfig")
    def test_main_with_event_study(self, mock_logger, capsys):
        """main() with event study enabled produces event study results."""
        test_args = ["prog", "--synthetic"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        with open(output_dir / "result.json") as f:
            data = json.load(f)
        assert "event_study" in data
        assert "transitions_found" in data.get("event_study", {})
        import shutil
        shutil.rmtree(output_dir)

    @patch("logging.basicConfig")
    def test_main_creates_market_metrics_parquet(self, mock_logger, capsys):
        """main() creates market_metrics.parquet."""
        test_args = ["prog", "--synthetic", "--no-event-study"]
        with patch.object(sys, "argv", test_args):
            main()
            captured = capsys.readouterr().out
        match = re.search(r"Experiment complete: (.+?) ---", captured)
        assert match
        output_dir = Path(match.group(1))
        assert (output_dir / "market_metrics.parquet").exists()
        daily = pd.read_parquet(output_dir / "market_metrics.parquet")
        assert "limit_up_count" in daily.columns
        import shutil
        shutil.rmtree(output_dir)


# ══════════════════════════════════════════════════════════════════
# Test: load_data()
# ══════════════════════════════════════════════════════════════════


class TestLoadData:
    """load_data() with mocked duckdb."""

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_structure(self, mock_connect, mock_logger):
        """load_data() returns expected columns."""
        dates = pd.bdate_range("2024-01-02", periods=10)
        mock_df = pd.DataFrame({
            "symbol": ["600001"] * 10 + ["600002"] * 10,
            "date": list(dates) * 2,
            "change_pct": [1.0, 2.0, -0.5, 0.3, 1.5, -1.0, 0.8, 2.5, -0.2, 0.1] * 2,
            "close": [15.0] * 20,
            "pre_close": [14.8] * 20,
            "volume": [1000000] * 20,
            "amount": [1.5e7] * 20,
            "turnover_rate": [0.02] * 20,
            "amplitude": [0.03] * 20,
        })
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = mock_df
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        expected = {"symbol", "date", "change_pct", "close", "pre_close",
                     "volume", "amount", "turnover_rate", "amplitude"}
        assert expected.issubset(set(result.columns)), (
            f"Missing columns: {expected - set(result.columns)}")
        assert result["symbol"].nunique() == 2
        assert len(result) == 20

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_sorted(self, mock_connect, mock_logger):
        """load_data() returns sorted by symbol, then date."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        # deliberately unsorted input
        unsorted = pd.DataFrame({
            "symbol": ["600002"] * 5 + ["600001"] * 5,
            "date": list(dates) * 2,
            "change_pct": [0.5] * 10,
            "close": [15.0] * 10,
            "pre_close": [14.8] * 10,
            "volume": [1000000] * 10,
            "amount": [1.5e7] * 10,
            "turnover_rate": [0.02] * 10,
            "amplitude": [0.03] * 10,
        })
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = unsorted
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        pairs = list(zip(result["symbol"], result["date"]))
        assert pairs == sorted(pairs), "Result is not sorted by symbol then date"

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_filters_nan_change_pct(self, mock_connect, mock_logger):
        """load_data() handles NaN change_pct (SQL WHERE clause filters them)."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        with_nan = pd.DataFrame({
            "symbol": ["600001"] * 5,
            "date": list(dates),
            "change_pct": [1.0, np.nan, 2.0, np.nan, 3.0],
            "close": [15.0] * 5,
            "pre_close": [14.8] * 5,
            "volume": [1000000] * 5,
            "amount": [1.5e7] * 5,
            "turnover_rate": [0.02] * 5,
            "amplitude": [0.03] * 5,
        })
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = with_nan
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        # load_data sorts by symbol, date. The function trusts the SQL
        # WHERE change_pct IS NOT NULL filter and pandas doesn't drop NaN
        # post-query. We verify the result is valid.
        assert result["symbol"].nunique() == 1


# ══════════════════════════════════════════════════════════════════
# Test: compute_regime_portfolio_backtest additional edge cases
# ══════════════════════════════════════════════════════════════════


class TestComputeRegimePortfolioBacktestEdge:
    """Additional edge cases beyond existing tests."""

    def test_multiple_regimes_all_five(self):
        """All 5 regimes present, each with a clear best factor."""
        rng = np.random.default_rng(42)
        best_by_regime = {0: "ret_5d", 1: "ret_20d", 2: "vol_20d",
                          3: "turn_5d_chg", 4: "amount_5d_chg"}
        records = []
        for regime in range(5):
            for d in pd.bdate_range("2025-01-02", periods=10):
                for factor in ["ret_5d", "ret_20d", "vol_20d",
                               "turn_5d_chg", "amount_5d_chg"]:
                    base = 0.10 if factor == best_by_regime[regime] else 0.0
                    records.append({
                        "date": d, "regime": regime, "factor": factor,
                        "ic": float(rng.normal(base, 0.02)),
                        "p_value": float(rng.uniform(0, 1)),
                        "n_stocks": 100,
                    })
        ic_df = pd.DataFrame(records)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
            "limit_up_count": [50] * 10,
        })
        result = compute_regime_portfolio_backtest(ic_df, daily)
        bfs = result["best_factors_by_regime"]
        assert len(bfs) == 5
        for reg_key, expected_factor in best_by_regime.items():
            label = REGIME_LABELS.get(reg_key, str(reg_key))
            assert bfs.get(label) == expected_factor, (
                f"Expected {expected_factor} for {label}, got {bfs.get(label)}")

    def test_same_ic_no_clear_winner(self):
        """All factors have similar IC → still picks one deterministically."""
        rng = np.random.default_rng(99)
        records = []
        for regime in [0, 2, 4]:
            for d in pd.bdate_range("2025-01-02", periods=10):
                for factor in ["ret_5d", "ret_20d"]:
                    records.append({
                        "date": d, "regime": regime, "factor": factor,
                        "ic": float(rng.normal(0.05, 0.01)),
                        "p_value": float(rng.uniform(0, 1)),
                        "n_stocks": 100,
                    })
        ic_df = pd.DataFrame(records)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=10),
            "limit_up_count": [50] * 10,
        })
        result = compute_regime_portfolio_backtest(ic_df, daily)
        bfs = result["best_factors_by_regime"]
        for label in bfs:
            assert bfs[label] in ["ret_5d", "ret_20d"]

    def test_negative_ic_all_factors(self):
        """All factors negative IC → picks the least negative."""
        records = []
        for regime in [0, 1]:
            for d in pd.bdate_range("2025-01-02", periods=5):
                for factor in ["ret_5d", "ret_20d"]:
                    ic_val = -0.08 if factor == "ret_5d" else -0.15
                    records.append({
                        "date": d, "regime": regime, "factor": factor,
                        "ic": ic_val, "p_value": 0.5, "n_stocks": 100,
                    })
        ic_df = pd.DataFrame(records)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=5),
            "limit_up_count": [50] * 5,
        })
        result = compute_regime_portfolio_backtest(ic_df, daily)
        bfs = result["best_factors_by_regime"]
        for label in bfs:
            assert bfs[label] == "ret_5d"  # least negative (best)

    def test_json_safe_labels(self):
        """Regime labels in best_factors_by_regime are valid JSON keys."""
        rng = np.random.default_rng(42)
        records = []
        for regime in range(5):
            for d in pd.bdate_range("2025-01-02", periods=5):
                for factor in ["ret_5d", "ret_20d"]:
                    records.append({
                        "date": d, "regime": regime, "factor": factor,
                        "ic": float(rng.normal(0.05 if factor == "ret_5d" else 0, 0.1)),
                        "p_value": 0.5, "n_stocks": 100,
                    })
        ic_df = pd.DataFrame(records)
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=5),
            "limit_up_count": [50] * 5,
        })
        result = compute_regime_portfolio_backtest(ic_df, daily)
        bfs = result["best_factors_by_regime"]
        valid_labels = {"冰点", "偏低", "常态", "偏高", "高潮"}
        for label in bfs:
            assert isinstance(label, str)
            assert label in valid_labels, f"Unexpected label: {label}"


# ══════════════════════════════════════════════════════════════════
# Test: Cross-function consistency (pipeline orchestration)
# ══════════════════════════════════════════════════════════════════


class TestCrossFunctionConsistency:
    """End-to-end pipeline consistency checks."""

    def test_synthetic_pipeline_regime_ic_alignment(self):
        """Pipeline IC direction aligns with BETA_BY_REGIME embedding."""
        df = generate_synthetic_data()
        daily = compute_market_metrics(df)
        _synth_regime = df.groupby("date")["_synthetic_regime"].first()
        daily["regime"] = daily["date"].map(_synth_regime)
        daily_regime = daily.set_index("date")["regime"]

        df = compute_factors(df)
        factor_cols = ["ret_5d", "ret_20d", "vol_20d"]
        ic_df = compute_cross_sectional_ic(df, daily_regime, factor_cols)
        ic_results = analyze_ic_by_regime(ic_df)

        by_regime = ic_results.get("by_regime", {})
        for regime_label, factors in by_regime.items():
            ret_5d_ic = factors.get("ret_5d", {}).get("ic_mean", 0)
            # regime 0 (冰点) has BETA[0] = -0.05 → ret_5d IC should be negative
            # regime 4 (高潮) has BETA[4] = +0.05 → ret_5d IC should be positive
            if regime_label == "冰点":
                assert ret_5d_ic < -0.01, (
                    f"冰点 IC should be negative, got {ret_5d_ic}")
            elif regime_label == "高潮":
                assert ret_5d_ic > 0.01, (
                    f"高潮 IC should be positive, got {ret_5d_ic}")

    def test_premium_trend_aligns_with_rolling_math(self):
        """premium_trend equals rolling 5-day mean of premium_mean."""
        rng = np.random.default_rng(42)
        dates = pd.bdate_range("2024-01-02", periods=30)
        stock_df = pd.DataFrame({
            "symbol": ["600001"] * 30,
            "date": dates,
            "change_pct": rng.uniform(-5, 10, 30),
            "is_limit_up": [0] * 30,
            "is_limit_down": [0] * 30,
            "premium": [0.0] * 30,
            "amplitude": [3.0] * 30,
            "turnover_rate": [0.05] * 30,
            "amount": [1e8] * 30,
        })

        # Build daily with explicit premium_mean
        daily2 = pd.DataFrame({
            "date": dates[5:],
            "limit_up_count": rng.poisson(30, 25),
            "limit_down_count": rng.poisson(5, 25),
            "total_stocks": [4000] * 25,
            "avg_ret": [0.0] * 25,
            "med_ret": [0.0] * 25,
            "avg_amplitude": [3.0] * 25,
            "avg_turnover": [0.05] * 25,
            "premium_mean": rng.normal(1.0, 0.5, 25),
            "premium_median": [0.5] * 25,
            "premium_pos_ratio": [0.5] * 25,
            "premium_count": [10] * 25,
            "blast_rate": [0.1] * 25,
        })
        daily2["premium_trend"] = daily2["premium_mean"].rolling(5, min_periods=3).mean()
        daily2["premium_accel"] = daily2["premium_mean"].diff(3)

        result = compute_premium_momentum_factors(stock_df.iloc[5:].copy(), daily2)
        assert "premium_trend" in result.columns
        assert "premium_accel" in result.columns
        assert result["premium_trend"].notna().sum() >= 25 - 4  # rolling window

    def test_regime_transition_detection_determinism(self):
        """_detect_regime_transitions same result for same input."""
        rng = np.random.default_rng(42)
        regimes = rng.choice([0, 1, 2, 3, 4], size=100,
                             p=[0.15, 0.25, 0.30, 0.20, 0.10])
        dates = pd.bdate_range("2024-01-02", periods=100)
        series = pd.Series(regimes, index=dates, name="regime")

        r1 = _detect_regime_transitions(series)
        r2 = _detect_regime_transitions(series)
        assert r1.equals(r2)

    def test_synthetic_pipeline_end_to_end_ic_integrity(self):
        """Complete pipeline has no NaN IC and reasonable values."""
        df = generate_synthetic_data()
        daily = compute_market_metrics(df)
        _synth_regime = df.groupby("date")["_synthetic_regime"].first()
        daily["regime"] = daily["date"].map(_synth_regime)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        factor_cols = ["ret_5d", "ret_20d", "vol_20d", "turn_5d_chg", "amount_5d_chg"]
        ic_df = compute_cross_sectional_ic(df, daily_regime, factor_cols)

        assert len(ic_df) > 0
        assert ic_df["ic"].isna().sum() == 0, "NaN IC values found"
        assert ic_df["ic"].between(-1, 1).all(), "IC out of [-1, 1] range"
        assert ic_df["p_value"].between(0, 1).all()
        assert ic_df["n_stocks"].min() >= 50

    def test_pipeline_determinism(self):
        """Same seed produces identical IC results."""
        def run_pipeline():
            df = generate_synthetic_data()
            daily = compute_market_metrics(df)
            _synth_regime = df.groupby("date")["_synthetic_regime"].first()
            daily["regime"] = daily["date"].map(_synth_regime)
            daily_regime = daily.set_index("date")["regime"]
            df = compute_factors(df)
            factor_cols = ["ret_5d", "ret_20d"]
            ic_df = compute_cross_sectional_ic(df, daily_regime, factor_cols)
            return ic_df["ic"].values[:10]

        ic1 = run_pipeline()
        ic2 = run_pipeline()
        np.testing.assert_array_equal(ic1, ic2)


# ══════════════════════════════════════════════════════════════════
# Test: Event study with known transition patterns
# ══════════════════════════════════════════════════════════════════


class TestEventStudyKnownPatterns:
    """Event-study with specific regime transition patterns."""

    def test_single_transition_0_to_4(self):
        """Single known transition 0→4 detected."""
        dates = pd.bdate_range("2025-01-02", periods=80)
        regimes = [0] * 50 + [4] * 30
        series = pd.Series(regimes, index=dates, name="regime")

        rng = np.random.default_rng(42)
        records = []
        for i, d in enumerate(dates):
            records.append({"date": d, "regime": regimes[i], "factor": "ret_5d",
                            "ic": float(rng.normal(-0.02 if i < 50 else 0.05, 0.1)),
                            "p_value": float(rng.uniform(0, 1)), "n_stocks": 100})
        ic_df = pd.DataFrame(records)

        result = compute_event_study_analysis(ic_df, series, window=5, min_events=1)
        assert result["transitions_found"] >= 1

    def test_multiple_jumps(self):
        """Regime sequence 0→2→4→0 works correctly."""
        dates = pd.bdate_range("2025-01-02", periods=120)
        regime_seq = [0] * 30 + [2] * 30 + [4] * 30 + [0] * 30
        series = pd.Series(regime_seq, index=dates[:120], name="regime")

        transitions = _detect_regime_transitions(series)
        assert len(transitions) >= 3
        last_t = transitions.iloc[-1]
        assert int(last_t["from_regime"]) == 4
        assert int(last_t["to_regime"]) == 0

    def test_daily_oscillation_no_crash(self):
        """Rapid daily oscillation does not crash event study."""
        dates = pd.bdate_range("2025-01-02", periods=20)
        regimes = [0 if i % 2 == 0 else 4 for i in range(20)]
        series = pd.Series(regimes, index=dates, name="regime")

        rng = np.random.default_rng(42)
        records = []
        for i, d in enumerate(dates):
            records.append({"date": d, "regime": regimes[i], "factor": "ret_5d",
                            "ic": float(rng.normal(0, 0.1)),
                            "p_value": float(rng.uniform(0, 1)), "n_stocks": 100})
        ic_df = pd.DataFrame(records)

        result = compute_event_study_analysis(ic_df, series, window=3, min_events=1)
        assert result["transitions_found"] >= 1

    def test_event_study_direction_labels(self):
        """Transition keys use human-readable regime labels."""
        dates = pd.bdate_range("2025-01-02", periods=60)
        regimes = [0] * 20 + [2] * 20 + [4] * 20
        series = pd.Series(regimes, index=dates, name="regime")

        rng = np.random.default_rng(42)
        records = []
        for i, d in enumerate(dates):
            records.append({"date": d, "regime": regimes[i], "factor": "ret_5d",
                            "ic": float(rng.normal(0, 0.1)),
                            "p_value": float(rng.uniform(0, 1)), "n_stocks": 100})
        ic_df = pd.DataFrame(records)

        result = compute_event_study_analysis(ic_df, series, window=3, min_events=1)
        if result.get("events"):
            for key in result["events"]:
                assert "→" in key
                parts = key.split("→")
                assert len(parts) == 2
                for p in parts:
                    assert p in REGIME_LABELS.values()

    def test_min_events_boundary_exact(self):
        """Transition count exactly at min_events boundary triggers analysis."""
        dates = pd.bdate_range("2025-01-02", periods=50)
        regimes = [0] * 10 + [1] * 10 + [2] * 10 + [3] * 10 + [4] * 10
        series = pd.Series(regimes, index=dates, name="regime")

        rng = np.random.default_rng(42)
        records = []
        for d in dates:
            records.append({"date": d,
                            "regime": regimes[int(dates.get_loc(d))],
                            "factor": "ret_5d",
                            "ic": float(rng.normal(0, 0.1)),
                            "p_value": float(rng.uniform(0, 1)), "n_stocks": 100})
        ic_df = pd.DataFrame(records)
        result = compute_event_study_analysis(ic_df, series, window=3, min_events=3)
        assert result["transitions_found"] >= 3
        assert len(result.get("events", {})) >= 1


# ══════════════════════════════════════════════════════════════════
# Test: gen_report with event study
# ══════════════════════════════════════════════════════════════════


class TestGenReportWithEventStudy:
    """Report generation when event study is present."""

    @pytest.fixture
    def empty_results(self):
        return {"overall": {}, "by_regime": {}, "regime_distribution": {},
                "total_observations": 0}

    @pytest.fixture
    def market_stats(self):
        return {"涨停家数": {"mean": 30, "std": 10, "desc": "日度涨停股票数"},
                "溢价率": {"mean": "1.2%", "std": "0.5%",
                          "desc": "昨日涨停股今日平均溢价"}}

    def test_report_has_event_study_section(self, empty_results, market_stats):
        """Report with event study includes regime切换 section."""
        event_study = {
            "transitions_found": 5,
            "events": {
                "冰点→高潮": {
                    "instances": [{"date": "2025-01-15", "cum_before": -0.02,
                                   "cum_after": 0.05, "diff": 0.07}],
                    "n_instances": 1, "avg_cum_before": -0.02,
                    "avg_cum_after": 0.05, "avg_diff": 0.07,
                    "t_stat": 2.5, "p_value": 0.03,
                }
            },
        }
        report = gen_report(empty_results, market_stats, event_study)
        assert "Regime切换事件研究" in report
        assert "冰点→高潮" in report
        assert "p值=0.0300" in report

    def test_report_event_study_empty(self, empty_results, market_stats):
        """Report with empty event study shows fallback."""
        event_study = {"transitions_found": 0, "events": {}}
        report = gen_report(empty_results, market_stats, event_study)
        assert "无足够的regime切换事件" in report

    def test_report_event_study_none(self, empty_results, market_stats):
        """Report with None event study handles gracefully."""
        report = gen_report(empty_results, market_stats, None)
        assert "无足够的regime切换事件" in report

    def test_report_event_study_significant_p_value(self, empty_results, market_stats):
        """Significant p-value shown as (显著) in report."""
        event_study = {
            "transitions_found": 3,
            "events": {
                "冰点→偏高": {
                    "instances": [
                        {"date": "2025-01-10", "cum_before": -0.03,
                         "cum_after": 0.04, "diff": 0.07},
                    ],
                    "n_instances": 1, "avg_cum_before": -0.03,
                    "avg_cum_after": 0.04, "avg_diff": 0.07,
                    "t_stat": 3.0, "p_value": 0.01,
                }
            },
        }
        report = gen_report(empty_results, market_stats, event_study)
        assert "显著" in report.split("p值")[1] if "p值" in report else False

    def test_report_event_study_all_empty_inputs(self, empty_results, market_stats):
        """All-empty inputs produce coherent report without crash."""
        report = gen_report(empty_results, market_stats, None)
        assert isinstance(report, str)
        assert len(report) > 100


# ══════════════════════════════════════════════════════════════════
# Test: Additional corner cases
# ══════════════════════════════════════════════════════════════════


class TestAdditionalEdgeCases:
    """Corner cases not yet covered by any test file."""

    def test_zero_ret_next_returns_zero_ic(self):
        """When ret_next is all zero, IC should be 0."""
        df = generate_synthetic_data()
        df["ret_next"] = 0.0
        daily = compute_market_metrics(df)
        _synth_regime = df.groupby("date")["_synthetic_regime"].first()
        daily["regime"] = daily["date"].map(_synth_regime)
        daily_regime = daily.set_index("date")["regime"]
        df = compute_factors(df)
        ic_df = compute_cross_sectional_ic(df, daily_regime, ["ret_5d", "ret_20d"])
        assert len(ic_df) > 0
        # spearmanr of constant vs anything → nan → our code sets to 0.0
        assert ic_df["ic"].abs().max() < 1e-10, (
            f"Expected ~0 IC for constant ret_next, got max={ic_df['ic'].abs().max()}")

    def test_empty_ic_df_does_not_crash_analyze(self):
        """Empty ic_df passed to analyze_ic_by_regime returns empty dict."""
        empty = pd.DataFrame(columns=["date", "regime", "factor", "ic",
                                       "p_value", "n_stocks"])
        result = analyze_ic_by_regime(empty)
        assert isinstance(result, dict)
        assert result.get("total_observations", 0) == 0

    def test_insufficient_min_obs(self):
        """compute_factors with few stock-dates and min_obs=5 produces NaN."""
        dates = pd.bdate_range("2025-06-23", periods=3)
        few_rows = pd.DataFrame({
            "symbol": ["SYNTHETIC_0000"] * 3 + ["SYNTHETIC_0001"] * 3,
            "date": list(dates) * 2,
            "change_pct": [1.0, 2.0, -0.5, 0.3, -1.0, 0.8],
            "amplitude": [3.0] * 6,
            "turnover_rate": [0.05] * 6,
            "amount": [1e8] * 6,
            "is_limit_up": [0] * 6,
            "is_limit_down": [0] * 6,
            "premium": [0.0] * 6,
        })
        result = compute_factors(few_rows, min_obs=5)
        assert result["ret_5d"].isna().all(), f"Expected all NaN, got {result['ret_5d'].dropna()}"
        assert result["ret_20d"].isna().all()

    def test_no_limit_up_day_no_crash(self):
        """Day with zero limit_up_count does not crash regime."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=5),
            "limit_up_count": [0, 0, 0, 0, 0],
            "limit_down_count": [5, 3, 4, 2, 6],
            "total_stocks": [4000] * 5,
            "avg_ret": [0.0] * 5,
            "med_ret": [0.0] * 5,
            "avg_amplitude": [3.0] * 5,
            "avg_turnover": [0.05] * 5,
            "premium_mean": [np.nan] * 5,
            "premium_median": [np.nan] * 5,
            "premium_pos_ratio": [np.nan] * 5,
            "premium_count": [0] * 5,
        })
        regime = classify_regime(daily)
        assert len(regime) == 5
        # All-0 limit_up_count → quantiles equal → all same regime
        assert regime.nunique() == 1

    def test_constant_limit_up_count_uniform_regime(self):
        """Constant limit_up_count produces uniform regime."""
        daily = pd.DataFrame({
            "date": pd.bdate_range("2025-01-02", periods=20),
            "limit_up_count": [45] * 20,
            "limit_down_count": [5] * 20,
            "total_stocks": [4000] * 20,
            "avg_ret": [0.0] * 20,
            "med_ret": [0.0] * 20,
            "avg_amplitude": [3.0] * 20,
            "avg_turnover": [0.05] * 20,
            "premium_mean": [1.0] * 20,
            "premium_median": [0.5] * 20,
            "premium_pos_ratio": [0.5] * 20,
            "premium_count": [10] * 20,
        })
        regime = classify_regime(daily)
        assert regime.nunique() == 1



# ══════════════════════════════════════════════════════════════════
# Test: main() --synthetic flag
# ══════════════════════════════════════════════════════════════════


class TestMainSyntheticFlag:
    """Test main() entry point with --synthetic flag.

    The --synthetic path uses generate_synthetic_data() instead of
    load_data() + detect_limit_up(), and uses embedded regimes.
    """

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_synthetic_exit_code(self, mock_dir, mock_logger):
        """--synthetic flag returns exit code 0."""
        # Reduce synthetic size for speed
        import analysis_v2.core.config
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            result = main()
        assert result == 0

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_synthetic_creates_output_files(self, mock_dir, mock_logger):
        """--synthetic creates report.md, result.json, manifest.json."""
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            main()
        # Find the most recently created subdirectory
        subdirs = sorted(mock_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        assert len(subdirs) > 0, "No output subdirectories created"
        out = subdirs[0]
        assert (out / "report.md").exists(), "report.md not created"
        assert (out / "result.json").exists(), "result.json not created"
        assert (out / "manifest.json").exists(), "manifest.json not created"

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_synthetic_result_has_key_fields(self, mock_dir, mock_logger):
        """--synthetic result.json has expected top-level keys."""
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            main()
        subdirs = sorted(mock_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        out = subdirs[0]
        result = json.loads((out / "result.json").read_text())
        keys = {"mode", "n_trading_days", "n_stocks", "market_stats",
                "overall", "by_regime", "regime_portfolio"}
        missing = keys - set(result.keys())
        assert not missing, f"Missing keys: {missing}"
        assert result["mode"] == "synthetic"

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_synthetic_report_has_sections(self, mock_dir, mock_logger):
        """--synthetic report.md has expected sections."""
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            main()
        subdirs = sorted(mock_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        out = subdirs[0]
        md = (out / "report.md").read_text()
        assert "全样本截面IC" in md
        assert "分状态截面IC" in md
        assert "Regime条件化" in md


# ══════════════════════════════════════════════════════════════════
# Test: main() --no-event-study flag
# ══════════════════════════════════════════════════════════════════


class TestMainNoEventStudyFlag:
    """Test main() with --no-event-study flag.

    This flag should skip the event study computation, keeping
    event_study_results as an empty dict.
    """

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic", "--no-event-study"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_no_event_study_flag(self, mock_dir, mock_logger):
        """--no-event-study result has empty event_study dict."""
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            main()
        subdirs = sorted(mock_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        out = subdirs[0]
        result = json.loads((out / "result.json").read_text())
        assert "event_study" in result
        assert isinstance(result["event_study"], dict),             f"Expected dict, got {type(result['event_study'])}"
        assert len(result["event_study"]) == 0 or             result["event_study"].get("events", None) == {},             "event_study should be empty with --no-event-study"

    @patch("logging.basicConfig")
    @patch("sys.argv", ["script", "--synthetic"])
    @patch("analysis_v2.core.config.TEMP_REPORTS_DIR", new_callable=lambda: Path(tempfile.mkdtemp()))
    def test_main_with_event_study_by_default(self, mock_dir, mock_logger):
        """Without --no-event-study, event_study should have data."""
        with patch.object(analysis_v2.core.config, "TEMP_REPORTS_DIR", mock_dir):
            main()
        subdirs = sorted(mock_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        out = subdirs[0]
        result = json.loads((out / "result.json").read_text())
        assert "event_study" in result
        # With synthetic data, should have either data or the skipped result
        es = result["event_study"]
        assert isinstance(es, dict)


# ══════════════════════════════════════════════════════════════════
# Test: load_data() zero rows
# ══════════════════════════════════════════════════════════════════


class TestLoadDataZeroRows:
    """load_data() edge case: duckdb returns empty DataFrame."""

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_empty_result(self, mock_connect, mock_logger):
        """Empty duckdb result returns empty DataFrame (no crash)."""
        empty_df = pd.DataFrame(columns=[
            "symbol", "date", "change_pct", "close", "pre_close",
            "volume", "amount", "turnover_rate", "amplitude",
        ])
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = empty_df
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        expected_cols = {"symbol", "date", "change_pct"}
        assert expected_cols.issubset(set(result.columns)),             f"Missing columns: {expected_cols - set(result.columns)}"

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_single_row(self, mock_connect, mock_logger):
        """Single row from duckdb doesn't crash."""
        dates = pd.bdate_range("2024-01-02", periods=1)
        single = pd.DataFrame({
            "symbol": ["600001"],
            "date": dates,
            "change_pct": [1.0],
            "close": [15.0],
            "pre_close": [14.8],
            "volume": [1000000],
            "amount": [1.5e7],
            "turnover_rate": [0.02],
            "amplitude": [0.03],
        })
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = single
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        assert len(result) == 1
        assert result["symbol"].iloc[0] == "600001"

    @patch("logging.basicConfig")
    @patch("duckdb.connect")
    def test_load_data_single_symbol_multiple_dates(self, mock_connect, mock_logger):
        """Single symbol with multiple dates sorted correctly."""
        dates = pd.bdate_range("2024-01-02", periods=5)
        df = pd.DataFrame({
            "symbol": ["600001"] * 5,
            "date": list(dates),
            "change_pct": [1.0, 2.0, -0.5, 0.3, 1.5],
            "close": [15.0] * 5,
            "pre_close": [14.8] * 5,
            "volume": [1000000] * 5,
            "amount": [1.5e7] * 5,
            "turnover_rate": [0.02] * 5,
            "amplitude": [0.03] * 5,
        })
        mock_exec = MagicMock()
        mock_exec.fetchdf.return_value = df
        mock_con = MagicMock()
        mock_con.execute.return_value = mock_exec
        mock_connect.return_value = mock_con

        with patch.object(Path, "resolve", return_value=Path("/tmp/fake_project")):
            result = load_data()

        assert len(result) == 5
        # Dates should be sorted
        dates_list = list(result["date"])
        assert dates_list == sorted(dates_list)
