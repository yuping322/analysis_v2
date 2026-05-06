import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.sparse_signal import SparseSignalGenerator, run_sparse_backtest
from analysis_v2.backtesting.sparse_analysis import (
    analyze_signal_frequency,
    compare_signal_days_ic,
    decompose_signal_timing,
    analyze_sparse_backtest,
    SparseBacktestAnalysis,
)
from analysis_v2.core.types import BacktestResult


def _make_ohlcv(n_stocks=10, n_days=500, seed=42):
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    records = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.0005, 0.015)
            close = price * (1 + ret)
            high = close * (1 + abs(rng.normal(0, 0.005)))
            low = close * (1 - abs(rng.normal(0, 0.005)))
            open_ = low + rng.uniform(0, 1) * (high - low)
            volume = rng.integers(100000, 10000000)
            records.append({
                "date": d, "symbol": sym,
                "open": round(open_, 2), "high": round(high, 2),
                "low": round(low, 2), "close": round(close, 2),
                "volume": int(volume),
            })
            price = close
    return pd.DataFrame(records).set_index(["date", "symbol"])


def _make_factor_wide(n_stocks=10, n_days=500, seed=99):
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    return pd.DataFrame(rng.normal(0, 1, size=(n_days, n_stocks)), index=dates, columns=symbols)


def _make_signal_mask(n_days=500, signal_interval=20):
    dates = pd.bdate_range("2022-01-03", periods=n_days)
    mask = np.zeros(n_days, dtype=bool)
    mask[::signal_interval] = True
    return pd.DataFrame({"signal": mask}, index=dates)


@pytest.fixture
def ohlcv():
    return _make_ohlcv()


@pytest.fixture
def factor_wide():
    return _make_factor_wide()


@pytest.fixture
def signal_mask():
    return _make_signal_mask()


class TestSparseSignalGenerator:
    def test_basic(self, factor_wide, signal_mask):
        gen = SparseSignalGenerator(signal_mask, holding_days=10)
        entries, exits = gen.generate(factor_wide, n_quantiles=5, direction="long")

        assert isinstance(entries, pd.DataFrame)
        assert isinstance(exits, pd.DataFrame)
        assert entries.shape == factor_wide.shape
        assert exits.shape == factor_wide.shape
        assert entries.dtypes.iloc[0] == bool
        assert exits.dtypes.iloc[0] == bool

        signal_dates = signal_mask.index[signal_mask["signal"]]
        assert entries.loc[signal_dates].values.sum() > 0

        non_signal_dates = signal_mask.index[~signal_mask["signal"]]
        assert entries.loc[non_signal_dates].values.sum() == 0

    def test_holding_days(self, factor_wide):
        dates = pd.bdate_range("2022-01-03", periods=200)
        mask = np.zeros(200, dtype=bool)
        mask[0] = True
        mask[30] = True
        mask[60] = True
        sm = pd.DataFrame({"signal": mask}, index=dates)
        factor_subset = factor_wide.reindex(dates)

        holding = 10
        gen = SparseSignalGenerator(sm, holding_days=holding, exit_on_new_signal=False)
        entries, exits = gen.generate(factor_subset, n_quantiles=5, direction="long")

        assert entries.values.sum() > 0
        entry_indices = np.where(entries.values.any(axis=1))[0]
        exit_indices = np.where(exits.values.any(axis=1))[0]

        if len(entry_indices) > 0 and len(exit_indices) > 0:
            for e_idx, x_idx in zip(entry_indices, exit_indices):
                assert x_idx == e_idx + holding, (
                    f"Exit at {x_idx} should be {holding} days after entry at {e_idx}"
                )

    def test_overlapping(self, factor_wide):
        dates = pd.bdate_range("2022-01-03", periods=100)
        mask = np.zeros(100, dtype=bool)
        mask[0] = True
        mask[5] = True
        mask[10] = True
        sm = pd.DataFrame({"signal": mask}, index=dates)
        factor_subset = factor_wide.reindex(dates)

        holding = 15
        gen = SparseSignalGenerator(sm, holding_days=holding, exit_on_new_signal=True)
        entries, exits = gen.generate(factor_subset, n_quantiles=5, direction="long")

        assert entries.values.sum() > 0
        exit_dates = exits.index[exits.values.any(axis=1)]
        assert len(exit_dates) > 0


class TestRunSparseBacktest:
    def test_basic(self, ohlcv, factor_wide, signal_mask):
        result = run_sparse_backtest(
            ohlcv=ohlcv,
            factor=factor_wide,
            signal_mask=signal_mask,
        )
        assert isinstance(result, BacktestResult)
        assert isinstance(result.total_return, float)
        assert isinstance(result.sharpe_ratio, float)
        assert len(result.equity_curve) > 0

    def test_no_signals(self, ohlcv, factor_wide):
        dates = pd.bdate_range("2022-01-03", periods=500)
        empty_mask = pd.DataFrame({"signal": np.zeros(500, dtype=bool)}, index=dates)
        result = run_sparse_backtest(
            ohlcv=ohlcv,
            factor=factor_wide,
            signal_mask=empty_mask,
        )
        assert isinstance(result, BacktestResult)
        assert result.total_return == 0.0
        assert result.sharpe_ratio == 0.0


class TestSparseAnalysis:
    def test_analyze_signal_frequency(self):
        dates = pd.bdate_range("2022-01-03", periods=100)
        mask = np.zeros(100, dtype=bool)
        mask[10] = True
        mask[20] = True
        mask[30] = True
        sm = pd.DataFrame({"signal": mask}, index=dates)

        result = analyze_signal_frequency(sm)
        assert isinstance(result, dict)
        assert result["total_signals"] == 3
        assert result["signal_days_ratio"] == 0.03

    def test_compare_signal_days_ic(self, factor_wide, signal_mask):
        forward_returns = pd.DataFrame(
            np.random.default_rng(42).normal(0, 0.02, size=factor_wide.shape),
            index=factor_wide.index,
            columns=factor_wide.columns,
        )
        result = compare_signal_days_ic(signal_mask, factor_wide, forward_returns)
        assert isinstance(result, dict)
        assert "ic_mean_signal" in result
        assert "ic_mean_non_signal" in result
        assert "t_stat" in result

    def test_decompose_signal_timing(self):
        dates = pd.bdate_range("2022-01-03", periods=200)
        rng = np.random.default_rng(42)
        market_returns = pd.Series(rng.normal(0.0005, 0.01, size=200), index=dates)
        strategy_returns = pd.Series(rng.normal(0.001, 0.015, size=200), index=dates)
        mask = np.zeros(200, dtype=bool)
        mask[::20] = True
        sm = pd.DataFrame({"signal": mask}, index=dates)

        result = decompose_signal_timing(sm, market_returns, strategy_returns)
        assert isinstance(result, dict)
        assert "timing_return" in result
        assert "selection_return" in result
        assert "timing_ratio" in result

    def test_analyze_sparse_backtest(self, factor_wide, signal_mask):
        analysis = analyze_sparse_backtest(
            signal_mask=signal_mask,
            factor_wide=factor_wide,
            factor=None,
            forward_returns=None,
            market_returns=None,
            strategy_returns=None,
        )
        assert isinstance(analysis, SparseBacktestAnalysis)
        assert isinstance(analysis.frequency, dict)
        assert analysis.frequency["total_signals"] > 0
        assert analysis.ic_analysis is None
        assert analysis.timing_decomposition is None
