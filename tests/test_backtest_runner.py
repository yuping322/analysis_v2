import numpy as np
import pandas as pd
import pytest
from analysis_v2.backtesting import BacktestRunner
from analysis_v2.backtesting.types import (
    BacktestConfig,
    UnifiedBacktestResult,
)


def _make_multiindex_ohlcv(n_dates: int = 60, n_symbols: int = 10, seed: int = 0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2023-01-02", periods=n_dates)
    symbols = [f"{i:06d}.SZ" for i in range(n_symbols)]
    close = pd.DataFrame(
        100 * np.cumprod(1 + rng.normal(scale=0.01, size=(n_dates, n_symbols)), axis=0),
        index=dates,
        columns=symbols,
    )
    ohlcv = pd.DataFrame({"close": close.stack()})  # noqa: PD013
    ohlcv.index.names = ["date", "symbol"]
    return ohlcv, close


class TestBacktestRunner:
    def test_init_defaults(self):
        runner = BacktestRunner()
        assert runner.config.initial_capital == 1_000_000

    def test_init_with_config(self):
        config = BacktestConfig(initial_capital=500_000, commission=0.0005)
        runner = BacktestRunner(config)
        assert runner.config.initial_capital == 500_000
        assert runner.config.commission == 0.0005

    def test_no_input_raises(self):
        runner = BacktestRunner()
        with pytest.raises(ValueError, match="Must provide"):
            runner.run(pd.DataFrame())

    def test_to_unified_result_from_dict(self):
        runner = BacktestRunner()
        config = BacktestConfig()

        raw = {
            "equity_curve": pd.Series([1.0, 1.05, 1.02, 1.08]),
            "daily_returns": pd.Series([0.0, 0.05, -0.0286, 0.0588]),
        }
        result = runner._to_unified_result(raw, config)
        assert isinstance(result, UnifiedBacktestResult)
        assert result.total_return >= -0.01

    def test_to_unified_result_empty(self):
        runner = BacktestRunner()
        config = BacktestConfig()
        raw = {}
        result = runner._to_unified_result(raw, config)
        assert isinstance(result, UnifiedBacktestResult)
        assert result.total_return == 0.0
        assert result.daily_returns.empty


class TestSparseAndDailyHoldDispatch:
    """runner.py used to silently swallow a parameter-mismatch TypeError in
    _run_sparse_backtest/_run_daily_hold_backtest (behind
    `except (ImportError, TypeError)`), returning an empty
    UnifiedBacktestResult instead of erroring or actually running the
    backtest. These pin down that both paths now produce a real result.
    """

    def test_engine_sparse_produces_non_empty_result(self):
        ohlcv, close = _make_multiindex_ohlcv()
        result = BacktestRunner(BacktestConfig(engine="sparse")).run(
            ohlcv=ohlcv, factor=close, n_quantiles=3, size=0.15,
        )
        assert result.config.engine == "sparse"
        assert not result.equity_curve.empty
        assert not result.daily_returns.empty

    def test_signals_without_factor_raises_instead_of_empty_result(self):
        ohlcv, _close = _make_multiindex_ohlcv()
        dates = ohlcv.index.get_level_values("date").unique()
        mask = pd.DataFrame(False, index=dates, columns=["signal"])  # noqa: FBT003
        mask.iloc[::5] = True
        runner = BacktestRunner()
        with pytest.raises(NotImplementedError, match="factor"):
            runner.run(ohlcv=ohlcv, signals=mask)

    def test_daily_hold_backtest_produces_non_empty_result(self):
        ohlcv, close = _make_multiindex_ohlcv()
        dates = close.index
        signal_list = {
            str(dates[5].date()): [close.columns[0], close.columns[1]],
            str(dates[20].date()): [close.columns[2]],
        }
        result = BacktestRunner().run(ohlcv=ohlcv, signal_list=signal_list)
        assert not result.equity_curve.empty
