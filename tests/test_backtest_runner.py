import numpy as np
import pandas as pd
import pytest
from tests.vectorbt_support import requires_vectorbt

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

    @requires_vectorbt
    def test_engine_sparse_produces_non_empty_result(self):
        ohlcv, close = _make_multiindex_ohlcv()
        result = BacktestRunner(BacktestConfig(engine="sparse")).run(
            ohlcv=ohlcv,
            factor=close,
            n_quantiles=3,
            size=0.15,
        )
        assert result.config.engine == "sparse"
        assert not result.equity_curve.empty
        assert not result.daily_returns.empty

    def test_signals_without_factor_raises_instead_of_empty_result(self):
        ohlcv, _close = _make_multiindex_ohlcv()
        dates = ohlcv.index.get_level_values("date").unique()
        mask = pd.DataFrame(False, index=dates, columns=["signal"])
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


class TestSparseEngineHonoursConfig:
    """engine='sparse' 曾经只转发 commission/slippage，静默丢掉
    BacktestConfig 的 stamp_tax / t_plus_1，以及 VaR、行业敞口两个风控开关——
    同一份 config 换个 engine 就换了一套成本假设（违反 cost_model 的统一成本
    约定）。这里用桩函数拦下引擎调用，直接检查转发出去的 kwargs。
    """

    @staticmethod
    def _capture(monkeypatch):
        from analysis_v2.backtesting import sparse_signal

        captured: dict = {}

        def _fake(**kwargs):
            captured.update(kwargs)
            return {"equity_curve": pd.Series([1.0, 1.01, 1.02])}

        monkeypatch.setattr(sparse_signal, "VECTORBT_AVAILABLE", True)
        monkeypatch.setattr(sparse_signal, "run_sparse_backtest", _fake)
        return captured

    def test_cost_assumptions_are_forwarded(self, monkeypatch):
        captured = self._capture(monkeypatch)
        ohlcv, close = _make_multiindex_ohlcv()
        config = BacktestConfig(
            engine="sparse",
            commission=0.001,
            slippage=0.002,
            stamp_tax=0.003,
            t_plus_1=False,
        )
        BacktestRunner(config).run(ohlcv=ohlcv, factor=close, n_quantiles=3)

        assert captured["commission"] == 0.001
        assert captured["slippage"] == 0.002
        assert captured["stamp_tax"] == 0.003
        assert captured["stamp_tax_direction"] == config.stamp_tax_direction
        assert captured["enforce_t_plus_1"] is False
        assert captured["initial_capital"] == config.initial_capital
        assert captured["risk_free_rate"] == config.risk_free_rate

    def test_quantile_and_sparse_agree_on_cost_kwargs(self):
        """两条路径的成本假设必须来自同一个来源。"""
        config = BacktestConfig(commission=0.001, stamp_tax=0.003, t_plus_1=False)
        costs = BacktestRunner._cost_kwargs(config)
        assert costs["commission"] == 0.001
        assert costs["stamp_tax"] == 0.003
        assert costs["enforce_t_plus_1"] is False
        # rebalance_freq 刻意不在统一成本里：它会在信号生成前重采样 factor
        # 面板，跟稀疏引擎自带的 signal_mask/holding_days 择时语义冲突。
        assert "rebalance_freq" not in costs

    def test_industry_limit_reaches_sparse_engine(self, monkeypatch):
        captured = self._capture(monkeypatch)
        ohlcv, close = _make_multiindex_ohlcv()
        config = BacktestConfig(engine="sparse", industry_limit_pct=0.25)
        BacktestRunner(config).run(ohlcv=ohlcv, factor=close, n_quantiles=3)
        assert captured["industry_limit_pct"] == 0.25

    def test_missing_vectorbt_raises_instead_of_empty_result(self, monkeypatch):
        from analysis_v2.backtesting import sparse_signal

        monkeypatch.setattr(sparse_signal, "VECTORBT_AVAILABLE", False)
        ohlcv, close = _make_multiindex_ohlcv()
        runner = BacktestRunner(BacktestConfig(engine="sparse"))
        with pytest.raises(ImportError, match="vectorbt"):
            runner.run(ohlcv=ohlcv, factor=close, n_quantiles=3)
