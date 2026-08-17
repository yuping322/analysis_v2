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
        # sparse 路径最终落到 engine.single_factor_backtest，那个函数要 vectorbt。
        # vectorbt 是可选 extra（pyproject `backtesting = ["vectorbt>=0.25.0"]`），
        # CI 装的是 `pip install -e .[dev]`，默认 `uv sync` 也不装——没有守卫时
        # 这条测试在这两种环境下 100% 失败。更别扭的是失败方式：缺 vectorbt 时
        # runner 的 `except ImportError` 恰好返回空结果，也就是这条测试想消灭的
        # 那个行为，于是它断言的东西正好是它自己触发的。
        pytest.importorskip(
            "vectorbt", reason="sparse 引擎需要可选依赖 vectorbt（extra: backtesting）"
        )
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


class TestSparseEngineHonoursConfig:
    """engine="sparse" 必须和 engine="vectorbt" 吃同一份 BacktestConfig。

    2026-08-16（PR#47）把 sparse 分支从"静默返回空结果的 stub"换成了真实现，
    但只透传了 initial_capital / commission / slippage / risk_free_rate 四项。
    stamp_tax / t_plus_1 / rebalance_freq / industry_limit_pct 和 VaR 仓位上限
    一条都没传下去——同一个 config 换个 engine= 就是两套成本口径和两套风控，
    与 CLAUDE.md "统一成本假设见 cost_model.py::DEFAULT_COSTS" 冲突。

    这些测试不需要 vectorbt：只检查 runner 组装出来的参数，不真的跑回测。
    """

    def _capture_sparse_kwargs(self, monkeypatch, config, **run_kwargs):
        captured = {}

        def _fake(**kwargs):
            captured.update(kwargs)
            # 抛 ImportError 让 runner 走"缺 vectorbt"的降级分支直接返回，
            # 这样不需要真的装 vectorbt 就能检查参数组装。
            msg = "stub — 只抓参数，不跑回测"
            raise ImportError(msg)

        monkeypatch.setattr(
            "analysis_v2.backtesting.sparse_signal.run_sparse_backtest", _fake
        )
        ohlcv, close = _make_multiindex_ohlcv()
        BacktestRunner(config).run(ohlcv=ohlcv, factor=close, **run_kwargs)
        return captured

    def test_cost_and_risk_config_reaches_the_engine(self, monkeypatch):
        cfg = BacktestConfig(
            engine="sparse",
            stamp_tax=0.002,
            t_plus_1=False,
            rebalance_freq="W",
            industry_limit_pct=0.03,
        )
        kw = self._capture_sparse_kwargs(monkeypatch, cfg)

        assert kw["stamp_tax"] == 0.002
        assert kw["enforce_t_plus_1"] is False
        assert kw["rebalance_freq"] == "W"
        assert kw["industry_limit_pct"] == 0.03
        assert kw["stamp_tax_direction"] == cfg.stamp_tax_direction

    def test_var_cap_applies_to_sparse_too(self, monkeypatch):
        """VaR 仓位上限以前只在分档路径生效。"""
        cfg = BacktestConfig(engine="sparse", var_confidence=0.95, var_budget_pct=0.001)
        kw = self._capture_sparse_kwargs(monkeypatch, cfg, size=0.5)
        assert kw["size"] <= 0.5, "VaR cap 没有作用到 sparse 路径"
        assert kw["size"] <= cfg.var_max_position_pct

    def test_non_long_direction_is_rejected_not_silently_empty(self, monkeypatch):
        """SparseSignalGenerator 对非 long 方向返回全 False 的 entries——
        回测会"成功"但零交易，和"策略不赚钱"无法区分。必须报错。"""
        ohlcv, close = _make_multiindex_ohlcv()
        runner = BacktestRunner(BacktestConfig(engine="sparse"))
        with pytest.raises(NotImplementedError, match="direction"):
            runner.run(ohlcv=ohlcv, factor=close, direction="short")


class TestSparseMaskIsActuallySparse:
    """`_factor_to_signal_mask` 以前对每一行都取 top 分位，掩码在时间上是满的。

    `SparseSignalGenerator` 只用掩码判断"这一天有没有信号"（any(axis=1)），
    配上默认 exit_on_new_signal=True，等于每个交易日都建仓平仓——"稀疏信号
    引擎"实际跑的是日频调仓。
    """

    @staticmethod
    def _mask(freq):
        from analysis_v2.backtesting.runner import _factor_to_signal_mask

        _, close = _make_multiindex_ohlcv(n_dates=90)
        return _factor_to_signal_mask(close, 5, "long", rebalance_freq=freq)

    def test_daily_freq_signals_every_day(self):
        mask = self._mask("D")
        assert int(mask.any(axis=1).sum()) == len(mask)

    def test_monthly_freq_signals_once_per_month(self):
        mask = self._mask("M")
        n_signal_dates = int(mask.any(axis=1).sum())
        # 90 个工作日 ≈ 4~5 个月
        assert 3 <= n_signal_dates <= 6, f"月频调仓却出了 {n_signal_dates} 天信号"

    def test_weekly_is_between_daily_and_monthly(self):
        assert (
            int(self._mask("M").any(axis=1).sum())
            < int(self._mask("W").any(axis=1).sum())
            < int(self._mask("D").any(axis=1).sum())
        )

    def test_legacy_pandas_freq_alias_does_not_crash(self):
        """BacktestConfig.rebalance_freq 默认就是 "M"，而 pandas 3.0 只认 "ME"。

        分档路径 engine.py 也把这个值原样交给 pd.Grouper，装上 vectorbt 后
        会直接 ValueError: 'M' is no longer supported。
        """
        assert int(self._mask("M").any(axis=1).sum()) > 0
