"""Test that long-short (direction="both") backtest works without SizeType reversal error.

In vectorbt 1.0.0, SizeType.Percent does not support position reversal (going from
long to short or vice versa). The _build_portfolio() function must use SizeType.Value
when short_entries is not None to avoid:
  "SizeType.Percent does not support position reversal using signals"
"""

import numpy as np
import pandas as pd
import pytest

from analysis_v2.backtesting.engine import single_factor_backtest

# `single_factor_backtest` 需要可选依赖 vectorbt（pyproject extra: backtesting）。
# CI 装的是 `pip install -e .[dev]`，默认 `uv sync` 也不装它——没有这道守卫时
# 本文件的用例在这两种环境下全部 ImportError 失败，把"环境没装可选依赖"伪装
# 成"回测坏了"，淹没真正的失败信号。
pytest.importorskip(
    "vectorbt", reason="回测引擎需要可选依赖 vectorbt（extra: backtesting）"
)


def _make_multi_symbol_ohlcv(
    n_symbols: int = 5,
    n_dates: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-column OHLCV DataFrame suitable for long-short backtesting."""
    np.random.seed(seed)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"STOCK_{i:04d}" for i in range(n_symbols)]

    base = 100.0
    dfs = []
    for sym in symbols:
        prices = [base]
        for _ in range(n_dates - 1):
            prices.append(prices[-1] * (1 + np.random.normal(0, 0.02)))
        prices = np.array(prices)

        df = pd.DataFrame(
            {
                "open": prices * (1 + np.random.normal(0, 0.003, n_dates)),
                "high": prices * (1 + np.abs(np.random.normal(0, 0.01, n_dates))),
                "low": prices * (1 - np.abs(np.random.normal(0, 0.01, n_dates))),
                "close": prices,
                "volume": np.random.randint(100_000, 1_000_000, n_dates),
            },
            index=dates,
        )
        df.columns = pd.MultiIndex.from_product([[sym], df.columns])
        dfs.append(df)

    return pd.concat(dfs, axis=1)


def _make_multi_symbol_factor(
    n_symbols: int = 5,
    n_dates: int = 30,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a multi-column factor DataFrame."""
    np.random.seed(seed + 1)
    dates = pd.date_range("2024-01-01", periods=n_dates, freq="D")
    symbols = [f"STOCK_{i:04d}" for i in range(n_symbols)]
    data = np.random.randn(n_dates, n_symbols)
    return pd.DataFrame(data, index=dates, columns=symbols)


class TestLongShortBacktest:
    """Verify direction="both" backtest does not raise SizeType.Percent reversal error."""

    def test_long_short_runs_successfully(self):
        """Long-short backtest should complete without SizeType errors."""
        ohlcv = _make_multi_symbol_ohlcv(n_symbols=5, n_dates=30)
        factor = _make_multi_symbol_factor(n_symbols=5, n_dates=30)

        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test_factor",
            initial_capital=1_000_000,
            commission=0.0003,
            slippage=0.0,
            n_quantiles=5,
            direction="both",
            size=0.1,
            enforce_t_plus_1=True,
        )

        # Should complete without error
        assert result is not None
        assert hasattr(result, "total_return")
        # Not checking specific return values — just that it didn't crash

    @pytest.mark.parametrize("size", [0.05, 0.1, 0.2])
    def test_long_short_with_different_sizes(self, size: float):
        """Long-short backtest should work with various size values."""
        ohlcv = _make_multi_symbol_ohlcv(n_symbols=3, n_dates=25, seed=99)
        factor = _make_multi_symbol_factor(n_symbols=3, n_dates=25, seed=99)

        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test_factor",
            initial_capital=1_000_000,
            commission=0.0003,
            n_quantiles=5,
            direction="both",
            size=size,
            enforce_t_plus_1=True,
        )

        assert result is not None
        assert result.total_return is not None

    def test_long_only_still_works(self):
        """Verify long-only backtest (direction='long') still works with percent sizing."""
        ohlcv = _make_multi_symbol_ohlcv(n_symbols=5, n_dates=30)
        factor = _make_multi_symbol_factor(n_symbols=5, n_dates=30)

        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name="test_factor",
            initial_capital=1_000_000,
            n_quantiles=5,
            direction="long",
            size=0.1,
            enforce_t_plus_1=True,
        )

        assert result is not None
        assert hasattr(result, "total_return")
