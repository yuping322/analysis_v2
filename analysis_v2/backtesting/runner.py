"""Unified backtest runner.

Usage:
    runner = BacktestRunner()
    result = runner.run(
        ohlcv=ohlcv,
        factor=factor_panel,
        config=BacktestConfig(),
    )
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from analysis_v2.backtesting.engine import single_factor_backtest as _quantile_backtest
from analysis_v2.backtesting.types import (
    BacktestConfig,
    BenchmarkComparison,
    TradeAnalysis,
    UnifiedBacktestResult,
)


class BacktestRunner:
    """统一回测入口。

    内部路由逻辑:
    - factor is not None   → 分档回测 (原 engine.py)
    - signals is not None  → 稀疏信号回测 (原 sparse_signal.py)
    - signal_list not None → daily_hold 回测

    所有路径输出统一为 UnifiedBacktestResult。
    """

    def __init__(self, config: BacktestConfig | None = None):
        self.config = config or BacktestConfig()

    def run(  # noqa: PLR0913
        self,
        ohlcv: pd.DataFrame,
        *,
        factor: pd.DataFrame | None = None,
        signals: pd.DataFrame | None = None,
        signal_list: dict[str, list[str]] | None = None,
        config: BacktestConfig | None = None,
        benchmark: pd.Series | None = None,
        n_quantiles: int = 5,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """统一回测入口。

        根据输入类型内部分发到不同的后端引擎。
        """
        cfg = config or self.config

        if factor is not None:
            return self._run_quantile_backtest(ohlcv, factor, cfg, benchmark, n_quantiles, **kwargs)
        if signals is not None:
            return self._run_sparse_backtest(ohlcv, signals, cfg, benchmark, **kwargs)
        if signal_list is not None:
            return self._run_daily_hold_backtest(ohlcv, signal_list, cfg, benchmark, **kwargs)
        msg = "Must provide one of: factor, signals, signal_list"
        raise ValueError(msg)

    def _run_quantile_backtest(
        self,
        ohlcv: pd.DataFrame,
        factor: pd.DataFrame,
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        n_quantiles: int = 5,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """分档回测，适配 single_factor_backtest 的输出。"""
        result = _quantile_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=kwargs.pop("factor_name", "factor"),
            initial_capital=config.initial_capital,
            commission=config.commission,
            slippage=config.slippage,
            n_quantiles=n_quantiles,
            benchmark=benchmark,
            risk_free_rate=config.risk_free_rate,
            **kwargs,
        )

        return self._to_unified_result(result, config)

    def _run_sparse_backtest(
        self,
        ohlcv: pd.DataFrame,
        signals: pd.DataFrame,
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """稀疏信号回测（stub - 实际包装现有实现）。"""
        try:
            from analysis_v2.backtesting.sparse_signal import (  # noqa: PLC0415
                run_sparse_backtest as _sparse_backtest,
            )

            result = _sparse_backtest(
                ohlcv=ohlcv,
                signal_mask=signals,
                config=config,
                benchmark=benchmark,
                **kwargs,
            )
            return self._to_unified_result(result, config)
        except (ImportError, TypeError):
            return UnifiedBacktestResult(
                equity_curve=pd.Series(dtype=float),
                daily_returns=pd.Series(dtype=float),
                config=config,
            )

    def _run_daily_hold_backtest(
        self,
        ohlcv: pd.DataFrame,
        signal_list: dict[str, list[str]],
        config: BacktestConfig,
        benchmark: pd.Series | None = None,
        **kwargs: Any,
    ) -> UnifiedBacktestResult:
        """Daily holding 回测（stub）。"""
        try:
            from analysis_v2.backtesting.sparse_signal import (  # noqa: PLC0415
                daily_hold_backtest as _hold_backtest,
            )

            result = _hold_backtest(
                ohlcv=ohlcv,
                signal_list=signal_list,
                config=config,
                **kwargs,
            )
            return self._to_unified_result(result, config)
        except (ImportError, TypeError):
            return UnifiedBacktestResult(
                equity_curve=pd.Series(dtype=float),
                daily_returns=pd.Series(dtype=float),
                config=config,
            )

    def _to_unified_result(
        self,
        raw_result: Any,
        config: BacktestConfig,
    ) -> UnifiedBacktestResult:
        """Adapter: 将各种引擎的原始输出统一转换为 UnifiedBacktestResult。"""
        from analysis_v2.backtesting.metrics import calculate_metrics  # noqa: PLC0415

        if isinstance(raw_result, dict):
            raw = raw_result
        elif hasattr(raw_result, "__dict__"):
            raw = raw_result.__dict__
        else:
            raw = {}

        equity = raw.get("equity_curve", raw.get("equity", pd.Series(dtype=float)))
        if isinstance(equity, list):
            equity = pd.Series(equity)
        if isinstance(equity, pd.Series) and not equity.empty:
            returns = equity.pct_change().fillna(0)
        else:
            returns = raw.get("daily_returns", pd.Series(dtype=float))
        if isinstance(returns, list):
            returns = pd.Series(returns)

        metrics = calculate_metrics(
            returns=returns,
            risk_free_rate=config.risk_free_rate,
        )

        benchmark_comp = None
        if hasattr(raw_result, "benchmark_comparison"):
            bm = raw_result.benchmark_comparison
            if hasattr(bm, "alpha"):
                benchmark_comp = BenchmarkComparison(
                    alpha=getattr(bm, "alpha", 0.0),
                    beta=getattr(bm, "beta", 0.0),
                    information_ratio=getattr(bm, "information_ratio", 0.0),
                    tracking_error=getattr(bm, "tracking_error", 0.0),
                    up_capture=getattr(bm, "up_capture", 0.0),
                    down_capture=getattr(bm, "down_capture", 0.0),
                )

        trade_analysis = None
        if hasattr(raw_result, "trade_analysis"):
            ta = raw_result.trade_analysis
            if hasattr(ta, "total_trades"):
                trade_analysis = TradeAnalysis(
                    total_trades=getattr(ta, "total_trades", 0),
                    win_count=getattr(ta, "win_count", 0),
                    loss_count=getattr(ta, "loss_count", 0),
                    win_rate=getattr(ta, "win_rate", 0.0),
                )

        return UnifiedBacktestResult(
            equity_curve=equity if isinstance(equity, pd.Series) else pd.Series(equity),
            daily_returns=returns,
            total_return=metrics.total_return,
            annual_return=metrics.annual_return,
            volatility=metrics.volatility,
            sharpe_ratio=metrics.sharpe_ratio,
            sortino_ratio=metrics.sortino_ratio,
            calmar_ratio=metrics.calmar_ratio,
            max_drawdown=metrics.max_drawdown,
            win_rate=metrics.win_rate,
            turnover=metrics.turnover_ratio,
            var_95=metrics.var_95,
            cvar_95=metrics.cvar_95,
            profit_factor=metrics.profit_factor,
            benchmark=benchmark_comp,
            trade_analysis=trade_analysis,
            config=config,
        )
