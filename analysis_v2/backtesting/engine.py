"""Backtesting engine — single factor backtesting using vectorbt."""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.metrics import (
    calculate_metrics,
    calculate_period_breakdown,
    calculate_rolling_metrics,
)
from analysis_v2.backtesting.statistical_tests import calculate_significance
from analysis_v2.backtesting.trade_analyzer import analyze_trades, rebuild_round_trips
from analysis_v2.backtesting.validation import BacktestValidator
from analysis_v2.risk.benchmark import calculate_benchmark_comparison
from analysis_v2.types_integration import BacktestResult

try:
    from analysis_v2.evaluation.monitoring import FactorMonitor
    _MONITORING_AVAILABLE = True
except ImportError:
    _MONITORING_AVAILABLE = False

logger = logging.getLogger(__name__)

try:
    import vectorbt as vbt
    VECTORBT_AVAILABLE = True
except ImportError:
    VECTORBT_AVAILABLE = False


def single_factor_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    factor_name: str = "factor",
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    n_quantiles: int = 5,
    direction: str = "long",
    size: float = 0.1,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.03,
    bootstrap_samples: int = 1000,
    rolling_window: int = 60,
    strict_validation: bool = False,
    monitor: Any = None,
) -> BacktestResult:
    """Run single factor quantile backtest with comprehensive analysis.

    Args:
        ohlcv: OHLCV data (MultiIndex date,symbol or wide-format)
        factor: Factor values aligned with ohlcv
        factor_name: Name of the factor
        initial_capital: Starting capital
        commission: Commission rate (e.g. 0.0003 for 0.03%)
        slippage: Slippage rate
        n_quantiles: Number of quantiles for stratification
        direction: 'long', 'short', or 'both'
        size: Position size as fraction of capital per signal
        benchmark: Benchmark return series (optional)
        risk_free_rate: Annual risk-free rate
        bootstrap_samples: Number of bootstrap resamples for CI
        rolling_window: Window size for rolling metrics
        strict_validation: Whether to raise on validation warnings
        monitor: Optional FactorMonitor instance for production monitoring

    Returns:
        BacktestResult with comprehensive metrics
    """
    if not VECTORBT_AVAILABLE:
        raise ImportError("vectorbt not installed. Run: pip install analysis_v2[backtesting]")

    if ohlcv.empty or (isinstance(factor, pd.Series) and factor.empty):
        return _empty_result("empty input")

    validator = BacktestValidator(strict=strict_validation)
    validator.validate_all(ohlcv=ohlcv, factor=factor, benchmark=benchmark)
    if validator.errors:
        if strict_validation:
            raise ValueError(f"Validation failed: {validator.errors}")
        import logging
        logging.getLogger(__name__).warning(f"Validation warnings: {validator.warnings}")

    close = _prepare_close(ohlcv)
    factor_wide = _prepare_factor_wide(factor)

    if close.empty or factor_wide.empty:
        return _empty_result("empty close or factor")

    common_idx = close.index.intersection(factor_wide.index)
    close = close.loc[common_idx]
    factor_wide = factor_wide.loc[common_idx]

    close.index = pd.DatetimeIndex(close.index.values)
    factor_wide.index = pd.DatetimeIndex(factor_wide.index.values)

    if direction == "both":
        long_entries = _quantile_signal(factor_wide, n_quantiles, top=True)
        short_entries = _quantile_signal(factor_wide, n_quantiles, top=False)
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=long_entries,
            short_entries=short_entries,
            init_cash=initial_capital,
            fees=commission,
            slippage=slippage,
            size=size,
            freq="D",
        )
    else:
        entries = _quantile_signal(factor_wide, n_quantiles, top=(direction == "long"))
        pf = vbt.Portfolio.from_signals(
            close=close,
            entries=entries,
            init_cash=initial_capital,
            fees=commission,
            slippage=slippage,
            size=size,
            freq="D",
        )

    equity = pf.value()
    stats = pf.stats()
    returns = pf.returns()

    total_return = _safe_stat(stats, "Total Return [%]", 0.0) / 100.0
    sharpe = _safe_stat(stats, "Sharpe Ratio", 0.0)
    max_dd = _safe_stat(stats, "Max Drawdown [%]", 0.0) / 100.0
    win_rate_val = _safe_stat(stats, "Win Rate [%]", np.nan)
    trades_count = int(round(_safe_stat(stats, "Total Trades", 0)))

    if total_return != 0.0:
        n_days = max(len(returns.dropna()), 1)
        annual_return = (1 + total_return) ** (252 / n_days) - 1
    else:
        annual_return = 0.0

    ret_series = returns.dropna()
    if isinstance(ret_series, pd.DataFrame):
        ret_series = ret_series.iloc[:, 0]

    # Benchmark comparison
    alpha = beta = ir = te = up_cap = down_cap = treynor = rel_dd = 0.0
    if benchmark is not None:
        bm = calculate_benchmark_comparison(ret_series, benchmark, risk_free_rate=risk_free_rate, rolling_window=rolling_window)
        alpha = bm.alpha
        beta = bm.beta
        ir = bm.information_ratio
        te = bm.tracking_error
        up_cap = bm.up_capture
        down_cap = bm.down_capture
        treynor = bm.treynor_ratio
        rel_dd = bm.relative_drawdown

    # Period breakdown
    pb = calculate_period_breakdown(ret_series)

    # Rolling metrics
    rm = calculate_rolling_metrics(ret_series, window=rolling_window)

    # Trade analysis from vectorbt
    trade_analysis_result = None
    try:
        trades_df = pf.trades.records_readable
        if trades_df is not None and len(trades_df) > 0:
            trade_log = []
            for _, t in trades_df.iterrows():
                col = t.get("Column", "")
                action = "BUY" if t.get("Size", 0) > 0 else "SELL"
                trade_log.append({
                    "date": t.get("Entry Timestamp", t.get("Exit Timestamp", "")),
                    "code": str(col) if col else "",
                    "action": action,
                    "size": abs(int(t.get("Size", 0))),
                    "price": float(t.get("Entry Price", t.get("Exit Price", 0.0))),
                    "value": float(abs(t.get("Size", 0)) * t.get("Entry Price", t.get("Exit Price", 0.0))),
                })
            round_trips = rebuild_round_trips(trade_log)
            trade_analysis_result = analyze_trades(
                trade_log=trade_log,
                round_trips=round_trips,
                total_commission=float(commission * initial_capital * len(trade_log) / 2),
                total_return=total_return,
            )
    except Exception:
        logger.exception("Trade analysis failed during backtest")

    # Statistical tests
    sig = None
    if len(ret_series) >= 20:
        bm_returns = benchmark.dropna() if benchmark is not None else None
        sig = calculate_significance(
            ret_series, benchmark_returns=bm_returns,
            n_bootstrap=bootstrap_samples, risk_free_rate=risk_free_rate,
        )

    equity_list = equity.tolist() if hasattr(equity, 'tolist') else list(equity)
    equity_dates = [str(d.date()) if hasattr(d, 'date') else str(d) for d in equity.index] if hasattr(equity, 'index') else []

    # Monitoring
    monitoring_alerts: list[dict[str, Any]] = []
    if monitor is not None and _MONITORING_AVAILABLE and len(ret_series) >= 60:
        try:
            from dataclasses import asdict
            if hasattr(monitor, 'monitor_consecutive_losses'):
                alert = monitor.monitor_consecutive_losses(factor_name, ret_series)
                if alert:
                    monitoring_alerts.append({"check": "consecutive_losses", **asdict(alert)})
            if hasattr(monitor, 'monitor_turnover') and trade_analysis_result:
                turnover_vals = np.array([trade_analysis_result.avg_turnover_per_trade])
                if len(turnover_vals) > 0:
                    turnover_series = pd.Series(turnover_vals)
                    alert = monitor.monitor_turnover(factor_name, turnover_series)
                    if alert:
                        monitoring_alerts.append({"check": "turnover_spike", **asdict(alert)})
        except Exception:
            logger.exception("FactorMonitor failed during backtest")

    return BacktestResult(
        monitoring_alerts=monitoring_alerts,
        total_return=float(total_return),
        annual_return=float(annual_return),
        sharpe_ratio=float(sharpe),
        max_drawdown=float(-abs(max_dd)),
        win_rate=float(win_rate_val) if not np.isnan(win_rate_val) else 0.0,
        equity_curve=equity_list,
        trades=trades_count,
        volatility=float(_safe_stat(stats, "Annualized Volatility", 0.0)),
        calmar_ratio=float(_safe_stat(stats, "Calmar Ratio", 0.0)),
        metrics={k: float(v) for k, v in stats.items() if isinstance(v, (int, float))} if hasattr(stats, 'items') else {},
        # Benchmark
        benchmark_returns=benchmark.tolist() if benchmark is not None else [],
        alpha=alpha, beta=beta, information_ratio=ir, tracking_error=te,
        up_capture=up_cap, down_capture=down_cap, treynor_ratio=treynor, relative_drawdown=rel_dd,
        # Period breakdown
        monthly_returns=pb.monthly_returns.to_dict() if not pb.monthly_returns.empty else {},
        yearly_returns=pb.yearly_returns.to_dict() if not pb.yearly_returns.empty else {},
        monthly_win_rate=pb.monthly_win_rate,
        best_month=list(pb.best_month) if pb.best_month[0] else ("", 0.0),
        worst_month=list(pb.worst_month) if pb.worst_month[0] else ("", 0.0),
        # Rolling metrics
        rolling_sharpe=rm.rolling_sharpe.dropna().tolist(),
        rolling_volatility=rm.rolling_volatility.dropna().tolist(),
        rolling_drawdown=rm.rolling_drawdown.dropna().tolist(),
        rolling_win_rate=rm.rolling_win_rate.dropna().tolist(),
        rolling_dates=[str(d.date()) for d in rm.rolling_sharpe.dropna().index] if hasattr(rm.rolling_sharpe, 'index') else [],
        # Trade analysis
        trade_analysis=trade_analysis_result.to_dict() if trade_analysis_result else {},
        # Statistical tests
        sharpe_ci_lower=sig.sharpe_ci[0] if sig else 0.0,
        sharpe_ci_upper=sig.sharpe_ci[1] if sig else 0.0,
        annual_return_ci_lower=sig.annual_return_ci[0] if sig else 0.0,
        annual_return_ci_upper=sig.annual_return_ci[1] if sig else 0.0,
        return_t_stat=sig.return_t_stat if sig else 0.0,
        return_p_value=sig.return_p_value if sig else 0.0,
        # Metadata
        backtest_id=hash(f"{factor_name}_{datetime.now().isoformat()}") % 10**16,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        run_config={
            "initial_capital": initial_capital, "commission": commission,
            "slippage": slippage, "n_quantiles": n_quantiles,
            "direction": direction, "size": size,
            "risk_free_rate": risk_free_rate,
        },
        equity_dates=equity_dates,
    )


def _empty_result(reason: str = "") -> BacktestResult:
    return BacktestResult(
        total_return=0.0, annual_return=0.0, sharpe_ratio=0.0,
        max_drawdown=0.0, win_rate=0.0, equity_curve=[],
    )


def _prepare_close(ohlcv: pd.DataFrame) -> pd.DataFrame:
    if isinstance(ohlcv.index, pd.MultiIndex):
        if "close" in ohlcv.columns:
            return ohlcv["close"].unstack(level="symbol")
        return pd.DataFrame()
    if "close" in ohlcv.columns:
        return ohlcv[["close"]]
    return ohlcv


def _prepare_factor_wide(factor: pd.Series | pd.DataFrame) -> pd.DataFrame:
    if isinstance(factor, pd.Series):
        if isinstance(factor.index, pd.MultiIndex):
            return factor.unstack(level="symbol")
        return factor.to_frame("factor")
    return factor


def _quantile_signal(factor_wide: pd.DataFrame, n_quantiles: int, top: bool = True) -> pd.DataFrame:
    ranks = factor_wide.rank(axis=1, pct=True)
    if top:
        return ranks >= (n_quantiles - 1) / n_quantiles
    else:
        return ranks <= 1.0 / n_quantiles


def _safe_stat(stats: pd.Series | dict, key: str, default: float) -> float:
    if hasattr(stats, 'get'):
        val = stats.get(key, default)
    else:
        val = stats.get(key, default) if isinstance(stats, dict) else default
    if isinstance(val, pd.Timestamp):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default
