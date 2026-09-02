from __future__ import annotations

# single_factor_backtest is a distinct, vectorbt-backed EVENT-DRIVEN quantile
# engine (entries/exits on rank crossing a threshold, not a fixed rebalance
# schedule) — it is NOT a duplicate execution path to be mechanically
# replaced by strategy_runner.run_strategy_backtest. BacktestRunner
# (runner.py, engine="vectorbt") itself wraps this function for one of its
# two engine modes, so "use BacktestRunner instead" is not actually an
# escape from it. New code building a weight matrix should still prefer
# run_strategy_backtest / run_factor_strategy_backtest (ADR-0004/0005); this
# module stays for callers that need genuine event-driven quantile signals
# (see docs/adr/0005-backtest-execution-core-consolidation.md).
#
# OPTIONAL DEPENDENCY: this engine requires the `backtesting` extra
# (`uv sync --extra backtesting`) because vectorbt is not installed by
# default. Everything reachable from single_factor_backtest inherits that
# requirement — cli_commands/backtest.py, runner.py (engine="vectorbt"),
# comparison.py, walk_forward.py, sparse_signal.py, multi_factor.py.
# The main execution path (strategy_runner.execute_weights) has no such
# dependency; see ADR-0014 §2.
import logging
import warnings
from collections import defaultdict
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

try:
    from vectorbt.portfolio.enums import SizeType
except ImportError:
    SizeType = None

from analysis_v2.backtesting.cost_model import DEFAULT_COSTS
from analysis_v2.backtesting.data_prep import (
    _safe_stat,
    align_data,
    prepare_close,
    prepare_factor_wide,
)
from analysis_v2.backtesting.market_impact import estimate_market_impact
from analysis_v2.backtesting.metrics import (
    calculate_period_breakdown,
    calculate_rolling_metrics,
)
from analysis_v2.backtesting.risk_stop_loss import StopLossConfig, StopLossManager
from analysis_v2.backtesting.statistical_tests import calculate_significance
from analysis_v2.backtesting.trade_analyzer import analyze_trades, rebuild_round_trips
from analysis_v2.backtesting.types import (
    QuantileSignalGenerator,
    SignalGenerator,
    TradeRecord,
)
from analysis_v2.backtesting.validation import BacktestValidator
from analysis_v2.core.types import BacktestResult
from analysis_v2.indicators.price_limit import identify_stock_type


def _resolve_execution_price(
    ohlcv: pd.DataFrame,
    execution_price: str = "close",
) -> pd.DataFrame:
    """Return wide-format price panel used for fills (close or open)."""
    if execution_price == "close":
        return prepare_close(ohlcv)
    if execution_price == "open":
        if isinstance(ohlcv.index, pd.MultiIndex):
            if "open" in ohlcv.columns:
                panel = ohlcv["open"].unstack(level="symbol")
                return panel.ffill().dropna(axis=1, how="all")
        if "open" in getattr(ohlcv, "columns", []):
            return ohlcv[["open"]].ffill().dropna(axis=1, how="all")
    return prepare_close(ohlcv)  # fallback


def _build_limit_mask(
    close: pd.DataFrame,
    limit_pcts: dict[str, float],
    threshold: float = 0.001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Vectorized panel-level limit_up / limit_down detection."""
    if close.empty:
        empty = pd.DataFrame(False, index=close.index, columns=close.columns)
        return empty, empty.copy()
    prev_close = close.shift(1)
    denom = prev_close.replace(0, np.nan)
    change = (close - prev_close) / denom
    if limit_pcts:
        limit_series = pd.Series(limit_pcts).reindex(close.columns)
    else:
        limit_series = pd.Series(0.10, index=close.columns)
    limit_series = limit_series.fillna(0.10)
    limit_panel = pd.DataFrame(
        np.broadcast_to(limit_series.values, close.shape),
        index=close.index,
        columns=close.columns,
    )
    limit_up = (change >= limit_panel - threshold).fillna(False)
    limit_down = (change <= -limit_panel + threshold).fillna(False)
    return limit_up, limit_down


def _apply_market_impact(
    size: float,
    close: pd.DataFrame,
    entries: pd.DataFrame | None,
    adv_panel: pd.DataFrame | None,
) -> float:
    """Reduce ``size`` by Almgren-Chriss market impact (single scalar)."""
    if entries is None or adv_panel is None or adv_panel.empty:
        return size
    if isinstance(entries, pd.DataFrame) and not entries.any().any():
        return size
    trade_value = entries.astype(float) * size * close
    if trade_value.isna().all().all():
        return size
    try:
        impact = estimate_market_impact(
            float(trade_value.sum().sum()),
            float(adv_panel.stack().mean()),
        )
    except Exception:
        return size
    return max(size * (1.0 - float(impact)), size * 0.5)


def _apply_proactive_stop_loss(
    close: pd.DataFrame,
    entries: pd.DataFrame,
    exits: pd.DataFrame | None,
    stop_loss_pct: float,
) -> pd.DataFrame | None:
    """Force exit=True the day after position drops by ``stop_loss_pct`` from entry."""
    if stop_loss_pct <= 0 or entries is None or close.empty:
        return exits
    entry_price = close.where(entries.astype(bool)).ffill()
    pnl = (close - entry_price) / entry_price.replace(0, np.nan)
    triggered = (pnl <= -stop_loss_pct).shift(1).fillna(False)
    if exits is None:
        return triggered
    return exits | triggered


from .risk_benchmark import calculate_benchmark_comparison

try:
    from analysis_v2.evaluation.statistics.monitoring import FactorMonitor  # noqa: F401

    _MONITORING_AVAILABLE = True
except ImportError:
    _MONITORING_AVAILABLE = False

logger = logging.getLogger(__name__)

try:
    import vectorbt as vbt

    VECTORBT_AVAILABLE = True
    _SIZETYPE_PERCENT = (
        "percent"  # vbt 1.0.0 uses string enum instead of SizeType.Percent
    )
except ImportError:
    VECTORBT_AVAILABLE = False

_DEFAULT_SIGNAL_GENERATOR = QuantileSignalGenerator()


def _apply_industry_limit_to_entries(
    entries: pd.DataFrame,
    industry_map: dict[str, str],
    limit_pct: float,
) -> pd.DataFrame:
    """Mask entries for symbols in industries whose exposure exceeds ``limit_pct``.

    For each rebalance day, group active entries by industry. If any industry's
    fraction of total entries exceeds ``limit_pct``, drop entries (in deterministic
    alphabetical tail order) until the industry's fraction equals ``limit_pct``.
    Returns a new DataFrame with the masked entries.
    """
    if entries is None or entries.empty or not industry_map or limit_pct <= 0:
        return entries
    out = entries.copy()
    for date_idx in entries.index:
        active_cols = entries.columns[entries.loc[date_idx]]
        if len(active_cols) == 0:
            continue
        total = len(active_cols)
        by_industry: dict[str, list[str]] = defaultdict(list)
        for sym in active_cols:
            by_industry[industry_map.get(str(sym), "Other")].append(str(sym))
        for syms in by_industry.values():
            if len(syms) / total > limit_pct:
                keep = max(1, int(total * limit_pct))
                drop = sorted(syms)[keep:]
                for sym in drop:
                    if sym in out.columns:
                        out.loc[date_idx, sym] = False
    return out


def _load_industry_map() -> dict[str, str]:
    """Lazy-load symbol→industry_l1 mapping from FactorCache (best-effort)."""
    try:
        from analysis_v2.core import FactorCache

        cache = FactorCache()
        ind_panel = cache.load_meta_panel("industry")
        if ind_panel is None or ind_panel.empty:
            return {}
        if "symbol" in ind_panel.columns and "industry_l1" in ind_panel.columns:
            return {
                str(sym): str(ind)
                for sym, ind in zip(
                    ind_panel["symbol"], ind_panel["industry_l1"], strict=False
                )
                if sym and ind
            }
    except Exception:
        logger.debug("industry_map load failed (non-fatal)", exc_info=True)
    return {}


def single_factor_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    factor_name: str = "factor",
    initial_capital: float = 1_000_000,
    commission: float = DEFAULT_COSTS.commission,
    slippage: float = DEFAULT_COSTS.slippage,
    stamp_tax: float = DEFAULT_COSTS.stamp_tax,
    n_quantiles: int = 5,
    direction: str = "long",
    size: float = 0.1,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = DEFAULT_COSTS.risk_free_rate,
    bootstrap_samples: int = 1000,
    rolling_window: int = 60,
    strict_validation: bool = False,
    monitor: Any = None,
    signal_generator: SignalGenerator | None = None,
    enforce_t_plus_1: bool = True,
    rebalance_freq: str = "D",
    stop_loss_config: StopLossConfig | None = None,
    stamp_tax_direction: str = DEFAULT_COSTS.stamp_tax_direction,
    execution_price: str = "close",
    enable_limit_filter: bool = True,
    enable_market_impact: bool = True,
    adv_panel: pd.DataFrame | None = None,
    proactive_stop_loss: bool = True,
    industry_limit_pct: float = 0.0,
    industry_map: dict[str, str] | None = None,
) -> BacktestResult:
    if not VECTORBT_AVAILABLE:
        msg = (
            "single_factor_backtest 需要可选依赖 vectorbt（事件驱动分位数回测引擎）。"
            "安装：uv sync --extra backtesting。"
            "若只需权重矩阵回测（固定周期调仓），改用 "
            "analysis_v2.backtesting.run_strategy_backtest —— 它不需要 vectorbt。"
        )
        raise ImportError(msg)

    if ohlcv.empty or (isinstance(factor, pd.Series) and factor.empty):
        return _empty_result("empty input")

    validator = BacktestValidator(strict=strict_validation)
    validator.validate_all(ohlcv=ohlcv, factor=factor, benchmark=benchmark)
    if validator.errors:
        if strict_validation:
            raise ValueError(f"Validation failed: {validator.errors}")
        logger.warning("Validation warnings: %s", validator.warnings)

    close = _resolve_execution_price(ohlcv, execution_price)
    factor_wide = prepare_factor_wide(factor)

    if close.empty or factor_wide.empty:
        return _empty_result("empty close or factor")

    close, factor_wide = align_data(close, factor_wide)

    if rebalance_freq.upper() not in {"D", "1D", "DAY", "DAILY"}:
        # Keep the latest signal between rebalance dates.  This makes the
        # BacktestConfig.rebalance_freq effective without a second engine.
        rebalance_dates = (
            factor_wide.index.to_series()
            .groupby(pd.Grouper(freq=rebalance_freq))
            .max()
            .dropna()
        )
        factor_wide = (
            factor_wide.loc[pd.DatetimeIndex(rebalance_dates)]
            .reindex(close.index)
            .ffill()
        )

    gen = signal_generator or _DEFAULT_SIGNAL_GENERATOR
    sig = gen.generate(factor_wide, n_quantiles, direction)
    if len(sig) == 4:
        long_entries, long_exits, short_entries, short_exits = sig
    elif len(sig) == 2:
        long_entries, long_exits = sig
        short_entries, short_exits = None, None
    else:
        long_entries = sig[0]
        long_exits = sig[1] if len(sig) > 1 else None
        short_entries = sig[2] if len(sig) > 2 else None
        short_exits = sig[3] if len(sig) > 3 else None

    if enforce_t_plus_1:
        # Save pre-shift entries to derive exits: exit whenever rank drops below threshold
        _entries_raw = (
            long_entries.copy() if hasattr(long_entries, "copy") else long_entries
        )
        long_entries = long_entries.shift(1, fill_value=False)
        # Exit when NOT in top quantile (with t+1), so every rank drop triggers a full exit.
        # This replaces the crossover-only exit from QuantileSignalGenerator which misses
        # subsequent non-top days, leaving many positions open (Total Closed Trades = 0).
        if long_exits is not None:
            long_exits = (~_entries_raw).shift(1, fill_value=False)
        if short_entries is not None:
            short_entries = short_entries.shift(1, fill_value=False)
        if short_exits is not None:
            short_exits = short_exits.shift(1, fill_value=False)

    if not long_entries.values.any():
        # Fallback: fill column-wise NaN with that column's median and retry.
        # This handles factors that are NaN-heavy on some dates due to rolling windows.
        filled = factor_wide.fillna(factor_wide.median())
        if not filled.equals(factor_wide):
            sig2 = gen.generate(filled, n_quantiles, direction)
            if len(sig2) >= 2:
                long_entries2 = sig2[0]
                if long_entries2.values.any():
                    long_exits2 = sig2[1] if len(sig2) > 1 else None
                    short_entries2 = sig2[2] if len(sig2) > 2 else None
                    short_exits2 = sig2[3] if len(sig2) > 3 else None
                    long_entries = long_entries2
                    long_exits = long_exits2
                    short_entries = short_entries2
                    short_exits = short_exits2
                    logger.info("Retry with column-median-filled factor succeeded")
        if not long_entries.values.any():
            return _empty_result("no entries generated")

    # ── Phase 1 wiring: limit filter, market impact, proactive stop loss ──
    if enable_limit_filter and not close.empty:
        try:
            limit_pcts = identify_stock_type([str(c) for c in close.columns])
            limit_up, limit_down = _build_limit_mask(close, limit_pcts)
            if long_entries is not None:
                long_entries = long_entries & ~limit_up
            if long_exits is not None:
                long_exits = long_exits & ~limit_down
            if short_entries is not None:
                short_entries = short_entries & ~limit_down
            if short_exits is not None:
                short_exits = short_exits & ~limit_up
        except Exception:
            logger.warning("Limit filter skipped due to error", exc_info=True)

    if enable_market_impact and adv_panel is not None:
        size = _apply_market_impact(size, close, long_entries, adv_panel)

    if (
        proactive_stop_loss
        and stop_loss_config is not None
        and getattr(stop_loss_config, "position_stop_loss_pct", 0) > 0
    ):
        long_exits = _apply_proactive_stop_loss(
            close,
            long_entries,
            long_exits,
            stop_loss_config.position_stop_loss_pct,
        )

    # ── Phase 2.10: industry exposure hard cap ──
    if industry_limit_pct > 0:
        effective_map = industry_map or _load_industry_map()
        if effective_map and long_entries is not None:
            long_entries = _apply_industry_limit_to_entries(
                long_entries,
                effective_map,
                industry_limit_pct,
            )
        if effective_map and short_entries is not None:
            short_entries = _apply_industry_limit_to_entries(
                short_entries,
                effective_map,
                industry_limit_pct,
            )

    pf = _build_portfolio(
        close,
        long_entries,
        long_exits,
        short_entries,
        short_exits,
        initial_capital,
        commission,
        slippage,
        size,
        stamp_tax=stamp_tax,
        stamp_tax_direction=stamp_tax_direction,
    )

    equity = pf.value()
    if isinstance(equity, pd.DataFrame):
        equity = equity.sum(axis=1)

    if stop_loss_config is not None:
        try:
            stop_mgr = StopLossManager(stop_loss_config)
            trades_records = pf.trades.records
            if trades_records is not None and len(trades_records) > 0:
                for _, trade in trades_records.iterrows():
                    sym = trade.get("Column", "")
                    entry_p = trade.get("Entry Price", 0.0)
                    exit_p = trade.get("Exit Price", 0.0)
                    if stop_mgr.check_position_stop(
                        sym, float(exit_p), float(entry_p), float(max(entry_p, exit_p))
                    ):
                        logger.info("Stop-loss triggered for %s", sym)
        except Exception:
            logger.warning(
                "StopLossManager encountered an error (non-fatal)", exc_info=True
            )

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=UserWarning, message=".*multiple columns.*"
        )
        try:
            stats = pf.stats()
        except Exception:
            logger.warning(
                "pf.stats() failed due to pandas 3.x incompatibility; "
                "computing fallback stats from equity curve + trades"
            )
            total_return_pct = float((equity.iloc[-1] / equity.iloc[0] - 1) * 100)
            cummax_equity = equity.cummax()
            dd = (equity - cummax_equity) / cummax_equity
            max_dd_pct = float(dd.min() * 100)

            trades_df = pf.trades.records
            if (
                trades_df is not None
                and len(trades_df) > 0
                and "return" in trades_df.columns
            ):
                wins = int((trades_df["return"] > 0).sum())
                win_rate_pct = round(wins / len(trades_df) * 100, 4)
            else:
                win_rate_pct = 0.0

            tc = pf.trades.count()
            total_closed = int(tc.sum()) if hasattr(tc, "sum") else int(tc)
            sr = pf.sharpe_ratio()
            sharpe_val = float(sr.mean()) if isinstance(sr, pd.Series) else float(sr)
            stats = pd.Series(
                {
                    "Total Return [%]": total_return_pct,
                    "Max Drawdown [%]": max_dd_pct,
                    "Win Rate [%]": win_rate_pct,
                    "Total Closed Trades": total_closed,
                    "Calmar Ratio": 0.0,
                    "Sharpe Ratio": sharpe_val,
                    "Annualized Volatility": 0.0,
                }
            )

    # Compute portfolio-level returns from equity curve, NOT pf.returns().
    # pf.returns() for multi-column portfolios gives per-asset returns; summing
    # them inflates the scale (500 stocks × 0.1% = 50% "return") and breaks
    # period-breakdown compounding, rolling metrics, and benchmark comparison.
    returns = equity.pct_change().fillna(0)
    # Also annotate the return series so downstream consumers can inspect it.
    returns.name = "portfolio_return"

    core_metrics = _extract_core_metrics(stats, returns)
    # vectorbt 1.0.0: stats["Total Trades"] is PER-COLUMN average for
    # multi-column portfolios. Override with the true count.
    core_metrics["trades_count"] = len(pf.trades.records)
    # Manually compute Sharpe from the return series — vectorbt's multi-column
    # Sharpe can be inf/nan when per-column returns cancel (frequent with
    # accumulate=False and sparse trading).
    ret_clean = returns.dropna()
    if len(ret_clean) > 5:
        rf_daily = (1 + risk_free_rate) ** (1 / 252) - 1
        excess = ret_clean - rf_daily
        if excess.std() > 1e-12:
            core_metrics["sharpe"] = float(excess.mean() / excess.std() * np.sqrt(252))
        else:
            core_metrics["sharpe"] = 0.0
    trade_analysis_result = _compute_trade_analysis(
        pf, commission, initial_capital, core_metrics["total_return"]
    )
    bm_result = _compute_benchmark_comparison(
        core_metrics["ret_series"], benchmark, risk_free_rate, rolling_window
    )
    pb = calculate_period_breakdown(core_metrics["ret_series"])
    rm = calculate_rolling_metrics(core_metrics["ret_series"], window=rolling_window)
    sig = _compute_statistical_tests(
        core_metrics["ret_series"], benchmark, bootstrap_samples, risk_free_rate
    )
    alerts = _compute_monitoring(
        monitor, factor_name, core_metrics["ret_series"], trade_analysis_result
    )

    equity_list = equity.tolist() if hasattr(equity, "tolist") else list(equity)
    equity_dates = (
        [str(d.date()) if hasattr(d, "date") else str(d) for d in equity.index]
        if hasattr(equity, "index")
        else []
    )

    result = BacktestResult(
        monitoring_alerts=alerts,
        total_return=core_metrics["total_return"],
        annual_return=core_metrics["annual_return"],
        sharpe_ratio=core_metrics["sharpe"],
        max_drawdown=core_metrics["max_dd"],
        win_rate=core_metrics["win_rate_val"],
        equity_curve=equity_list,
        trades=core_metrics["trades_count"],
        volatility=core_metrics["volatility"],
        calmar_ratio=core_metrics["calmar"],
        metrics={k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}
        if hasattr(stats, "items")
        else {},
        backtest_id=hash(f"{factor_name}_{datetime.now().isoformat()}") % 10**16,
        timestamp=datetime.now().isoformat(timespec="seconds"),
        run_config={
            "initial_capital": initial_capital,
            "commission": commission,
            "slippage": slippage,
            "n_quantiles": n_quantiles,
            "direction": direction,
            "size": size,
            "risk_free_rate": risk_free_rate,
        },
        equity_dates=equity_dates,
    )

    result.benchmark_returns = benchmark.tolist() if benchmark is not None else []
    result.alpha = bm_result.alpha
    result.beta = bm_result.beta
    result.information_ratio = bm_result.information_ratio
    result.tracking_error = bm_result.tracking_error
    result.up_capture = bm_result.up_capture
    result.down_capture = bm_result.down_capture
    result.treynor_ratio = bm_result.treynor_ratio
    result.relative_drawdown = bm_result.relative_drawdown
    result.monthly_returns = (
        pb.monthly_returns.to_dict() if not pb.monthly_returns.empty else {}
    )
    result.yearly_returns = (
        pb.yearly_returns.to_dict() if not pb.yearly_returns.empty else {}
    )
    result.monthly_win_rate = pb.monthly_win_rate
    result.best_month = list(pb.best_month) if pb.best_month[0] else ("", 0.0)
    result.worst_month = list(pb.worst_month) if pb.worst_month[0] else ("", 0.0)
    result.rolling_sharpe = rm.rolling_sharpe.dropna().tolist()
    result.rolling_volatility = rm.rolling_volatility.dropna().tolist()
    result.rolling_drawdown = rm.rolling_drawdown.dropna().tolist()
    result.rolling_win_rate = rm.rolling_win_rate.dropna().tolist()
    result.rolling_dates = (
        [str(d.date()) for d in rm.rolling_sharpe.dropna().index]
        if hasattr(rm.rolling_sharpe, "index")
        else []
    )
    result.trade_analysis = (
        trade_analysis_result.to_dict() if trade_analysis_result else {}
    )
    result.sharpe_ci_lower = sig.sharpe_ci[0] if sig else 0.0
    result.sharpe_ci_upper = sig.sharpe_ci[1] if sig else 0.0
    result.annual_return_ci_lower = sig.annual_return_ci[0] if sig else 0.0
    result.annual_return_ci_upper = sig.annual_return_ci[1] if sig else 0.0
    result.return_t_stat = sig.return_t_stat if sig else 0.0
    result.return_p_value = sig.return_p_value if sig else 0.0

    # Daily return series
    result.daily_returns = returns.tolist()
    result.daily_return_dates = [
        str(d.date()) if hasattr(d, "date") else str(d) for d in returns.index
    ]
    # Daily holdings count from portfolio
    pf_value = pf.value()
    if isinstance(pf_value, pd.DataFrame):
        result.daily_holdings_count = (pf_value > 0).sum(axis=1).tolist()
    else:
        result.daily_holdings_count = [int(v > 0) for v in pf_value.tolist()]

    return result


def _build_portfolio(
    close: pd.DataFrame,
    long_entries: pd.DataFrame,
    long_exits: pd.DataFrame | None,
    short_entries: pd.DataFrame | None,
    short_exits: pd.DataFrame | None,
    initial_capital: float,
    commission: float,
    slippage: float,
    size: float,
    stamp_tax: float = 0.0005,
    stamp_tax_direction: str = "sell",
):
    """Build a vectorbt portfolio. ``stamp_tax`` is applied on the sell side
    (or both, per ``stamp_tax_direction``) by inflating per-trade fees.
    """

    fees = _build_per_direction_fees(
        close,
        long_entries,
        long_exits,
        short_entries,
        short_exits,
        commission,
        stamp_tax,
        stamp_tax_direction,
    )

    # Use accumulate=False so each entry/exit pair creates a complete round-trip.
    # With accumulate=True, partial reductions never fully close positions in
    # short backtest windows (41 dates × 300 symbols), leading to Total Closed Trades = 0.
    if short_entries is not None:
        # SizeType.Percent does not support position reversal (going from long
        # to short or vice versa).  Use SizeType.Value which expresses size as
        # a fixed cash amount per entry and handles reversal correctly.
        return vbt.Portfolio.from_signals(
            close=close,
            entries=long_entries,
            exits=long_exits,
            short_entries=short_entries,
            short_exits=short_exits,
            accumulate=False,
            init_cash=initial_capital,
            fees=fees,
            slippage=slippage,
            size=initial_capital * size,  # convert percentage to cash value
            size_type="value",
            freq="D",
        )
    return vbt.Portfolio.from_signals(
        close=close,
        entries=long_entries,
        exits=long_exits,
        accumulate=False,
        init_cash=initial_capital,
        fees=fees,
        slippage=slippage,
        size=size,
        size_type=_SIZETYPE_PERCENT,
        freq="D",
    )


def _build_per_direction_fees(
    close: pd.DataFrame,
    long_entries: pd.DataFrame,
    long_exits: pd.DataFrame | None,
    short_entries: pd.DataFrame | None,
    short_exits: pd.DataFrame | None,
    commission: float,
    stamp_tax: float,
    stamp_tax_direction: str,
) -> float | pd.DataFrame:
    """Return a per-fill fee grid (scalar or per-cell DataFrame).

    vectorbt 1.0 accepts a per-cell ``fees`` DataFrame aligned to the close
    panel. We only switch from scalar to DataFrame when stamp_tax > 0 and at
    least one direction is requested.
    """
    if stamp_tax <= 0 or stamp_tax_direction not in {"sell", "buy", "both"}:
        return commission
    fees = pd.DataFrame(commission, index=close.index, columns=close.columns)
    if stamp_tax_direction in ("sell", "both"):
        if long_exits is not None:
            fees = fees.mask(long_exits.astype(bool), commission + stamp_tax)
        if short_entries is not None:
            fees = fees.mask(short_entries.astype(bool), commission + stamp_tax)
    if stamp_tax_direction in ("buy", "both"):
        if long_entries is not None:
            fees = fees.mask(long_entries.astype(bool), commission + stamp_tax)
        if short_exits is not None:
            fees = fees.mask(short_exits.astype(bool), commission + stamp_tax)
    return fees


def _extract_core_metrics(
    stats: pd.Series, returns: pd.Series | pd.DataFrame
) -> dict[str, Any]:
    total_return = _safe_stat(stats, "Total Return [%]", 0.0) / 100.0
    sharpe = _safe_stat(stats, "Sharpe Ratio", 0.0)
    max_dd = _safe_stat(stats, "Max Drawdown [%]", 0.0) / 100.0
    win_rate_val = _safe_stat(stats, "Win Rate [%]", np.nan) / 100.0
    # Use "Total Closed Trades" (integer) over "Total Trades" (fractional = avg open positions)
    trades_count = int(round(_safe_stat(stats, "Total Closed Trades", 0)))
    calmar = _safe_stat(stats, "Calmar Ratio", 0.0)

    if total_return != 0.0:
        total_return = max(total_return, -0.999)
        n_days = max(len(returns.dropna()), 1)
        annual_return = (1 + total_return) ** (252 / n_days) - 1
    else:
        annual_return = 0.0

    ret_series = returns.dropna()
    if isinstance(ret_series, pd.DataFrame):
        ret_series = ret_series.iloc[:, 0]

    # vectorbt 1.0.0 no longer exposes "Annualized Volatility" in stats().
    # Fall back to manual computation from the return series.
    vol = _safe_stat(stats, "Annualized Volatility", None)
    if vol is None or (isinstance(vol, float) and vol == 0.0):
        # Re-derive from return series (more reliable)
        vol = float(ret_series.std() * np.sqrt(252)) if len(ret_series) > 1 else 0.0

    return {
        "total_return": float(total_return),
        "annual_return": float(annual_return),
        "sharpe": float(sharpe),
        "max_dd": float(-abs(max_dd)),
        "win_rate_val": float(win_rate_val) if not np.isnan(win_rate_val) else 0.0,
        "trades_count": trades_count,
        "volatility": float(vol),
        "calmar": float(calmar),
        "ret_series": ret_series,
    }


def _compute_trade_analysis(
    pf,
    commission: float,
    initial_capital: float,
    total_return: float,
):
    try:
        trades_df = pf.trades.records_readable
        if trades_df is not None and len(trades_df) > 0:
            trade_log = []
            for _, t in trades_df.iterrows():
                col = t.get("Column", "")
                trade_log.append(
                    TradeRecord(
                        date=t.get("Entry Timestamp", t.get("Exit Timestamp", "")),
                        code=str(col) if col else "",
                        action="BUY" if t.get("Size", 0) > 0 else "SELL",
                        size=abs(int(t.get("Size", 0))),
                        price=float(t.get("Entry Price", t.get("Exit Price", 0.0))),
                        value=float(
                            abs(int(t.get("Size", 0)))
                            * t.get("Entry Price", t.get("Exit Price", 0.0))
                        ),
                    )
                )
            round_trips = rebuild_round_trips(trade_log)
            trade_log_dicts = [t.to_dict() for t in trade_log]
            return analyze_trades(
                trade_log=trade_log_dicts,
                round_trips=round_trips,
                total_commission=0.0,
                total_return=total_return,
            )
    except Exception:
        logger.exception("Trade analysis failed during backtest")
    return None


def _compute_benchmark_comparison(
    ret_series: pd.Series,
    benchmark: pd.Series | None,
    risk_free_rate: float,
    rolling_window: int,
):
    alpha = beta = ir = te = up_cap = down_cap = treynor = rel_dd = 0.0
    from .risk_benchmark import BenchmarkComparison

    if benchmark is not None:
        bm = calculate_benchmark_comparison(
            ret_series,
            benchmark,
            risk_free_rate=risk_free_rate,
            rolling_window=rolling_window,
        )
        alpha = bm.alpha
        beta = bm.beta
        ir = bm.information_ratio
        te = bm.tracking_error
        up_cap = bm.up_capture
        down_cap = bm.down_capture
        treynor = bm.treynor_ratio
        rel_dd = bm.relative_drawdown

    return BenchmarkComparison(
        alpha=alpha,
        beta=beta,
        information_ratio=ir,
        tracking_error=te,
        up_capture=up_cap,
        down_capture=down_cap,
        treynor_ratio=treynor,
        relative_drawdown=rel_dd,
    )


def _compute_statistical_tests(
    ret_series: pd.Series,
    benchmark: pd.Series | None,
    bootstrap_samples: int,
    risk_free_rate: float,
):
    if len(ret_series) >= 20:
        bm_returns = benchmark.dropna() if benchmark is not None else None
        return calculate_significance(
            ret_series,
            benchmark_returns=bm_returns,
            n_bootstrap=bootstrap_samples,
            risk_free_rate=risk_free_rate,
        )
    return None


def _compute_monitoring(
    monitor: Any,
    factor_name: str,
    ret_series: pd.Series,
    trade_analysis_result,
) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    if monitor is not None and _MONITORING_AVAILABLE and len(ret_series) >= 60:
        try:
            from dataclasses import asdict

            if hasattr(monitor, "monitor_consecutive_losses"):
                alert = monitor.monitor_consecutive_losses(factor_name, ret_series)
                if alert:
                    alerts.append({"check": "consecutive_losses", **asdict(alert)})
            if hasattr(monitor, "monitor_turnover") and trade_analysis_result:
                turnover_vals = np.array([trade_analysis_result.avg_turnover_per_trade])
                if len(turnover_vals) > 0:
                    turnover_series = pd.Series(turnover_vals)
                    alert = monitor.monitor_turnover(factor_name, turnover_series)
                    if alert:
                        alerts.append({"check": "turnover_spike", **asdict(alert)})
        except Exception:
            logger.exception("FactorMonitor failed during backtest")
    return alerts


def _empty_result(reason: str = "") -> BacktestResult:
    return BacktestResult(
        total_return=0.0,
        annual_return=0.0,
        sharpe_ratio=0.0,
        max_drawdown=0.0,
        win_rate=0.0,
        equity_curve=[],
    )
