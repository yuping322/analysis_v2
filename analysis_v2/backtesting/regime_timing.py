"""Regime timing backtest: market-level position sizing based on premium rate regime.

Uses pre-computed premium+regime data cached by experiment_final.py.
The regime signal (high/mid/low) is mapped to a CSI 500 position size,
with realistic trading costs applied.

Data source
-----------
The premium+regime parquet is computed by running the experiment script:
  data_cache/temp/research/sentiment_cycle_v2_dgtiger_20260702/experiment_final.py
It is cached at:
  data_cache/market_data/daily/premium/premium_regime.parquet
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.types import BacktestResult, BenchmarkMetrics

logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
DEFAULT_CACHE_PATH = (
    PROJ / "data_cache/market_data/daily/premium/premium_regime.parquet"
)


def load_premium_data(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
) -> pd.DataFrame | None:
    """Load cached premium+regime data.

    Returns None if the cache file doesn't exist.
    """
    path = Path(cache_path)
    if not path.exists():
        logger.warning("Premium cache not found at %s", path)
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


def compute_backtest_metrics(
    bt: pd.DataFrame,
    risk_free_rate: float = 0.03,
) -> dict[str, Any]:
    """Compute performance metrics from the regime backtest data.

    Parameters
    ----------
    bt : pd.DataFrame
        Must contain columns: net_ret, equity, market_ret, bh_equity, drawdown, regime
    risk_free_rate : float
        Annual risk-free rate.

    Returns
    -------
    dict with metric names and values
    """
    init_capital = 1_000_000
    total_ret = float(bt["equity"].iloc[-1] / init_capital - 1)
    n_days = max(len(bt), 1)
    years = max(n_days / 252, 1 / 252)
    ann_ret = (1 + total_ret) ** (1 / years) - 1 if total_ret > -1 else -1

    vol = (
        float(bt["net_ret"].std() * np.sqrt(252))
        if bt["net_ret"].std() > 0
        else 0.0
    )

    daily_rf = risk_free_rate / 252
    excess = bt["net_ret"] - daily_rf
    sharpe = (
        float(excess.mean() / bt["net_ret"].std() * np.sqrt(252))
        if bt["net_ret"].std() > 1e-12
        else 0.0
    )

    max_dd = float(bt["drawdown"].min())
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0
    win_rate = float((bt["net_ret"] > 0).mean())
    total_cost_bps = float(bt.get("cost", pd.Series(0.0)).sum() * 10000)

    # Benchmark
    bh_total = float(bt["bh_equity"].iloc[-1] / init_capital - 1)
    bh_ann = (1 + bh_total) ** (1 / years) - 1 if bh_total > -1 else -1
    bh_vol = (
        float(bt["market_ret"].std() * np.sqrt(252))
        if bt["market_ret"].std() > 0
        else 0.0
    )
    bh_sharpe = (
        float(bt["market_ret"].mean() / bt["market_ret"].std() * np.sqrt(252))
        if bt["market_ret"].std() > 1e-12
        else 0.0
    )

    # Regime-wise performance
    regime_perf = {}
    for regime in ["high", "mid", "low"]:
        sub = bt[bt["regime"] == regime]
        if len(sub) < 3:
            continue
        regime_perf[regime] = {
            "n_days": int(len(sub)),
            "market_mean_bps": float(sub["market_ret"].mean() * 10000),
            "strategy_mean_bps": float(sub["net_ret"].mean() * 10000),
            "win_rate": float((sub["net_ret"] > 0).mean()),
        }

    # Drawdown detail
    dd_start_idx = bt["drawdown"].idxmin()
    dd_end_idx = (
        bt["drawdown"].iloc[dd_start_idx:].idxmax()
        if dd_start_idx < len(bt) - 1
        else bt.index[-1]
    )

    return {
        "total_return_pct": float(total_ret * 100),
        "annual_return_pct": float(ann_ret * 100),
        "volatility_pct": float(vol * 100),
        "sharpe_ratio": float(sharpe),
        "max_drawdown_pct": float(max_dd * 100),
        "calmar_ratio": float(calmar),
        "win_rate_pct": float(win_rate * 100),
        "n_trading_days": int(n_days),
        "total_cost_bps": float(total_cost_bps),
        "benchmark_total_return_pct": float(bh_total * 100),
        "benchmark_annual_return_pct": float(bh_ann * 100),
        "benchmark_volatility_pct": float(bh_vol * 100),
        "benchmark_sharpe": float(bh_sharpe),
        "regime_performance": regime_perf,
        "regime_distribution": {
            r: int((bt["regime"] == r).sum()) for r in ["high", "mid", "low"]
        },
        "median_prem_ma10_bps": float(bt["prem_ma10"].median() * 10000),
    }


def build_backtest_result(
    bt: pd.DataFrame,
    metrics: dict[str, Any],
) -> BacktestResult:
    """Build a BacktestResult from the backtest data and metrics."""
    return BacktestResult(
        total_return=metrics["total_return_pct"] / 100,
        annual_return=metrics["annual_return_pct"] / 100,
        sharpe_ratio=metrics["sharpe_ratio"],
        max_drawdown=metrics["max_drawdown_pct"] / 100,
        win_rate=metrics["win_rate_pct"] / 100,
        equity_curve=bt["equity"].tolist(),
        trades=int((bt["position"].diff().abs() > 0).sum()),
        calmar_ratio=metrics["calmar_ratio"],
        volatility=metrics["volatility_pct"] / 100,
        metrics=metrics,
        daily_returns=bt["net_ret"].tolist(),
        daily_return_dates=bt["date"].dt.strftime("%Y-%m-%d").tolist(),
        equity_dates=bt["date"].dt.strftime("%Y-%m-%d").tolist(),
        run_config={
            "type": "regime_timing",
            "instrument": "CSI 500 (000905.SH)",
            "position_map": {"high": 1.0, "mid": 0.5, "low": 0.0},
            "data_source": str(DEFAULT_CACHE_PATH),
            "cost_params": {
                "commission_bp": 3,
                "stamp_tax_bp": 10,
            },
        },
        benchmark=BenchmarkMetrics(
            benchmark_returns=bt["market_ret"].tolist(),
            benchmark_total_return=metrics["benchmark_total_return_pct"] / 100,
        ),
    )


def run_regime_backtest(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
    risk_free_rate: float = 0.03,
    start_date: str | None = None,
    end_date: str | None = None,
) -> BacktestResult | None:
    """Run the regime timing backtest and return a BacktestResult.

    This is the main entry point for framework integration.

    Parameters
    ----------
    cache_path : Path
        Path to the cached premium+regime parquet file.
    risk_free_rate : float
        Annual risk-free rate.
    start_date : str, optional
        Filter data from this date (YYYY-MM-DD).
    end_date : str, optional
        Filter data up to this date (YYYY-MM-DD).

    Returns
    -------
    BacktestResult or None if cached data unavailable.
    """
    bt = load_premium_data(cache_path)
    if bt is None:
        return None

    # Date filtering
    if start_date:
        bt = bt[bt["date"] >= pd.Timestamp(start_date)]
    if end_date:
        bt = bt[bt["date"] <= pd.Timestamp(end_date)]

    if len(bt) < 10:
        logger.warning("Too few data points after filtering: %d", len(bt))
        return None

    bt = bt.reset_index(drop=True)
    metrics = compute_backtest_metrics(bt, risk_free_rate)
    result = build_backtest_result(bt, metrics)

    logger.info(
        "Regime backtest: Ret=%.1f%%, Sharpe=%.2f, MaxDD=%.1f%%, BH_Sharpe=%.2f",
        metrics["total_return_pct"],
        metrics["sharpe_ratio"],
        metrics["max_drawdown_pct"],
        metrics["benchmark_sharpe"],
    )

    return result
