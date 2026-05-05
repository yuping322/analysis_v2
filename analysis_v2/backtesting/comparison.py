"""Strategy comparison — run multiple backtests and compare."""
from __future__ import annotations

import pandas as pd

from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.types_integration import BacktestResult


def compare_strategies(
    ohlcv: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    strategies: dict[str, dict],
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
) -> dict[str, BacktestResult]:
    """Run multiple strategy backtests and return comparison results.

    Args:
        ohlcv: OHLCV data
        factors: Dict of factor name -> DataFrame
        strategies: Dict of strategy_name -> config dict
            config keys: factor_names, weight_scheme, direction, etc.
        initial_capital: Starting capital
        commission: Commission rate
        slippage: Slippage rate

    Returns:
        Dict of strategy_name -> BacktestResult
    """
    results: dict[str, BacktestResult] = {}
    for name, config in strategies.items():
        result = multi_factor_backtest(
            ohlcv=ohlcv,
            factors=factors,
            factor_names=config.get("factor_names", []),
            initial_capital=initial_capital,
            commission=commission,
            slippage=slippage,
            weight_scheme=config.get("weight_scheme", "equal"),
            direction=config.get("direction", "long"),
        )
        results[name] = result
    return results


def strategies_to_dataframe(results: dict[str, BacktestResult]) -> pd.DataFrame:
    """Convert comparison results to a ranked DataFrame.

    Args:
        results: Dict of strategy_name -> BacktestResult

    Returns:
        DataFrame with metrics and ranking
    """
    records = []
    for name, r in results.items():
        records.append({
            "strategy": name,
            "total_return": r.total_return,
            "annual_return": r.annual_return,
            "sharpe_ratio": r.sharpe_ratio,
            "max_drawdown": r.max_drawdown,
            "win_rate": r.win_rate,
            "calmar_ratio": r.calmar_ratio,
            "trades": r.trades,
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("sharpe_ratio", ascending=False)
        df["rank"] = range(1, len(df) + 1)
    return df
