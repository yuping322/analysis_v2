"""Multi-factor backtesting — combine multiple factors."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.types_integration import BacktestResult


def multi_factor_backtest(
    ohlcv: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    factor_names: list[str],
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    weight_scheme: str = "equal",
    direction: str = "long",
    **kwargs,
) -> BacktestResult:
    """Run multi-factor composite backtest.

    Args:
        ohlcv: OHLCV data
        factors: Dict of factor name -> DataFrame (index=date, columns=symbols)
        factor_names: List of factor names to combine
        initial_capital: Starting capital
        commission: Commission rate
        slippage: Slippage rate
        weight_scheme: 'equal', 'ic_ir', or 'custom'
        direction: Trading direction

    Returns:
        BacktestResult
    """
    # Collect valid factor DataFrames
    factor_dfs: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        if name in factors:
            f = factors[name]
            if isinstance(f.index, pd.MultiIndex):
                f = f.iloc[:, 0].unstack(level="symbol") if isinstance(f, pd.DataFrame) else f.unstack(level="symbol")
            factor_dfs[name] = f

    if not factor_dfs:
        return BacktestResult(
            total_return=0.0, annual_return=0.0, sharpe_ratio=0.0,
            max_drawdown=0.0, win_rate=0.0, equity_curve=[],
        )

    # Normalize each factor (z-score)
    normalized: dict[str, pd.DataFrame] = {}
    for name, f in factor_dfs.items():
        mean = f.mean()
        std = f.std()
        normalized[name] = (f - mean) / std.replace(0, np.nan)

    # Compute weights
    if weight_scheme == "equal":
        weights = _equal_weights(list(normalized.keys()))
    elif weight_scheme == "ic_ir":
        weights = _ic_ir_weights(normalized)
    else:
        weights = {n: 1.0 / len(normalized) for n in normalized}

    # Composite score
    composite = pd.DataFrame(0.0, index=ohlcv.index if not isinstance(ohlcv.index, pd.MultiIndex) else normalized[next(iter(normalized))].index, columns=next(iter(normalized.values())).columns)
    composite = composite * 0.0
    for name, w in weights.items():
        if name in normalized:
            composite = composite.add(normalized[name] * w, fill_value=0.0)

    # Run single factor backtest on composite
    return single_factor_backtest(
        ohlcv=ohlcv,
        factor=composite,
        factor_name="composite",
        initial_capital=initial_capital,
        commission=commission,
        slippage=slippage,
        direction=direction,
        **kwargs,
    )


def _equal_weights(names: list[str]) -> dict[str, float]:
    w = 1.0 / len(names)
    return {n: w for n in names}


def _ic_ir_weights(normalized: dict[str, pd.DataFrame]) -> dict[str, float]:
    ic_irs: dict[str, float] = {}
    for name, f in normalized.items():
        ic = f.mean().mean()
        ir = f.std().mean()
        ic_irs[name] = abs(ic / ir) if ir > 0 else 1.0
    total = sum(ic_irs.values())
    if total > 0:
        return {n: v / total for n, v in ic_irs.items()}
    return _equal_weights(list(normalized.keys()))


def equal_weight_scheme(names: list[str]) -> list[float]:
    w = 1.0 / len(names)
    return [w] * len(names)


def ic_ir_weight_scheme(factor_rets: dict[str, pd.Series]) -> dict[str, float]:
    ic_irs: dict[str, float] = {}
    for name, ret in factor_rets.items():
        ic = ret.mean()
        ir = ret.std()
        ic_irs[name] = abs(ic / ir) if ir > 0 else 1.0
    total = sum(ic_irs.values())
    if total > 0:
        return {n: v / total for n, v in ic_irs.items()}
    return {n: 1.0 / len(factor_rets) for n in factor_rets}
