from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.backtesting.data_prep import prepare_close
from analysis_v2.backtesting.engine import single_factor_backtest
from analysis_v2.core.types import BacktestResult

try:
    from analysis_v2.evaluation.panel_utils import (
        build_factor_panel,
        build_returns_panel,
    )
    from analysis_v2.evaluation.statistics.quality_gate import QualityGate

    EVAL_AVAILABLE = True
except ImportError:
    EVAL_AVAILABLE = False


def multi_factor_backtest(
    ohlcv: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    factor_names: list[str],
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    weight_scheme: str = "equal",
    direction: str = "long",
    benchmark: pd.Series | None = None,
    **kwargs,
) -> BacktestResult:
    factor_dfs: dict[str, pd.DataFrame] = {}
    for name in factor_names:
        if name in factors:
            f = factors[name]
            if isinstance(f.index, pd.MultiIndex):
                f = (
                    f.iloc[:, 0].unstack(level="symbol")
                    if isinstance(f, pd.DataFrame)
                    else f.unstack(level="symbol")
                )
            factor_dfs[name] = f

    if not factor_dfs:
        return BacktestResult(
            total_return=0.0,
            annual_return=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            win_rate=0.0,
            equity_curve=[],
        )

    normalized: dict[str, pd.DataFrame] = {}
    for name, f in factor_dfs.items():
        mean = f.mean()
        std = f.std()
        normalized[name] = (f - mean) / std.replace(0, np.nan)

    from .weights import equal_weights, normalize_weight_scores

    if weight_scheme == "equal":
        weights = equal_weights(list(normalized.keys()))
    elif weight_scheme == "ic_ir":
        scores: dict[str, float] = {}
        for name, f in normalized.items():
            ic = f.mean().mean()
            ir = f.std().mean()
            scores[name] = abs(ic / ir) if ir > 0 else 1.0
        weights = normalize_weight_scores(scores)
    elif weight_scheme == "ic_ir_v2" and EVAL_AVAILABLE:
        try:
            close = prepare_close(ohlcv)
            weights = _ic_ir_weights_v2(factor_dfs, close)
        except Exception:
            weights = equal_weights(list(normalized.keys()))
    else:
        weights = equal_weights(list(normalized.keys()))

    ref = next(iter(normalized.values()))
    index = ohlcv.index if not isinstance(ohlcv.index, pd.MultiIndex) else ref.index
    composite = pd.DataFrame(0.0, index=index, columns=ref.columns)
    for name, w in weights.items():
        if name in normalized:
            composite = composite.add(normalized[name] * w, fill_value=0.0)

    return single_factor_backtest(
        ohlcv=ohlcv,
        factor=composite,
        factor_name="composite",
        initial_capital=initial_capital,
        commission=commission,
        slippage=slippage,
        direction=direction,
        benchmark=benchmark,
        **kwargs,
    )


def _ic_ir_weights_v2(
    factors: dict[str, pd.DataFrame],
    close_data: pd.DataFrame,
    periods: list[int] = (5,),
) -> dict[str, float]:
    from .weights import equal_weights

    qg = QualityGate()
    ic_ir_values: dict[str, float] = {}

    for name, factor_df in factors.items():
        try:
            panel = build_factor_panel(factor_df, close_data)
            returns_panel = build_returns_panel(close_data, periods=periods)
            result = qg.validate_factor(panel, returns_panel, factor_name=name)
            ic_ir_values[name] = abs(result.ic_analysis.ic_ir)
        except Exception:
            ic_ir_values[name] = 1.0

    total = sum(ic_ir_values.values())
    if total <= 0:
        return equal_weights(list(factors.keys()))
    return {k: v / total for k, v in ic_ir_values.items()}
