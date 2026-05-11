"""Walk-forward validation module."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis_v2.core.types import BacktestResult


@dataclass
class WalkForwardConfig:
    n_windows: int = 5
    train_ratio: float = 0.7
    min_train_days: int = 252
    min_test_days: int = 63
    expanding: bool = True


@dataclass
class WalkForwardResult:
    window_results: list[dict] = field(default_factory=list)
    avg_oos_sharpe: float = 0.0
    avg_oos_return: float = 0.0
    oos_sharpe_std: float = 0.0
    sharpe_drop: float = 0.0
    stability_score: float = 0.0


def walk_forward_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    config: WalkForwardConfig,
    backtest_fn: Callable[..., BacktestResult],
    **kwargs,
) -> WalkForwardResult:
    common_idx = ohlcv.index.intersection(factor.index)
    ohlcv = ohlcv.loc[common_idx].sort_index()
    factor = factor.loc[common_idx].sort_index()
    total_n = len(ohlcv)
    window_edges = np.linspace(0, total_n, config.n_windows + 1, dtype=int)

    window_results: list[dict] = []
    oos_sharpes: list[float] = []
    oos_returns: list[float] = []
    is_sharpes: list[float] = []

    for i in range(config.n_windows):
        window_start = window_edges[i]
        window_end = window_edges[i + 1]
        window_len = window_end - window_start

        test_len = max(int(window_len * (1 - config.train_ratio)), config.min_test_days)
        train_len = window_len - test_len

        if train_len < config.min_train_days:
            continue

        if config.expanding:
            train_start = 0
        else:
            train_start = window_start

        train_end = window_end - test_len
        test_start = train_end
        test_end = window_end

        train_data = ohlcv.iloc[train_start:train_end]
        train_factor = factor.iloc[train_start:train_end]
        test_data = ohlcv.iloc[test_start:test_end]
        test_factor = factor.iloc[test_start:test_end]

        train_result = backtest_fn(train_data, train_factor, **kwargs)
        test_result = backtest_fn(test_data, test_factor, **kwargs)

        window_results.append(
            {
                "window_idx": i,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "in_sample_metrics": {
                    "total_return": train_result.total_return,
                    "sharpe_ratio": train_result.sharpe_ratio,
                    "max_drawdown": train_result.max_drawdown,
                    "volatility": train_result.volatility,
                },
                "out_of_sample_metrics": {
                    "total_return": test_result.total_return,
                    "sharpe_ratio": test_result.sharpe_ratio,
                    "max_drawdown": test_result.max_drawdown,
                    "volatility": test_result.volatility,
                },
            }
        )

        oos_sharpes.append(test_result.sharpe_ratio)
        oos_returns.append(test_result.total_return)
        is_sharpes.append(train_result.sharpe_ratio)

    avg_oos_sharpe = float(np.mean(oos_sharpes)) if oos_sharpes else 0.0
    avg_oos_return = float(np.mean(oos_returns)) if oos_returns else 0.0
    oos_sharpe_std = float(np.std(oos_sharpes)) if oos_sharpes else 0.0
    avg_is_sharpe = float(np.mean(is_sharpes)) if is_sharpes else 0.0
    sharpe_drop = avg_is_sharpe - avg_oos_sharpe
    stability_score = max(0.0, 1.0 - sharpe_drop / max(avg_is_sharpe, 0.01))

    return WalkForwardResult(
        window_results=window_results,
        avg_oos_sharpe=avg_oos_sharpe,
        avg_oos_return=avg_oos_return,
        oos_sharpe_std=oos_sharpe_std,
        sharpe_drop=sharpe_drop,
        stability_score=stability_score,
    )


def walk_forward_validation_report(result: WalkForwardResult) -> str:
    lines: list[str] = []
    lines.append("# Walk-Forward Validation Report")
    lines.append("")
    lines.append("## Aggregate Statistics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Avg OOS Sharpe | {result.avg_oos_sharpe:.3f} |")
    lines.append(f"| Avg OOS Return | {result.avg_oos_return:.2%} |")
    lines.append(f"| OOS Sharpe Std | {result.oos_sharpe_std:.3f} |")
    lines.append(f"| Sharpe Drop (IS - OOS) | {result.sharpe_drop:.3f} |")
    lines.append(f"| Stability Score | {result.stability_score:.3f} |")
    lines.append("")

    if result.window_results:
        lines.append("## Per-Window Results")
        lines.append("")
        for wr in result.window_results:
            lines.append(f"### Window {wr['window_idx']}")
            lines.append("")
            lines.append("| | Value |")
            lines.append("|--------|-------|")
            lines.append(
                f"| Train Range | {wr['train_start']} \u2013 {wr['train_end']} |"
            )
            lines.append(f"| Test Range | {wr['test_start']} \u2013 {wr['test_end']} |")
            lines.append("")
            lines.append("#### In-Sample")
            lines.append("")
            ism = wr["in_sample_metrics"]
            lines.append(f"- Return: {ism['total_return']:.2%}")
            lines.append(f"- Sharpe: {ism['sharpe_ratio']:.3f}")
            lines.append(f"- MaxDD: {ism['max_drawdown']:.2%}")
            lines.append(f"- Volatility: {ism['volatility']:.2%}")
            lines.append("")
            lines.append("#### Out-of-Sample")
            lines.append("")
            osm = wr["out_of_sample_metrics"]
            lines.append(f"- Return: {osm['total_return']:.2%}")
            lines.append(f"- Sharpe: {osm['sharpe_ratio']:.3f}")
            lines.append(f"- MaxDD: {osm['max_drawdown']:.2%}")
            lines.append(f"- Volatility: {osm['volatility']:.2%}")
            lines.append("")

    return "\n".join(lines)
