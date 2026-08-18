"""Walk-forward validation module."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.core.types import BacktestResult, PurgedWalkForwardConfig

logger = logging.getLogger(__name__)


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


# PurgedWalkForwardConfig 2026-08-15 下沉到 `core/types.py`（挨着
# SharedAnalysisConfig，同一条理由：evaluation 与 backtesting 共用的纯参数
# 容器不该住在其中一层里）。此处 import 回来，本模块的既有用法不变。


@dataclass
class PurgedWalkForwardResult:
    window_results: list[dict]
    avg_oos_sharpe: float
    avg_oos_return: float
    oos_sharpe_std: float
    sharpe_drop: float
    stability_score: float
    best_params: dict[str, Any] | None = None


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

        # Skip degenerate windows: total length insufficient for min train+test days
        min_required = config.min_train_days + config.min_test_days
        if window_len < min_required:
            logger.warning(
                "Skip window %d: window_len=%d < min_required=%d",
                i,
                window_len,
                min_required,
            )
            continue

        test_len = max(int(window_len * (1 - config.train_ratio)), config.min_test_days)
        # Clamp test_len so train_len never goes negative
        test_len = min(test_len, window_len - config.min_train_days)
        if test_len < config.min_test_days:
            logger.warning(
                "Skip window %d: test_len=%d < min_test_days=%d after clamp",
                i,
                test_len,
                config.min_test_days,
            )
            continue
        if test_len <= 0:
            logger.warning(
                "Skip window %d: test_len=%d non-positive after clamp", i, test_len
            )
            continue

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


def purged_walk_forward_backtest(
    ohlcv: pd.DataFrame,
    factor: pd.Series | pd.DataFrame,
    config: PurgedWalkForwardConfig | None = None,
    backtest_fn: Callable[..., BacktestResult] | None = None,
    param_grid: dict[str, list] | None = None,
    **kwargs,
) -> PurgedWalkForwardResult:
    """
    Purged walk-forward backtest with embargo periods.

    Train: [t, t+n_train-embargo]
    Test:  [t+n_train+purge, t+n_train+purge+n_test]

    The embargo prevents information leakage from train set into test set.
    The purge gap prevents overlap between train labels and test features.

    When param_grid is provided, the function performs grid search within
    each training window to select the best parameters, then evaluates
    on the test window.
    """

    if config is None:
        config = PurgedWalkForwardConfig()
    if backtest_fn is None:
        from analysis_v2.backtesting.engine import single_factor_backtest

        backtest_fn = single_factor_backtest

    close = (
        ohlcv["close"]
        if isinstance(ohlcv, pd.DataFrame) and "close" in ohlcv.columns
        else ohlcv
    )
    if isinstance(factor, pd.Series):
        factor_wide = (
            factor.unstack()
            if isinstance(factor.index, pd.MultiIndex)
            else factor.to_frame()
        )
    else:
        factor_wide = factor

    if isinstance(close, pd.DataFrame):
        common_idx = close.index.intersection(factor_wide.index)
    else:
        common_idx = factor_wide.index

    n_total = len(common_idx)
    if n_total < config.n_train + config.n_test + config.embargo + config.purge:
        return PurgedWalkForwardResult(
            window_results=[],
            avg_oos_sharpe=0.0,
            avg_oos_return=0.0,
            oos_sharpe_std=0.0,
            sharpe_drop=0.0,
            stability_score=0.0,
        )

    window_results = []
    oos_sharpes = []
    oos_returns = []
    is_sharpes = []

    for window in range(config.n_splits):
        if config.expanding:
            train_end = config.n_train + window * config.n_test
            if train_end > n_total - config.n_test:
                logger.info(
                    "Skip degenerate fold %d: train_end=%d > n_total-n_test=%d",
                    window,
                    train_end,
                    n_total - config.n_test,
                )
                continue
            train_start = 0
        else:
            train_start = window * config.n_test
            train_end = train_start + config.n_train
            if train_end + config.n_test > n_total:
                logger.info(
                    "Skip degenerate fold %d: train_end+n_test=%d > n_total=%d",
                    window,
                    train_end + config.n_test,
                    n_total,
                )
                continue

        test_start = train_end + config.purge
        test_end = min(test_start + config.n_test, n_total)

        effective_train_end = train_end - config.embargo
        if effective_train_end <= train_start:
            continue

        train_idx = common_idx[train_start:effective_train_end]
        test_idx = common_idx[test_start:test_end]

        if len(train_idx) < 10 or len(test_idx) < 5:
            continue

        if isinstance(close, pd.DataFrame):
            train_close = close.loc[train_idx]
            test_close = close.loc[test_idx]
        else:
            train_close = close
            test_close = close

        train_factor = factor_wide.loc[train_idx]
        test_factor = factor_wide.loc[test_idx]

        ohlcv_train = (
            ohlcv.loc[train_idx]
            if isinstance(ohlcv, pd.DataFrame) and ohlcv.index.name == close.index.name
            else ohlcv
        )
        ohlcv_test = (
            ohlcv.loc[test_idx]
            if isinstance(ohlcv, pd.DataFrame) and ohlcv.index.name == close.index.name
            else ohlcv
        )

        best_params: dict[str, Any] | None = None
        if param_grid:
            best_score = -float("inf")
            from itertools import product

            keys = list(param_grid.keys())
            for values in product(*param_grid.values()):
                params = dict(zip(keys, values, strict=False))
                try:
                    tr = backtest_fn(
                        ohlcv=ohlcv_train,
                        factor=train_factor,
                        factor_name=f"train_w{window}",
                        **{**kwargs, **params},
                    )
                    if tr.sharpe_ratio > best_score:
                        best_score = tr.sharpe_ratio
                        best_params = params
                except Exception as e:
                    logger.debug("Param combo failed: %s", e)
                    continue

        try:
            train_result = backtest_fn(
                ohlcv=ohlcv_train,
                factor=train_factor,
                factor_name=f"train_w{window}",
                **(best_params or kwargs),
            )
        except Exception as e:
            logger.warning("Train backtest failed on window %d: %s", window, e)
            continue

        try:
            test_result = backtest_fn(
                ohlcv=ohlcv_test,
                factor=test_factor,
                factor_name=f"test_w{window}",
                **(best_params or kwargs),
            )
        except Exception as e:
            logger.warning("Test backtest failed on window %d: %s", window, e)
            continue

        is_sharpe = train_result.sharpe_ratio
        oos_sharpe = test_result.sharpe_ratio
        oos_return = test_result.annual_return

        # NaN guard: skip folds with NaN metrics to avoid corrupting summary stats
        if np.isnan(oos_sharpe) or np.isnan(oos_return):
            logger.warning(
                "Skip fold %d: NaN metrics (oos_sharpe=%s, oos_return=%s)",
                window,
                oos_sharpe,
                oos_return,
            )
            continue

        window_results.append(
            {
                "window": window,
                "train_start": str(train_idx[0])[:10],
                "train_end": str(train_idx[-1])[:10],
                "test_start": str(test_idx[0])[:10],
                "test_end": str(test_idx[-1])[:10],
                "is_sharpe": is_sharpe,
                "oos_sharpe": oos_sharpe,
                "oos_return": oos_return,
                "oos_volatility": test_result.volatility,
                "oos_max_drawdown": test_result.max_drawdown,
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                "best_params": best_params,
            }
        )

        oos_sharpes.append(oos_sharpe)
        oos_returns.append(oos_return)
        is_sharpes.append(is_sharpe)

    if not window_results:
        return PurgedWalkForwardResult(
            window_results=[],
            avg_oos_sharpe=0.0,
            avg_oos_return=0.0,
            oos_sharpe_std=0.0,
            sharpe_drop=0.0,
            stability_score=0.0,
        )

    avg_is_sharpe = np.mean(is_sharpes)
    avg_oos_sharpe = np.mean(oos_sharpes)
    avg_oos_return = np.mean(oos_returns)
    oos_sharpe_std = np.std(oos_sharpes)
    sharpe_drop = avg_is_sharpe - avg_oos_sharpe
    stability_score = max(0.0, 1.0 - sharpe_drop / max(avg_is_sharpe, 0.01))

    return PurgedWalkForwardResult(
        window_results=window_results,
        avg_oos_sharpe=float(avg_oos_sharpe),
        avg_oos_return=float(avg_oos_return),
        oos_sharpe_std=float(oos_sharpe_std),
        sharpe_drop=float(sharpe_drop),
        stability_score=float(stability_score),
    )


def purged_walk_forward_validation_report(
    result: PurgedWalkForwardResult,
) -> str:
    """生成 purged walk-forward 文本报告."""

    lines = ["# Purged Walk-Forward Validation Report\n"]
    lines.append("## Aggregate OOS Performance")
    lines.append(f"- Avg OOS Sharpe: {result.avg_oos_sharpe:.4f}")
    lines.append(f"- Avg OOS Return: {result.avg_oos_return:.4f}")
    lines.append(f"- OOS Sharpe Std: {result.oos_sharpe_std:.4f}")
    lines.append(f"- Sharpe Drop (IS-OOS): {result.sharpe_drop:.4f}")
    lines.append(f"- Stability Score: {result.stability_score:.4f}")
    lines.append("")

    lines.append(f"## Per-Window Results ({len(result.window_results)} windows)")
    for wr in result.window_results:
        lines.append(f"### Window {wr['window']}")
        lines.append(
            f"- Train: {wr['train_start']} \u2192 {wr['train_end']} ({wr['n_train']} days)"
        )
        lines.append(
            f"- Test:  {wr['test_start']} \u2192 {wr['test_end']} ({wr['n_test']} days)"
        )
        lines.append(
            f"- IS Sharpe: {wr['is_sharpe']:.4f} | OOS Sharpe: {wr['oos_sharpe']:.4f}"
        )
        lines.append(
            f"- OOS Return: {wr['oos_return']:.4f} | OOS Vol: {wr.get('oos_volatility', 0):.4f}"
        )
        if wr.get("best_params"):
            lines.append(f"- Best Params: {wr['best_params']}")
        lines.append("")

    return "\n".join(lines)
