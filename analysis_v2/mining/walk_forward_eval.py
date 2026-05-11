from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import (
    cross_sectional_ic,
    ic_ir,
    ic_mean,
    ic_positive_ratio,
)


@dataclass
class MiningWalkForwardConfig:
    n_splits: int = 3
    train_years: float = 2.0
    val_years: float = 0.5
    min_ic_ir: float = 0.5
    max_ic_drop: float = 0.5
    consistency_threshold: float = 0.6


@dataclass
class WalkForwardFactorResult:
    expression: str
    train_results: list[dict]
    val_results: list[dict]
    ic_drops: list[float]
    avg_train_ic_ir: float
    avg_val_ic_ir: float
    overall_ic_ir: float
    consistency_score: float
    passed: bool


@dataclass
class WalkForwardEvalResult:
    factor_results: list[WalkForwardFactorResult]
    pass_rate: float
    best_factors: list[WalkForwardFactorResult]


def _compute_factor_panel(data: pd.DataFrame, expression: str) -> pd.DataFrame:
    if expression in data.columns:
        vals = data[expression]
    else:
        vals = data.eval(expression)
    if isinstance(vals.index, pd.MultiIndex):
        vals = vals.unstack().sort_index()
        vals = vals.loc[:, ~vals.columns.duplicated()]
        return vals
    return vals.to_frame(expression).sort_index()


def _compute_returns_panel(data: pd.DataFrame, return_column: str) -> pd.DataFrame:
    ret = data[return_column]
    if isinstance(ret.index, pd.MultiIndex):
        ret = ret.unstack().sort_index()
        ret = ret.loc[:, ~ret.columns.duplicated()]
        return ret
    return ret.to_frame(return_column).sort_index()


def _compute_ic_stats(ic_series: pd.Series) -> dict[str, float]:
    return {
        "ic_mean": ic_mean(ic_series),
        "ic_ir": ic_ir(ic_series),
        "ic_pos_ratio": ic_positive_ratio(ic_series),
    }


def _create_splits(
    dates: pd.DatetimeIndex, n_splits: int, train_years: float, val_years: float
) -> list[tuple[int, int, int, int]]:
    n_dates = len(dates)
    train_days = int(train_years * 252)
    val_days = int(val_years * 252)
    window_days = train_days + val_days
    if n_dates < window_days:
        return []
    max_start = n_dates - window_days
    step = max_start // max(n_splits - 1, 1) if n_splits > 1 else 0
    splits = []
    for i in range(n_splits):
        ts = min(i * step, max_start)
        te = ts + train_days
        vs = te
        ve = vs + val_days
        if ve > n_dates:
            break
        splits.append((ts, te, vs, ve))
    return splits


def evaluate_mined_factors(
    expressions: list[str],
    data: pd.DataFrame,
    config: MiningWalkForwardConfig,
    return_column: str = "returns",
) -> WalkForwardEvalResult:
    if isinstance(data.index, pd.MultiIndex):
        all_dates = data.index.get_level_values(0).unique().sort_values()
    else:
        all_dates = data.index.sort_values()

    splits = _create_splits(
        all_dates, config.n_splits, config.train_years, config.val_years
    )

    factor_results = []
    returns_panel = _compute_returns_panel(data, return_column)

    for expr in expressions:
        factor_panel = _compute_factor_panel(data, expr)
        common_symbols = factor_panel.columns.intersection(returns_panel.columns)
        if len(common_symbols) == 0:
            continue

        fp_aligned = factor_panel[common_symbols]
        rp_aligned = returns_panel[common_symbols]

        train_results = []
        val_results = []
        ic_drops = []

        for ts, te, vs, ve in splits:
            train_dates = all_dates[ts:te]
            val_dates = all_dates[vs:ve]

            train_fp = fp_aligned.reindex(train_dates).dropna(how="all")
            train_rp = rp_aligned.reindex(train_dates).dropna(how="all")
            val_fp = fp_aligned.reindex(val_dates).dropna(how="all")
            val_rp = rp_aligned.reindex(val_dates).dropna(how="all")

            if len(train_fp) < 5 or len(val_fp) < 5:
                continue

            train_ic = cross_sectional_ic(train_fp, train_rp)
            val_ic = cross_sectional_ic(val_fp, val_rp)

            train_stats = _compute_ic_stats(train_ic)
            val_stats = _compute_ic_stats(val_ic)
            train_results.append(train_stats)
            val_results.append(val_stats)

            t_ir = train_stats["ic_ir"]
            v_ir = val_stats["ic_ir"]
            denom = max(abs(t_ir), 0.01)
            ic_drops.append((t_ir - v_ir) / denom)

        if not train_results:
            continue

        avg_train_ic_ir = float(np.mean([r["ic_ir"] for r in train_results]))
        avg_val_ic_ir = float(np.mean([r["ic_ir"] for r in val_results]))
        overall_ic_ir = 0.3 * avg_train_ic_ir + 0.7 * avg_val_ic_ir

        n_windows = len(train_results)
        passed_windows = sum(
            1
            for i in range(n_windows)
            if train_results[i]["ic_ir"] >= config.min_ic_ir
            and val_results[i]["ic_ir"] >= config.min_ic_ir
            and ic_drops[i] <= config.max_ic_drop
        )
        consistency_score = passed_windows / n_windows if n_windows > 0 else 0.0
        passed = consistency_score >= config.consistency_threshold

        factor_results.append(
            WalkForwardFactorResult(
                expression=expr,
                train_results=train_results,
                val_results=val_results,
                ic_drops=ic_drops,
                avg_train_ic_ir=avg_train_ic_ir,
                avg_val_ic_ir=avg_val_ic_ir,
                overall_ic_ir=overall_ic_ir,
                consistency_score=consistency_score,
                passed=passed,
            )
        )

    best_factors = [r for r in factor_results if r.passed]
    pass_rate = len(best_factors) / len(factor_results) if factor_results else 0.0

    return WalkForwardEvalResult(
        factor_results=factor_results,
        pass_rate=pass_rate,
        best_factors=best_factors,
    )


def plot_walk_forward_stability(result: WalkForwardEvalResult, top_k: int = 10) -> str:
    sorted_results = sorted(
        result.factor_results,
        key=lambda r: r.overall_ic_ir,
        reverse=True,
    )[:top_k]

    if not sorted_results:
        return "No factors to display."

    header = f"{'Expression':<40} {'Train_IC_IR':>12} {'Val_IC_IR':>12} {'Overall_IC_IR':>14} {'Consistency':>12} {'Passed':>8}"
    sep = "-" * len(header)
    lines = [header, sep]
    for r in sorted_results:
        expr = r.expression if len(r.expression) <= 38 else r.expression[:35] + "..."
        lines.append(
            f"{expr:<40} {r.avg_train_ic_ir:>12.4f} {r.avg_val_ic_ir:>12.4f} {r.overall_ic_ir:>14.4f} {r.consistency_score:>12.2%} {r.passed!s:>8}"
        )

    summary = (
        f"\nFactors evaluated: {len(result.factor_results)} | "
        f"Passed: {len(result.best_factors)} | "
        f"Pass rate: {result.pass_rate:.2%}"
    )
    lines.append(sep)
    lines.append(summary)

    return "\n".join(lines)
