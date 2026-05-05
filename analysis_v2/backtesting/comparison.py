"""Strategy comparison — run multiple backtests, batch runner, and consensus stock picking."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.types_integration import BacktestResult


def compare_strategies(
    ohlcv: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    strategies: dict[str, dict],
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    return_series: dict[str, pd.Series] | None = None,
) -> dict[str, BacktestResult]:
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
        if return_series is not None:
            index = pd.to_datetime(result.equity_dates) if result.equity_dates else None
            eq = pd.Series(result.equity_curve, index=index)
            return_series[name] = eq.pct_change().dropna()
    return results


def strategies_to_dataframe(results: dict[str, BacktestResult]) -> pd.DataFrame:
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
            "alpha": r.alpha,
            "beta": r.beta,
            "information_ratio": r.information_ratio,
        })
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("sharpe_ratio", ascending=False)
        df["rank"] = range(1, len(df) + 1)
    return df


def paired_t_test(results1: pd.Series, results2: pd.Series) -> dict:
    aligned = results1.dropna().align(results2.dropna(), join="inner")
    r1, r2 = aligned
    if len(r1) < 2:
        return {"t_stat": 0.0, "p_value": 1.0, "mean_diff": 0.0, "cohens_d": 0.0}
    t_stat, p_value = stats.ttest_rel(r1, r2)
    mean_diff = float(r1.mean() - r2.mean())
    std_diff = float((r1 - r2).std())
    cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0
    return {
        "t_stat": float(t_stat),
        "p_value": float(p_value),
        "mean_diff": mean_diff,
        "cohens_d": cohens_d,
    }


def rank_strategies(results: dict[str, BacktestResult]) -> pd.DataFrame:
    records = []
    for name, r in results.items():
        records.append({
            "strategy": name,
            "sharpe_ratio": r.sharpe_ratio,
            "calmar_ratio": r.calmar_ratio,
            "sortino_ratio": r.metrics.get("sortino_ratio", 0.0),
            "max_drawdown": r.max_drawdown,
            "win_rate": r.win_rate,
            "total_return": r.total_return,
        })
    df = pd.DataFrame(records)
    if df.empty:
        return df
    metrics_to_rank = ["sharpe_ratio", "calmar_ratio", "sortino_ratio", "win_rate", "total_return"]
    for m in metrics_to_rank:
        df[f"{m}_rank"] = df[m].rank(ascending=False)
    df["max_drawdown_rank"] = df["max_drawdown"].rank(ascending=True)
    rank_cols = [f"{m}_rank" for m in metrics_to_rank] + ["max_drawdown_rank"]
    df["composite_rank"] = df[rank_cols].mean(axis=1)
    df = df.sort_values("composite_rank")
    df["rank"] = range(1, len(df) + 1)
    return df


@dataclass
class StrategyComparisonResult:
    strategy_name: str
    sharpe: float = 0.0
    calmar: float = 0.0
    sortino: float = 0.0
    max_dd: float = 0.0
    win_rate: float = 0.0
    total_return: float = 0.0
    paired_t_test_results: dict | None = None


@dataclass
class BatchResult:
    results: dict[str, BacktestResult] = field(default_factory=dict)
    ranking: pd.DataFrame = field(default_factory=pd.DataFrame)
    consensus_stocks: list[dict] = field(default_factory=list)
    consensus_threshold: float = 0.5


def run_batch_backtest(
    prediction_files: dict[str, pd.DataFrame],
    ohlcv: pd.DataFrame,
    strategy_name: str = "equal_weight",
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    top_n_strategies: int = 5,
    consensus_threshold: float = 0.5,
    **kwargs,
) -> BatchResult:
    from analysis_v2.backtesting.engine import single_factor_backtest

    results: dict[str, BacktestResult] = {}
    for fname, pred_df in prediction_files.items():
        try:
            result = multi_factor_backtest(
                ohlcv=ohlcv,
                factors={"pred_weight": pred_df.pivot(index="date", columns="code", values="weight")},
                factor_names=["pred_weight"],
                initial_capital=initial_capital,
                commission=commission,
                weight_scheme="equal",
                **kwargs,
            )
            results[fname] = result
        except Exception as e:
            import logging
            logging.getLogger(__name__).warning(f"Batch backtest failed for {fname}: {e}")

    ranking = strategies_to_dataframe(results)

    consensus = _extract_consensus_stocks(
        results, prediction_files,
        top_n=min(top_n_strategies, len(results)),
        threshold=consensus_threshold,
    )

    return BatchResult(
        results=results, ranking=ranking,
        consensus_stocks=consensus, consensus_threshold=consensus_threshold,
    )


def _extract_consensus_stocks(
    ranked_results: dict[str, BacktestResult],
    prediction_files: dict[str, pd.DataFrame],
    top_n: int,
    threshold: float,
) -> list[dict]:
    from collections import defaultdict

    sorted_names = sorted(ranked_results.keys(), key=lambda n: ranked_results[n].sharpe_ratio, reverse=True)
    top_names = sorted_names[:top_n]

    date_stock_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for name in top_names:
        if name not in prediction_files:
            continue
        pdf = prediction_files[name]
        for _, row in pdf.iterrows():
            date = str(row["date"])[:10] if hasattr(row["date"], "strftime") else str(row["date"])
            code = str(row["code"]).zfill(6)
            date_stock_counts[date][code] += 1

    min_count = max(1, int(top_n * threshold))
    consensus: list[dict] = []
    for date, stocks in date_stock_counts.items():
        for code, count in stocks.items():
            if count >= min_count:
                consensus.append({
                    "date": date,
                    "code": code,
                    "frequency": count / top_n,
                    "strategy_count": count,
                })

    return sorted(consensus, key=lambda x: x["frequency"], reverse=True)
