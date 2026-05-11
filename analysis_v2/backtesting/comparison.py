"""Strategy comparison, batch backtesting, and consensus stock picking."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from analysis_v2.backtesting.multi_factor import multi_factor_backtest
from analysis_v2.core.types import BacktestResult


@dataclass
class BatchResult:
    results: dict[str, BacktestResult] = field(default_factory=dict)
    ranking: pd.DataFrame = field(default_factory=pd.DataFrame)
    consensus_stocks: list[dict] = field(default_factory=list)
    consensus_threshold: float = 0.5


def compare_strategies(
    ohlcv: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    strategies: dict[str, dict],
    initial_capital: float = 1_000_000,
    commission: float = 0.0003,
    slippage: float = 0.0,
    **kwargs,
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
        **kwargs: Passed through to multi_factor_backtest and single_factor_backtest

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
            benchmark=config.get("benchmark"),
            **kwargs,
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
        records.append(
            {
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
            }
        )
    df = pd.DataFrame(records)
    if not df.empty:
        df = df.sort_values("sharpe_ratio", ascending=False)
        df["rank"] = range(1, len(df) + 1)
    return df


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
    """Batch run multiple prediction files, rank by Sharpe, extract consensus stocks.

    Args:
        prediction_files: Dict of file_name -> pred_df (must have date, code, weight columns)
        ohlcv: Market data
        strategy_name: Strategy name for single_factor_backtest
        initial_capital: Starting capital
        commission: Commission rate
        top_n_strategies: Number of top strategies to use for consensus
        consensus_threshold: Min frequency (0-1) for a stock to be considered consensus

    Returns:
        BatchResult with results, ranking, and consensus stocks
    """
    from analysis_v2.backtesting.engine import single_factor_backtest

    results: dict[str, BacktestResult] = {}
    ranking_records = []

    for file_name, pred_df in prediction_files.items():
        factor = _prediction_to_signal(pred_df, ohlcv)
        if factor is None:
            continue
        result = single_factor_backtest(
            ohlcv=ohlcv,
            factor=factor,
            factor_name=file_name,
            initial_capital=initial_capital,
            commission=commission,
            **kwargs,
        )
        results[file_name] = result
        ranking_records.append(
            {
                "file_name": file_name,
                "sharpe_ratio": result.sharpe_ratio,
                "total_return": result.total_return,
                "annual_return": result.annual_return,
            }
        )

    ranking = pd.DataFrame(ranking_records)
    if not ranking.empty:
        ranking = ranking.sort_values("sharpe_ratio", ascending=False).reset_index(
            drop=True
        )
        ranking["rank"] = range(1, len(ranking) + 1)

    consensus_stocks = _extract_consensus_stocks(
        results,
        prediction_files,
        top_n_strategies,
        consensus_threshold,
    )

    return BatchResult(
        results=results,
        ranking=ranking,
        consensus_stocks=consensus_stocks,
        consensus_threshold=consensus_threshold,
    )


def _extract_consensus_stocks(
    ranked_results: dict[str, BacktestResult],
    prediction_files: dict[str, pd.DataFrame],
    top_n: int,
    threshold: float,
) -> list[dict]:
    """Find stocks that appear frequently in the top-N ranked strategies."""
    top_strategies = sorted(
        ranked_results.keys(),
        key=lambda k: ranked_results[k].sharpe_ratio,
        reverse=True,
    )[:top_n]
    if not top_strategies:
        return []

    stock_counts: dict[str, float] = {}
    total_weighted = 0.0

    for i, name in enumerate(top_strategies):
        if name in prediction_files:
            df = prediction_files[name]
            codes = df["code"].unique() if "code" in df.columns else []
            weight = 1.0 / (i + 1)
            for code in codes:
                stock_counts[code] = stock_counts.get(code, 0.0) + weight
            total_weighted += 1.0

    if total_weighted == 0:
        return []

    result = []
    for code, freq in sorted(stock_counts.items(), key=lambda x: -x[1]):
        freq_ratio = freq / max(len(top_strategies), 1)
        if freq_ratio >= threshold:
            result.append(
                {"code": code, "frequency": freq_ratio, "strategies": int(freq)}
            )
    return result


def _prediction_to_signal(
    pred_df: pd.DataFrame,
    ohlcv: pd.DataFrame,
) -> pd.Series | None:
    """Convert a prediction DataFrame (date, code, weight) into a factor-like signal."""

    if pred_df.empty or "date" not in pred_df.columns or "code" not in pred_df.columns:
        return None
    if isinstance(ohlcv.index, pd.MultiIndex):
        dates = ohlcv.index.get_level_values("date").unique()
        symbols = ohlcv.index.get_level_values("symbol").unique()
    else:
        dates = ohlcv.index
        symbols = (
            ohlcv.columns
            if ohlcv.columns.nlevels > 1
            else list(ohlcv.columns)
            if not ohlcv.empty
            else []
        )

    pred_df = pred_df.copy()
    pred_df["date"] = pd.to_datetime(pred_df["date"]).normalize()
    pred_df["code"] = pred_df["code"].astype(str).str.zfill(6)
    if "weight" not in pred_df.columns:
        pred_df["weight"] = 1.0

    signal_list = []
    for d in dates:
        day_df = pred_df[pred_df["date"] == d]
        if day_df.empty:
            continue
        for _, row in day_df.iterrows():
            code = row["code"]
            weight = row.get("weight", 1.0)
            if code in symbols:
                signal_list.append({"date": d, "symbol": code, "signal": float(weight)})

    if not signal_list:
        return None

    signal_df = pd.DataFrame(signal_list)
    return signal_df.set_index(["date", "symbol"])["signal"]
