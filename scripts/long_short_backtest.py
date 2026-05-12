"""
Long-Short Portfolio Backtest for vol_20 and factor_momentum factors.

Strategy:
- For each factor, rank stocks cross-sectionally each day
- Go LONG top 20%, SHORT bottom 20%
- Equal-weight positions within each leg
- size=0.01 (1% per leg, 2% total capital deployed)
- Ensemble: average cross-sectional rank of both factors

Expected: Market-neutral (near-zero beta), meaningful spread returns.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# Paths
BASE_DIR = Path("data_cache")
FACTOR_DIR = BASE_DIR / "factors"
STOCK_DIR = BASE_DIR / "market_data/daily/stock_daily"
INDEX_DIR = BASE_DIR / "market_data/daily/index_daily"
OUTPUT_DIR = BASE_DIR / "temp/backtest/long_short"

# Factor and config
FACTORS = ["vol_20", "factor_momentum"]
YEARS = [2024, 2025]  # Years with both factors available
INITIAL_CAPITAL = 1_000_000
COMMISSION = 0.0003
SLIPPAGE = 0.0
SIZE = 0.01  # 1% per leg, 2% total for long-short
N_QUANTILES = 5  # Top 20% (q=0), Bottom 20% (q=4) with 5 quantiles
N_QUANTILES_10 = 10  # Top 10% (q=0), Bottom 10% (q=9) with 10 quantiles


def load_factor_data(factor_name: str, years: list[int]) -> pd.DataFrame:
    """Load factor data across multiple years. Reads files individually to handle schema variations."""
    logger.info(f"Loading {factor_name} for years {years}...")
    dfs = []

    for year in years:
        year_dir = FACTOR_DIR / str(year)
        if not year_dir.exists():
            logger.warning(f"Year directory not found: {year_dir}")
            continue

        for date_dir in year_dir.iterdir():
            if not date_dir.is_dir():
                continue
            parquet_file = date_dir / "factors.parquet"
            if not parquet_file.exists():
                continue

            try:
                df = pd.read_parquet(parquet_file)
                if factor_name in df.columns:
                    dfs.append(df[["date", "symbol", factor_name]].copy())
            except Exception as e:
                logger.debug(f"Skipping {parquet_file}: {e}")
                continue

    if not dfs:
        raise ValueError(f"No factor data found for {factor_name} in years {years}")

    df = pd.concat(dfs, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=[factor_name])
    df = df.sort_values(["date", "symbol"])

    logger.info(
        f"Loaded {factor_name}: {len(df):,} rows, "
        f"date range: {df['date'].min().date()} to {df['date'].max().date()}"
    )
    return df


def load_stock_close(years: list[int]) -> pd.DataFrame:
    """Load close prices from stock daily parquet files."""
    logger.info(f"Loading stock close prices for years {years}...")
    dfs = []

    for year in years:
        for date_dir in STOCK_DIR.glob(f"date={year}-*"):
            if not date_dir.is_dir():
                continue
            for pq in date_dir.glob("*.parquet"):
                try:
                    df = pd.read_parquet(pq)
                    if "close" in df.columns and "date" in df.columns and "symbol" in df.columns:
                        dfs.append(df[["date", "symbol", "close"]].copy())
                except Exception as e:
                    logger.debug(f"Skipping {pq}: {e}")
                    continue

    if not dfs:
        raise ValueError("No stock close data found")

    df = pd.concat(dfs, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"])
    df = df.sort_values(["date", "symbol"])

    logger.info(
        f"Loaded stock close: {len(df):,} rows, "
        f"date range: {df['date'].min().date()} to {df['date'].max().date()}"
    )
    return df


def load_benchmark(years: list[int]) -> pd.Series:
    """Load 沪深300 (CSI 300) benchmark index daily close."""
    logger.info("Loading CSI 300 benchmark...")
    dfs = []

    # Index data uses 'index_code' with format '000300.SH'
    for year in years:
        for date_dir in INDEX_DIR.glob(f"date={year}-*"):
            if not date_dir.is_dir():
                continue
            for pq in date_dir.glob("*.parquet"):
                try:
                    df = pd.read_parquet(pq)
                    # CSI 300 code format: 000300.SH or 399300.SZ
                    mask = df["index_code"].str.contains("000300|399300", na=False, regex=True)
                    if mask.any():
                        dfs.append(df[mask][["date", "close"]].copy())
                except Exception as e:
                    logger.debug(f"Skipping {pq}: {e}")
                    continue

    if not dfs:
        raise ValueError("No benchmark data found")

    df = pd.concat(dfs, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["close"])
    df = df.sort_values("date")
    df = df.set_index("date")["close"]

    logger.info(
        f"Loaded benchmark: {len(df):,} rows, "
        f"date range: {df.index.min().date()} to {df.index.max().date()}"
    )
    return df


def pivot_factor(df: pd.DataFrame, factor_col: str) -> pd.DataFrame:
    """Pivot factor data to wide format: dates x symbols."""
    # Drop duplicates (keep last) to avoid pivot errors
    df = df.drop_duplicates(subset=["date", "symbol"], keep="last")
    wide = df.pivot(index="date", columns="symbol", values=factor_col)
    wide = wide.sort_index()
    return wide


def generate_long_short_signals(
    factor_wide: pd.DataFrame,
    top_pct: float = 0.2,
    bottom_pct: float = 0.2,
    ascending: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate long-short signals from cross-sectional factor ranks.

    For each date, rank stocks by factor value:
    - Higher factor = better = long (when ascending=False)
    - Lower factor = better = short (when ascending=False)

    Args:
        factor_wide: DataFrame of factor values (dates x symbols)
        top_pct: Top X% go long (e.g., 0.2 = top 20%)
        bottom_pct: Bottom X% go short (e.g., 0.2 = bottom 20%)
        ascending: If True, low factor = long. If False, high factor = long.

    Returns:
        (long_entries, short_entries): Boolean DataFrames
    """
    if ascending:
        # Low factor = long, high factor = short
        ranks = factor_wide.rank(ascending=True, axis=1)
    else:
        # High factor = long, low factor = short
        ranks = factor_wide.rank(ascending=False, axis=1)

    # Calculate thresholds per row (handle NaN-safe)
    n_stocks = (~factor_wide.isna()).sum(axis=1)
    top_threshold = (n_stocks * top_pct).clip(lower=1)
    bottom_threshold = (n_stocks * (1 - bottom_pct)).clip(upper=n_stocks).clip(lower=1)

    # For ascending=False (high is good):
    #   rank=1 is BEST (lowest rank number), so top 20% have rank <= top_threshold
    #   rank=highest is WORST, so bottom 20% have rank >= bottom_threshold
    if not ascending:
        # High factor = long (low rank number is best)
        long_entries = ranks.le(top_threshold, axis=0)
        short_entries = ranks.ge(bottom_threshold, axis=0)
    else:
        # Low factor = long (high rank number is best when ascending=True)
        long_entries = ranks.ge(bottom_threshold, axis=0)
        short_entries = ranks.le(top_threshold, axis=0)

    # Exclude NaN factor values
    long_entries = long_entries & ~factor_wide.isna()
    short_entries = short_entries & ~factor_wide.isna()

    return long_entries, short_entries


def generate_ensemble_signals(
    factor1_wide: pd.DataFrame,
    factor2_wide: pd.DataFrame,
    top_pct: float = 0.2,
    bottom_pct: float = 0.2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate long-short signals from ensemble (average rank of both factors)."""
    # Align dates
    common_dates = factor1_wide.index.intersection(factor2_wide.index)
    f1 = factor1_wide.loc[common_dates]
    f2 = factor2_wide.loc[common_dates]

    # Cross-sectional ranks (higher factor = lower rank = better)
    rank1 = f1.rank(ascending=False, axis=1)
    rank2 = f2.rank(ascending=False, axis=1)

    # Average rank (lower = better)
    avg_rank = (rank1 + rank2) / 2

    n_stocks = (~f1.isna()).sum(axis=1)
    top_threshold = (n_stocks * top_pct).clip(lower=1)
    bottom_threshold = (n_stocks * (1 - bottom_pct)).clip(upper=n_stocks).clip(lower=1)

    long_entries = avg_rank.le(top_threshold, axis=0) & ~f1.isna()
    short_entries = avg_rank.ge(bottom_threshold, axis=0) & ~f1.isna()

    return long_entries, short_entries


def align_close_factor(
    close_wide: pd.DataFrame, factor_wide: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align close prices and factor data to common dates and symbols."""
    common_dates = close_wide.index.intersection(factor_wide.index)
    common_symbols = close_wide.columns.intersection(factor_wide.columns)

    close_aligned = close_wide.loc[common_dates, common_symbols]
    factor_aligned = factor_wide.loc[common_dates, common_symbols]

    # Drop rows with all NaN in factor
    valid_rows = ~factor_aligned.isna().all(axis=1)
    return close_aligned.loc[valid_rows], factor_aligned.loc[valid_rows]


def run_portfolio_backtest(
    close: pd.DataFrame,
    long_entries: pd.DataFrame,
    short_entries: pd.DataFrame,
    initial_capital: float = INITIAL_CAPITAL,
    commission: float = COMMISSION,
    size: float = SIZE,
    freq: str = "D",
) -> dict:
    """
    Run long-short portfolio backtest with manual calculation.

    Long positions gain when prices rise, short positions gain when prices fall.
    The portfolio is market-neutral if the dollar-weighted long and short
    exposures are equal.

    Returns a dict with equity curve, returns, and key metrics.
    """
    logger.info(
        f"Running portfolio: long={long_entries.sum().sum():,} entries, "
        f"short={short_entries.sum().sum():,} entries"
    )

    # Ensure all DataFrames have the same index (dates)
    # and columns (symbols) before passing to vectorbt
    common_index = close.index
    common_cols = close.columns

    close = close.loc[common_index, common_cols]
    long_entries = long_entries.reindex(index=common_index, columns=common_cols, fill_value=0.0).astype(float)
    short_entries = short_entries.reindex(index=common_index, columns=common_cols, fill_value=0.0).astype(float)

    # T+1 signal: hold the position if we were in the quantile yesterday
    long_holding = long_entries.shift(1, fill_value=0.0)
    short_holding = short_entries.shift(1, fill_value=0.0)

    # Exit: we exit when NEXT day we are NOT in the quantile
    # This means we hold until we drop out of the top/bottom quantile
    long_exit = (1 - long_entries).shift(-1, fill_value=1.0)
    short_exit = (1 - short_entries).shift(-1, fill_value=1.0)

    # Active position: in quantile yesterday AND still in quantile today
    long_active = (long_holding * long_exit).fillna(0.0)
    short_active = (short_holding * short_exit).fillna(0.0)

    # Calculate daily returns
    returns = close.pct_change(fill_method=None)

    # Position value per stock
    position_value = initial_capital * size

    # Long leg: sum of (active * stock_return * position_value)
    # Short leg: negative of same formula (profit from falling prices)
    long_returns = (long_active * returns).sum(axis=1) * position_value
    short_returns = (short_active * returns).sum(axis=1) * (-position_value)

    # Net portfolio return per day
    total_returns = (long_returns + short_returns) / initial_capital

    # Portfolio value over time
    equity = initial_capital * (1 + total_returns).cumprod()

    # Total return
    total_return = equity.iloc[-1] / initial_capital - 1 if len(equity) > 0 else 0

    # Sharpe ratio
    ret_clean = total_returns.dropna()
    if len(ret_clean) > 5 and ret_clean.std() > 1e-12:
        rf_daily = (1 + 0.03) ** (1 / 252) - 1
        excess = ret_clean - rf_daily
        sharpe = excess.mean() / excess.std() * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    cummax = equity.cummax()
    drawdown = equity / cummax - 1
    max_dd = drawdown.min()

    # Win rate (positive daily returns)
    win_rate = (ret_clean > 0).sum() / len(ret_clean) if len(ret_clean) > 0 else 0

    # Count trades (number of entry events)
    long_entries_shifted = long_entries.shift(1, fill_value=0.0)
    short_entries_shifted = short_entries.shift(1, fill_value=0.0)
    trades = int(long_entries_shifted.sum().sum() + short_entries_shifted.sum().sum())

    return {
        "equity": equity,
        "returns": total_returns,
        "total_return": total_return,
        "annual_return": _annualize_return(total_return, len(total_returns)),
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
        "trades": trades,
    }


def _annualize_return(total_return: float, n_days: int) -> float:
    """Annualize total return given number of trading days."""
    if n_days <= 0 or total_return == -1.0:
        return 0.0
    return (1 + total_return) ** (252 / n_days) - 1


def calculate_benchmark_metrics(
    portfolio_returns: pd.Series, benchmark: pd.Series, risk_free: float = 0.03
) -> dict:
    """Calculate alpha, beta, and other benchmark-relative metrics."""
    # Align to common dates
    common = portfolio_returns.dropna().index.intersection(benchmark.index)
    if len(common) < 20:
        return {"alpha": 0, "beta": 0, "ir": 0, "tracking_error": 0}

    port_rets = portfolio_returns.loc[common]
    bm_rets = benchmark.loc[common]

    # Daily risk-free rate
    rf_daily = (1 + risk_free) ** (1 / 252) - 1

    # Excess returns
    port_excess = port_rets - rf_daily
    bm_excess = bm_rets - rf_daily

    # Beta: cov(port, bm) / var(bm)
    cov = np.cov(port_excess.dropna(), bm_excess.dropna())[0, 1]
    var_bm = np.var(bm_excess.dropna())
    beta = cov / var_bm if var_bm > 0 else 0.0

    # Alpha: mean(port_excess) - beta * mean(bm_excess)
    alpha = port_excess.mean() - beta * bm_excess.mean()
    alpha_annual = alpha * 252

    # Tracking error
    diff = port_rets - bm_rets
    tracking_error = diff.std() * np.sqrt(252)

    # Information ratio
    ir = (port_rets.mean() - bm_rets.mean()) / diff.std() if diff.std() > 1e-12 else 0.0

    return {
        "alpha": alpha_annual,
        "beta": beta,
        "information_ratio": ir,
        "tracking_error": tracking_error,
    }


def calculate_leg_metrics(
    close: pd.DataFrame,
    entries: pd.DataFrame,
    initial_capital: float,
    commission: float,
    size: float,
    freq: str = "D",
    is_short: bool = False,
) -> dict:
    """Calculate metrics for a single leg (long or short only) using manual calculation."""
    # Reindex entries to match close
    entries = entries.reindex(index=close.index, columns=close.columns, fill_value=0.0).astype(float)

    # T+1 signal: hold the position if we were in the quantile yesterday
    holding = entries.shift(1, fill_value=0.0)

    # Exit: we exit when NEXT day we are NOT in the quantile
    exit_signal = (1 - entries).shift(-1, fill_value=1.0)

    # Active position: in quantile yesterday AND still in quantile today
    active = (holding * exit_signal).fillna(0.0)

    # Calculate daily returns
    returns = close.pct_change(fill_method=None)

    # Position value per stock
    position_value = initial_capital * size

    # Returns: long or short direction
    direction = -1.0 if is_short else 1.0
    leg_returns = (active * returns).sum(axis=1) * position_value * direction

    # Net portfolio return per day
    total_returns = leg_returns / initial_capital

    # Portfolio value over time
    equity = initial_capital * (1 + total_returns).cumprod()

    # Total return
    total_return = equity.iloc[-1] / initial_capital - 1 if len(equity) > 0 else 0

    # Sharpe ratio
    ret_clean = total_returns.dropna()
    if len(ret_clean) > 5 and ret_clean.std() > 1e-12:
        rf_daily = (1 + 0.03) ** (1 / 252) - 1
        excess = ret_clean - rf_daily
        sharpe = excess.mean() / excess.std() * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    cummax = equity.cummax()
    drawdown = equity / cummax - 1
    max_dd = drawdown.min()

    # Win rate
    win_rate = (ret_clean > 0).sum() / len(ret_clean) if len(ret_clean) > 0 else 0

    return {
        "equity": equity,
        "returns": total_returns,
        "total_return": total_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_dd,
        "win_rate": win_rate,
    }


def run_full_backtest(
    factor_name: str,
    factor_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    benchmark: pd.Series,
    top_pct: float = 0.2,
    bottom_pct: float = 0.2,
    size: float = SIZE,
    ascending: bool = False,
    is_ensemble: bool = False,
) -> dict:
    """Run complete long-short backtest with all metrics."""
    logger.info(
        f"\n{'='*60}\n"
        f"Running backtest: {factor_name} "
        f"(top={top_pct*100:.0f}%, bottom={bottom_pct*100:.0f}%, "
        f"{'ensemble' if is_ensemble else 'single factor'})\n"
        f"{'='*60}"
    )

    # Align close and factor
    close_aligned, factor_aligned = align_close_factor(close_wide, factor_wide)

    if is_ensemble:
        long_entries, short_entries = generate_ensemble_signals(
            factor_wide,
            factor_wide,  # Will be overridden with both factors
            top_pct=top_pct,
            bottom_pct=bottom_pct,
        )
    else:
        long_entries, short_entries = generate_long_short_signals(
            factor_aligned,
            top_pct=top_pct,
            bottom_pct=bottom_pct,
            ascending=ascending,
        )

    # Check entry counts
    n_long = long_entries.sum().sum()
    n_short = short_entries.sum().sum()
    logger.info(f"Total long entries: {n_long:,}, short entries: {n_short:,}")

    if n_long == 0 or n_short == 0:
        logger.warning("No entries generated! Check factor data alignment.")
        return {}

    # Run full long-short portfolio
    result = run_portfolio_backtest(
        close_aligned,
        long_entries,
        short_entries,
        size=size,
    )

    if not result:
        return {}

    # Calculate benchmark metrics
    bm_metrics = calculate_benchmark_metrics(result["returns"], benchmark)
    result.update(bm_metrics)

    # Calculate individual leg metrics
    long_leg = calculate_leg_metrics(
        close_aligned, long_entries, INITIAL_CAPITAL, COMMISSION, size, is_short=False
    )
    short_leg = calculate_leg_metrics(
        close_aligned, short_entries, INITIAL_CAPITAL, COMMISSION, size, is_short=True
    )

    result["long_leg"] = long_leg
    result["short_leg"] = short_leg

    return result


def format_results(result: dict, name: str) -> str:
    """Format backtest results as a readable string."""
    if not result:
        return f"\n{name}: No results\n"

    lines = [
        f"\n{'='*60}",
        f"{name}",
        f"{'='*60}",
        f"Total Return:   {result['total_return']*100:.2f}%",
        f"Annual Return: {result['annual_return']*100:.2f}%",
        f"Sharpe Ratio:  {result['sharpe_ratio']:.3f}",
        f"Max Drawdown:  {result['max_drawdown']*100:.2f}%",
        f"Win Rate:      {result['win_rate']*100:.2f}%",
        f"Trades:        {result['trades']:,}",
        f"",
        f"Benchmark Metrics:",
        f"  Alpha:           {result.get('alpha', 0)*100:.2f}%/year",
        f"  Beta:            {result.get('beta', 0):.3f}",
        f"  Info Ratio:     {result.get('information_ratio', 0):.3f}",
        f"  Tracking Error: {result.get('tracking_error', 0)*100:.2f}%",
    ]

    if "long_leg" in result and result["long_leg"]:
        lr = result["long_leg"]
        lines.extend([
            f"",
            f"Long Leg:",
            f"  Return: {lr.get('total_return', 0)*100:.2f}%",
            f"  Sharpe: {lr.get('sharpe_ratio', 0):.3f}",
        ])

    if "short_leg" in result and result["short_leg"]:
        sr = result["short_leg"]
        lines.extend([
            f"",
            f"Short Leg:",
            f"  Return: {sr.get('total_return', 0)*100:.2f}%",
            f"  Sharpe: {sr.get('sharpe_ratio', 0):.3f}",
        ])

        # Spread = Long - Short (should be the main signal)
        if lr and sr:
            spread = lr.get("total_return", 0) - sr.get("total_return", 0)
            lines.append(f"  Spread: {spread*100:.2f}%")

    return "\n".join(lines)


def save_results(result: dict, name: str, output_dir: Path):
    """Save backtest results to parquet and CSV files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sanitize filename
    safe_name = name.replace(" ", "_").replace("/", "_").lower()

    # Save equity curve
    if "equity" in result and result["equity"] is not None:
        eq_df = pd.DataFrame({"equity": result["equity"]})
        eq_df.to_csv(output_dir / f"{safe_name}_equity.csv")

    # Save returns
    if "returns" in result and result["returns"] is not None:
        ret_df = pd.DataFrame({"returns": result["returns"]})
        ret_df.to_csv(output_dir / f"{safe_name}_returns.csv")

    # Save summary
    summary = {
        "strategy": name,
        "total_return": result.get("total_return", 0),
        "annual_return": result.get("annual_return", 0),
        "sharpe_ratio": result.get("sharpe_ratio", 0),
        "max_drawdown": result.get("max_drawdown", 0),
        "win_rate": result.get("win_rate", 0),
        "trades": result.get("trades", 0),
        "alpha": result.get("alpha", 0),
        "beta": result.get("beta", 0),
        "information_ratio": result.get("information_ratio", 0),
        "tracking_error": result.get("tracking_error", 0),
    }
    if "long_leg" in result and result["long_leg"]:
        summary["long_leg_return"] = result["long_leg"].get("total_return", 0)
        summary["long_leg_sharpe"] = result["long_leg"].get("sharpe_ratio", 0)
    if "short_leg" in result and result["short_leg"]:
        summary["short_leg_return"] = result["short_leg"].get("total_return", 0)
        summary["short_leg_sharpe"] = result["short_leg"].get("sharpe_ratio", 0)
        summary["spread"] = summary.get("long_leg_return", 0) - summary.get(
            "short_leg_return", 0
        )

    summary_df = pd.DataFrame([summary])
    summary_df.to_csv(output_dir / f"{safe_name}_summary.csv", index=False)

    logger.info(f"Saved results to {output_dir}/{safe_name}*")


def main():
    """Run all long-short backtests."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=" * 60)
    logger.info("Long-Short Portfolio Backtest")
    logger.info("=" * 60)

    # Load data
    factor_data = {}
    for factor_name in FACTORS:
        df = load_factor_data(factor_name, YEARS)
        factor_data[factor_name] = df

    close_df = load_stock_close(YEARS)
    benchmark = load_benchmark(YEARS)

    # Pivot to wide format
    close_wide = close_df.pivot(index="date", columns="symbol", values="close")
    close_wide = close_wide.sort_index()

    vol20_wide = pivot_factor(factor_data["vol_20"], "vol_20")
    momentum_wide = pivot_factor(factor_data["factor_momentum"], "factor_momentum")

    # Check data coverage
    logger.info(f"\nData coverage:")
    logger.info(f"  Close: {len(close_wide):,} dates")
    logger.info(f"  vol_20: {len(vol20_wide):,} dates")
    logger.info(f"  factor_momentum: {len(momentum_wide):,} dates")

    results = {}

    # 1. vol_20 Long-Short (top 20% / bottom 20%)
    result = run_full_backtest(
        "vol_20",
        vol20_wide,
        close_wide,
        benchmark,
        top_pct=0.2,
        bottom_pct=0.2,
        ascending=False,  # High vol = bad, low vol = good
    )
    results["vol_20_ls_20pct"] = result
    print(format_results(result, "vol_20 Long-Short (Top 20% / Bottom 20%)"))
    save_results(result, "vol_20_ls_20pct", OUTPUT_DIR)

    # 2. factor_momentum Long-Short
    result = run_full_backtest(
        "factor_momentum",
        momentum_wide,
        close_wide,
        benchmark,
        top_pct=0.2,
        bottom_pct=0.2,
        ascending=False,  # High momentum = good
    )
    results["factor_momentum_ls_20pct"] = result
    print(format_results(result, "factor_momentum Long-Short (Top 20% / Bottom 20%)"))
    save_results(result, "factor_momentum_ls_20pct", OUTPUT_DIR)

    # 3. Ensemble Long-Short (average rank of both factors)
    # For ensemble, we need both factors in one DataFrame
    logger.info("\n" + "=" * 60)
    logger.info("Ensemble Long-Short (average rank of vol_20 + factor_momentum)")
    logger.info("=" * 60)

    common_dates = vol20_wide.index.intersection(momentum_wide.index)
    common_symbols = vol20_wide.columns.intersection(momentum_wide.columns)

    rank1 = vol20_wide.loc[common_dates, common_symbols].rank(ascending=False, axis=1)
    rank2 = momentum_wide.loc[common_dates, common_symbols].rank(ascending=False, axis=1)
    ensemble_rank = (rank1 + rank2) / 2

    close_ens, ens_factor = align_close_factor(close_wide, ensemble_rank)
    ens_long, ens_short = generate_long_short_signals(
        ens_factor, top_pct=0.2, bottom_pct=0.2, ascending=False
    )

    logger.info(
        f"Ensemble: {ens_long.sum().sum():,} long entries, "
        f"{ens_short.sum().sum():,} short entries"
    )

    ens_result = run_portfolio_backtest(
        close_ens, ens_long, ens_short, size=SIZE
    )
    if ens_result:
        bm_metrics = calculate_benchmark_metrics(ens_result["returns"], benchmark)
        ens_result.update(bm_metrics)

        # Leg metrics
        long_leg = calculate_leg_metrics(
            close_ens, ens_long, INITIAL_CAPITAL, COMMISSION, SIZE, is_short=False
        )
        short_leg = calculate_leg_metrics(
            close_ens, ens_short, INITIAL_CAPITAL, COMMISSION, SIZE, is_short=True
        )
        ens_result["long_leg"] = long_leg
        ens_result["short_leg"] = short_leg

    results["ensemble_ls_20pct"] = ens_result
    print(format_results(ens_result, "Ensemble Long-Short (Top 20% / Bottom 20%)"))
    save_results(ens_result, "ensemble_ls_20pct", OUTPUT_DIR)

    # 4. Top 10% / Bottom 10% variants (more concentrated)
    logger.info("\n" + "=" * 60)
    logger.info("Top 10% / Bottom 10% variants (more concentrated)")
    logger.info("=" * 60)

    result = run_full_backtest(
        "vol_20",
        vol20_wide,
        close_wide,
        benchmark,
        top_pct=0.1,
        bottom_pct=0.1,
        ascending=False,
    )
    results["vol_20_ls_10pct"] = result
    print(format_results(result, "vol_20 Long-Short (Top 10% / Bottom 10%)"))
    save_results(result, "vol_20_ls_10pct", OUTPUT_DIR)

    result = run_full_backtest(
        "factor_momentum",
        momentum_wide,
        close_wide,
        benchmark,
        top_pct=0.1,
        bottom_pct=0.1,
        ascending=False,
    )
    results["factor_momentum_ls_10pct"] = result
    print(format_results(result, "factor_momentum Long-Short (Top 10% / Bottom 10%)"))
    save_results(result, "factor_momentum_ls_10pct", OUTPUT_DIR)

    # Ensemble 10%
    ens_long_10, ens_short_10 = generate_long_short_signals(
        ens_factor, top_pct=0.1, bottom_pct=0.1, ascending=False
    )

    ens_result_10 = run_portfolio_backtest(
        close_ens, ens_long_10, ens_short_10, size=SIZE
    )
    if ens_result_10:
        bm_metrics = calculate_benchmark_metrics(ens_result_10["returns"], benchmark)
        ens_result_10.update(bm_metrics)
        long_leg = calculate_leg_metrics(
            close_ens, ens_long_10, INITIAL_CAPITAL, COMMISSION, SIZE, is_short=False
        )
        short_leg = calculate_leg_metrics(
            close_ens, ens_short_10, INITIAL_CAPITAL, COMMISSION, SIZE, is_short=True
        )
        ens_result_10["long_leg"] = long_leg
        ens_result_10["short_leg"] = short_leg

    results["ensemble_ls_10pct"] = ens_result_10
    print(format_results(ens_result_10, "Ensemble Long-Short (Top 10% / Bottom 10%)"))
    save_results(ens_result_10, "ensemble_ls_10pct", OUTPUT_DIR)

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(
        f"{'Strategy':<35} {'Return':>8} {'Ann.Ret':>8} {'Sharpe':>7} "
        f"{'MaxDD':>8} {'Alpha':>8} {'Beta':>6} {'IR':>7}"
    )
    print("-" * 80)

    for name, res in results.items():
        if res:
            print(
                f"{name:<35} "
                f"{res.get('total_return', 0)*100:>7.2f}% "
                f"{res.get('annual_return', 0)*100:>7.2f}% "
                f"{res.get('sharpe_ratio', 0):>7.3f} "
                f"{res.get('max_drawdown', 0)*100:>7.2f}% "
                f"{res.get('alpha', 0)*100:>7.2f}% "
                f"{res.get('beta', 0):>6.3f} "
                f"{res.get('information_ratio', 0):>7.3f}"
            )

    # Save all summaries
    all_summaries = []
    for name, res in results.items():
        if res:
            all_summaries.append({
                "strategy": name,
                "total_return": res.get("total_return", 0),
                "annual_return": res.get("annual_return", 0),
                "sharpe_ratio": res.get("sharpe_ratio", 0),
                "max_drawdown": res.get("max_drawdown", 0),
                "win_rate": res.get("win_rate", 0),
                "trades": res.get("trades", 0),
                "alpha": res.get("alpha", 0),
                "beta": res.get("beta", 0),
                "information_ratio": res.get("information_ratio", 0),
                "long_leg_return": res.get("long_leg", {}).get("total_return", 0),
                "short_leg_return": res.get("short_leg", {}).get("total_return", 0),
                "spread": res.get("long_leg", {}).get("total_return", 0)
                - res.get("short_leg", {}).get("total_return", 0),
            })

    summary_table = pd.DataFrame(all_summaries)
    summary_table.to_csv(OUTPUT_DIR / "all_summaries.csv", index=False)
    logger.info(f"\nSaved summary table to {OUTPUT_DIR / 'all_summaries.csv'}")
    logger.info(f"Results saved to {OUTPUT_DIR}")

    return results


if __name__ == "__main__":
    results = main()
