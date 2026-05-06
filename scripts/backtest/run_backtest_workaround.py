#!/usr/bin/env python3
"""
Workaround script for CLI backtest command.

CLI bugs worked around:
  1. cli.py:76 - import init_data_source doesn't exist (just skip it, data auto-inits)
  2. cli.py:298 - import get_ohlcv doesn't exist (use get_stock_daily per symbol)
  3. cli.py:290-295 - api.get_factors() returns FactorResult, must .get(name) for DataFrame
  4. cli.py:313-322 - FactorResult passed as `factor`, engine expects Series|DataFrame

Engine bug noted:
  - engine.py:128 - int(_safe_stat("Total Trades")) truncates fractional avg to 0

Usage:
    python run_backtest_workaround.py
"""
import logging
import sys

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("backtest_workaround")

FACTOR_NAME = "ma_5"
SYMBOLS = ["000001.SZ", "000002.SZ", "000858.SZ"]
START = "2024-01-01"
END = "2024-03-31"


def fetch_ohlcv_multi(symbols, start, end):
    """Build MultiIndex (date, symbol) OHLCV DataFrame as backtest engine expects."""
    from analysis_v2.data import get_stock_daily

    frames = []
    for sym in symbols:
        df = get_stock_daily(sym, start_date=start, end_date=end)
        if df.empty:
            logger.warning("No data for %s", sym)
            continue
        df["symbol"] = sym
        df = df.reset_index()
        frames.append(df)
    if not frames:
        raise ValueError("No OHLCV data fetched")
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.set_index(["date", "symbol"])
    cols = [c for c in ["open", "close", "high", "low", "volume"] if c in combined.columns]
    return combined[cols]


def main():
    from analysis_v2.backtesting import single_factor_backtest
    from analysis_v2.factors.api.core import FactorAPI

    # 1. OHLCV data
    logger.info("Fetching OHLCV for %s", SYMBOLS)
    ohlcv = fetch_ohlcv_multi(SYMBOLS, START, END)
    logger.info("OHLCV shape: %s", ohlcv.shape)

    # 2. Factor data via FactorAPI (returns FactorResult)
    logger.info("Getting factor '%s'", FACTOR_NAME)
    api = FactorAPI()
    factor_result = api.get_factors(
        securities=SYMBOLS,
        factors=[FACTOR_NAME],
        start_date=START,
        end_date=END,
    )
    # Extract the DataFrame from FactorResult
    factor_df = factor_result.get(FACTOR_NAME)
    logger.info("Factor shape: %s", factor_df.shape)

    # 3. Run backtest
    logger.info("Running single_factor_backtest...")
    result = single_factor_backtest(
        ohlcv=ohlcv,
        factor=factor_df,
        factor_name=FACTOR_NAME,
        initial_capital=1_000_000,
        commission=0.0003,
        n_quantiles=5,
        direction="long",
    )

    print(f"\n{'=' * 60}")
    print(f" BACKTEST RESULT: {FACTOR_NAME}")
    print(f" Period: {START} ~ {END}  |  Symbols: {SYMBOLS}")
    print(f"{'=' * 60}")
    print(f"  Total Return:    {result.total_return:.4%}")
    print(f"  Annual Return:   {result.annual_return:.4%}")
    print(f"  Sharpe Ratio:    {result.sharpe_ratio:.3f}")
    print(f"  Max Drawdown:    {result.max_drawdown:.2%}")
    print(f"  Win Rate:        {result.win_rate:.2%}")
    print(f"  Volatility:      {result.volatility:.2%}")
    print(f"  Total Trades:    {result.trades}")
    print(f"{'=' * 60}\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
