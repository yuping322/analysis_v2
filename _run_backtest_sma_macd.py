"""Backtest sma(macd_dif, 20) using cached factor data — no API needed."""

import logging
import os
import warnings

warnings.filterwarnings("ignore")
os.environ["ANALYSIS_LOG_LEVEL"] = "WARNING"

from pathlib import Path

import duckdb
import pandas as pd

from analysis_v2.backtesting import single_factor_backtest
from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

_ROOT = Path(__file__).resolve().parent
FACTOR_CACHE = _ROOT / "data_cache/factors/2026"
MARKET_CACHE = _ROOT / "data_cache/market_data/daily/stock_daily"
OUTPUT_DIR = _ROOT / "data_cache/temp/backtest/ga_factor"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

symbols = [
    "002001.SZ",
    "002003.SZ",
    "002004.SZ",
    "002006.SZ",
    "002007.SZ",
    "002008.SZ",
    "002009.SZ",
    "002010.SZ",
    "002011.SZ",
    "002012.SZ",
    "600519.SH",
    "000001.SZ",
    "000002.SZ",
    "000333.SZ",
    "000651.SZ",
    "000858.SZ",
    "002415.SZ",
    "002714.SZ",
    "300750.SZ",
    "600036.SH",
]
start, end = "2026-01-02", "2026-03-31"

# ── Step 1: Read factor cache — compute sma(macd_dif, 20) ─────────────────
print("Reading factor cache...")
factor_paths = sorted(FACTOR_CACHE.glob("*/factors.parquet"))
factor_paths = [p for p in factor_paths if start <= p.parent.name <= end]
print(f"  {len(factor_paths)} factor date files")

sym_list = "(" + ",".join(f"'{s}'" for s in symbols) + ")"

con = duckdb.connect()
factor_df = con.execute(f"""
    SELECT symbol, date, macd_dif
    FROM read_parquet(ARRAY[{", ".join(repr(str(p)) for p in factor_paths)}], union_by_name=true)
    WHERE date >= '{start}' AND date <= '{end}'
      AND symbol IN {sym_list}
    ORDER BY symbol, date
""").fetchdf()
con.close()

logger = logging.getLogger(__name__)
print(f"  Factor raw: {factor_df.shape}")

factor_df["date"] = pd.to_datetime(factor_df["date"])
factor_df = factor_df.drop_duplicates(subset=["date", "symbol"], keep="last")
factor_df = factor_df.sort_values(["symbol", "date"])

# Compute sma(macd_dif, 20)
factor_df["sma_macd_dif_20"] = factor_df.groupby("symbol")["macd_dif"].transform(
    lambda x: x.rolling(20, min_periods=10).mean()
)

# Wide format: date x symbol
factor_series = factor_df.set_index(["date", "symbol"])["sma_macd_dif_20"].unstack()
print(f"  Factor panel: {factor_series.shape}")

# ── Step 2: Read close from market data ─────────────────────────────────
print("Reading market data...")
market_dirs = sorted(MARKET_CACHE.glob("date=*"))
market_dirs = [d for d in market_dirs if start <= d.name.replace("date=", "") <= end]
print(f"  {len(market_dirs)} market date dirs")

close_frames = []
for dd in market_dirs:
    pfs = list(dd.glob("*.parquet"))
    if not pfs:
        continue
    pf = pfs[0]
    conn2 = duckdb.connect()
    df = conn2.execute(f"""
        SELECT date, symbol, close FROM '{pf}'
        WHERE symbol IN {sym_list}
          AND date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    conn2.close()
    if not df.empty:
        close_frames.append(df)

close_df = pd.concat(close_frames) if close_frames else pd.DataFrame()
close_df["date"] = pd.to_datetime(close_df["date"])
# Deduplicate before unstack
close_df = close_df.drop_duplicates(subset=["date", "symbol"], keep="last")
close_wide = close_df.set_index(["date", "symbol"])["close"].unstack()
close_wide = close_wide.sort_index()
print(f"  Close panel: {close_wide.shape}")

# ── Step 3: Align ──────────────────────────────────────────────────────────
common_idx = close_wide.index.intersection(factor_series.index)
print(f"  Common dates: {len(common_idx)}")
close_wide = close_wide.loc[common_idx]
factor_series = factor_series.loc[common_idx]

# Ensure index is DatetimeIndex (same type as factor_panel)
close_wide.index = pd.DatetimeIndex(close_wide.index)
factor_series.index = pd.DatetimeIndex(factor_series.index)

common_syms = [
    s for s in symbols if s in close_wide.columns and s in factor_series.columns
]
close_wide = close_wide[common_syms]
factor_series = factor_series[common_syms]
print(f"  Aligned: close={close_wide.shape}, factor={factor_series.shape}")

# ── Step 4: Backtest ──────────────────────────────────────────────────────
print("\nRunning backtest...")
result = single_factor_backtest(
    ohlcv=close_wide,
    factor=factor_series,
    factor_name="sma(macd_dif, 20)",
    initial_capital=1_000_000,
    commission=0.0003,
    n_quantiles=5,
    direction="long",
    benchmark=None,
)

print("\n" + "=" * 50)
print("  Factor: sma(macd_dif, 20)")
print(f"  Symbols: {len(common_syms)}, Dates: {len(common_idx)}")
print(f"  Total Return:  {result.total_return:.2%}")
print(f"  Sharpe:       {result.sharpe_ratio:.3f}")
print(f"  Max Drawdown: {result.max_drawdown:.2%}")
print(f"  Annual Ret:   {result.annualized_return:.2%}")
if hasattr(result, "win_rate") and result.win_rate is not None:
    print(f"  Win Rate:     {result.win_rate:.2%}")
print("=" * 50)

# Save
result.save(str(OUTPUT_DIR / "sma_macd_dif_20_result.json"))
equity = pd.Series(result.equity_curve)
if len(equity) > 1:
    equity.pct_change().dropna().to_csv(
        str(OUTPUT_DIR / "sma_macd_dif_20_returns.csv"), header=["return"]
    )
    print(f"  Returns: {OUTPUT_DIR / 'sma_macd_dif_20_returns.csv'}")

report = MarkdownReportGenerator(result)
report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
report.save(str(OUTPUT_DIR / "sma_macd_dif_20_report.md"))
print(f"  Report:  {OUTPUT_DIR / 'sma_macd_dif_20_report.md'}")
print(f"\nOutput dir: {OUTPUT_DIR}")
