"""
Strategy optimization — sequential steps to avoid timeout.
Step 1: Load and cache aligned data, run backtests.
"""
import warnings, os, sys
warnings.filterwarnings("ignore")
os.environ["ANALYSIS_LOG_LEVEL"] = "WARNING"

import numpy as np
import pandas as pd
from pathlib import Path

PROJ = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJ))
os.chdir(str(PROJ))

# ── Load pre-computed factor data (from existing parquet) ──────────────
print("Loading factor data...")
import duckdb
FACTOR_CACHE = PROJ / "data_cache" / "factors"

fpaths = []
for yr in range(2022, 2027):
    yr_dir = FACTOR_CACHE / str(yr)
    if yr_dir.exists():
        fpaths.extend(str(p) for p in yr_dir.glob("*/factors.parquet"))

pl = ", ".join(repr(p) for p in fpaths)
con = duckdb.connect()
raw = con.execute(f"""
    SELECT symbol, date, factor_momentum, vol_20
    FROM read_parquet([{pl}], union_by_name=true)
    ORDER BY symbol, date
""").fetchdf()
con.close()

raw["date"] = pd.to_datetime(raw["date"])
raw = raw.drop_duplicates(subset=["date", "symbol"], keep="last")

# Find valid dates
cov = raw.groupby("date")[["factor_momentum", "vol_20"]].apply(
    lambda x: x.notna().all(axis=1).sum()
)
valid_dates = cov[cov >= 100].index
print(f"  Valid dates: {len(valid_dates)}")

# ── Load close prices (from pre-computed cache if exists) ─────────────
close_cache = PROJ / "data_cache" / "temp" / "close_2022_2026.parquet"
MARKET_DIR = PROJ / "data_cache" / "market_data" / "daily" / "stock_daily"

if close_cache.exists():
    print("  Loading cached close prices...")
    close_wide = pd.read_parquet(close_cache)
else:
    print("  Loading close prices from market data...")
    start = valid_dates.min().strftime("%Y-%m-%d")
    end = valid_dates.max().strftime("%Y-%m-%d")
    mkt_dirs = sorted(MARKET_DIR.iterdir())
    mkt_dirs = [d for d in mkt_dirs if d.is_dir() and start <= d.name.replace("date=", "") <= end]
    mkt_paths = [str(p) for d in mkt_dirs for p in d.glob("*.parquet")]
    con = duckdb.connect()
    pl = ", ".join(repr(p) for p in mkt_paths)
    close_df = con.execute(f"""
        SELECT symbol, date, close FROM read_parquet([{pl}], union_by_name=true)
        WHERE date >= '{start}' AND date <= '{end}' AND close IS NOT NULL
        ORDER BY symbol, date
    """).fetchdf()
    con.close()
    close_df["date"] = pd.to_datetime(close_df["date"])
    close_wide = close_df.set_index(["date", "symbol"])["close"].unstack().sort_index()
    close_wide.to_parquet(close_cache)
    print(f"  Cached close: {close_wide.shape}")

# ── Prepare factor panels ────────────────────────────────────────────
sub = raw[raw["date"].isin(valid_dates)].copy()
vol_wide = sub.set_index(["date", "symbol"])["vol_20"].unstack().sort_index()
mom_wide = sub.set_index(["date", "symbol"])["factor_momentum"].unstack().sort_index()

common_syms = sorted(set(close_wide.columns) & set(vol_wide.columns) & set(mom_wide.columns))
common_dates = close_wide.index.intersection(vol_wide.index).intersection(mom_wide.index)

# Top 200 by median close
close_aligned = close_wide.loc[common_dates, common_syms]
top200 = set(close_aligned.median().sort_values(ascending=False).head(200).index)
common_syms = sorted(top200 & set(common_syms))

close_aligned = close_wide.loc[common_dates, common_syms]
vol_aligned = vol_wide.loc[common_dates, common_syms]
mom_aligned = mom_wide.loc[common_dates, common_syms]

# Ensemble rank
vol_rank = vol_aligned.rank(axis=1, pct=True)
mom_rank = mom_aligned.rank(axis=1, pct=True)
ens_aligned = (vol_rank + mom_rank) / 2

# Benchmark
INDEX_DIR = PROJ / "data_cache" / "market_data" / "daily" / "index_daily"
benchmark = None
idx_dirs = sorted(INDEX_DIR.iterdir()) if INDEX_DIR.exists() else []
idx_dirs = [d for d in idx_dirs if d.is_dir() and common_dates[0].strftime("%Y-%m-%d") <= d.name.replace("date=", "") <= common_dates[-1].strftime("%Y-%m-%d")]
idx_paths = [str(p) for d in idx_dirs for p in d.glob("*.parquet")]
if idx_paths:
    con = duckdb.connect()
    pl = ", ".join(repr(p) for p in idx_paths)
    bm_df = con.execute(f"""
        SELECT index_code, date, close FROM read_parquet([{pl}], union_by_name=true)
        WHERE index_code='000300.SH' ORDER BY date
    """).fetchdf()
    con.close()
    if not bm_df.empty:
        bm_df["date"] = pd.to_datetime(bm_df["date"])
        benchmark = bm_df.set_index("date")["close"].sort_index()

print(f"  Panel: {close_aligned.shape} ({len(common_dates)} dates × {len(common_syms)} syms)")
print(f"  Benchmark: {len(benchmark) if benchmark is not None else 0} days")

# ── Run backtests (sequentially, one at a time) ──────────────────────
from analysis_v2.backtesting import single_factor_backtest
from analysis_v2.visualization.markdown_report import MarkdownReportGenerator
from analysis_v2.core.config import TEMP_BACKTEST_DIR

OUTPUT_DIR = TEMP_BACKTEST_DIR / "strategy_optimize"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = [
    ("1-vol20-long-top10",      vol_aligned, "long", 10, 0.02),
    ("2-vol20-long-short",      vol_aligned, "both", 10, 0.02),
    ("3-momentum-long-top10",   mom_aligned, "long", 10, 0.02),
    ("4-momentum-long-short",   mom_aligned, "both", 10, 0.02),
    ("5-ensemble-long-top10",   ens_aligned, "long", 10, 0.02),
    ("6-ensemble-long-short",   ens_aligned, "both", 10, 0.02),
]

summary = []
for label, fdata, direction, nq, sz in STRATEGIES:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    try:
        result = single_factor_backtest(
            ohlcv=close_aligned, factor=fdata, factor_name=label,
            initial_capital=1_000_000, commission=0.0003,
            n_quantiles=nq, direction=direction, benchmark=benchmark,
            enforce_t_plus_1=False, size=sz,
        )
        print(f"    Return: {result.total_return:.4%}  Sharpe: {result.sharpe_ratio:.3f}  "
              f"DD: {result.max_drawdown:.4%}  Win: {result.win_rate:.2%}")
        print(f"    Alpha: {getattr(result,'alpha',0):.4f}  Beta: {getattr(result,'beta',0):.5f}  "
              f"Vol: {getattr(result,'volatility',0):.6f}")
        print(f"    Trades: {getattr(result,'trades',0)}")

        result.save(str(OUTPUT_DIR / f"{label}_result.json"))
        try:
            report = MarkdownReportGenerator(result)
            report.add_overview().add_benchmark_comparison().add_period_breakdown().add_risk_metrics()
            report.save(str(OUTPUT_DIR / f"{label}_report.md"))
        except Exception:
            pass
        summary.append({
            "strategy": label, "total_return": result.total_return,
            "sharpe_ratio": result.sharpe_ratio, "max_drawdown": result.max_drawdown,
            "win_rate": result.win_rate, "trades": result.trades,
            "volatility": getattr(result, "volatility", 0),
            "alpha": getattr(result, "alpha", 0), "beta": getattr(result, "beta", 0),
        })
    except Exception as e:
        import traceback; traceback.print_exc()
        summary.append({"strategy": label, "error": str(e)})

# ── Summary ──────────────────────────────────────────────────────────
pd.DataFrame(summary).to_json(str(OUTPUT_DIR / "summary.json"), orient="records", indent=2, force_ascii=False)
print(f"\n{'='*60}")
print("FINAL SUMMARY")
print(f"{'='*60}")
print(f"  {'Strategy':30s} {'Return':>10} {'Sharpe':>7} {'Win%':>6} {'Alpha':>8} {'Beta':>7} {'Trades':>7}")
for s in summary:
    if s.get("error"):
        print(f"  {s['strategy']:30s} ERROR: {str(s['error'])[:60]}")
    else:
        print(f"  {s['strategy']:30s} {s['total_return']:>10.4%} {s['sharpe_ratio']:>7.3f} {s['win_rate']:>6.2%} {s['alpha']:>8.4f} {s['beta']:>7.5f} {s['trades']:>7d}")
print(f"\nResults: {OUTPUT_DIR}")
