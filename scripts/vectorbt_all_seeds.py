"""Vectorbt batch backtest — best champion per seed.

Builds the panel ONCE, evaluates all 15 best champions, and produces
a comparison table with full portfolio metrics.

Usage:
    uv run python scripts/vectorbt_all_seeds.py [--start 2026-01-05] [--end 2026-05-08] [--syms 500]
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.backtesting.engine import single_factor_backtest

INDEX_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "index_daily"


def load_benchmark(start: str, end: str) -> pd.Series:
    """Load CSI 300 daily close as benchmark series (index=date, values=close)."""
    print("  Loading CSI300 benchmark...", end=" ", flush=True)
    dfs = []
    for ddir in sorted(INDEX_DATA.iterdir()):
        if not ddir.is_dir():
            continue
        dt = ddir.name.replace("date=", "")
        if dt < start or dt > end:
            continue
        pf = ddir / "data.parquet"
        if pf.exists():
            try:
                df = pd.read_parquet(pf)
                csi = df[df["index_code"] == "000300.SH"]
                if not csi.empty:
                    dfs.append(csi[["date", "close"]])
            except:
                continue
    if not dfs:
        print("NOT FOUND — using equal-weight benchmark")
        return pd.Series()
    bench = pd.concat(dfs, ignore_index=True)
    bench["date"] = pd.to_datetime(bench["date"])
    bench = bench.set_index("date").sort_index()
    bench = bench[~bench.index.duplicated(keep="first")]
    print(f"{len(bench)} dates")
    return bench["close"]


def build_panel(start: str, end: str, max_syms: int):
    """Load factor panel + OHLCV (close only)."""
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    print(f"Loading factors {start} → {end}...", end=" ", flush=True)
    t0 = time.time()

    # Factors
    factor_dfs, col_cov = [], {}
    for yr in range(int(start[:4]), int(end[:4]) + 1):
        yr_dir = FACTOR_CACHE / str(yr)
        if not yr_dir.exists():
            continue
        for ddir in sorted(yr_dir.iterdir()):
            if not ddir.is_dir():
                continue
            d = ddir.name
            if d < start or d > end:
                continue
            pf = ddir / "factors.parquet"
            if not pf.exists():
                continue
            try:
                df = pd.read_parquet(pf)
                if not df.empty:
                    factor_dfs.append(df)
                    for c in set(df.columns):
                        col_cov[c] = col_cov.get(c, 0) + 1
            except:
                continue
    n_dates = len(factor_dfs)
    thresh = max(0.8 * n_dates, 2)
    sel = {c for c, cnt in col_cov.items() if cnt >= thresh} - {"date", "symbol"}
    frames = [
        df[["date", "symbol"] + [c for c in sorted(sel) if c in df.columns]].copy()
        for df in factor_dfs
        if len([c for c in sel if c in df.columns]) > 0
    ]
    panel = pd.concat(frames, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.set_index(["date", "symbol"]).sort_index()
    panel = panel[~panel.index.duplicated(keep="last")]

    # OHLCV via duckdb
    try:
        extra_end = pd.Timestamp(end) + pd.Timedelta(days=60)
        yr_dirs = sorted(MARKET_DATA.iterdir())
        filtered = [
            d
            for d in yr_dirs
            if d.is_dir()
            and start <= d.name.replace("date=", "") <= extra_end.strftime("%Y-%m-%d")
        ]
        paths = [
            str(p) for d in filtered for p in d.iterdir() if p.suffix == ".parquet"
        ]
        if paths:
            conn = duckdb.connect()
            pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)
            ohlcv_df = conn.execute(
                f"SELECT symbol, date, close, volume, high, low, open, amount "
                f"FROM read_parquet([{pl}], union_by_name=true) "
                f"WHERE date >= '{start}' AND date <= '{end}' ORDER BY symbol, date"
            ).fetchdf()
            conn.close()
            ohlcv_df["date"] = pd.to_datetime(ohlcv_df["date"])
            ohlcv = ohlcv_df.set_index(["date", "symbol"]).sort_index()
            ohlcv = ohlcv[~ohlcv.index.duplicated(keep="last")]
            panel = panel.join(ohlcv, how="left", rsuffix="_raw")
    except Exception as e:
        print(f"OHLCV failed: {e}")

    panel = panel[~panel.index.duplicated(keep="last")]

    # Limit symbols
    if max_syms < panel.index.get_level_values("symbol").nunique():
        if "market_cap" in panel.columns:
            mc = (
                panel["market_cap"]
                .groupby(level="symbol")
                .median()
                .sort_values(ascending=False)
            )
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(mc.head(max_syms).index)
                )
            ]

    # Build close_wide
    close_wide = panel["close"].unstack(level="symbol").sort_index()
    close_wide.index = pd.DatetimeIndex(close_wide.index)

    n_sym = close_wide.shape[1]
    n_dt = close_wide.shape[0]
    fcols = [
        c for c in panel.columns if c not in {"date", "symbol", "close", "fwd_ret"}
    ]
    print(
        f"Panel: ({panel.shape[0]}, {len(fcols)} factors) close_wide: {close_wide.shape} ({time.time() - t0:.1f}s)"
    )
    return panel, close_wide


def safe_eval(expr: str, panel: pd.DataFrame) -> pd.Series | None:
    _ALLOWED = {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Mod,
        ast.USub,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Subscript,
    }
    try:
        tree = ast.parse(expr, mode="eval")
    except:
        return None
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED:
            return None
        if isinstance(node, ast.Call) and not isinstance(node.func, ast.Name):
            return None
    safe = {c: panel[c] for c in panel.columns}
    safe.update(
        {
            "abs": np.abs,
            "log": lambda x: np.log(np.abs(x).clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "rank": lambda x: x.rank(pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
            "sma": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).mean(),
            "ema": lambda x, w=5: x.ewm(span=w, min_periods=1).mean(),
            "std": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).std(),
            "mean": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).mean(),
            "max": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).max(),
            "min": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).min(),
            "median": lambda x, w=5: x.rolling(w, min_periods=max(1, w // 2)).median(),
        }
    )
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        if isinstance(r, pd.Series):
            return r.replace([np.inf, -np.inf], np.nan)
        return pd.Series(r, index=panel.index)
    except:
        return None


def main():
    parser = argparse.ArgumentParser(
        description="Vectorbt batch backtest for all seed champions"
    )
    parser.add_argument("--start", default="2026-01-05")
    parser.add_argument("--end", default="2026-05-08")
    parser.add_argument("--syms", type=int, default=500, help="Max symbols")
    parser.add_argument("--quantiles", type=int, default=5)
    parser.add_argument("--capital", type=float, default=1_000_000)
    parser.add_argument(
        "--size", type=float, default=0.2, help="Position size per signal (0.2 = 20%)"
    )
    parser.add_argument(
        "--direction", default="long", choices=["long", "short", "long_short"]
    )
    args = parser.parse_args()

    # Load the best champion per seed from our earlier IC eval
    ic_json = (
        PROJECT_ROOT
        / "data_cache"
        / "temp"
        / "backtest"
        / "ga_champions"
        / "all_seeds"
        / "comparison.json"
    )
    if not ic_json.exists():
        print(f"ERROR: Run eval_all_seeds.py first — {ic_json} not found")
        return
    all_ic_results = json.loads(ic_json.read_text())["results"]

    # Best champion per seed by |IC_IR|
    best_per_seed = {}
    for r in all_ic_results:
        seed = r["seed"]
        ic_ir = r.get("ic_ir", 0)
        if seed not in best_per_seed or abs(ic_ir) > abs(best_per_seed[seed]["ic_ir"]):
            best_per_seed[seed] = r

    seeds_ordered = sorted(best_per_seed.keys())
    print(f"\nBest champion per seed ({len(seeds_ordered)} total):")
    for s in seeds_ordered:
        r = best_per_seed[s]
        print(f"  {s:<18} IC_IR={r['ic_ir']:>+7.3f}  {r['expression'][:50]}")

    # Build panel once
    panel, close_wide = build_panel(args.start, args.end, args.syms)
    print(
        f"  Close wide: {close_wide.shape}, symbols={close_wide.shape[1]}, dates={close_wide.shape[0]}"
    )

    # Load CSI300 benchmark
    bench_prices = load_benchmark(args.start, args.end)
    if not bench_prices.empty:
        # Compute benchmark returns to pass to single_factor_backtest
        bench_rets = bench_prices.pct_change().dropna()
        # Reindex to match close_wide dates
        bench_rets = bench_rets.reindex(close_wide.index).fillna(0)
        print(
            f"  Benchmark (CSI300): {len(bench_rets)} dates, "
            f"ret={float(bench_rets.sum()):+.4%}  ann={float((1 + bench_rets.mean()) ** 252 - 1):+.2%}"
        )
    else:
        bench_rets = None

    # Run vectorbt backtest for each seed's best champion
    print(f"\n{'=' * 90}")
    print("  Vectorbt Backtest — Best Champion Per Seed")
    print(
        f"  Period: {args.start} → {args.end}  |  Top {args.syms} stocks  |  Direction: {args.direction}"
    )
    print(f"{'=' * 90}")
    print(
        f"  {'Seed':<16} {'Expression':<30} {'Ret':>7} {'Ann':>7} {'Sharpe':>6} {'Win%':>6} {'MDD':>7} {'Calm':>6} {'Trades':>5} {'Alpha':>7}"
    )
    print(f"  {'─' * 88}")

    results = []
    for seed_name in seeds_ordered:
        champ = best_per_seed[seed_name]
        expr = champ["expression"]

        factor_s = safe_eval(expr, panel)
        if factor_s is None or factor_s.dropna().empty:
            print(f"  {seed_name:<16} {'SKIP (eval failed)':<30}")
            continue

        factor_wide = factor_s.unstack(level="symbol")
        factor_wide.index = pd.DatetimeIndex(factor_wide.index)
        # Reindex to close_wide dates
        factor_wide = factor_wide.reindex(close_wide.index)

        try:
            res = single_factor_backtest(
                ohlcv=close_wide,
                factor=factor_wide,
                factor_name=seed_name,
                initial_capital=args.capital,
                commission=0.0003,
                n_quantiles=args.quantiles,
                direction=args.direction,
                size=args.size,
                benchmark=bench_rets,
                strict_validation=False,
            )
            results.append(
                {
                    "seed": seed_name,
                    "expression": expr,
                    # ── Core performance ──
                    "total_return": res.total_return,
                    "annual_return": res.annual_return,
                    "sharpe_ratio": res.sharpe_ratio,
                    "max_drawdown": res.max_drawdown,
                    "win_rate": res.win_rate,
                    "n_trades": res.trades,
                    "volatility": res.volatility,
                    "calmar_ratio": res.calmar_ratio,
                    # ── Benchmark-relative (vs CSI300) ──
                    "alpha": res.alpha,
                    "beta": res.beta,
                    "information_ratio": res.information_ratio,
                    "tracking_error": res.tracking_error,
                    "up_capture": res.up_capture,
                    "down_capture": res.down_capture,
                    "treynor_ratio": res.treynor_ratio,
                    "relative_drawdown": res.relative_drawdown,
                    # ── Period breakdown ──
                    "monthly_win_rate": res.period.monthly_win_rate,
                    "best_month": list(res.period.best_month)
                    if res.period.best_month
                    else ["", 0.0],
                    "worst_month": list(res.period.worst_month)
                    if res.period.worst_month
                    else ["", 0.0],
                    "monthly_returns": res.period.monthly_returns,
                    "yearly_returns": res.period.yearly_returns,
                    # ── Rolling metrics ──
                    "rolling_sharpe": res.rolling.rolling_sharpe[:10]
                    if hasattr(res, "rolling")
                    else [],
                    "rolling_volatility": res.rolling.rolling_volatility[:10]
                    if hasattr(res, "rolling")
                    else [],
                    # ── Trade analysis ──
                    "trade_analysis": res.trade.trade_analysis
                    if hasattr(res, "trade")
                    else {},
                    # ── Statistical tests ──
                    "sharpe_ci_lower": res.stats.sharpe_ci_lower
                    if hasattr(res.stats, "sharpe_ci_lower")
                    else 0,
                    "sharpe_ci_upper": res.stats.sharpe_ci_upper
                    if hasattr(res.stats, "sharpe_ci_upper")
                    else 0,
                    "return_p_value": res.stats.return_p_value
                    if hasattr(res.stats, "return_p_value")
                    else 0,
                    "annual_return_ci_lower": res.stats.annual_return_ci_lower
                    if hasattr(res.stats, "annual_return_ci_lower")
                    else 0,
                    "annual_return_ci_upper": res.stats.annual_return_ci_upper
                    if hasattr(res.stats, "annual_return_ci_upper")
                    else 0,
                    # ── Config snapshot ──
                    "config": {
                        "initial_capital": res.run_config.get("initial_capital", 0)
                        if hasattr(res, "run_config")
                        else 0,
                        "commission": res.run_config.get("commission", 0)
                        if hasattr(res, "run_config")
                        else 0,
                        "n_quantiles": res.run_config.get("n_quantiles", 0)
                        if hasattr(res, "run_config")
                        else 0,
                        "direction": res.run_config.get("direction", "")
                        if hasattr(res, "run_config")
                        else "",
                        "size": res.run_config.get("size", 0)
                        if hasattr(res, "run_config")
                        else 0,
                    },
                }
            )

            print(
                f"  {seed_name:<16} {expr[:28]:<30} {res.total_return:>6.2%}  "
                f"{res.annual_return:>6.2%}  {res.sharpe_ratio:>5.2f}  "
                f"{getattr(res, 'win_rate', 0):>5.1%}  {res.max_drawdown:>6.2%}  "
                f"{getattr(res, 'calmar_ratio', 0):>5.2f}  {res.trades:>5d}  "
                f"{res.alpha:>+.4f}"
            )
        except Exception as e:
            print(f"  {seed_name:<16} ERROR: {e}")
            results.append(
                {
                    "seed": seed_name,
                    "expression": expr,
                    "status": "error",
                    "error": str(e),
                }
            )

    # Summary
    print(f"  {'─' * 90}")

    valid = [r for r in results if r.get("total_return") is not None]
    if valid:
        best_ret = max(valid, key=lambda r: r["total_return"])
        best_sharpe = max(valid, key=lambda r: r["sharpe_ratio"])
        best_calmar = max(valid, key=lambda r: r.get("calmar_ratio", 0))

        print(
            f"\n  Best Return : {best_ret['seed']}  Ret={best_ret['total_return']:+.2%}  Sharpe={best_ret['sharpe_ratio']:.2f}"
        )
        print(
            f"  Best Sharpe : {best_sharpe['seed']}  Sharpe={best_sharpe['sharpe_ratio']:.2f}  Ret={best_sharpe['total_return']:+.2%}"
        )
        print(
            f"  Best Calmar : {best_calmar['seed']}  Calmar={best_calmar.get('calmar_ratio', 0):.2f}  MDD={best_calmar['max_drawdown']:.2%}"
        )

    # Save
    out_dir = (
        PROJECT_ROOT / "data_cache" / "temp" / "backtest" / "ga_champions" / "all_seeds"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "vectorbt_comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "start": args.start,
                "end": args.end,
                "n_syms": args.syms,
                "quantiles": args.quantiles,
                "capital": args.capital,
                "size": args.size,
                "direction": args.direction,
                "results": results,
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
