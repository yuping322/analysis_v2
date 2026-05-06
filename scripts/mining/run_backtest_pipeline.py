#!/usr/bin/env python3
"""One-click pipeline: GA champion factors → backtest → results.

Usage:
    python scripts/mining/run_backtest_pipeline.py
    python scripts/mining/run_backtest_pipeline.py --factors all
    python scripts/mining/run_backtest_pipeline.py --factors top5
    python scripts/mining/run_backtest_pipeline.py --start 2024-01 --end 2025-12
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

# ── The best GA-discovered expressions to test ─────────────────────────
# Format: (expression, name, description, source_config)
CHAMPION_FACTORS = [
    # T+20 long-horizon winners
    ("(ma_5 * vol_ma_5)", "ga_ma5_x_vol5", "MA5×均量(月频动量)"),
    ("(vol_ma_10 * ma_120)", "ga_vol10_x_ma120", "均量×MA120(长线趋势)"),
    ("(vol_ma_10 * ma_5)", "ga_vol10_x_ma5", "均量×MA5(短线量价)"),
    # T+1 daily winners
    ("(rsi_6 - bias_5)", "ga_rsi6_bias5", "RSI6-乖离率(超买超卖)"),
    ("abs(abs(bias_5))", "ga_abs_bias5", "绝对偏离度(反转信号)"),
    ("log(sqrt(bias_10))", "ga_log_sqrt_bias10", "对数开方偏离度"),
    ("(cube_of_size - roc_12)", "ga_cube_minus_roc12", "市值立方-ROC12"),
    # T+5 weekly winners
    ("abs(abs(abs(rsi_6)))", "ga_abs3_rsi6", "三重绝对RSI(周反转)"),
    ("(vol_ma_20 * volatility_60)", "ga_vol20_x_vtx60", "均量×波动率(周风险)"),
    # Deep complexity winner
    ("(roc_6 * roc_6)", "ga_roc6_sq", "ROC6平方(动量加速度)"),
]

# Common technical factors as baselines for comparison
BASELINE_FACTORS = [
    ("pe_ratio", "pe_ratio", "市盈率(PE)"),
    ("ma_5", "ma_5", "5日均线"),
    ("rsi_14", "rsi_14", "RSI14"),
    ("market_cap", "market_cap", "市值"),
    ("amount_ma_5", "amount_ma_5", "5日均额"),
]


def build_factor_panel_quick(start: str, end: str) -> pd.DataFrame:
    """Build factor panel from cache (reuse an existing session if possible)."""
    from analysis_v2.mining.factor_panel import build_factor_panel
    return build_factor_panel(
        start_date=start, end_date=end,
        max_symbols=1000, return_horizon=1,
        winsorize=True, standardize=True,
    )


def compute_ga_expression(expr: str, panel: pd.DataFrame) -> pd.Series:
    """Compute a GA expression on the panel data."""
    safe_dict = {}
    for col in panel.columns:
        safe_dict[col] = panel[col]
    safe_dict.update({
        "np": np, "pd": pd,
        "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
        "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
        "abs": np.abs,
        "rank": lambda x: x.rank(pct=True),
        "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        "sma": lambda x, w: x.rolling(w, min_periods=w // 2).mean(),
        "ema": lambda x, w: x.ewm(span=w, min_periods=w // 2).mean(),
        "std": lambda x, w: x.rolling(w, min_periods=w // 2).std(),
    })
    try:
        result = eval(expr, {"__builtins__": {}}, safe_dict)
        if isinstance(result, pd.Series):
            return result.replace([np.inf, -np.inf], np.nan)
        return pd.Series(result, index=panel.index)
    except Exception as e:
        print(f"  ⚠ Expression failed: {expr} — {e}")
        return pd.Series(np.nan, index=panel.index)


def run_backtest(
    factor_wide: pd.DataFrame,
    close_panel: pd.DataFrame,
    name: str,
    direction: str = "long",
) -> dict:
    """Long-short quintile backtest — pure pandas/numpy (no vectorbt needed)."""
    close_panel.index = pd.DatetimeIndex(close_panel.index.values.astype("datetime64[ns]"))
    factor_wide.index = pd.DatetimeIndex(factor_wide.index)

    daily_returns = close_panel.pct_change().shift(-1)
    weights = pd.DataFrame(0.0, index=factor_wide.index, columns=factor_wide.columns)

    for date in factor_wide.index:
        row = factor_wide.loc[date].dropna()
        if len(row) < 20:
            continue
        n = max(1, len(row) // 5)
        ranked = row.rank()
        top = ranked.nlargest(n).index
        bottom = ranked.nsmallest(n).index
        if direction in ("long", "both"):
            weights.loc[date, top] = 1.0 / n
        if direction in ("short", "both"):
            weights.loc[date, bottom] = -1.0 / n

    ret = (weights * daily_returns).sum(axis=1)
    ret = ret.replace([np.inf, -np.inf], np.nan).dropna()
    if len(ret) < 10:
        return {"name": name, "total_return": 0, "annual_return": 0,
                "sharpe": 0, "max_drawdown": 0, "win_rate": 0,
                "trades": 0, "calmar": 0, "alpha": 0}

    total_ret = float(ret.sum())
    ann_ret = float((1 + total_ret) ** (252 / len(ret)) - 1)
    sharpe = float(ann_ret / (ret.std() * np.sqrt(252) + 1e-10))
    cum = (1 + ret).cumprod()
    roll_max = cum.cummax()
    dd = (cum - roll_max) / roll_max
    max_dd = float(dd.min())
    calmar = float(ann_ret / (abs(max_dd) + 1e-10))
    win_rate = float((ret > 0).mean() * 100)
    n_trades = int((weights != 0).any(axis=1).sum())

    return {
        "name": name,
        "total_return": round(total_ret * 100, 2),
        "annual_return": round(ann_ret * 100, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd * 100, 2),
        "win_rate": round(win_rate, 1),
        "trades": n_trades,
        "calmar": round(calmar, 2),
    }


def build_close_panel(start: str, end: str) -> pd.DataFrame:
    """Build close price panel (date × symbol) for backtesting."""
    from pathlib import Path
    import duckdb

    md_base = Path("data_cache/market_data/daily/stock_daily")
    if not md_base.exists():
        raise FileNotFoundError(f"Market data not found at {md_base}")

    year_dirs = [d for d in sorted(md_base.iterdir()) if d.is_dir()
                 and start[:4] <= d.name.replace("date=", "")[:4] <= end[:4]]

    paths = []
    for d in year_dirs:
        date_str = d.name.replace("date=", "")
        if start <= date_str <= end:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))

    if not paths:
        raise ValueError(f"No market data found for {start}→{end}")

    conn = duckdb.connect()
    path_list = ", ".join(f"'{p}'" for p in paths)
    df = conn.execute(
        f"SELECT symbol, date, close FROM read_parquet([{path_list}], union_by_name=true) "
        f"WHERE close IS NOT NULL ORDER BY symbol, date"
    ).fetchdf()
    conn.close()

    df["date"] = pd.to_datetime(df["date"])
    wide = df.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    wide.index = pd.DatetimeIndex(wide.index.values.astype("datetime64[ns]"))
    return wide.sort_index()


def print_results_table(all_results: list[dict], title: str) -> None:
    """Print a nice results table."""
    print(f"\n{'='*80}")
    print(f"  {title}")
    print(f"{'='*80}")
    print(f"  {'Name':<30} {'年化%':<8} {'Sharpe':<8} {'最大回撤%':<10} {'胜率%':<7} {'Calmar':<8}")
    print(f"  {'─'*30} {'─'*8} {'─'*8} {'─'*10} {'─'*7} {'─'*8}")
    for r in sorted(all_results, key=lambda x: x["sharpe"], reverse=True):
        name = r.get("name", "?")[:30]
        print(f"  {name:<30} {r['annual_return']:<8.2f} {r['sharpe']:<8.3f} "
              f"{r['max_drawdown']:<10.2f} {r['win_rate']:<7.1f} {r['calmar']:<8.2f}")


def main():
    parser = argparse.ArgumentParser(description="GA factor backtest pipeline")
    parser.add_argument("--start", default="2025-04-01", help="Start date")
    parser.add_argument("--end", default="2025-12-31", help="End date")
    parser.add_argument("--factors", default="top10",
                        choices=["all", "top10", "top5", "baseline"],
                        help="Which factors to test")
    parser.add_argument("--direction", default="long",
                        choices=["long", "short", "both"],
                        help="Trading direction")
    parser.add_argument("--output", default="output/backtest_results.json",
                        help="Save results to JSON")
    args = parser.parse_args()

    t0 = time.time()

    # ── 1. Select factors ────────────────────────────────────────────
    # Always include baselines
    factors_to_test = list(BASELINE_FACTORS)

    if args.factors == "baseline":
        title_suffix = "Baseline Only"
    elif args.factors == "top5":
        factors_to_test += CHAMPION_FACTORS[:5]
        title_suffix = "GA Top 5 + Baselines"
    elif args.factors == "top10":
        factors_to_test += CHAMPION_FACTORS[:10]
        title_suffix = "GA Top 10 + Baselines"
    else:  # all
        factors_to_test += CHAMPION_FACTORS
        title_suffix = "All GA Champions + Baselines"

    n_ga = sum(1 for _, name, _ in factors_to_test if name.startswith("ga_"))
    n_bl = sum(1 for _, name, _ in factors_to_test if not name.startswith("ga_"))

    print(f"\n  Factors: {n_ga} GA champions + {n_bl} baselines")
    print(f"  Period:  {args.start} → {args.end}")
    print(f"  Direction: {args.direction}")
    print()

    # ── 2. Build factor panels ───────────────────────────────────────
    print("[1/3] Building factor panel...")
    panel = build_factor_panel_quick(args.start, args.end)
    print(f"  Factor panel: {panel.shape[0]} rows × {panel.shape[1]} cols")
    print(f"  Symbols: {panel.index.get_level_values('symbol').nunique()}, "
          f"Dates: {panel.index.get_level_values('date').nunique()}")

    # ── 3. Compute GA expressions ────────────────────────────────────
    print("\n[2/3] Computing GA expressions...")
    factor_series_map = {}
    for expr, name, desc in factors_to_test:
        t1 = time.time()
        if name.startswith("ga_"):
            series = compute_ga_expression(expr, panel)
        else:
            # Baseline: just use the raw factor column
            if expr in panel.columns:
                series = panel[expr]
            else:
                print(f"  ⚠ Factor '{expr}' not found, skipping")
                continue
        elapsed = time.time() - t1
        factor_series_map[name] = series
        n_valid = series.dropna().shape[0]
        print(f"  {name:<28} {desc:<20} {n_valid:>6} valid values [{elapsed:.1f}s]")

    # ── 4. Build close panel and run backtests ───────────────────────
    print("\n[3/3] Running backtests...")
    close_panel = build_close_panel(args.start, args.end)

    # Align symbols: factor series only has top 1000 symbols, close has 5352
    panel_symbols = set(panel.index.get_level_values("symbol").unique())
    close_panel = close_panel[[c for c in close_panel.columns if c in panel_symbols]]
    close_panel.index = pd.DatetimeIndex(close_panel.index.values.astype("datetime64[ns]"))
    print(f"  Close panel: {close_panel.shape[0]} dates × {close_panel.shape[1]} symbols")

    all_results = []
    for name, series in factor_series_map.items():
        t1 = time.time()
        try:
            factor_wide = series.unstack(level="symbol")
            factor_wide.index = pd.DatetimeIndex(factor_wide.index)

            # Filter to common symbols
            common_symbols = [c for c in factor_wide.columns if c in close_panel.columns]
            factor_sub = factor_wide[common_symbols]
            close_sub = close_panel[common_symbols]

            # Align index
            common_idx = factor_sub.index.intersection(close_sub.index)
            factor_aligned = factor_sub.loc[common_idx]
            close_aligned = close_sub.loc[common_idx]

            # Drop columns that are all NaN
            factor_aligned = factor_aligned.dropna(how="all", axis=1)
            close_aligned = close_aligned[factor_aligned.columns]

            result = run_backtest(factor_aligned, close_aligned, name, args.direction)
            elapsed = time.time() - t1
            print(f"  Backtest {name:<28} Sharpe={result['sharpe']:<8.3f} "
                  f"年化={result['annual_return']:<6.2f}% [{elapsed:.1f}s]")
            all_results.append(result)
        except Exception as e:
            print(f"  ❌ {name} failed: {e}")

    # ── 5. Print results ────────────────────────────────────────────
    ga_results = [r for r in all_results if r["name"].startswith("ga_")]
    baseline_results = [r for r in all_results if not r["name"].startswith("ga_")]

    if baseline_results:
        print_results_table(baseline_results, "BASELINE FACTORS")
    if ga_results:
        print_results_table(ga_results, f"GA CHAMPION FACTORS — {title_suffix}")

    # Combined leaderboard
    print_results_table(all_results, "FULL LEADERBOARD (sorted by Sharpe)")

    # Highlight: best GA vs best baseline
    if ga_results and baseline_results:
        best_ga = max(ga_results, key=lambda x: x["sharpe"])
        best_bl = max(baseline_results, key=lambda x: x["sharpe"])
        print(f"\n  🏆 Best GA:      {best_ga['name']:<30} Sharpe={best_ga['sharpe']:.3f}  年化={best_ga['annual_return']:.2f}%")
        print(f"  📊 Best Baseline: {best_bl['name']:<30} Sharpe={best_bl['sharpe']:.3f}  年化={best_bl['annual_return']:.2f}%")
        delta_s = best_ga["sharpe"] - best_bl["sharpe"]
        delta_r = best_ga["annual_return"] - best_bl["annual_return"]
        print(f"  ✅ GA improvement: Sharpe +{delta_s:.3f}, 年化 +{delta_r:.2f}pp")

    # Save results
    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n  Results saved → {args.output}")

    total_time = time.time() - t0
    print(f"\n  Total: {total_time:.0f}s ({total_time/60:.1f} min)")


if __name__ == "__main__":
    main()
