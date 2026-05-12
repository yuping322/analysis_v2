"""Batch backtest all 15 seed champions on the same panel.

Usage:
    uv run python scripts/eval_all_seeds.py [--start 2026-01-05] [--end 2026-05-08] [--syms 300]

Output:
    data_cache/temp/backtest/ga_champions/all_seeds_comparison.json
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

from analysis_v2.mining.explore.config import TEMP_CHAMPIONS_DIR


def load_panel(start: str, end: str, max_syms: int) -> pd.DataFrame:
    """Build factor panel + OHLCV for backtest period."""
    FACTOR_CACHE = PROJECT_ROOT / "data_cache" / "factors"
    MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_daily"

    print(f"Loading factors {start} → {end}...", end=" ", flush=True)
    t0 = time.time()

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
        paths = []
        for d in filtered:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))
        if paths:
            conn = duckdb.connect()
            pl = ", ".join(f"'{p.replace(chr(39), chr(39) + chr(39))}'" for p in paths)
            ohlcv_df = conn.execute(
                f"SELECT symbol, date, close, volume, high, low, open, amount "
                f"FROM read_parquet([{pl}], union_by_name=true) "
                f"WHERE date >= '{start}' AND date <= '{end}' "
                f"ORDER BY symbol, date"
            ).fetchdf()
            conn.close()
            ohlcv_df["date"] = pd.to_datetime(ohlcv_df["date"])
            ohlcv_df = ohlcv_df.set_index(["date", "symbol"]).sort_index()
            ohlcv_df = ohlcv_df[~ohlcv_df.index.duplicated(keep="last")]
            panel = panel.join(ohlcv_df, how="left", rsuffix="_raw")
    except Exception as e:
        print(f"OHLCV failed: {e}")
    panel = panel[~panel.index.duplicated(keep="last")]

    # Limit symbols by market_cap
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
        else:
            syms = panel.index.get_level_values("symbol").unique()
            panel = panel.loc[
                panel.index.get_level_values("symbol").isin(
                    set(np.random.choice(syms, min(max_syms, len(syms)), replace=False))
                )
            ]

    n_sym = panel.index.get_level_values("symbol").nunique()
    n_dt = panel.index.get_level_values("date").nunique()
    print(f"Panel: {panel.shape}, {n_sym} syms, {n_dt} dates ({time.time()-t0:.1f}s)")
    return panel


def safe_eval(expr: str, panel: pd.DataFrame) -> pd.Series | None:
    """Safe expression evaluator with allowed functions."""
    _ALLOWED = {
        ast.Expression, ast.BinOp, ast.UnaryOp, ast.Add, ast.Sub,
        ast.Mult, ast.Div, ast.Mod, ast.USub,
        ast.Name, ast.Constant, ast.Load, ast.Call, ast.Subscript,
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
    safe.update({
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
    })
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        if isinstance(r, pd.Series):
            return r.replace([np.inf, -np.inf], np.nan)
        return pd.Series(r, index=panel.index)
    except:
        return None


def compute_ic(factor_s: pd.Series, fwd_ret: pd.Series) -> tuple[float, float, float]:
    """Cross-sectional IC at each date."""
    panel = pd.DataFrame({"factor": factor_s, "fwd_ret": fwd_ret}).dropna()
    ics = []
    for dt, grp in panel.groupby(level="date"):
        if len(grp) < 30:
            continue
        corr = grp["factor"].rank().corr(grp["fwd_ret"].rank())
        if not pd.isna(corr):
            ics.append(corr)
    if not ics:
        return 0.0, 0.0, 0.0
    arr = np.array(ics)
    return float(np.mean(arr)), float(np.mean(arr) / (np.std(arr) + 1e-12) * np.sqrt(252)), float(np.mean(arr > 0))


def main():
    parser = argparse.ArgumentParser(description="Batch backtest all seed champions")
    parser.add_argument("--start", default="2026-01-05", help="Start date")
    parser.add_argument("--end", default="2026-05-08", help="End date")
    parser.add_argument("--syms", type=int, default=300, help="Max symbols")
    args = parser.parse_args()

    # Load panel once
    panel = load_panel(args.start, args.end, args.syms)
    print(f"Panel columns (sample): {list(panel.columns[:10])}")
    print(f"'close' in panel: {'close' in panel.columns}")

    # Compute forward return from close (T+1 return)
    if "close" in panel.columns:
        close = panel["close"]
        fwd_ret = close.groupby(level="symbol").transform(
            lambda x: x.shift(-1) / x - 1
        )
        fwd_ret = fwd_ret.replace([np.inf, -np.inf], np.nan)
        print(f"Forward returns: {fwd_ret.dropna().shape[0]} valid obs (from close)")
    else:
        fwd_ret = pd.Series(index=panel.index)
        print("WARNING: No 'close' column — forward returns unavailable")

    # Find all champion dirs
    champ_base = TEMP_CHAMPIONS_DIR
    dirs = sorted([d for d in champ_base.glob("20260512_143959_*")])
    print(f"\nFound {len(dirs)} seed champion dirs\n")

    all_results = []
    for d in dirs:
        reg = d / "champions_registry.json"
        if not reg.exists():
            continue
        data = json.loads(reg.read_text())
        champions = data.get("champions", [])[:5]  # top 5 per seed
        seed_name = d.name.split("_", 2)[-1]  # e.g. "A1_value"

        print(f"[{seed_name:20s}] {len(champions)} champions", flush=True)

        for champ in champions:
            expr = champ["expression"]
            gen = champ.get("generation", 0)
            factor_s = safe_eval(expr, panel)
            if factor_s is None or factor_s.dropna().empty:
                continue

            ic_mean, ic_ir, ic_pos = compute_ic(factor_s, fwd_ret)

            # Quick quantile spread
            comb = pd.DataFrame({"f": factor_s, "r": fwd_ret}).dropna()
            if len(comb) >= 100:
                q5 = comb.groupby(level="date")["f"].transform(
                    lambda x: pd.qcut(x.rank(method="first"), 5, labels=False, duplicates="drop")
                )
                if q5.notna().any():
                    comb["q"] = q5
                    max_q = int(comb["q"].max())
                    top_ret = comb[comb["q"] == max_q]["r"].mean()
                    bot_ret = comb[comb["q"] == 0]["r"].mean()
                    spread = top_ret - bot_ret
                    spread_sharpe = (top_ret - bot_ret) / (comb["r"].std() + 1e-12) * np.sqrt(252)
                else:
                    spread, top_ret, bot_ret, spread_sharpe = 0.0, 0.0, 0.0, 0.0
            else:
                spread, top_ret, bot_ret, spread_sharpe = 0.0, 0.0, 0.0, 0.0

            all_results.append({
                "seed": seed_name,
                "generation": gen,
                "expression": expr,
                "ic_mean": round(ic_mean, 4),
                "ic_ir": round(ic_ir, 4),
                "ic_pos_pct": round(ic_pos, 4),
                "spread": round(spread, 4),
                "top_ret": round(top_ret, 4),
                "bot_ret": round(bot_ret, 4),
                "spread_sharpe": round(spread_sharpe, 2),
                "n_obs": len(comb),
            })

        # Print per-seed best
        seed_res = [r for r in all_results if r["seed"] == seed_name]
        if seed_res:
            best = max(seed_res, key=lambda r: r["ic_ir"])
            print(f"  Best IC_IR={best['ic_ir']:.3f}  expr={best['expression'][:50]}")

    # Summary table
    print(f"\n{'=' * 90}")
    print(f"  All Seeds Backtest Summary — {args.start} → {args.end} ({args.syms} syms)")
    print(f"{'=' * 90}")
    print(f"  {'Seed':<16} {'Expr':<35} {'IC':>7} {'IC_IR':>7} {'IC+%':>6} {'Spread':>8} {'TopRet':>8} {'Shp':>6}")
    print(f"  {'-' * 90}")

    # Best per seed
    best_per_seed = {}
    for r in all_results:
        key = r["seed"]
        if key not in best_per_seed or r["ic_ir"] > best_per_seed[key]["ic_ir"]:
            best_per_seed[key] = r

    for seed_name in sorted(best_per_seed.keys()):
        r = best_per_seed[seed_name]
        expr_short = r["expression"][:33]
        print(f"  {r['seed']:<16} {expr_short:<35} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.3f} {r['ic_pos_pct']:>5.0%} {r['spread']:>8.4f} {r['top_ret']:>8.4f} {r['spread_sharpe']:>6.2f}")

    print(f"{'=' * 90}")

    # Top 10 overall by IC_IR
    print(f"\n{'─' * 40}")
    print(f"  Top 10 Champions (by IC_IR)")
    print(f"{'─' * 40}")
    sorted_all = sorted(all_results, key=lambda r: r["ic_ir"], reverse=True)
    for i, r in enumerate(sorted_all[:10], 1):
        print(f"  {i:2d}. [{r['seed']:<12}] IC_IR={r['ic_ir']:.3f}  IC={r['ic_mean']:.4f}  Spread={r['spread']:.4f}")
        print(f"      {r['expression']}")

    # Save
    out_dir = PROJECT_ROOT / "data_cache" / "temp" / "backtest" / "ga_champions" / "all_seeds"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "comparison.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "start": args.start,
            "end": args.end,
            "n_syms": args.syms,
            "n_seeds": len(best_per_seed),
            "n_champions": len(all_results),
            "results": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved → {out_path}")


if __name__ == "__main__":
    main()
