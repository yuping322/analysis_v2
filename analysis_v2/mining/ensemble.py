from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "ensemble")

ENSEMBLE_MEMBERS = [
    ("abs(natural_log_of_market_cap)", "abs", "natural_log_of_market_cap"),
    ("abs(ps_ratio)", "abs", "ps_ratio"),
    ("sqrt(macd_dif)", "sqrt", "macd_dif"),
    ("log(ema_12)", "log", "ema_12"),
]

BASELINES = [
    ("ma_5", None, "ma_5", "MA5"),
    ("pe_ratio", None, "pe_ratio", "PE"),
    ("rsi_14", None, "rsi_14", "RSI14"),
]


def build_panel(start: str, end: str, symbols: int = 500) -> pd.DataFrame:
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp

    return bfp(
        start,
        end,
        max_symbols=symbols,
        return_horizon=1,
        winsorize=True,
        standardize=True,
    )


def _expr_is_safe(expr: str) -> bool:
    import ast

    _ALLOWED = {
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.BoolOp,
        ast.Compare,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.Pow,
        ast.Mod,
        ast.USub,
        ast.UAdd,
        ast.Not,
        ast.Invert,
        ast.Eq,
        ast.NotEq,
        ast.Lt,
        ast.LtE,
        ast.Gt,
        ast.GtE,
        ast.And,
        ast.Or,
        ast.Name,
        ast.Constant,
        ast.Load,
        ast.Call,
        ast.Subscript,
        ast.Slice,
        ast.Tuple,
        ast.List,
    }
    if hasattr(ast, "Index"):
        _ALLOWED.add(ast.Index)
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if type(node) not in _ALLOWED:
            return False
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                return False
    return True


def compute_expr(transform: str | None, factor: str, panel: pd.DataFrame) -> pd.Series:
    if transform is None:
        return panel[factor]
    expr = f"{transform}({factor})"
    if not _expr_is_safe(expr):
        return pd.Series(np.nan, index=panel.index)

    safe = {c: panel[c] for c in panel.columns}
    safe.update(
        {
            "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
            "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
            "abs": np.abs,
            "rank": lambda x: x.rank(pct=True),
            "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
        }
    )
    try:
        r = eval(expr, {"__builtins__": {}}, safe)
        return (
            r.replace([np.inf, -np.inf], np.nan)
            if isinstance(r, pd.Series)
            else pd.Series(r, index=panel.index)
        )
    except Exception:
        return pd.Series(np.nan, index=panel.index)


def quantile_bt(factor_wide: pd.DataFrame, close_wide: pd.DataFrame) -> dict:
    dr = close_wide.pct_change().shift(-1)
    w = pd.DataFrame(0.0, index=factor_wide.index, columns=factor_wide.columns)
    for date in factor_wide.index:
        row = factor_wide.loc[date].dropna()
        if len(row) < 20:
            continue
        n = max(1, len(row) // 5)
        ranked = row.rank()
        top = ranked.nlargest(n).index
        bottom = ranked.nsmallest(n).index
        w.loc[date, top] = 1.0 / n
        w.loc[date, bottom] = -1.0 / n
    ret = (w * dr).sum(axis=1).replace([np.inf, -np.inf], np.nan).dropna()
    if len(ret) < 10:
        return {}
    tr = float(ret.sum())
    ar = float((1 + tr) ** (252 / len(ret)) - 1) if tr > -1 else -1.0
    sr = float(ar / (ret.std() * np.sqrt(252) + 1e-10))
    cum = (1 + ret).cumprod()
    md = float(((cum / cum.cummax()) - 1).min())
    cr = float(ar / (abs(md) + 1e-10))
    wr = float((ret > 0).mean() * 100)
    return {
        "total_return": round(tr * 100, 2),
        "annual_return": round(ar * 100, 2),
        "sharpe": round(sr, 3),
        "max_drawdown": round(md * 100, 2),
        "win_rate": round(wr, 1),
        "calmar": round(cr, 2),
    }


def build_close(symbols: set, start: str, end: str) -> pd.DataFrame:
    import duckdb

    md_base = Path("data_cache/market_data/daily/stock_daily")

    date_dirs = []
    for d in sorted(md_base.iterdir()):
        ds = d.name.replace("date=", "")
        if start[:10] <= ds <= end[:10]:
            date_dirs.append(str(d))

    if not date_dirs:
        return pd.DataFrame()

    conn = duckdb.connect()
    glob_paths = [f"{d}/*.parquet" for d in date_dirs]
    pl = ", ".join(f"'{p}'" for p in glob_paths)
    cdf = conn.execute(
        f"SELECT symbol, date, close FROM read_parquet([{pl}], union_by_name=true) WHERE close IS NOT NULL"
    ).fetchdf()
    conn.close()
    cdf["date"] = pd.to_datetime(cdf["date"])
    cp = cdf.pivot_table(index="date", columns="symbol", values="close", aggfunc="last")
    cp.index = pd.DatetimeIndex(cp.index.values.astype("datetime64[ns]"))
    cp = cp[[c for c in cp.columns if c in symbols]]
    return cp


def print_table(rows: list[dict], cols: list[str]) -> None:
    print(f"  {'Name':<40} {' '.join(f'{c:>8}' for c in cols)}")
    print(f"  {'─' * 40} {'─' * len(cols) * 9}")
    for r in sorted(rows, key=lambda x: x.get(cols[0], 0) if cols else 0, reverse=True):
        vals = " ".join(f"{r.get(c, '')!s:>8}" for c in cols)
        print(f"  {r.get('name', ''):<40} {vals}")


def run_ensemble_backtest(
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    ensemble_members: list[tuple[str, str, str]] | None = None,
    baselines: list[tuple[str, str | None, str, str]] | None = None,
    symbols: int = 500,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> dict:
    if ensemble_members is None:
        ensemble_members = ENSEMBLE_MEMBERS
    if baselines is None:
        baselines = BASELINES

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    print("=" * 70)
    print(f"  ENSEMBLE BACKTEST — {start[:4]}→{end[:4]}")
    print("=" * 70)
    print(
        f"\n  Ensemble members: {len(ensemble_members)} stable low-correlation factors"
    )
    for name, tf, f in ensemble_members:
        print(f"    {name}")
    print()

    panel = build_panel(start, end, symbols=symbols)
    syms = set(panel.index.get_level_values("symbol").unique())
    close = build_close(syms, start, end)
    close = close[[c for c in close.columns if c in syms]]

    print(
        f"  Panel: {panel.shape[0]} rows, {len(syms)} symbols, "
        f"{panel.index.get_level_values('date').nunique()} dates"
    )
    print(f"  Close: {close.shape}")

    print(f"\n{'─' * 70}")
    print("  Computing signals...")
    print(f"{'─' * 70}")

    factor_map = {}
    for name, tf, f in ensemble_members:
        series = compute_expr(tf, f, panel)
        fw = series.unstack(level="symbol")
        factor_map[name] = fw
        n_valid = series.dropna().shape[0]
        print(f"  {name:<40} {n_valid:>7} valid values")

    for name, tf, f, desc in baselines:
        if f in panel.columns:
            series = panel[f]
        else:
            print(f"  {desc:<40} SKIP (not available)")
            continue
        fw = series.unstack(level="symbol")
        factor_map[desc] = fw
        print(f"  {desc:<40} {fw.notna().sum().sum():>7} valid values")

    print(f"\n{'─' * 70}")
    print("  Building ensemble (average rank across members)...")
    print(f"{'─' * 70}")

    rank_sum = None
    n_ensemble = 0
    for name, tf, f in ensemble_members:
        fw = factor_map[name]
        ranks = fw.rank(axis=1, pct=True)
        if rank_sum is None:
            rank_sum = ranks.copy()
        else:
            rank_sum = rank_sum.add(ranks, fill_value=0)
        n_ensemble += 1
        print(f"  + {name}: daily rank normalized")

    ensemble_signal = rank_sum / n_ensemble
    factor_map["ENSEMBLE"] = ensemble_signal
    print(f"  = ENSEMBLE: average rank of {n_ensemble} factors")

    print(f"\n{'─' * 70}")
    print("  Backtesting all factors across 3 years...")
    print(f"{'─' * 70}")

    results = []
    for name, fw in sorted(factor_map.items(), key=lambda x: x[0]):
        idx = fw.index.intersection(close.index)
        cols = [c for c in fw.columns if c in close.columns]
        bt = quantile_bt(fw.loc[idx, cols], close.loc[idx, cols])
        if bt:
            bt["name"] = name
            results.append(bt)
            print(
                f"  {name:<40} Sharpe={bt['sharpe']:<7.3f} 年化={bt['annual_return']:<7.2f}% "
                f"回撤={bt['max_drawdown']:<7.2f}%"
            )

    print(f"\n{'=' * 70}")
    print("  RESULTS — Sorted by Sharpe")
    print(f"{'=' * 70}")
    print_table(
        results, ["sharpe", "annual_return", "max_drawdown", "win_rate", "calmar"]
    )

    # Ensemble vs best individual
    ensemble_res = next((r for r in results if r["name"] == "ENSEMBLE"), {})
    indiv_res = [r for r in results if r["name"] not in ("ENSEMBLE",)]

    comparison = {}
    if indiv_res:
        best_indiv = max(indiv_res, key=lambda r: r.get("sharpe", 0))
        comparison = {
            "ensemble": ensemble_res,
            "best_individual": best_indiv,
            "improvement_sharpe": round(
                ensemble_res.get("sharpe", 0) - best_indiv.get("sharpe", 0), 3
            ),
        }
        print(f"\n  {'─' * 70}")
        print("  ENSEMBLE vs BEST INDIVIDUAL")
        print(f"  {'─' * 70}")
        print(f"  {'':<25} {'Sharpe':<10} {'年化%':<10} {'回撤%':<10}")
        print(
            f"  {'ENSEMBLE':<25} {ensemble_res.get('sharpe', 0):<10.3f} "
            f"{ensemble_res.get('annual_return', 0):<10.2f} {ensemble_res.get('max_drawdown', 0):<10.2f}"
        )
        print(
            f"  {best_indiv['name']:<25} {best_indiv.get('sharpe', 0):<10.3f} "
            f"{best_indiv.get('annual_return', 0):<10.2f} {best_indiv.get('max_drawdown', 0):<10.2f}"
        )

    # Yearly breakdown
    print(f"\n  {'─' * 70}")
    print("  ENSEMBLE — Yearly Breakdown")
    print(f"  {'─' * 70}")

    es = ensemble_signal
    ec = close
    yearly = {}
    for year in [2023, 2024, 2025]:
        y_start = f"{year}-01-01"
        y_end = f"{year}-12-31"
        idx = es.index.intersection(ec.loc[y_start:y_end].index)
        cols = [c for c in es.columns if c in ec.columns]
        if len(idx) < 20 or not cols:
            continue
        bt = quantile_bt(es.loc[idx, cols], ec.loc[idx, cols])
        if bt:
            yearly[str(year)] = bt
            print(
                f"  {year:<5} Sharpe={bt['sharpe']:<7.3f} 年化={bt['annual_return']:<7.2f}% "
                f"回撤={bt['max_drawdown']:<7.2f}% Calmar={bt['calmar']:<7.2f}"
            )

    # Save
    out = output / "ensemble_results.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  Saved → {out}")
    print(f"  Time: {time.time() - t0:.0f}s")

    return {
        "results": results,
        "comparison": comparison,
        "yearly_breakdown": yearly,
        "output_file": str(out),
    }
