#!/usr/bin/env python3
"""
Phase 5: Best factor group evaluation + ml/v2-style comparison.

Loads only needed columns from per-date parquet files (fast),
evaluates composite signals (equal-weight, IC_IR-weight, PC1),
runs comparison, and prepares for backtesting.

Usage:
    uv run python3 scripts/eval_best_groups_v5.py
    uv run python3 scripts/eval_best_groups_v5.py --start 2024-06-01
    uv run python3 scripts/eval_best_groups_v5.py --end 2026-07-01
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# 0. Configuration
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
FACTOR_DIR = ROOT / "data_cache/factors"
MKT_DIR = ROOT / "data_cache/market_data/daily/stock_daily"
CATEGORY_DIR = ROOT / "data_cache/temp/evaluation/discovery_v2_category"
OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/eval_best_groups_v5"

# ---------------------------------------------------------------------------
# 1. Factor → source file mapping (schema scan, fast)
# ---------------------------------------------------------------------------


def build_factor_source_map() -> dict[str, str]:
    """Build factor_name → source_file_basename mapping.

    Scans one representative date directory to find which parquet file
    each factor column lives in.
    """
    name_to_source: dict[str, str] = {}
    # Use the most recent available date
    year_dirs = sorted(FACTOR_DIR.iterdir())
    for yd in reversed(year_dirs):
        if not yd.is_dir() or not yd.name.isdigit():
            continue
        date_dirs = sorted(yd.iterdir())
        for dd in reversed(date_dirs):
            if not dd.is_dir():
                continue
            for src in sorted(dd.glob("factors_*.parquet")):
                try:
                    schema = pq.read_schema(src)
                    for col in schema.names:
                        if col not in ("date", "symbol") and col not in name_to_source:
                            name_to_source[col] = src.name
                except Exception:
                    continue
            if name_to_source:
                return name_to_source
    return name_to_source


def load_factor_panels(
    names: list[str],
    name_to_source: dict[str, str],
    start: str,
    end: str,
) -> dict[str, pd.DataFrame]:
    """Load specific factor columns as date×symbol panels.

    Efficient: reads only needed columns from relevant per-date parquet files.
    """
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    # Group names by source file
    source_to_names: dict[str, list[str]] = {}
    for name in names:
        source = name_to_source.get(name)
        if source is not None:
            source_to_names.setdefault(source, []).append(name)

    if not source_to_names:
        return {}

    # Load per date
    date_panels: dict[str, dict[str, pd.Series]] = {}
    year_dirs = sorted(FACTOR_DIR.iterdir())

    for yd in year_dirs:
        if not yd.is_dir() or not yd.name.isdigit():
            continue
        year = int(yd.name)
        if year < start_dt.year - 1 or year > end_dt.year + 1:
            continue

        for dd in sorted(yd.iterdir()):
            if not dd.is_dir():
                continue
            try:
                dt = pd.Timestamp(dd.name)
            except Exception:
                continue
            if dt < start_dt or dt > end_dt:
                continue
            ds = dt.strftime("%Y-%m-%d")

            for source, fnames in source_to_names.items():
                fp = dd / source
                if not fp.exists():
                    continue
                try:
                    schema_names = pq.read_schema(fp).names
                    keep = ["symbol"] + [c for c in fnames if c in schema_names]
                    if len(keep) <= 1:
                        continue
                    df = pd.read_parquet(fp, columns=keep)
                    df["symbol"] = df["symbol"].astype(str).str.upper()
                    # Num cols only
                    numeric_cols = [
                        c
                        for c in df.columns
                        if c != "symbol"
                        and df[c].dtype in ("float64", "float32", "int64", "int32")
                    ]
                    for col in numeric_cols:
                        series = df[["symbol", col]].dropna().set_index("symbol")[col]
                        if len(series) > 0:
                            date_panels.setdefault(col, {})[ds] = series
                except Exception:
                    continue

    # Convert to date×symbol DataFrames
    result: dict[str, pd.DataFrame] = {}
    for name, daily_data in date_panels.items():
        if len(daily_data) < 5:
            continue
        panel = pd.DataFrame(daily_data).T
        panel.index = pd.to_datetime(panel.index)
        panel.index.name = "date"
        result[name] = panel

    return result


# ---------------------------------------------------------------------------
# 2. Close / returns panel
# ---------------------------------------------------------------------------


def load_close_panel(start: str, end: str) -> pd.DataFrame:
    """Load close price panel from market_data hive-partitioned parquet."""
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)

    all_close: dict[str, pd.Series] = {}
    for date_dir in sorted(MKT_DIR.glob("date=*")):
        try:
            dt_str = date_dir.name.replace("date=", "")
            dt = pd.Timestamp(dt_str)
        except Exception:
            continue
        if dt < start_dt or dt > end_dt:
            continue

        for fp in sorted(date_dir.glob("data*.parquet")):
            try:
                df = pd.read_parquet(fp, columns=["symbol", "close"])
                df["symbol"] = df["symbol"].astype(str).str.upper()
                series = (
                    df.dropna()
                    .drop_duplicates(subset="symbol")
                    .set_index("symbol")["close"]
                )
                if len(series) > 0:
                    all_close[dt_str] = series
            except Exception:
                continue

    if not all_close:
        return pd.DataFrame()

    panel = pd.DataFrame(all_close).T
    panel.index = pd.to_datetime(panel.index)
    panel.index.name = "date"
    return panel.sort_index().sort_index(axis=1)


def compute_forward_returns(
    close: pd.DataFrame, periods: list[int] | None = None
) -> dict[int, pd.DataFrame]:
    """Compute forward returns from close panel."""
    if periods is None:
        periods = [1, 5, 21]
    returns: dict[int, pd.DataFrame] = {}
    for p in periods:
        ret = close.shift(-p) / close - 1
        ret.columns = close.columns
        returns[p] = ret
    return returns


# ---------------------------------------------------------------------------
# 3. Composite signal construction
# ---------------------------------------------------------------------------


def build_composite(
    factor_panels: dict[str, pd.DataFrame],
    factor_names: list[str],
    method: str = "equal_weight",
    ic_weights: dict[str, float] | None = None,
) -> pd.Series:
    """Build z-score composite from factor panels.

    method="equal_weight": cross-sectional z-score then average.
    method="ic_ir_weight": z-score weighted by IC_IR.
    """
    # Find common dates
    common = None
    for fn in factor_names:
        fp = factor_panels.get(fn)
        if fp is not None and not fp.empty:
            if common is None:
                common = set(fp.index)
            else:
                common &= set(fp.index)

    if not common:
        return pd.Series(dtype=float)

    dates = sorted(common)
    date_series: dict = {}

    for dt in dates:
        vals = []
        weights = []
        for fn in factor_names:
            fp = factor_panels.get(fn)
            if fp is None or dt not in fp.index:
                continue
            s = fp.loc[dt].dropna()
            mu = s.mean()
            std = s.std()
            if std < 1e-10 or len(s) < 10:
                continue
            z = (s - mu) / std
            w = ic_weights.get(fn, 1.0) if ic_weights else 1.0
            vals.append(z * w)
            weights.append(abs(w))

        if not vals or not weights:
            continue

        total = sum(weights)
        if total < 1e-10:
            continue
        combined = sum(v * (w / total) for v, w in zip(vals, weights, strict=False))
        date_series[dt] = combined

    if not date_series:
        return pd.Series(dtype=float)

    return pd.concat(date_series).sort_index()


def build_pc1_anchor(
    factor_panels: dict[str, pd.DataFrame],
    factor_names: list[str],
) -> pd.Series:
    """PC1 with sign anchoring — ml/v2-style intra-family synthesis.

    For each date, compute PC1 of factor cross-section, anchor sign
    using previous date's PC1 direction, detect instability.
    """
    common = None
    for fn in factor_names:
        fp = factor_panels.get(fn)
        if fp is not None and not fp.empty:
            common = set(fp.index) if common is None else (common & set(fp.index))

    if not common:
        return pd.Series(dtype=float)

    dates = sorted(common)
    factor_data = {
        fn: factor_panels[fn].loc[dates] for fn in factor_names if fn in factor_panels
    }

    prev_pc1_stocks: list[str] | None = None
    prev_pc1_vals: np.ndarray | None = None
    all_scores: dict = {}

    for dt in dates:
        sections = []
        stocks_set = None
        for fn, fv in factor_data.items():
            if dt not in fv.index:
                continue
            s = fv.loc[dt].dropna()
            if len(s) < 10:
                continue
            stocks_set = set(s.index) if stocks_set is None else stocks_set
            sections.append(s)

        if len(sections) < 2:
            continue

        common_stocks = sorted(stocks_set)
        if len(common_stocks) < 10:
            continue

        X = np.column_stack(
            [s.reindex(common_stocks).fillna(0).values for s in sections]
        )
        X_c = X - X.mean(axis=0)
        X_s = X_c / np.clip(X_c.std(axis=0), 1e-8, None)

        try:
            U, S_vals, _Vt = np.linalg.svd(X_s, full_matrices=False)
        except np.linalg.LinAlgError:
            continue

        pc1_raw = U[:, 0] * S_vals[0]
        evals = S_vals[: min(3, len(S_vals))] ** 2 / max(len(common_stocks) - 1, 1)
        stable = (
            (len(evals) >= 2 and evals[0] / evals[1] >= 1.5)
            if len(evals) >= 2
            else True
        )

        if prev_pc1_vals is not None and prev_pc1_stocks is not None:
            overlap = list(set(prev_pc1_stocks) & set(common_stocks))
            if len(overlap) >= 10:
                pi = [prev_pc1_stocks.index(s) for s in overlap]
                ci = [common_stocks.index(s) for s in overlap]
                cc = np.corrcoef(prev_pc1_vals[pi], pc1_raw[ci])[0, 1]
                if np.isfinite(cc) and abs(cc) < 0.7:
                    stable = False
                if np.isfinite(cc) and cc < 0:
                    pc1_raw = -pc1_raw

        weight = 1.0 if stable else 0.3
        if weight < 1.0:
            eq = np.mean(X, axis=1)
            eq = (eq - eq.mean()) / np.clip(eq.std(), 1e-8, None)
            pc1_raw = weight * pc1_raw + (1 - weight) * eq

        for i, stock in enumerate(common_stocks):
            all_scores[(dt, stock)] = pc1_raw[i]

        prev_pc1_stocks = common_stocks
        prev_pc1_vals = pc1_raw.copy()

    if not all_scores:
        return pd.Series(dtype=float)

    idx = pd.MultiIndex.from_tuples(list(all_scores.keys()), names=["date", "symbol"])
    return pd.Series(list(all_scores.values()), index=idx)


# ---------------------------------------------------------------------------
# 4. Evaluation (FactorEval)
# ---------------------------------------------------------------------------


def safe_eval(eval_obj, panel_a, rets_a):
    """Safe IC + LS computation."""
    from analysis_v2.evaluation.unified import FactorEval

    eval_obj = eval_obj or FactorEval()

    try:
        ic_series = eval_obj.ic(panel_a, rets_a)
        ic_summary = eval_obj.ic_summary(ic_series)
        grp = eval_obj.group_returns(panel_a, rets_a, n_groups=5)

        qh = grp.get("qh", grp.get("group_5", grp.get("top", pd.Series(dtype=float))))
        ql = grp.get(
            "ql", grp.get("group_1", grp.get("bottom", pd.Series(dtype=float)))
        )

        if (
            isinstance(qh, pd.Series)
            and isinstance(ql, pd.Series)
            and len(qh) > 0
            and len(ql) > 0
        ):
            ls = qh - ql
            ls_sharpe = (
                float(np.sqrt(252) * ls.mean() / ls.std()) if ls.std() > 1e-8 else 0.0
            )
        else:
            ls = pd.Series(dtype=float)
            ls_sharpe = 0.0

        return {
            "mean_ic": float(ic_summary.get("mean_ic", ic_summary.get("mean", 0))),
            "ic_std": float(ic_summary.get("ic_std", ic_summary.get("std", 0))),
            "ic_ir": float(ic_summary.get("ic_ir", ic_summary.get("ir", 0))),
            "ic_t_stat": float(ic_summary.get("t_stat", 0)),
            "ic_p_value": float(ic_summary.get("p_value", 1)),
            "ls_sharpe": ls_sharpe,
            "ls_cum_ret": float(ls.sum()),
            "ls_mean": float(ls.mean()),
            "ls_std": float(ls.std()),
            "ls_win_rate": float((ls > 0).mean()) if len(ls) > 1 else 0.0,
            "n_dates": len(ic_series),
        }
    except Exception as e:
        return {"error": str(e), "n_dates": 0}


def evaluate_signal(
    name: str,
    label: str,
    composite: pd.Series,
    returns_panel: pd.DataFrame,
    method_name: str = "eq",
) -> dict[str, Any]:
    """Evaluate a composite signal."""
    if len(composite) < 10:
        return {
            "name": name,
            "label": label,
            "method": method_name,
            "error": "Too few data",
        }

    from analysis_v2.evaluation.unified import FactorEval

    # Pivot MultiIndex series to date×symbol panel
    if isinstance(composite.index, pd.MultiIndex):
        panel = composite.to_frame("score").reset_index()
        if "date" not in panel.columns:
            panel = panel.rename(columns={panel.columns[0]: "date"})
        panel = panel.pivot_table(
            index="date", columns="symbol", values="score", aggfunc="first"
        )
    else:
        return {
            "name": name,
            "label": label,
            "method": method_name,
            "error": "Unsupported index",
        }

    common_dates = panel.index.intersection(returns_panel.index)
    common_cols = panel.columns.intersection(returns_panel.columns)
    panel_a = panel.loc[common_dates, common_cols]
    rets_a = returns_panel.loc[common_dates, common_cols]

    if len(panel_a) < 5 or panel_a.shape[1] < 10:
        return {
            "name": name,
            "label": label,
            "method": method_name,
            "error": f"Too small: {panel_a.shape}",
        }

    eval_obj = FactorEval()
    result = safe_eval(eval_obj, panel_a, rets_a)
    result["name"] = name
    result["label"] = label
    result["method"] = method_name
    return result


# ---------------------------------------------------------------------------
# 5. Strategy definitions
# ---------------------------------------------------------------------------


def load_strategy_defs(
    category_dir: Path,
) -> tuple[dict[str, list[str]], dict, dict[str, list[str]]]:
    """Load all strategy definitions."""
    with open(category_dir / "category_info.json") as f:
        cat_info = json.load(f)

    cand_path = category_dir / "candidate_groups.json"
    with open(cand_path) as f:
        cand_groups = json.load(f)

    strategies: dict[str, list[str]] = {}
    for cat, info in cat_info.items():
        strategies[f"{cat}_selected"] = info["selected"]

    all_sel = sum((info["selected"] for info in cat_info.values()), [])
    strategies["all_categories_selected"] = all_sel

    for n in [1, 2, 3]:
        sel = sum((info["selected"][:n] for info in cat_info.values()), [])
        strategies[f"top{n}_per_category"] = sel

    strategies.update(cand_groups)
    return strategies, cat_info


# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Phase 5: Best group evaluation + ml/v2 comparison"
    )
    parser.add_argument("--start", default="2024-06-01")
    parser.add_argument("--end", default="2026-07-03")
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    start = args.start
    end = args.end
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # ── Load strategy definitions ──
    strategies, cat_info = load_strategy_defs(CATEGORY_DIR)
    print(f"Loaded {len(strategies)} strategy definitions ({len(cat_info)} categories)")
    print(f"Date range: {start} → {end}")

    # Get all factor names needed
    all_factor_names = sorted(set(fn for fns in strategies.values() for fn in fns))
    print(f"\nTotal unique factors needed: {len(all_factor_names)}")

    # ── Build factor → source mapping ──
    print("\nBuilding factor→source mapping...")
    name_to_source = build_factor_source_map()
    found = sum(1 for n in all_factor_names if n in name_to_source)
    print(f"  Mapped {found}/{len(all_factor_names)} factors to source files")

    # ── Load factor panels ──
    print(f"\nLoading {len(all_factor_names)} factor panels...")
    t1 = time.time()
    factor_panels = load_factor_panels(all_factor_names, name_to_source, start, end)
    t2 = time.time()
    print(f"  Loaded {len(factor_panels)} panels in {t2 - t1:.1f}s")
    for name, p in sorted(factor_panels.items()):
        print(f"    {name}: {p.shape[0]} dates × {p.shape[1]} stocks")

    # ── Load close + returns ──
    print("\nLoading close panel...")
    close = load_close_panel(start, end)
    print(f"  Close: {close.shape[0]} dates × {close.shape[1]} stocks")

    returns_dict = compute_forward_returns(close, periods=[1])
    returns_panel = returns_dict.get(1)
    if returns_panel is not None:
        print(
            f"  Returns (1-day): {returns_panel.shape[0]} dates × {returns_panel.shape[1]} stocks"
        )

    # ── IC evaluation for individual factors ──
    from analysis_v2.evaluation.unified import FactorEval

    print("\n" + "=" * 70)
    print("Individual factor IC evaluation")
    print("=" * 70)

    eval_obj = FactorEval()
    ic_results = []
    for name in sorted(factor_panels.keys()):
        panel = factor_panels[name]
        common_d = panel.index.intersection(returns_panel.index)
        common_c = panel.columns.intersection(returns_panel.columns)
        if len(common_d) < 10 or len(common_c) < 10:
            continue
        result = safe_eval(
            eval_obj,
            panel.loc[common_d, common_c],
            returns_panel.loc[common_d, common_c],
        )
        ic_results.append(
            {
                "factor": name,
                "mean_ic": result.get("mean_ic", 0),
                "ic_ir": result.get("ic_ir", 0),
                "n_dates": result.get("n_dates", 0),
            }
        )

    ic_df = pd.DataFrame(ic_results).sort_values("mean_ic", key=abs, ascending=False)
    print("\nTop 20 by |mean_IC|:")
    for _, row in ic_df.head(20).iterrows():
        print(
            f"  {row['factor']:30s}  IC={row['mean_ic']:+.6f}  IR={row['ic_ir']:+.4f}  n={row['n_dates']}"
        )

    # Save IC weights mapping
    ic_weight_map = {}
    for _, row in ic_df.iterrows():
        if row["factor"] in factor_panels:
            ic_weight_map[row["factor"]] = abs(row["mean_ic"])

    # ── Evaluate strategies ──
    print("\n" + "=" * 70)
    print("Composite strategy evaluation")
    print("=" * 70)

    methods = ["equal_weight", "pc1_anchor"]
    all_eval_results = []

    for sid, factor_names in sorted(strategies.items()):
        # Skip if too few factors have data
        avail = [fn for fn in factor_names if fn in factor_panels]
        if len(avail) < 2:
            print(
                f"  {sid:40s}  → SKIP (only {len(avail)}/{len(factor_names)} available)"
            )
            continue

        label = sid
        for method in methods:
            if method == "equal_weight":
                composite = build_composite(factor_panels, avail, "equal_weight")
            elif method == "ic_ir_weight":
                composite = build_composite(
                    factor_panels, avail, "ic_ir_weight", ic_weights=ic_weight_map
                )
            elif method == "pc1_anchor":
                composite = build_pc1_anchor(factor_panels, avail)
            else:
                continue

            result = evaluate_signal(sid, label, composite, returns_panel, method)
            all_eval_results.append(result)

            if result.get("error"):
                print(f"  {sid:40s}  {method:15s}  ERROR: {result['error']}")
            else:
                print(
                    f"  {sid:40s}  {method:15s}  IC={result.get('mean_ic', 0):+.6f}  "
                    f"IR={result.get('ic_ir', 0):+.4f}  "
                    f"LS_Sharpe={result.get('ls_sharpe', 0):+.2f}  "
                    f"N={result.get('n_dates', 0)}"
                )

    # ── Summary table ──
    print("\n" + "=" * 70)
    print("Summary (ranked by LS Sharpe)")
    print("=" * 70)

    summary_rows = []
    for r in all_eval_results:
        if r.get("error"):
            continue
        summary_rows.append(
            {
                "strategy": r["name"],
                "method": r["method"],
                "mean_ic": r.get("mean_ic", 0),
                "ic_ir": r.get("ic_ir", 0),
                "ls_sharpe": r.get("ls_sharpe", 0),
                "ls_mean": r.get("ls_mean", 0),
                "ls_std": r.get("ls_std", 0),
                "ls_win_rate": r.get("ls_win_rate", 0),
                "n_dates": r.get("n_dates", 0),
            }
        )

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values("ls_sharpe", ascending=False)
        print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

        # Save
        summary.to_csv(output_dir / "results.csv", index=False)
        print(f"\nResults saved to {output_dir}/results.csv")

        # Top strategies for backtest
        top = summary.nlargest(10, "ls_sharpe")
        print("\nTop 10 strategies (for backtesting):")
        for _, row in top.iterrows():
            print(
                f"  {row['strategy']:40s}  {row['method']:15s}  "
                f"IC={row['mean_ic']:+.4f}  IR={row['ic_ir']:+.4f}  "
                f"LS_Sharpe={row['ls_sharpe']:+.2f}  N={row['n_dates']}"
            )

    t_total = time.time() - t0
    print(f"\nTotal time: {t_total:.1f}s")


if __name__ == "__main__":
    main()
