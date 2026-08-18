#!/usr/bin/env python3
"""
Phase 4: Best group comparison + ml/v2-style family synthesis.

Selects best factor groups from V3 analysis, evaluates them via IC,
applies ml/v2-style within-family and cross-family synthesis as a
benchmark, then compares all strategies.

References:
- analysis_v2/ml/v2/synthesis/intra_family.py  (PC1 + sign anchor, ridge)
- analysis_v2/ml/v2/synthesis/cross_family.py  (rolling ridge blending)
- analysis_v2/evaluation/statistics/family_map.py
- data_cache/temp/evaluation/discovery_v2_category/category_info.json
- data_cache/temp/evaluation/strategy_evolution_v3/results.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data_cache/temp/evaluation/best_groups_comparison_v4"

# ---------------------------------------------------------------------------
# 1. Category / factor definitions from V3 discovery output
# ---------------------------------------------------------------------------


def load_category_info() -> dict:
    """Load category_info.json — effective dimension per category + selected factors."""
    path = ROOT / "data_cache/temp/evaluation/discovery_v2_category/category_info.json"
    with open(path) as f:
        return json.load(f)


def load_candidate_groups() -> dict[str, list[str]]:
    """Load candidate_groups.json — pre-defined group strategies."""
    path = (
        ROOT / "data_cache/temp/evaluation/discovery_v2_category/candidate_groups.json"
    )
    with open(path) as f:
        return json.load(f)


def get_best_strategies(results_csv: str, top_n: int = 20) -> pd.DataFrame:
    """Extract top strategies by Sharpe from V3 results (excluding Phase 9)."""
    rows = []
    with open(results_csv) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    df = pd.DataFrame(rows)
    # Exclude Phase 9 (multi-fold has aggregation issues)
    df = df[~df["phase"].str.contains("9_multi", na=False)]

    # Filter valid sharpe
    df["sharpe_f"] = pd.to_numeric(df["sharpe"], errors="coerce")
    df = df.dropna(subset=["sharpe_f"])

    top = df.nlargest(top_n, "sharpe_f")
    cols = [
        "name",
        "phase",
        "sharpe_f",
        "cum_ret",
        "win_rate",
        "mean_ic",
        "ic_ir",
        "n_avail",
    ]
    return top[cols]


# ---------------------------------------------------------------------------
# 2. Best groups selection — from V3 analysis
# ---------------------------------------------------------------------------

# Ordered by V3 Phase-1 full-period Sharpe, plus key Phase 6/7/8 standouts
BEST_GROUP_DEFS: dict[str, dict] = {
    "a_price_selected": {
        "label": "Price (equal-weight)",
        "factors": ["price_1y", "price_3m", "price_1m"],
        "category": "price",
    },
    "b_momentum_selected": {
        "label": "Momentum (equal-weight)",
        "factors": ["MOM10", "MOM120", "MOM20"],
        "category": "momentum",
    },
    "c_other_selected": {
        "label": "Other (equal-weight)",
        "factors": ["cr_20", "bull_power"],
        "category": "other",
    },
    "d_trend_selected": {
        "label": "Trend (equal-weight)",
        "factors": ["aroon_down_25", "aroon_up_25", "bias_12"],
        "category": "trend",
    },
    "e_price_momentum_blend": {
        "label": "Price+Momentum (equal-weight)",
        "factors": ["price_1y", "price_3m", "price_1m", "MOM10", "MOM120", "MOM20"],
        "category": "blend",
    },
    "f_price_tech_blend": {
        "label": "Price+Tech (equal-weight)",
        "factors": [
            "price_1y",
            "price_3m",
            "price_1m",
            "talib_ADOSC",
            "talib_VAR_20",
            "talib_HT_DCPHASE",
        ],
        "category": "blend",
    },
}


def resolve_group_factors(
    category_info: dict, candidate_groups: dict
) -> dict[str, list[str]]:
    """Resolve factor lists for each group."""
    resolved = {}
    for gid, gdef in BEST_GROUP_DEFS.items():
        if gdef["factors"] is not None:
            resolved[gid] = gdef["factors"]
        else:
            resolved[gid] = category_info[gdef["category"]]["selected"]
    return resolved


# ---------------------------------------------------------------------------
# 3. Composite signal construction
# ---------------------------------------------------------------------------


def build_composite_panel(
    factor_panel: dict[str, pd.DataFrame],
    factor_names: list[str],
    method: str = "equal_weight",
) -> pd.Series:
    """Build a composite signal from a list of factor panels.

    method="equal_weight": z-score within each date, then average
    method="ic_ir_weight": z-score weighted by per-factor IC_IR
    """
    common_dates = None
    for fn in factor_names:
        if fn in factor_panel:
            fp = factor_panel[fn]
            if common_dates is None:
                common_dates = set(fp.index)
            else:
                common_dates &= set(fp.index)

    if not common_dates:
        return pd.Series(dtype=float)

    sorted_dates = sorted(common_dates)
    factor_vals = {
        fn: factor_panel[fn].loc[sorted_dates]
        for fn in factor_names
        if fn in factor_panel
    }

    date_arrays = {}
    for dt in sorted_dates:
        z_scores = []
        for fn in factor_names:
            if fn not in factor_vals:
                continue
            fv = factor_vals[fn]
            if dt not in fv.index:
                continue
            series = fv.loc[dt].dropna()
            if len(series) < 5:
                continue
            mu = series.mean()
            std = series.std()
            if std < 1e-10:
                continue
            z = (series - mu) / std
            z_scores.append(z)

        if not z_scores:
            continue

        combined = pd.concat(z_scores, axis=1).mean(axis=1)
        date_arrays[dt] = combined

    if not date_arrays:
        return pd.Series(dtype=float)

    return pd.concat(date_arrays).sort_index()


def build_pc1_anchor_panel(
    factor_panel: dict[str, pd.DataFrame],
    factor_names: list[str],
) -> pd.Series:
    """PC1 with sign anchoring — ml/v2-style intra-family synthesis.

    For each date, compute PC1 of factor cross-section, anchor sign
    using previous date's PC1 direction, and detect instability via
    eigenvalue ratio.
    """
    common_dates = None
    for fn in factor_names:
        if fn in factor_panel:
            fp = factor_panel[fn]
            if common_dates is None:
                common_dates = set(fp.index)
            else:
                common_dates &= set(fp.index)

    if not common_dates:
        return pd.Series(dtype=float)

    sorted_dates = sorted(common_dates)
    all_scores: dict = {}

    factor_data = {}
    for fn in factor_names:
        if fn in factor_panel:
            factor_data[fn] = factor_panel[fn].loc[sorted_dates]

    prev_pc1_stocks: list[str] | None = None
    prev_pc1_vals: np.ndarray | None = None

    for dt in sorted_dates:
        sections = []
        stocks_set = None
        for fn, fv in factor_data.items():
            if dt not in fv.index:
                continue
            s = fv.loc[dt].dropna()
            if len(s) < 10:
                continue
            if stocks_set is None:
                stocks_set = set(s.index)
            sections.append(s)

        if not sections or len(sections) < 2:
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
            prev_set = set(prev_pc1_stocks)
            curr_set = set(common_stocks)
            overlap = list(prev_set & curr_set)
            if len(overlap) >= 10:
                prev_idx = [prev_pc1_stocks.index(s) for s in overlap]
                curr_idx = [common_stocks.index(s) for s in overlap]
                cc = np.corrcoef(prev_pc1_vals[prev_idx], pc1_raw[curr_idx])[0, 1]
                if np.isfinite(cc) and cc < 0:
                    pc1_raw = -pc1_raw
                if np.isfinite(cc) and cc < 0.7:
                    stable = False

        weight = 1.0 if stable else 0.3

        if weight < 1.0:
            eq = np.mean(X, axis=1)
            eq = (eq - eq.mean()) / np.clip(eq.std(), 1e-8, None)
            pc1_raw = weight * pc1_raw + (1 - weight) * eq

        for i, stock in enumerate(common_stocks):
            all_scores[(dt, stock)] = pc1_raw[i]

        prev_pc1_stocks = common_stocks
        prev_pc1_vals = pc1_raw

    if not all_scores:
        return build_composite_panel(factor_panel, factor_names)

    idx = pd.MultiIndex.from_tuples(list(all_scores.keys()), names=["date", "symbol"])
    return pd.Series(list(all_scores.values()), index=idx)


# ---------------------------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------------------------


def evaluate_composite(
    name: str,
    label: str,
    composite: pd.Series,
    returns_panel: pd.DataFrame,
    close: pd.DataFrame,
) -> dict:
    """Evaluate a composite signal using FactorEval."""
    if len(composite) < 10:
        return {"name": name, "label": label, "error": "Too few data"}

    eval_ = FactorEval()

    # Pivot to date×symbol panel
    if isinstance(composite.index, pd.MultiIndex):
        panel = composite.to_frame("score").reset_index()
        panel = panel.pivot_table(
            index="date", columns="symbol", values="score", aggfunc="first"
        )
    else:
        return {"name": name, "label": label, "error": "Unsupported index type"}

    common_dates = panel.index.intersection(returns_panel.index)
    common_cols = panel.columns.intersection(returns_panel.columns)
    panel_a = panel.loc[common_dates, common_cols]
    rets_a = returns_panel.loc[common_dates, common_cols]

    if len(panel_a) < 5 or panel_a.shape[1] < 10:
        return {
            "name": name,
            "label": label,
            "error": f"Panel too small: {panel_a.shape}",
        }

    try:
        ic_series = eval_.ic(panel_a, rets_a)
        ic_summary = eval_.ic_summary(ic_series)

        grp = eval_.group_returns(panel_a, rets_a, n_groups=5)
        ls_returns = grp["qh"] - grp["ql"]
        ls_sharpe = (
            float(np.sqrt(252) * ls_returns.mean() / ls_returns.std())
            if ls_returns.std() > 1e-8
            else 0.0
        )

        result = {
            "name": name,
            "label": label,
            "mean_ic": float(ic_summary.get("mean_ic", ic_summary.get("mean", 0))),
            "ic_ir": float(ic_summary.get("ic_ir", ic_summary.get("ir", 0))),
            "ic_t_stat": float(ic_summary.get("t_stat", 0)),
            "ic_p_value": float(ic_summary.get("p_value", 1)),
            "ls_sharpe": float(ls_sharpe),
            "ls_cum_ret": float(ls_returns.sum()),
            "ls_win_rate": float((ls_returns > 0).mean()),
            "n_dates": len(ic_series),
            "n_stocks": panel_a.shape[1],
            "error": None,
        }
    except Exception as e:
        result = {"name": name, "label": label, "error": str(e)}

    return result


def print_comparison(results: list[dict]):
    """Print comparison table."""
    if not results:
        return

    print(f"\n{'=' * 120}")
    print("  BEST GROUPS COMPARISON")
    print(f"{'=' * 120}")
    print(
        f"{'Label':<48} {'Method':<12} {'MeanIC':<10} {'IC_IR':<10} {'LS Sharpe':<12} {'LS CumRet':<14} {'WinRate':<10} {'N'}"
    )
    print(f"{'-' * 120}")

    for r in results:
        if r.get("error"):
            print(
                f"{r['label']:<48} {'ERR':<12} {'':<10} {'':<10} {'':<12} {'':<14} {'':<10} ERROR: {r['error']}"
            )
        else:
            method = (
                "PC1"
                if "PC1" in r["label"]
                else "EQW"
                if "equal" in r["label"]
                else "ICIR"
                if "IC_IR" in r["label"]
                else "BLEND"
            )
            m = (
                method
                if "PC1" in r["label"]
                else (
                    "ICIR"
                    if "IC_IR" in r["label"]
                    else ("EQW" if "blend" not in r["label"] else "BLEND")
                )
            )
            print(
                f"{r['label']:<48} {m:<12} {r['mean_ic']:<10.4f} {r['ic_ir']:<10.2f} {r['ls_sharpe']:<12.2f} {r['ls_cum_ret']:<14.2%} {r['ls_win_rate']:<10.2%} {r['n_dates']}"
            )

    print(f"{'=' * 120}")


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default="2026-06-30")
    parser.add_argument("--output", default=str(OUTPUT_DIR))
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # Load V3 results for reference
    v3_csv = ROOT / "data_cache/temp/evaluation/strategy_evolution_v3/results.csv"
    if v3_csv.exists():
        top_strategies = get_best_strategies(str(v3_csv))
        print("Top strategies from V3:", file=sys.stderr)
        print(top_strategies.to_string(index=False), file=sys.stderr)
    else:
        print(f"V3 results not found at {v3_csv}", file=sys.stderr)

    # Load category info
    category_info = load_category_info()
    candidate_groups = load_candidate_groups()
    print(
        f"\nLoaded {len(category_info)} categories, {len(candidate_groups)} candidate groups",
        file=sys.stderr,
    )

    # Resolve factor groups
    groups = resolve_group_factors(category_info, candidate_groups)

    # Load factor data
    print(f"\nLoading factor panel ({args.start} → {args.end})...", file=sys.stderr)
    cache = FactorCache()
    all_factors = sorted({f for g in groups.values() for f in g})
    print(f"  Need {len(all_factors)} unique factors", file=sys.stderr)

    factor_panel = cache.get_many(
        all_factors, args.start, args.end, return_format="dict"
    )
    print(f"  Loaded {len(factor_panel)} factors", file=sys.stderr)

    # Load market data
    ohlcv = cache.load_market_panel(args.start, args.end)
    close = ohlcv.get("close", pd.DataFrame())
    returns_panel = close.pct_change().dropna(how="all")
    print(f"  Returns panel: {returns_panel.shape}", file=sys.stderr)

    results = []

    # --- Part A: Evaluate V3 equal-weight groups ---
    print(f"\n{'=' * 60}", file=sys.stderr)
    print("Part A: V3-style equal-weight groups", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    for gid in sorted(groups.keys()):
        factors = groups[gid]
        gdef = BEST_GROUP_DEFS[gid]
        label = gdef["label"]

        print(f"  {label} ({len(factors)} factors)...", file=sys.stderr, end=" ")
        composite = build_composite_panel(factor_panel, factors, method="equal_weight")
        r = evaluate_composite(gid, label, composite, returns_panel, close)
        status = (
            f"IC={r.get('mean_ic', 'ERR'):.4f}"
            if "mean_ic" in r
            else f"ERROR: {r.get('error', 'unknown')}"
        )
        print(status, file=sys.stderr)
        results.append(r)

    # --- Part B: ml/v2-style PC1-anchor groups ---
    print(f"\n{'=' * 60}", file=sys.stderr)
    print("Part B: ml/v2-style PC1-anchor groups", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    for gid in sorted(groups.keys()):
        factors = groups[gid]
        gdef = BEST_GROUP_DEFS[gid]
        label = f"{gdef['label']} (PC1)"

        if len(factors) < 2:
            print(f"  Skipping {label}: need >=2 factors", file=sys.stderr)
            continue

        print(f"  {label} ({len(factors)} factors)...", file=sys.stderr, end=" ")
        composite = build_pc1_anchor_panel(factor_panel, factors)
        r = evaluate_composite(f"{gid}_pc1", label, composite, returns_panel, close)
        status = (
            f"IC={r.get('mean_ic', 'ERR'):.4f}"
            if "mean_ic" in r
            else f"ERROR: {r.get('error', 'unknown')}"
        )
        print(status, file=sys.stderr)
        results.append(r)

    # --- Part C: Cross-family IC_IR-weighted alpha ---
    print(f"\n{'=' * 60}", file=sys.stderr)
    print("Part C: Cross-family IC_IR-weighted alpha", file=sys.stderr)
    print(f"{'=' * 60}", file=sys.stderr)

    all_cats = [c for c in category_info if len(category_info[c]["selected"]) >= 1]

    cat_scores = {}
    for cat in all_cats:
        factors = category_info[cat]["selected"]
        if len(factors) >= 2:
            score = build_pc1_anchor_panel(factor_panel, factors)
        else:
            score = build_composite_panel(factor_panel, factors)
        if len(score) > 0:
            cat_scores[cat] = score

    print(f"  Built {len(cat_scores)} category scores", file=sys.stderr)

    if len(cat_scores) >= 2:
        cat_metrics = {}
        for cat, score in cat_scores.items():
            r = evaluate_composite(
                f"cat_{cat}", f"cat_{cat}", score, returns_panel, close
            )
            if "mean_ic" in r:
                cat_metrics[cat] = r

        if cat_metrics:
            ic_ir_weights = {}
            for cat, m in cat_metrics.items():
                w = max(m["ic_ir"], 0)
                ic_ir_weights[cat] = w
            total_w = sum(ic_ir_weights.values())
            if total_w > 0:
                ic_ir_weights = {cat: w / total_w for cat, w in ic_ir_weights.items()}
                print(
                    f"  IC_IR weights: {dict(sorted(ic_ir_weights.items(), key=lambda x: -x[1]))}",
                    file=sys.stderr,
                )

                alpha_parts = []
                for cat, score in cat_scores.items():
                    w = ic_ir_weights.get(cat, 0)
                    if w > 0:
                        alpha_parts.append(w * score)

                if alpha_parts:
                    alpha = sum(alpha_parts)
                    r = evaluate_composite(
                        "ml_v2_alpha",
                        "Cross-cat IC_IR alpha",
                        alpha,
                        returns_panel,
                        close,
                    )
                    if "mean_ic" in r:
                        results.append(r)
                        print(
                            f"  Cross-cat IC_IR alpha: IC={r['mean_ic']:.4f}, LS Sharpe={r['ls_sharpe']:.2f}",
                            file=sys.stderr,
                        )

    # Print comparison
    print_comparison(results)

    # Save results
    out_path = output_path / "results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(results)} results to {out_path}", file=sys.stderr)

    # Report
    report_path = output_path / "report.md"
    with open(report_path, "w") as f:
        f.write("# Best Groups Comparison (v4)\n\n")
        f.write(f"_Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}_\n")
        f.write(f"_Period: {args.start} → {args.end}_\n\n")
        f.write("## Best Groups from V3 Analysis\n\n")
        top = get_best_strategies(str(v3_csv))
        f.write(top.to_string() + "\n\n")
        f.write("## Comparison Results\n\n")
        f.write(
            "| Label | Method | Mean IC | IC_IR | LS Sharpe | LS CumRet | Win Rate |\n"
        )
        f.write(
            "|-------|--------|---------|-------|-----------|-----------|----------|\n"
        )
        for r in results:
            if r.get("error"):
                f.write(f"| {r['label']} | — | — | — | — | — | ERROR: {r['error']} |\n")
            else:
                meth = (
                    "PC1"
                    if "PC1" in r["label"]
                    else ("ICIR" if "IC_IR" in r["label"] else "EQW")
                )
                f.write(
                    f"| {r['label']} | {meth} | {r['mean_ic']:.4f} | {r['ic_ir']:.2f} | {r['ls_sharpe']:.2f} | {r['ls_cum_ret']:.2%} | {r['ls_win_rate']:.2%} |\n"
                )
        f.write(f"\n_Runtime: {time.time() - t0:.1f}s_\n")

    print(f"\nReport: {report_path}", file=sys.stderr)
    print(f"Results: {out_path}", file=sys.stderr)
    print(f"Runtime: {time.time() - t0:.1f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
