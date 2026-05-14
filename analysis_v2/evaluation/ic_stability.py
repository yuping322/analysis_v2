"""Long-term IC stability analysis — 3 years, 14 core factors × 7 transforms.

Finds the most STABLE factor transformations by analyzing rolling IC_IR.
Builds a low-correlation ensemble from the stable candidates.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.mining.factor_panel import build_factor_panel as bfp

logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "ic_analysis")

CORE_FACTORS = [
    "pe_ratio",
    "pb_ratio",
    "ps_ratio",
    "pcf_ratio",
    "market_cap",
    "circulating_market_cap",
    "natural_log_of_market_cap",
    "cube_of_size",
    "ema_5",
    "ema_12",
    "ema_26",
    "macd_dif",
    "macd_dea",
    "macd_hist",
]

TRANSFORMS: list[tuple[str | None, str]] = [
    (None, "raw"),
    ("abs", "abs"),
    ("log", "log"),
    ("sqrt", "sqrt"),
    ("rank", "rank"),
    ("zscore", "zscore"),
]


def load_panel(start: str, end: str, symbols: int = 800) -> pd.DataFrame:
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


def compute_transform(expr: str, panel: pd.DataFrame) -> pd.Series:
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


def compute_daily_ic(factor_vals: pd.Series, returns: pd.Series) -> pd.Series:
    from scipy.stats import spearmanr

    df = pd.DataFrame({"f": factor_vals, "r": returns}).dropna()
    by_date = df.groupby(level="date")
    ics = {}
    for date, grp in by_date:
        if len(grp) < 30:
            continue
        fv = grp["f"].values
        rv = grp["r"].values
        if np.all(fv == fv[0]) or np.all(rv == rv[0]):
            continue
        try:
            ic, _ = spearmanr(fv, rv)
            ics[date] = ic if not np.isnan(ic) else None
        except Exception:
            continue
    s = pd.Series(ics).dropna().sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def rolling_ic_ir(ic_series: pd.Series, window: int = 60) -> pd.Series:
    rm = ic_series.rolling(window, min_periods=window // 2).mean()
    rs = ic_series.rolling(window, min_periods=window // 2).std().clip(lower=1e-10)
    return rm / rs * np.sqrt(window)


def run_ic_stability_analysis(
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    symbols: int = 800,
    core_factors: list[str] | None = None,
    transforms: list[tuple[str | None, str]] | None = None,
    output_dir: str = DEFAULT_OUTPUT_DIR,
) -> dict:
    """多年滚动IC_IR稳定性分析，返回结果 JSON 可序列化 dict"""
    t0 = time.time()

    if core_factors is None:
        core_factors = CORE_FACTORS
    if transforms is None:
        transforms = TRANSFORMS

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("  IC STABILITY ANALYSIS — 3 years, 14 core factors x 6 transforms")
    print("=" * 70)
    print(f"\n  Period: {start} -> {end}")
    print(
        f"  Factors: {len(core_factors)} core x {len(transforms)} transforms = {len(core_factors) * len(transforms)} candidates"
    )
    print()

    panel = load_panel(start, end, symbols=symbols)
    print(f"  Panel: {panel.shape[0]} rows x {panel.shape[1]} cols")
    print(f"  Symbols: {panel.index.get_level_values('symbol').nunique()}")
    print(f"  Dates:   {panel.index.get_level_values('date').nunique()}")
    print(f"  Returns non-null: {panel['returns'].notna().sum()} / {len(panel)}")

    print(f"\n{'─' * 70}")
    print("  Computing IC series for each factor transform...")
    print(f"{'─' * 70}")

    results = []

    for i, factor in enumerate(core_factors):
        if factor not in panel.columns:
            continue
        raw_series = panel[factor]

        for transform_fn, transform_name in transforms:
            name = f"{transform_name}({factor})" if transform_name != "raw" else factor

            t1 = time.time()

            if transform_name == "raw":
                transformed = raw_series
            elif transform_name == "sq":
                transformed = raw_series**2
            else:
                expr = f"{transform_fn}({factor})"
                transformed = compute_transform(expr, panel)

            ic_series = compute_daily_ic(transformed, panel["returns"])
            elapsed = time.time() - t1

            if len(ic_series) < 20:
                continue

            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std())
            ic_ir_global = float(ic_mean / (ic_std + 1e-10) * np.sqrt(len(ic_series)))

            roll_icir = rolling_ic_ir(ic_series, window=60).dropna()
            roll_mean_icir = float(roll_icir.mean())
            roll_std_icir = float(roll_icir.std())
            roll_min_icir = float(roll_icir.min())
            roll_max_icir = float(roll_icir.max())

            pos_pct = float((roll_icir > 0).mean()) * 100

            autocorr = ic_series.autocorr()
            half_life = (
                -np.log(2) / np.log(max(abs(autocorr), 0.01))
                if abs(autocorr) > 0.01
                else 999
            )

            results.append(
                {
                    "name": name,
                    "factor": factor,
                    "transform": transform_name,
                    "ic_mean": round(ic_mean, 5),
                    "ic_std": round(ic_std, 5),
                    "ic_ir": round(ic_ir_global, 3),
                    "roll_icir_mean": round(roll_mean_icir, 3),
                    "roll_icir_std": round(roll_std_icir, 3),
                    "roll_icir_min": round(roll_min_icir, 3),
                    "roll_icir_max": round(roll_max_icir, 3),
                    "pos_pct": round(pos_pct, 1),
                    "autocorr": round(autocorr, 3),
                    "half_life_days": round(half_life, 1),
                    "n_dates": len(ic_series),
                }
            )

            if (len(results)) % 10 == 0:
                print(
                    f"  Computed {len(results)}/{len(core_factors) * len(transforms)}..."
                )

    df = pd.DataFrame(results)
    print(f"\n  Completed: {len(df)} valid candidates")

    print(f"\n{'─' * 70}")
    print("  TOP 20 — Ranked by Stability (IC_IR x sign_consistency)")
    print(f"{'─' * 70}")
    print(
        f"  {'Rank':<5} {'Name':<30} {'IC_mean':<8} {'Roll_ICIR':<10} {'Roll_std':<9} {'Pos%':<6} {'AutoCorr':<9} {'HL(d)':<7}"
    )
    print(
        f"  {'─' * 5} {'─' * 30} {'─' * 8} {'─' * 10} {'─' * 9} {'─' * 6} {'─' * 9} {'─' * 7}"
    )

    df["stability_score"] = df.apply(
        lambda r: abs(r["roll_icir_mean"])
        * (r["pos_pct"] / 100)
        / max(r["roll_icir_std"], 0.01),
        axis=1,
    )
    df = df.sort_values("stability_score", ascending=False).reset_index(drop=True)

    for i, r in df.head(20).iterrows():
        print(
            f"  {i + 1:<5} {r['name']:<30} {r['ic_mean']:<8.5f} {r['roll_icir_mean']:<10.3f} "
            f"{r['roll_icir_std']:<9.3f} {r['pos_pct']:<6.1f} {r['autocorr']:<9.3f} {r['half_life_days']:<7.0f}"
        )

    print(f"\n{'─' * 70}")
    print("  ENSEMBLE CONSTRUCTION — Low-correlation stable factors")
    print(f"{'─' * 70}")

    top_n = 20
    top_candidates = df.head(top_n)
    print(f"\n  Computing IC correlations for top {top_n} candidates...")

    ic_map: dict[str, pd.Series] = {}
    for _, row in top_candidates.iterrows():
        factor, transform = row["factor"], row["transform"]
        if factor not in panel.columns:
            continue
        raw = panel[factor]
        if transform == "raw":
            tv = raw
        else:
            tv = compute_transform(f"{transform}({factor})", panel)
        ic_map[row["name"]] = compute_daily_ic(tv, panel["returns"])

    ic_df = pd.DataFrame(ic_map)
    corr = ic_df.corr(method="spearman")

    selected = []
    remaining = list(top_candidates["name"])
    ranked = top_candidates.sort_values("stability_score", ascending=False)[
        "name"
    ].tolist()

    for cand in ranked:
        if cand not in remaining:
            continue
        selected.append(cand)
        remaining.remove(cand)
        if cand in corr.columns:
            high_corr = corr[cand][corr[cand].abs() > 0.5].index.tolist()
            for hc in high_corr:
                if hc in remaining:
                    remaining.remove(hc)

    print(f"\n  Selected {len(selected)} ensemble members:")
    print(f"  {'Name':<35} {'Stability':<10} {'Roll_ICIR':<10} {'IC_mean':<10}")
    print(f"  {'─' * 35} {'─' * 10} {'─' * 10} {'─' * 10}")
    for name in selected:
        r = df[df["name"] == name].iloc[0]
        print(
            f"  {name:<35} {r['stability_score']:<10.2f} {r['roll_icir_mean']:<10.3f} {r['ic_mean']:<10.5f}"
        )

    if len(selected) >= 2:
        ec = ic_df[selected].corr(method="spearman")
        avg_corr = (
            (ec.sum().sum() - len(ec)) / (len(ec) * (len(ec) - 1)) if len(ec) > 1 else 0
        )
        print(f"\n  Avg pairwise IC correlation within ensemble: {avg_corr:.3f}")
    else:
        avg_corr = 0.0

    df.to_csv(out / "ic_stability_full.csv", index=False)
    with open(out / "ensemble.json", "w") as f:
        json.dump(
            {"selected": selected, "avg_corr": avg_corr if len(selected) >= 2 else 0},
            f,
            indent=2,
        )

    total = time.time() - t0
    print(f"\n  Saved to {out}/")
    print(f"  Total: {total:.0f}s ({total / 60:.1f} min)")

    return {
        "status": "ok",
        "n_candidates": len(df),
        "n_ensemble": len(selected),
        "avg_ensemble_corr": round(avg_corr, 4),
        "output_dir": str(out.resolve()),
        "elapsed_seconds": round(total, 1),
    }


# ═══ Lightweight stability audit (merged from factor_compute/validation/stability_audit) ═══


def run_stability_audit() -> str:
    """Check IC stability of sample factors across multiple time windows.

    Reads cached factor data, computes IC per window, reports stability stats.
    """
    from analysis_v2.core.cache import FactorStore
    from analysis_v2.core.config import FACTOR_CACHE_DIR
    from analysis_v2.factors import FactorRegistry

    report_lines = ["=" * 60, "Factor Stability Audit", "=" * 60, ""]
    store = FactorStore(FACTOR_CACHE_DIR)

    all_dates = sorted(store.list_dates())

    if len(all_dates) < 60:
        report_lines.append(
            f"  Insufficient cache data: {len(all_dates)} dates (need >= 60)"
        )
        report_lines.append(
            "  Run 'factor compute run' or 'factor compute pool' to populate cache first."
        )
        return "\n".join(report_lines)

    report_lines.append(
        f"  Cache dates: {len(all_dates)}, range {all_dates[0]} ~ {all_dates[-1]}"
    )

    all_factors = FactorRegistry.list_factors()
    computable = [
        f
        for f in all_factors
        if (
            hasattr(FactorRegistry.get(f), "dependencies")
            and FactorRegistry.get(f).dependencies
        )
        or (
            hasattr(FactorRegistry.get(f), "expression")
            and FactorRegistry.get(f).expression
        )
    ]
    if not computable:
        report_lines.append("  No computable factors found.")
        return "\n".join(report_lines)

    sample = random.sample(computable, min(30, len(computable)))

    n = len(all_dates)
    windows = [
        ("early", all_dates[: n // 3]),
        ("middle", all_dates[n // 3 : 2 * n // 3]),
        ("late", all_dates[2 * n // 3 :]),
    ]

    report_lines.append("")
    report_lines.append(
        f"  Sampling {len(sample)} factors across {len(windows)} windows"
    )
    report_lines.append("")

    stable_count = 0
    unstable_count = 0

    for fname in sample:
        ic_by_window = {}
        for wname, wdates in windows:
            ics = []
            for date_str in wdates:
                try:
                    df = store.read(date_str, category="factors")
                    if df is not None and not df.empty and fname in df.columns:
                        vals = df[fname].dropna()
                        if len(vals) > 10 and "returns" in df.columns:
                            rets = df["returns"].dropna()
                            common = vals.index.intersection(rets.index)
                            if len(common) > 10:
                                ic = (
                                    vals.loc[common]
                                    .rank()
                                    .corr(rets.loc[common].rank())
                                )
                                ics.append(ic)
                except Exception:
                    continue

            if ics:
                ic_by_window[wname] = {
                    "mean": float(np.mean(ics)),
                    "std": float(np.std(ics)),
                    "n": len(ics),
                }

        if not ic_by_window:
            continue

        ic_means = [v["mean"] for v in ic_by_window.values()]
        stability = 1.0 - (np.std(ic_means) / (np.mean(np.abs(ic_means)) + 1e-10))

        if stability > 0.5:
            stable_count += 1
        else:
            unstable_count += 1

        report_lines.append(
            f"  {fname:<30s} "
            + " | ".join(
                f"{wn}: IC={ic_by_window[wn]['mean']:+.3f}"
                for wn in sorted(ic_by_window)
            )
            + f"  stability={stability:.3f}"
        )

    report_lines.append("")
    report_lines.append(
        f"  Stable (>0.5): {stable_count}  Unstable (<=0.5): {unstable_count}"
    )
    report_lines.append(
        "  Status: STABLE" if unstable_count <= stable_count else "  Status: VOLATILE"
    )

    return "\n".join(report_lines)
