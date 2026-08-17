#!/usr/bin/env python3
"""
Phase 3: Robust Strategy Evolution (v3)
Correlation analysis, Adaptive IC-threshold shrinkage, coverage filter,
correlation pruning, IC_IR weighting, multi-fold walk-forward.

Usage:
    uv run --no-sync python3 scripts/research_strategy_evolution_v3.py
    uv run --no-sync python3 scripts/research_strategy_evolution_v3.py --end 2026-06-30
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
CONSOLIDATED = ROOT / "data_cache/factors/consolidated_full/2026"
MKT_DATA = ROOT / "data_cache/market_data/daily/stock_daily"
CATEGORY_DIR = ROOT / "data_cache/temp/evaluation/discovery_v2_category"
OUTPUT = ROOT / "data_cache/temp/evaluation/strategy_evolution_v3"
TOP_K = 300

# ═══════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════


def load_strategy_defs():
    """Load all strategy definitions from category_info.json + candidate_groups.json."""
    with open(CATEGORY_DIR / "category_info.json") as f:
        cat_info = json.load(f)
    with open(CATEGORY_DIR / "candidate_groups.json") as f:
        cand_groups = json.load(f)

    strategies = {}
    for cat, info in cat_info.items():
        strategies[f"{cat}_selected"] = info["selected"]
    all_sel = sum((info["selected"] for info in cat_info.values()), [])
    strategies["all_categories_selected"] = all_sel
    for n in [1, 2, 3]:
        sel = sum((info["selected"][:n] for info in cat_info.values()), [])
        strategies[f"top{n}_per_category"] = sel
    strategies.update(cand_groups)
    return strategies, cat_info


def load_panel(start, end, columns):
    """Load factor panel: {date_str: DataFrame(symbol_index × columns)}.
    Handles per-file schema differences (not all columns exist in all dates).
    """
    start_dt, end_dt = pd.Timestamp(start), pd.Timestamp(end)
    consolidated_root = ROOT / "data_cache/factors/consolidated_full"
    paths = []
    if consolidated_root.exists():
        year_dirs = sorted(consolidated_root.iterdir())
        for yr_dir in year_dirs:
            if not yr_dir.is_dir():
                continue
            try:
                int(yr_dir.name)
            except ValueError:
                continue
            for p in yr_dir.glob("*.parquet"):
                try:
                    dt = pd.Timestamp(p.stem)
                except Exception:
                    continue
                if start_dt <= dt <= end_dt:
                    paths.append(p)
    else:
        paths = [
            p
            for p in CONSOLIDATED.glob("*.parquet")
            if start_dt <= pd.Timestamp(p.stem) <= end_dt
        ]
    paths.sort(key=lambda p: p.stem)
    if not paths:
        return {}

    needed = set(columns)
    panel = {}
    for p in paths:
        dt = p.stem
        try:
            schema = pq.read_schema(p)
        except Exception:
            continue
        file_cols = set(schema.names)
        keep = ["symbol"] + [c for c in columns if c in file_cols]
        if len(keep) <= 1:
            continue
        df = pd.read_parquet(p, columns=keep)
        df["symbol"] = df["symbol"].str.strip().str.lower()
        df = df.set_index("symbol").drop(columns=["date"], errors="ignore")
        df = df[~df.index.duplicated(keep="first")]
        panel[dt] = df
    if panel:
        print(
            f"  Loaded {len(panel)} dates ({paths[0].stem} \u2192 {paths[-1].stem})",
            file=sys.stderr,
        )
    return panel


def load_close(start, end):
    """Load close prices: {date_str: Series}."""
    start_dt, end_dt = pd.Timestamp(start), pd.Timestamp(end)
    close = {}
    for p in sorted(MKT_DATA.glob("date=*")):
        try:
            dt = pd.Timestamp(p.name.replace("date=", ""))
        except ValueError:
            continue
        if dt < start_dt or dt > end_dt:
            continue
        df = pd.read_parquet(p)
        df["symbol"] = df["symbol"].str.strip().str.lower()
        close[p.name.replace("date=", "")] = df.set_index("symbol")["close"]
    return close


def build_rets(close_dict, dates):
    """Forward returns panel (date \u00d7 symbol)."""
    cm = {d: close_dict[d] for d in dates if d in close_dict}
    if not cm:
        return pd.DataFrame()
    cdf = pd.DataFrame(cm).T
    cdf.index = pd.to_datetime(cdf.index).sort_values()
    cdf = cdf.sort_index()
    return cdf.pct_change().shift(-1)


# ═══════════════════════════════════════════
# 2. Strategy Evaluation
# ═══════════════════════════════════════════


def zscore_composite(factor_vals, names):
    """Equal-weight z-score composite from factors."""
    avail = [c for c in names if c in factor_vals.columns]
    if not avail:
        return pd.Series(dtype=float)
    v = factor_vals[avail].dropna(how="all")
    if v.empty:
        return pd.Series(dtype=float)
    z = v.sub(v.mean()).div(v.std() + 1e-10)
    return z.mean(axis=1)


def ls_return(signal, fwd):
    """Long-short spread: long top-K minus short bottom-K."""
    common = signal.index.intersection(fwd.index)
    if len(common) < TOP_K * 2:
        return np.nan
    sig = signal[common].dropna().sort_values()
    fr = fwd[common]
    return float(fr[sig.index[-TOP_K:]].mean() - fr[sig.index[:TOP_K]].mean())


def compute_metrics(returns):
    s = returns.dropna()
    if len(s) < 10:
        return {}
    mu, sigma = float(s.mean()), float(s.std())
    sharpe = mu / (sigma + 1e-10) * np.sqrt(252)
    cum = float((1 + s).prod() - 1)
    dd = float(((1 + s).cumprod() / (1 + s).cumprod().cummax() - 1).min())
    wr = float((s > 0).mean())
    t, p = stats.ttest_1samp(s, 0)
    return {
        "n_dates": len(s),
        "mean_ret": round(mu, 6),
        "std_ret": round(sigma, 6),
        "sharpe": round(sharpe, 4),
        "cum_ret": round(cum, 4),
        "mdd": round(dd, 4),
        "win_rate": round(wr, 4),
        "t_stat": round(float(t), 4),
        "p_value": round(float(p), 6),
    }


def evaluate_strategy(name, factor_names, fp, dates, rets):
    """Evaluate one strategy: IC + long-short backtest."""
    ls_list, ic_list = [], []
    for i in range(len(dates) - 1):
        dt, ndt = dates[i], dates[i + 1]
        if dt not in fp or ndt not in rets.index:
            continue
        fdf = fp[dt]
        avail = [c for c in factor_names if c in fdf.columns]
        if not avail:
            continue
        sig = zscore_composite(fdf, avail)
        if sig.empty:
            continue
        fwd = rets.loc[ndt]
        common = sig.index.intersection(fwd.index)
        if len(common) >= 30:
            ic = sig[common].corr(fwd[common], method="spearman")
            if pd.notna(ic):
                ic_list.append(ic)
        lsv = ls_return(sig, fwd)
        if pd.notna(lsv):
            ls_list.append(lsv)

    n_avail = max(
        (
            len([c for c in factor_names if c in fp[d].columns])
            for d in dates
            if d in fp
        ),
        default=0,
    )

    res = {"name": name, "n_requested": len(factor_names), "n_avail": n_avail}
    if ic_list:
        a = np.array(ic_list)
        res.update(
            mean_ic=round(float(a.mean()), 6),
            ic_std=round(float(a.std()), 6),
            ic_ir=round(float(a.mean() / (a.std() + 1e-10) * np.sqrt(252)), 4),
            ic_pos=round(float((a > 0).mean()), 4),
            ic_n=len(a),
        )
    if ls_list:
        res.update(compute_metrics(pd.Series(ls_list)))
    else:
        res["error"] = "No LS returns"
    return res


def get_daily_ls_returns(factor_names, fp, dates, rets):
    """Get daily long-short return series for a strategy."""
    ls_series = []
    for i in range(len(dates) - 1):
        dt, ndt = dates[i], dates[i + 1]
        if dt not in fp or ndt not in rets.index:
            ls_series.append(np.nan)
            continue
        fdf = fp[dt]
        avail = [c for c in factor_names if c in fdf.columns]
        if not avail:
            ls_series.append(np.nan)
            continue
        sig = zscore_composite(fdf, avail)
        if sig.empty:
            ls_series.append(np.nan)
            continue
        lsv = ls_return(sig, rets.loc[ndt])
        ls_series.append(lsv)
    return pd.Series(ls_series, index=dates[: len(ls_series)])


# ═══════════════════════════════════════════
# 3. Per-factor IC (for adaptive selection)
# ═══════════════════════════════════════════


def compute_per_factor_ic(fp, dates, rets):
    """Compute per-factor IC as DataFrame (dates \u00d7 factors)."""
    records = []
    for i in range(len(dates) - 1):
        dt, ndt = dates[i], dates[i + 1]
        if dt not in fp or ndt not in rets.index:
            continue
        fdf = fp[dt]
        fwd = rets.loc[ndt]
        common = fdf.index.intersection(fwd.index)
        if len(common) < 30:
            continue
        f = fdf.loc[common]
        r = fwd.loc[common]
        for col in f.columns:
            ic = f[col].corr(r, method="spearman")
            if pd.notna(ic):
                records.append({"date": dt, "factor": col, "ic": ic})

    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    return df.pivot(index="date", columns="factor", values="ic")


def build_adaptive_strategies(cat_info, per_factor_ic):
    """Build IC-threshold-based strategies per category."""
    strategies = {}
    for cat, info in cat_info.items():
        factors = info["selected"]
        n_keep = info["n_keep"]

        best = sorted(
            [
                (
                    f,
                    per_factor_ic[f].dropna().mean()
                    if f in per_factor_ic.columns
                    else -999,
                )
                for f in factors
            ],
            key=lambda x: -x[1],
        )

        k = min(n_keep, len(best))
        strategies[f"{cat}_ic_top{n_keep}"] = [f for f, _ in best[:k]]

        pos = [f for f, ic in best if ic > 0 and ic != -999]
        if pos and len(pos) < len(factors):
            strategies[f"{cat}_ic_pos"] = pos

        ics = [ic for _, ic in best if ic != -999]
        if ics:
            med = np.median(ics)
            above = [f for f, ic in best if ic >= med and ic != -999]
            if above and len(above) < len(factors):
                strategies[f"{cat}_ic_above_median"] = above

        total = info.get("total", 0)
        if total > 0:
            strategies[f"{cat}_all"] = factors

    return strategies


# ═══════════════════════════════════════════
# 4. Walk-forward
# ═══════════════════════════════════════════


def walk_forward(fp, rets, dates, cat_info, train_ratio=0.6):
    """Walk-forward: train per-factor IC on first 60% dates, test on last 40%."""
    split = int(len(dates) * train_ratio)
    train_dates, test_dates = dates[:split], dates[split:]
    print(
        f"  Walk-forward: {len(train_dates)} train \u2192 {len(test_dates)} test",
        file=sys.stderr,
    )

    per_factor_ic = compute_per_factor_ic(fp, train_dates, rets)
    print(
        f"  Computed IC for {len(per_factor_ic.columns)} factors on train",
        file=sys.stderr,
    )

    adaptive = build_adaptive_strategies(cat_info, per_factor_ic)
    print(f"  Built {len(adaptive)} adaptive strategies from train IC", file=sys.stderr)

    results = []
    for nm, facs in adaptive.items():
        r = evaluate_strategy(f"WF_{nm}", facs, fp, test_dates, rets)
        r["period"] = "test_adaptive"
        results.append(r)

    for nm, facs in [
        ("all_original_selected", sum((v["selected"] for v in cat_info.values()), []))
    ]:
        r = evaluate_strategy(f"WF_orig_{nm}", facs, fp, test_dates, rets)
        r["period"] = "test_original"
        results.append(r)
    for n in [1, 2, 3]:
        sel = sum((v["selected"][:n] for v in cat_info.values()), [])
        r = evaluate_strategy(f"WF_orig_top{n}", sel, fp, test_dates, rets)
        r["period"] = "test_original"
        results.append(r)

    return results, adaptive


# ═══════════════════════════════════════════
# 5. Blended Strategies
# ═══════════════════════════════════════════


def build_blended_strategies(cat_info):
    """Build blended strategies from best single-category groups."""
    price = ["price_1y", "price_3m", "price_1m"]
    momentum = ["MOM10", "MOM120", "MOM20"]
    tech = ["talib_ADOSC", "talib_VAR_20", "talib_HT_DCPHASE"]

    blends = {
        "blend_price_momentum": price + momentum,
        "blend_price_tech": price + tech,
        "blend_momentum_tech": momentum + tech,
        "blend_all_3": price + momentum + tech,
    }

    all_sel = sum((v["selected"] for v in cat_info.values()), [])
    blends["all_selected_aggregate"] = all_sel

    return blends


# ═══════════════════════════════════════════
# 6. Correlation Analysis
# ═══════════════════════════════════════════


def correlation_analysis(strategy_groups, fp, dates, rets):
    """Compute pairwise return correlation between specified strategies."""
    valid_groups = {}
    for name, facs in strategy_groups.items():
        avail = sum(1 for f in facs if any(f in fp[d].columns for d in dates[:3]))
        if avail >= 1:
            valid_groups[name] = facs

    daily = {}
    for name, facs in valid_groups.items():
        s = get_daily_ls_returns(facs, fp, dates, rets)
        daily[name] = s

    df = pd.DataFrame(daily).dropna(how="all")
    return df.corr(method="spearman")


# ═══════════════════════════════════════════
# 7. Report + Plots
# ═══════════════════════════════════════════


def print_table(results, title):
    print(f"\n{'=' * 90}")
    print(f"  {title}")
    print(f"{'=' * 90}")
    hdr = (
        f"  {'Group':32s} {'N':>3s} {'MeanIC':>9s} {'IC_IR':>8s}"
        f" {'Sharpe':>9s} {'CumRet':>9s} {'MDD':>9s} {'WinRate':>8s} {'N':>5s}"
    )
    print(hdr)
    print(
        f"  {'-' * 32} {'-' * 3} {'-' * 9} {'-' * 8} {'-' * 9} {'-' * 9} {'-' * 9} {'-' * 8} {'-' * 5}"
    )
    for r in sorted(results, key=lambda x: x.get("sharpe", -999), reverse=True):
        nm = r.get("name", "?")[:32]
        n = r.get("n_avail", r.get("n", 0))
        if "error" in r:
            print(f"  {nm:32s} {n:>3d}  ERROR: {r['error']}")
        else:
            ic = f"{r.get('mean_ic', 0):+.4f}"
            ir = f"{r.get('ic_ir', 0):.2f}"
            sh = f"{r.get('sharpe', 0):.2f}"
            cr = f"{r.get('cum_ret', 0):.1%}"
            dd = f"{r.get('mdd', 0):.1%}"
            wr = f"{r.get('win_rate', 0):.0%}"
            nd = r.get("n_dates", 0)
            print(
                f"  {nm:32s} {n:>3d} {ic:>9s} {ir:>8s} {sh:>9s} {cr:>9s} {dd:>9s} {wr:>8s} {nd:>5d}"
            )


def plot_cumulative_returns(strategy_results, strategy_groups, fp, dates, rets):
    """Generate cumulative returns plot for top strategies."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [SKIP] matplotlib not available for plots", file=sys.stderr)
        return

    top = sorted(
        [r for r in strategy_results if "error" not in r],
        key=lambda x: x.get("sharpe", -999),
        reverse=True,
    )[:8]

    fig, ax = plt.subplots(figsize=(14, 7))
    for r in top:
        nm = r["name"]
        if nm not in strategy_groups:
            continue
        facs = strategy_groups[nm]
        ls = get_daily_ls_returns(facs, fp, dates, rets)
        cum = (1 + ls).cumprod()
        sharpe_val = r.get("sharpe")
        if sharpe_val is not None:
            label = f"{nm} (S={sharpe_val:.1f})"
        else:
            label = f"{nm} (S=N/A)"
        ax.plot(range(len(cum)), cum.values, label=label)

    ax.set_title("Cumulative Returns: Top 8 Strategies")
    ax.set_xlabel("Trading Days")
    ax.set_ylabel("Cumulative Return")
    ax.legend(loc="upper left", fontsize=8)
    ax.axhline(1, color="gray", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUTPUT / "cumulative_returns.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {OUTPUT / 'cumulative_returns.png'}", file=sys.stderr)


def plot_correlation_heatmap(corr_df):
    """Generate correlation heatmap."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("  [SKIP] seaborn not available for heatmap", file=sys.stderr)
        return

    if corr_df.empty or corr_df.shape[0] < 2:
        return

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax
    )
    ax.set_title("Daily Return Correlation Between Strategy Groups")
    fig.tight_layout()
    fig.savefig(OUTPUT / "correlation_heatmap.png", dpi=150)
    plt.close(fig)
    print(f"  Saved: {OUTPUT / 'correlation_heatmap.png'}", file=sys.stderr)


def generate_report(
    all_results, wf_adaptive, blended_strats, corr_df, dates, args, t_elapsed
):
    """Write report.md."""
    lines = [
        "# Strategy Evolution Report (Phase 3)",
        "",
        f"_Generated: 2026-07-04 | Data: consolidated_full/2026 ({args.start} \u2192 {args.end})_",
        f"_Trading dates: {len(dates)}_",
        "",
        "## Overview",
        "",
        "This report builds on Phase 1-2 category comparison with:",
        "",
        "1. **Coverage pre-filter (Phase 6)** \u2014 Only factors in >=80% of all dates",
        "2. **Correlation pruning (Phase 7)** \u2014 Within each category, drop IC-corr > 0.9",
        "3. **IC_IR weighting (Phase 8)** \u2014 Weight factors by per-factor IC_IR",
        "4. **Multi-fold walk-forward (Phase 9)** \u2014 3-fold rolling (2mo train \u2192 1mo test)",
        "5. **Correlation analysis** \u2014 Return correlation between strategy groups",
        "6. **Time-series plots** \u2014 Cumulative returns of top strategies",
        "",
    ]

    # Phase 1: Full-period evaluation (top 15 by Sharpe)
    p1 = [r for r in all_results if r.get("phase") == "1_full" and "error" not in r]
    p1.sort(key=lambda x: x.get("sharpe", -999), reverse=True)
    lines += [
        "## Phase 1: Full-Period Evaluation (Top 15)",
        "",
        "| Rank | Group | N | MeanIC | IC_IR | Sharpe | CumRet | MDD | WinRate |",
        "|------|-------|---|--------|-------|--------|--------|-----|---------|",
    ]
    for i, r in enumerate(p1[:15]):
        lines.append(
            f"| {i + 1} | {r['name'][:28]} | {r['n_avail']} "
            f"| {r.get('mean_ic', 0):+.4f} | {r.get('ic_ir', 0):.2f} "
            f"| {r.get('sharpe', 0):.2f} | {r.get('cum_ret', 0):.1%} "
            f"| {r.get('mdd', 0):.1%} | {r.get('win_rate', 0):.0%} |"
        )

    wf = [
        r for r in all_results if r.get("phase") == "2_walkforward" and "error" not in r
    ]
    if wf:
        wf.sort(key=lambda x: x.get("sharpe", -999), reverse=True)
        lines += [
            "",
            "## Phase 2: Walk-forward Validation",
            "",
            "_Train: first 60% of dates | Test: last 40%_",
            "",
            "### Adaptive vs Original on Test Period",
            "",
            "| Rank | Strategy | Period | N | Sharpe | CumRet | WinRate | p-value |",
            "|------|----------|--------|---|--------|--------|---------|---------|",
        ]
        for i, r in enumerate(wf[:20]):
            lines.append(
                f"| {i + 1} | {r['name'][:32]} | {r.get('period', '-')} "
                f"| {r['n_avail']} | {r.get('sharpe', 0):.2f} "
                f"| {r.get('cum_ret', 0):.1%} | {r.get('win_rate', 0):.0%} "
                f"| {r.get('p_value', 1):.4f} |"
            )

    b3 = [r for r in all_results if r.get("phase") == "3_blended" and "error" not in r]
    if b3:
        b3.sort(key=lambda x: x.get("sharpe", -999), reverse=True)
        lines += [
            "",
            "## Phase 3: Blended Strategies",
            "",
            "| Strategy | N | MeanIC | IC_IR | Sharpe | CumRet | WinRate |",
            "|----------|---|--------|-------|--------|--------|---------|",
        ]
        for r in b3:
            lines.append(
                f"| {r['name'][:28]} | {r['n_avail']} "
                f"| {r.get('mean_ic', 0):+.4f} | {r.get('ic_ir', 0):.2f} "
                f"| {r.get('sharpe', 0):.2f} | {r.get('cum_ret', 0):.1%} "
                f"| {r.get('win_rate', 0):.0%} |"
            )

    a4 = [r for r in all_results if r.get("phase") == "4_adaptive" and "error" not in r]
    if a4:
        a4.sort(key=lambda x: x.get("sharpe", -999), reverse=True)
        lines += [
            "",
            "## Phase 4: Adaptive IC-Threshold Strategies (Full Period)",
            "",
            "_Factor selection by per-category IC rank_",
            "",
            "| Strategy | N | MeanIC | IC_IR | Sharpe | CumRet | WinRate |",
            "|----------|---|--------|-------|--------|--------|---------|",
        ]
        for r in a4[:15]:
            lines.append(
                f"| {r['name'][:28]} | {r['n_avail']} "
                f"| {r.get('mean_ic', 0):+.4f} | {r.get('ic_ir', 0):.2f} "
                f"| {r.get('sharpe', 0):.2f} | {r.get('cum_ret', 0):.1%} "
                f"| {r.get('win_rate', 0):.0%} |"
            )

    if not corr_df.empty:
        lines += [
            "",
            "## Phase 5: Strategy Correlation",
            "",
            "_Spearman correlation of daily long-short returns_",
            "",
            "See correlation_heatmap.png for visual.",
            "",
        ]
        vals = []
        for i, c1 in enumerate(corr_df.columns):
            for j, c2 in enumerate(corr_df.columns):
                if i < j:
                    vals.append((c1, c2, corr_df.loc[c1, c2]))
        if vals:
            vals.sort(key=lambda x: -abs(x[2]))
            lines += [
                "| Strategy A | Strategy B | Correlation |",
                "|------------|------------|-------------|",
            ]
            for c1, c2, v in vals[:10]:
                lines.append(f"| {c1[:24]} | {c2[:24]} | {v:+.3f} |")

    # Phase 6-9 sections
    for phase_tag, phase_title in [
        ("6_covfiltered", "Phase 6: Coverage-Filtered Strategies"),
        ("7_pruned", "Phase 7: Correlation-Pruned Strategies"),
        ("8_icir_weighted", "Phase 8: IC_IR-Weighted Strategies"),
        ("9_multi_fold_agg", "Phase 9: Multi-Fold Walk-Forward (Avg)"),
    ]:
        seg = [
            r for r in all_results if r.get("phase") == phase_tag and "error" not in r
        ]
        if not seg:
            continue
        seg.sort(key=lambda x: x.get("sharpe", 0), reverse=True)
        lines += ["", f"## {phase_title}", ""]
        lines += [
            "| Strategy | N | MeanIC | IC_IR | Sharpe | CumRet | WinRate |",
            "|----------|---|--------|-------|--------|--------|---------|",
        ]
        for r in seg[:15]:
            lines.append(
                f"| {r['name'][:28]} | {r.get('n_avail', r.get('n_folds', 0))} "
                f"| {r.get('mean_ic', 0):+.4f} | {r.get('ic_ir', 0):.2f} "
                f"| {r.get('sharpe', 0):.2f} | {r.get('cum_ret', 0):.1%} "
                f"| {r.get('win_rate', 0):.0%} |"
            )

    lines += [
        "",
        "## Visual Outputs",
        "",
        "- cumulative_returns.png \u2014 Cumulative returns of top 8 strategies",
        "- correlation_heatmap.png \u2014 Return correlation heatmap",
        "",
    ]

    lines.append(f"\n_Total runtime: {t_elapsed:.1f}s_")

    report = "\n".join(lines) + "\n"
    (OUTPUT / "report.md").write_text(report)
    print(f"  Saved: {OUTPUT / 'report.md'}", file=sys.stderr)


# ═══════════════════════════════════════════
# 8. Phase 3 Enhancements
# ═══════════════════════════════════════════


def filter_columns_by_coverage(panel_dates, all_factor_names, min_pct=0.8):
    """Filter to factor columns that exist in >= min_pct of all dates."""
    n_dates = len(panel_dates)
    min_have = int(n_dates * min_pct)

    counts = dict.fromkeys(all_factor_names, 0)
    for dt in panel_dates:
        p = CONSOLIDATED / f"{dt}.parquet"
        if not p.exists():
            continue
        try:
            schema = pq.read_schema(p)
            file_cols = set(schema.names)
            for f in all_factor_names:
                if f in file_cols:
                    counts[f] = counts.get(f, 0) + 1
        except Exception:
            continue

    filtered = [f for f in all_factor_names if counts.get(f, 0) >= min_have]
    dropped = [f for f in all_factor_names if counts.get(f, 0) < min_have]

    if dropped:
        print(
            f"  Coverage filter (>={min_pct * 100:.0f}%): dropped {len(dropped)}/{len(all_factor_names)} factors",
            file=sys.stderr,
        )
        for f in sorted(dropped):
            print(f"    {f:30s} ({counts.get(f, 0)}/{n_dates} dates)", file=sys.stderr)

    return filtered, dropped, counts


def prune_columns_by_correlation(cat_info, fp, dates, rets, threshold=0.9):
    """Within each category, drop factors with mean pairwise IC correlation > threshold."""
    per_factor_ic = compute_per_factor_ic(fp, dates, rets)
    if per_factor_ic.empty:
        return cat_info

    updated = {}
    total_before = 0
    total_after = 0

    for cat, info in cat_info.items():
        selected = list(info.get("selected", []))
        total_before += len(selected)
        if len(selected) <= 1:
            updated[cat] = dict(info)
            updated[cat]["selected"] = selected
            total_after += len(selected)
            continue

        valid_names = [
            n
            for n in selected
            if n in per_factor_ic.columns and per_factor_ic[n].notna().sum() > 5
        ]
        if len(valid_names) <= 1:
            updated[cat] = dict(info)
            updated[cat]["selected"] = valid_names or selected
            total_after += len(updated[cat]["selected"])
            continue

        ic_df = per_factor_ic[valid_names]
        corr = ic_df.corr(method="spearman")

        to_drop = set()
        for i in range(len(valid_names)):
            for j in range(i + 1, len(valid_names)):
                if valid_names[i] not in to_drop and valid_names[j] not in to_drop:
                    if corr.iloc[i, j] > threshold:
                        ic_a = per_factor_ic[valid_names[i]].dropna()
                        ic_b = per_factor_ic[valid_names[j]].dropna()
                        ir_a = (
                            ic_a.mean() / (ic_a.std() + 1e-10)
                            if len(ic_a) > 5
                            else -999
                        )
                        ir_b = (
                            ic_b.mean() / (ic_b.std() + 1e-10)
                            if len(ic_b) > 5
                            else -999
                        )
                        if ir_a < ir_b:
                            to_drop.add(valid_names[i])
                        else:
                            to_drop.add(valid_names[j])

        pruned = [n for n in valid_names if n not in to_drop]
        if not pruned:
            irs = {}
            for n in valid_names:
                ic_s = per_factor_ic[n].dropna()
                irs[n] = ic_s.mean() / (ic_s.std() + 1e-10) if len(ic_s) > 0 else -999
            best = max(irs, key=irs.get)
            pruned = [best]

        updated[cat] = dict(info)
        updated[cat]["selected"] = pruned
        total_after += len(pruned)

        if len(pruned) < len(valid_names):
            print(
                f"  Prune {cat}: {len(valid_names)} -> {len(pruned)} (dropped {len(to_drop)})",
                file=sys.stderr,
            )

    print(
        f"  Correlation pruning: {total_before} -> {total_after} factors total",
        file=sys.stderr,
    )
    return updated


def zscore_composite_weighted(factor_vals, names, weights=None):
    """Weighted z-score composite."""
    if weights is None:
        return zscore_composite(factor_vals, names)

    vals = []
    wsum = 0.0
    for name in names:
        w = weights.get(name, 1.0)
        if name in factor_vals.columns:
            col = factor_vals[name]
            mu = col.mean()
            sd = col.std()
            if sd > 1e-10:
                vals.append((col - mu) / sd * w)
                wsum += abs(w)
    if not vals or wsum < 1e-10:
        return pd.Series(0.0, index=factor_vals.index)

    return sum(vals) / wsum


def evaluate_strategy_weighted(name, factor_names, fp, dates, rets, ic_weights=None):
    """Evaluate strategy with weighted z-score. Fixed: iterates over date pairs."""
    all_ls = []
    for i in range(len(dates) - 1):
        dt, ndt = dates[i], dates[i + 1]
        df = fp.get(dt)
        if df is None or df.empty:
            continue
        avail = [c for c in factor_names if c in df.columns]
        if not avail:
            continue

        signal = zscore_composite_weighted(df, avail, ic_weights)
        if ndt not in rets.index:
            continue
        fwd = rets.loc[ndt]
        common = signal.index.intersection(fwd.index)
        if len(common) < 50:
            continue
        ls = ls_return(signal.reindex(common), fwd.reindex(common))
        all_ls.append(ls)

    if not all_ls:
        return {
            "name": name,
            "period": "weighted",
            "n_requested": len(factor_names),
            "n_avail": 0,
            "error": "No LS returns",
        }

    ls_series = pd.Series(all_ls)
    metrics = compute_metrics(ls_series)
    metrics["name"] = name
    metrics["period"] = "weighted"
    metrics["n_requested"] = len(factor_names)
    metrics["n_avail"] = len(factor_names)
    return metrics


def walk_forward_folds(fp, rets, dates, cat_info, n_folds=3):
    """Multi-fold rolling walk-forward validation."""
    from collections import defaultdict

    months = sorted(set(d[:7] for d in dates))
    month_breaks = []
    for m in months:
        md = [d for d in dates if d.startswith(m)]
        if md:
            month_breaks.append((m, md))

    if len(month_breaks) < n_folds + 1:
        print(
            f"  Not enough months for {n_folds} folds (have {len(month_breaks)})",
            file=sys.stderr,
        )
        return [], [], []

    all_results = []

    for i in range(min(n_folds, len(month_breaks) - 2)):
        train1 = month_breaks[i]
        train2 = month_breaks[i + 1]
        test = month_breaks[i + 2]

        train_dates = train1[1] + train2[1]
        test_dates = test[1]

        if len(train_dates) < 20 or len(test_dates) < 5:
            continue

        print(
            f"  Fold {i + 1}: train {train1[0]}+{train2[0]} ({len(train_dates)}d) -> test {test[0]} ({len(test_dates)}d)",
            file=sys.stderr,
        )

        per_factor_ic = compute_per_factor_ic(fp, train_dates, rets)
        adaptive = build_adaptive_strategies(cat_info, per_factor_ic)

        for nm, facs in adaptive.items():
            r = evaluate_strategy(f"f{i + 1}_{nm}", facs, fp, test_dates, rets)
            r["fold"] = i + 1
            r["test_month"] = test[0]
            r["train_months"] = f"{train1[0]}+{train2[0]}"
            r["period"] = f"fold{i + 1}_test"
            all_results.append(r)

        all_sel = sum((v["selected"] for v in cat_info.values()), [])
        r = evaluate_strategy(f"f{i + 1}_orig_all", all_sel, fp, test_dates, rets)
        r["fold"] = i + 1
        r["period"] = f"fold{i + 1}_orig_test"
        all_results.append(r)

        for n in [1, 2, 3]:
            orig = sum((v["selected"][:n] for v in cat_info.values()), [])
            if orig:
                r = evaluate_strategy(
                    f"f{i + 1}_orig_top{n}", orig, fp, test_dates, rets
                )
                r["fold"] = i + 1
                r["period"] = f"fold{i + 1}_orig_test"
                all_results.append(r)

    if not all_results:
        return [], [], all_results

    by_name = defaultdict(list)
    for r in all_results:
        base = r["name"]
        for fi in range(1, 10):
            base = base.replace(f"f{fi}_", "")
        by_name[base].append(r)

    agg_results = []
    for base, results in by_name.items():
        valid = [r for r in results if r.get("sharpe") is not None]
        if not valid:
            continue
        avg_sharpe = float(np.mean([r["sharpe"] for r in valid]))
        avg_win = float(np.mean([r.get("win_rate", 0) for r in valid]))
        agg_results.append(
            {
                "name": f"WF_multi_{base}",
                "n_folds": len(valid),
                "avg_sharpe": round(avg_sharpe, 4),
                "avg_cumret": round(
                    float(np.mean([r.get("cum_ret", 0) for r in valid])), 4
                ),
                "avg_win_rate": round(avg_win, 4),
                "phase": "3_walkforward_agg",
            }
        )

    return agg_results, [], all_results


# ═══════════════════════════════════════════
# 9. Main
# ═══════════════════════════════════════════


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2026-01-01")
    p.add_argument("--end", default="2026-06-30")
    p.add_argument("--top-k", type=int, default=300)
    p.add_argument("--output", default=str(OUTPUT))
    args = p.parse_args()

    global TOP_K
    TOP_K = args.top_k
    OUTPUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    strategies, cat_info = load_strategy_defs()
    print(
        f"Loaded {len(strategies)} strategies from {len(cat_info)} categories",
        file=sys.stderr,
    )

    all_needed = sorted(set(sum(strategies.values(), [])))
    print(f"Need {len(all_needed)} unique factors", file=sys.stderr)

    print(f"Loading factor panel ({args.start} \u2192 {args.end})...", file=sys.stderr)
    fp = load_panel(args.start, args.end, all_needed)
    dates = sorted(fp.keys())
    print(f"Loaded {len(dates)} dates", file=sys.stderr)
    if not dates:
        print("FATAL: no factor data", file=sys.stderr)
        return

    print("Loading close data...", file=sys.stderr)
    close_dict = load_close(args.start, args.end)
    rets = build_rets(close_dict, dates)
    print(f"Returns panel: {rets.shape}", file=sys.stderr)
    if rets.empty:
        print("FATAL: no returns data", file=sys.stderr)
        return

    all_results = []

    # ── Phase 1: Full-period evaluation ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print(
        f"Phase 1: Evaluating {len(strategies)} strategies (full period)",
        file=sys.stderr,
    )
    print(f"{'=' * 80}", file=sys.stderr)
    for nm, facs in strategies.items():
        t1 = time.time()
        r = evaluate_strategy(nm, facs, fp, dates, rets)
        r["phase"] = "1_full"
        all_results.append(r)
        status = "OK" if "error" not in r else f"ERR: {r['error']}"
        print(
            f"  {nm:35s} {status} Sharpe={r.get('sharpe', 'N/A')} ({time.time() - t1:.1f}s)",
            file=sys.stderr,
        )

    # ── Phase 2: Walk-forward ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 2: Walk-forward validation", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    wf_results, wf_adaptive = walk_forward(fp, rets, dates, cat_info)
    for r in wf_results:
        r["phase"] = "2_walkforward"
        all_results.append(r)
        status = "OK" if "error" not in r else "ERR"
        print(
            f"  {r['name']:50s} {status} Sharpe={r.get('sharpe', 'N/A')}",
            file=sys.stderr,
        )

    # ── Phase 3: Blended ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 3: Blended strategies", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    blended = build_blended_strategies(cat_info)
    for nm, facs in blended.items():
        r = evaluate_strategy(nm, facs, fp, dates, rets)
        r["phase"] = "3_blended"
        all_results.append(r)
        print(f"  {nm:35s} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr)

    # ── Phase 4: Adaptive IC-threshold (full period) ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 4: Adaptive IC-threshold (full period)", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    per_factor_ic = compute_per_factor_ic(fp, dates, rets)
    print(f"  Per-factor IC: {len(per_factor_ic.columns)} factors", file=sys.stderr)
    adaptive_full = build_adaptive_strategies(cat_info, per_factor_ic)
    print(f"  Adaptive strategies: {len(adaptive_full)}", file=sys.stderr)
    for nm, facs in adaptive_full.items():
        r = evaluate_strategy(nm, facs, fp, dates, rets)
        r["phase"] = "4_adaptive"
        all_results.append(r)
        print(f"  {nm:40s} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr)

    # ── Phase 5: Correlation analysis ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 5: Correlation analysis", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    core_groups = {
        k: strategies[k]
        for k in strategies
        if k
        in (
            "price_selected",
            "momentum_selected",
            "tech_selected",
            "stat_selected",
            "all_categories_selected",
            "cat_ic_rank",
            "cat_variance",
            "cat_top3",
        )
    }
    core_groups.update(blended)
    corr_df = correlation_analysis(core_groups, fp, dates, rets)
    print(f"  Correlation matrix: {corr_df.shape}", file=sys.stderr)
    if not corr_df.empty:
        for c1 in corr_df.columns:
            for c2 in corr_df.columns:
                if c1 < c2:
                    print(
                        f"    {c1:32s} vs {c2:32s}: {corr_df.loc[c1, c2]:+.3f}",
                        file=sys.stderr,
                    )

    # ═══════════════════════════════════════════════════════════
    # Phase 6: Coverage Filter
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 6: Coverage analysis & filtered strategies", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)

    all_strategy_factors = sorted(set(sum(strategies.values(), [])))
    filtered, _dropped, _coverage_counts = filter_columns_by_coverage(
        dates, all_strategy_factors, min_pct=0.8
    )
    print(
        f"  Surviving coverage filter: {len(filtered)}/{len(all_strategy_factors)} factors",
        file=sys.stderr,
    )

    filtered_strategies = {}
    for nm, facs in strategies.items():
        filtered_facs = [f for f in facs if f in filtered]
        if filtered_facs:
            filtered_strategies[f"{nm}_covfiltered"] = filtered_facs

    print(f"  Filtered strategies: {len(filtered_strategies)}", file=sys.stderr)
    for nm, facs in filtered_strategies.items():
        if len(facs) < 1:
            continue
        r = evaluate_strategy(nm, facs, fp, dates, rets)
        r["phase"] = "6_covfiltered"
        all_results.append(r)
        print(f"  {nm:45s} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr)

    # ═══════════════════════════════════════════════════════════
    # Phase 7: Correlation-Pruned Strategies
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 7: Correlation-pruned strategies (full period)", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)

    pruned_cat_info = prune_columns_by_correlation(
        cat_info, fp, dates, rets, threshold=0.9
    )

    pruned_strategies = {}
    for nm, facs in strategies.items():
        if nm.endswith("_selected") and nm != "all_categories_selected":
            cat_name = nm.replace("_selected", "")
            if cat_name in pruned_cat_info:
                pruned_facs = pruned_cat_info[cat_name].get("selected", [])
                if pruned_facs:
                    pruned_strategies[f"{nm}_pruned"] = pruned_facs

    for nm, facs in pruned_strategies.items():
        if len(facs) < 1:
            continue
        r = evaluate_strategy(nm, facs, fp, dates, rets)
        r["phase"] = "7_pruned"
        all_results.append(r)
        print(
            f"  {nm:45s} N={len(facs)} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr
        )

    pruned_adaptive = build_adaptive_strategies(pruned_cat_info, per_factor_ic)
    for nm, facs in pruned_adaptive.items():
        r = evaluate_strategy(f"{nm}_pruned", facs, fp, dates, rets)
        r["phase"] = "7_pruned"
        all_results.append(r)
        print(
            f"  {nm:45s} N={len(facs)} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr
        )

    # ═══════════════════════════════════════════════════════════
    # Phase 8: IC_IR-Weighted Strategies
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 8: IC_IR-weighted strategies on pruned factors", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)

    ic_weights = {}
    for fac in per_factor_ic.columns:
        ic_series = per_factor_ic[fac].dropna()
        if len(ic_series) > 5:
            ir = ic_series.mean() / (ic_series.std() + 1e-10)
            ic_weights[fac] = max(ir, 0)

    for nm, facs in pruned_strategies.items():
        w = {f: ic_weights.get(f, 1.0) for f in facs}
        r = evaluate_strategy_weighted(
            f"{nm}_icir", facs, fp, dates, rets, ic_weights=w
        )
        r["phase"] = "8_icir_weighted"
        all_results.append(r)
        print(f"  {nm + '_icir':45s} Sharpe={r.get('sharpe', 'N/A')}", file=sys.stderr)

    # ═══════════════════════════════════════════════════════════
    # Phase 9: Multi-Fold Walk-Forward
    # ═══════════════════════════════════════════════════════════
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Phase 9: Multi-fold walk-forward validation", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)

    wf_agg, _, wf_fold_results = walk_forward_folds(
        fp, rets, dates, cat_info, n_folds=3
    )
    for r in wf_fold_results:
        r["phase"] = "9_multi_fold"
        all_results.append(r)
    for r in wf_agg:
        r["phase"] = "9_multi_fold_agg"
        all_results.append(r)
        print(
            f"  {r['name']:50s} folds={r['n_folds']} avg_sharpe={r['avg_sharpe']:.2f}",
            file=sys.stderr,
        )

    wf_agg2, _, wf_fold2 = walk_forward_folds(
        fp, rets, dates, pruned_cat_info, n_folds=3
    )
    for r in wf_fold2:
        r["phase"] = "9_multi_fold_pruned"
        all_results.append(r)
    for r in wf_agg2:
        r["phase"] = "9_multi_fold_pruned_agg"
        all_results.append(r)
        print(
            f"  {r['name']:50s} folds={r['n_folds']} avg_sharpe={r['avg_sharpe']:.2f}",
            file=sys.stderr,
        )

    # ── Plots ──
    print(f"\n{'=' * 80}", file=sys.stderr)
    print("Generating plots...", file=sys.stderr)
    print(f"{'=' * 80}", file=sys.stderr)
    plot_cumulative_returns(all_results, strategies, fp, dates, rets)
    plot_correlation_heatmap(corr_df)

    # ── Save results ──
    pdf = pd.DataFrame(all_results)
    pdf.to_csv(OUTPUT / "results.csv", index=False)
    print(f"\nSaved: {OUTPUT / 'results.csv'} ({len(pdf)} rows)", file=sys.stderr)

    # ── Report ──
    generate_report(
        all_results, wf_adaptive, blended, corr_df, dates, args, time.time() - t0
    )

    # ── Print summary ──
    print("\n" + "=" * 90)
    print("  PHASE 1: FULL PERIOD \u2014 TOP 10")
    print("=" * 90)
    p1_sorted = sorted(
        [r for r in all_results if r.get("phase") == "1_full" and "error" not in r],
        key=lambda x: x.get("sharpe", -999),
        reverse=True,
    )
    for r in p1_sorted[:10]:
        print(
            f"  {r['name'][:32]:32s} N={r['n_avail']:>3d} IC={r.get('mean_ic', 0):+.4f} "
            f"IR={r.get('ic_ir', 0):.2f} Sharpe={r['sharpe']:.2f} "
            f"Cum={r.get('cum_ret', 0):.1%} MDD={r.get('mdd', 0):.1%}"
        )

    wf_ok = [
        r for r in all_results if r.get("phase") == "2_walkforward" and "error" not in r
    ]
    if wf_ok:
        print("\n" + "=" * 90)
        print("  PHASE 2: WALK-FORWARD \u2014 TEST PERIOD TOP 10")
        print("=" * 90)
        wf_sorted = sorted(wf_ok, key=lambda x: x.get("sharpe", -999), reverse=True)
        for r in wf_sorted[:10]:
            sh = r.get("sharpe", 0)
            print(
                f"  {r['name'][:40]:40s} period={r.get('period', '?')} "
                f"Sharpe={sh:.2f} Cum={r.get('cum_ret', 0):.1%} "
                f"WinRate={r.get('win_rate', 0):.0%}"
            )

    print(f"\nTotal time: {time.time() - t0:.1f}s")

    manifest = {
        "command": "research_strategy_evolution_v3.py",
        "args": vars(args),
        "exit_code": 0,
        "run_time_s": round(time.time() - t0, 1),
        "n_dates": len(dates),
        "n_strategies": len(all_results),
        "top5_sharpe": [
            {
                "name": r["name"][:40],
                "sharpe": r.get("sharpe", 0),
                "cum_ret": r.get("cum_ret", 0),
                "win_rate": r.get("win_rate", 0),
            }
            for r in p1_sorted[:5]
        ],
    }
    (OUTPUT / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    print(f"Saved: {OUTPUT / 'manifest.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
