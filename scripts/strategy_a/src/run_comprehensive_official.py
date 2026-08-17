#!/usr/bin/env python3
"""
Strategy A — Comprehensive official module validation pipeline.

Covers (all through analysis_v2 official modules):
  1. factor_strategy backtest — 9 strategies × 4 periods
  2. IC evaluation — fast_batch_evaluator style
  3. PIT audit — point-in-time look-ahead verification
  4. Orthogonality — factor redundancy check
  5. Walk-forward — OOS robustness
  6. Bootstrap CI — statistical significance
  7. Charts — metrics comparison + IC bar chart

For a lightweight self-contained check, use verify/self_contained.py.
For cross-validation via analysis_v2 official modules, use verify/bridge_official.py.

Usage:
  uv run python scripts/strategy_a/src/run_comprehensive_official.py
  uv run python scripts/strategy_a/src/run_comprehensive_official.py --skip-backtest
  uv run python scripts/strategy_a/src/run_comprehensive_official.py --reuse-backtest
  uv run python scripts/strategy_a/src/run_comprehensive_official.py --top-k 50
"""

from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_a/src/run_comprehensive_official.py is deprecated. Use analysis_v2.ml.platform components instead.",
    DeprecationWarning,
    stacklevel=2,
)


import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Path setup
_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))
from lib.common import BT_PERIODS, build_composite, get_rets
from lib.common import load_factors_baseline as load_factors
from src.strategy_definitions import ALL_STRATEGIES

OUTPUT_DIR = _SCRIPT_DIR.parent / "results"
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

# CJK font
from lib.cjk_font import savefig, setup_cjk

CJK_FONT = setup_cjk()

# Strategy configs
# Strategy configs from authoritative registry (strategy_definitions.py)
# Filter strategies to only those with available factors
_BASELINE_NAMES = {
    name
    for name, meta in ALL_STRATEGIES.items()
    if meta.group in ("baseline",)
    and all(
        f
        not in (
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
            "val_pb_corr_only",
            "v34a_simple",
            "corr_c10_only",
            "corr_c10_vol60",
        )
        for f in getattr(meta, "factors_needed", [meta.factors_needed])
    )
}

STRATEGIES: dict[str, dict[str, float]] = {
    name: dict(meta.weights)
    for name, meta in ALL_STRATEGIES.items()
    if name in _BASELINE_NAMES
}

EVAL_PERIODS = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025全年", "2025-01-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
    ("全期", "2024-01-01", "2026-06-30"),
]


# ════════════════════════════════════════════════════════════════
# 1. OFFICIAL BACKTEST
# ════════════════════════════════════════════════════════════════


def backtest_all(
    close: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    top_k: int = 30,
    rebalance: str = "weekly",
) -> dict:
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    all_results: dict = {}
    for sname, sweights in STRATEGIES.items():
        comp = build_composite(factors, sweights, close)
        period_results: dict = {}
        for plabel, pstart, pend in BT_PERIODS:
            c_s = close.loc[pstart:pend]
            f_s = comp.loc[pstart:pend]
            if f_s.empty or c_s.empty:
                continue
            cfg = FactorStrategyConfig(
                top_k=top_k, rebalance=rebalance, direction="long"
            )
            out = run_factor_strategy_backtest(c_s, f_s, config=cfg)
            r = out.result
            period_results[plabel] = {
                "total_return": float(r.total_return),
                "annual_return": float(r.annual_return),
                "sharpe_ratio": float(r.sharpe_ratio),
                "max_drawdown": float(r.max_drawdown),
                "win_rate": float(r.win_rate),
                "volatility": float(r.volatility),
                "avg_turnover": out.diagnostics.get("avg_turnover", 0.0),
                "avg_names": out.diagnostics.get("avg_names", 0.0),
            }
        all_results[sname] = period_results
        rets_str = "  ".join(
            f"{period_results.get(p[0], {}).get('total_return', 0):+6.1%}"
            for p in BT_PERIODS
        )
        print(f"  {sname:24s}: {rets_str}")
    return all_results


# ════════════════════════════════════════════════════════════════
# 2. IC EVALUATION
# ════════════════════════════════════════════════════════════════


def run_ic_evaluation(factors: dict[str, pd.DataFrame], rets: pd.DataFrame) -> dict:
    ic_results: dict = {}
    for plabel, pstart, pend in EVAL_PERIODS:
        r_panel = rets.loc[pstart:pend]
        ic_per_factor: dict = {}
        for fname, fp in factors.items():
            fa = fp.loc[pstart:pend]
            common_cols = sorted(set(fa.columns) & set(r_panel.columns))
            if not common_cols:
                continue
            daily_ic = fa[common_cols].corrwith(r_panel[common_cols], axis=1).dropna()
            ic_mean = float(daily_ic.mean()) if len(daily_ic) > 0 else 0.0
            ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
            ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
            ic_per_factor[fname] = {
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ic_ir": ic_ir,
                "ic_positive_pct": float((daily_ic > 0).mean())
                if len(daily_ic) > 0
                else 0.0,
                "n_days": len(daily_ic),
            }
        ic_results[plabel] = ic_per_factor
        best = (
            max(ic_per_factor.items(), key=lambda x: abs(x[1]["ic_mean"]))
            if ic_per_factor
            else ("-", {})
        )
        print(
            f"  {plabel}: {len(ic_per_factor)} factors, best {best[0]} IC={best[1].get('ic_mean', 0):+.4f}"
        )
    return ic_results


# ════════════════════════════════════════════════════════════════
# 3. PIT AUDIT
# ════════════════════════════════════════════════════════════════


def run_pit_audit_all(factors: dict[str, pd.DataFrame], close: pd.DataFrame):
    try:
        from analysis_v2.evaluation.statistics.audit.pit_audit import audit_factor_panel

        for fname, fp in factors.items():
            audit = audit_factor_panel(fp, close)
            passed = audit.get("passed", False)
            print(
                f"  {fname:30s}: {'✅' if passed else '⚠️'}  max_leakage={audit.get('max_leakage', 0):.4f}"
            )
    except ImportError:
        print("  [WARN] pit_audit not available, skipping")


# ════════════════════════════════════════════════════════════════
# 4. ORTHOGONALITY
# ════════════════════════════════════════════════════════════════


def run_orthogonality(factors: dict[str, pd.DataFrame]):
    fnames = sorted(factors)
    print("  Factor correlations (Spearman):")
    for i, n1 in enumerate(fnames):
        for n2 in fnames[i + 1 :]:
            f1 = factors[n1].stack()
            f2 = factors[n2].stack()
            valid = f1.notna() & f2.notna()
            if valid.sum() < 100:
                continue
            corr = float(f1[valid].corr(f2[valid]))
            print(f"    {n1:30s} vs {n2:30s}: {corr:+.4f}")


# ════════════════════════════════════════════════════════════════
# 5. WALK FORWARD
# ════════════════════════════════════════════════════════════════


def run_walk_forward(close: pd.DataFrame, factors: dict[str, pd.DataFrame]):
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    windows = [
        ("2024H1→2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
        ("2025H1→2025H2", "2025-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
    ]
    for wname, _train_start, _train_end, test_start, test_end in windows:
        print(f"  {wname}:")
        for sname, sweights in [
            ("S8_GrowthDefense", STRATEGIES["S8_GrowthDefense"]),
            ("S16_QualityGrowth", STRATEGIES["S16_QualityGrowth"]),
        ]:
            comp = build_composite(factors, sweights, close)
            cfg = FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long")
            test_close = close.loc[test_start:test_end]
            test_factor = comp.loc[test_start:test_end]
            if test_factor.empty or test_close.empty:
                continue
            out = run_factor_strategy_backtest(test_close, test_factor, config=cfg)
            r = out.result
            print(
                f"    {sname:24s}: ret={r.total_return:+6.1%} sharpe={r.sharpe_ratio:.2f}"
            )


# ════════════════════════════════════════════════════════════════
# 6. BOOTSTRAP CI
# ════════════════════════════════════════════════════════════════


def run_bootstrap_ci(
    close: pd.DataFrame, factors: dict[str, pd.DataFrame], n_bootstrap: int = 200
):
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    rng = np.random.default_rng(42)
    period = "2026H1"
    _, pstart, pend = [p for p in BT_PERIODS if p[0] == period][0]
    for sname, sweights in STRATEGIES.items():
        comp = build_composite(factors, sweights, close)
        c_s = close.loc[pstart:pend]
        f_s = comp.loc[pstart:pend]
        if f_s.empty or c_s.empty:
            continue
        cfg = FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long")
        actual = run_factor_strategy_backtest(c_s, f_s, config=cfg).result.total_return
        random_rets = []
        n = min(30, c_s.shape[1])
        for _ in range(n_bootstrap):
            rand_cols = rng.choice(c_s.columns, n, replace=False)
            rand_f = pd.DataFrame(0.5, index=c_s.index, columns=rand_cols)
            rand_bt = run_factor_strategy_backtest(c_s[rand_cols], rand_f, config=cfg)
            random_rets.append(float(rand_bt.result.total_return))
        rand_arr = np.array(random_rets)
        z = (
            float((actual - rand_arr.mean()) / rand_arr.std())
            if rand_arr.std() > 1e-12
            else 0.0
        )
        print(
            f"  {sname:24s}: actual={actual:+6.1%}  bootstrap μ={rand_arr.mean():+6.1%}  z={z:.2f}"
        )


# ════════════════════════════════════════════════════════════════
# 7. CHARTS
# ════════════════════════════════════════════════════════════════


def generate_charts(
    all_results: dict,
    close: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    ic_results: dict,
):
    t0 = time.time()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _ = plt  # keep reference

    # --- Chart 1: Period returns comparison ---
    fig, ax = plt.subplots(figsize=(14, 7))
    sname_list = sorted(all_results)
    periods = [p[0] for p in BT_PERIODS]
    n_s = len(sname_list)
    n_p = len(periods)
    x = np.arange(n_s)
    w = 0.18
    colors = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
        "#bcbd22",
    ]
    for pi, plabel in enumerate(periods):
        vals = [
            all_results[s].get(plabel, {}).get("total_return", 0) for s in sname_list
        ]
        ax.bar(
            x + (pi - n_p / 2 + 0.5) * w,
            vals,
            w,
            label=plabel,
            color=colors[pi % len(colors)],
            alpha=0.85,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [s[:12] for s in sname_list], rotation=25, ha="right", fontsize=10
    )
    ax.set_ylabel("Total Return", fontsize=14)
    ax.set_title(
        "各策略跨期收益 (官方 factor_strategy 回测)", fontsize=16, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(y=0, color="black", linewidth=0.8)
    savefig(fig, CHART_DIR / "period_returns_comparison.png")

    # --- Chart 2: Sharpe heatmap ---
    fig, ax = plt.subplots(figsize=(12, max(7, n_s * 0.45)))
    sh_data = pd.DataFrame(
        {
            s: {
                plabel: all_results[s].get(plabel, {}).get("sharpe_ratio", 0)
                for plabel in periods
            }
            for s in sname_list
        }
    ).T
    im = ax.imshow(sh_data.values, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=3)
    ax.set_xticks(range(n_p))
    ax.set_xticklabels(periods, fontsize=11)
    ax.set_yticks(range(n_s))
    ax.set_yticklabels([s[:14] for s in sname_list], fontsize=10)
    ax.set_title("Sharpe Ratio 热力图", fontsize=16, fontweight="bold")
    for i in range(n_s):
        for j in range(n_p):
            ax.text(
                j,
                i,
                f"{sh_data.values[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
    plt.colorbar(im, ax=ax, fraction=0.02)
    savefig(fig, CHART_DIR / "sharpe_heatmap.png")

    # --- Chart 3: Return × Sharpe bubble ---
    fig, ax = plt.subplots(figsize=(12, 8))
    for sname in sname_list:
        for plabel in periods:
            r = all_results[sname].get(plabel, {})
            ret = r.get("total_return", 0)
            sh = r.get("sharpe_ratio", 0)
            ax.scatter(ret, sh, s=120, alpha=0.6)
            ax.annotate(sname[:6], (ret, sh), fontsize=7, alpha=0.7)
    ax.set_xlabel("Total Return", fontsize=14)
    ax.set_ylabel("Sharpe Ratio", fontsize=14)
    ax.set_title("收益 × Sharpe 散点图", fontsize=16, fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.axvline(x=0, color="gray", linewidth=0.5)
    savefig(fig, CHART_DIR / "metrics_comparison_2026H1.png")

    # --- Chart 4: IC bar chart ---
    if ic_results and "2026H1" in ic_results:
        fig, ax = plt.subplots(figsize=(12, 7))
        ics = ic_results["2026H1"]
        fnames = sorted(ics.keys(), key=lambda k: -abs(ics[k]["ic_mean"]))
        means = [ics[f]["ic_mean"] for f in fnames]
        irs = [ics[f]["ic_ir"] for f in fnames]
        x = np.arange(len(fnames))
        w = 0.38
        ax.bar(x - w / 2, means, w, label="IC 均值", color="#1f77b4", alpha=0.85)
        ax.bar(x + w / 2, irs, w, label="IC IR", color="#ff7f0e", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels(fnames, rotation=20, ha="right", fontsize=11)
        ax.set_ylabel("IC 指标", fontsize=14)
        ax.set_title("2026H1 各因子 IC 均值 / IR", fontsize=16, fontweight="bold")
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3, axis="y")
        ax.axhline(y=0, color="black", linewidth=0.8)
        savefig(fig, CHART_DIR / "ic_metrics_2026H1.png")

    print(f"  Charts → {CHART_DIR} ({time.time() - t0:.0f}s)")


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Strategy A — 全链路官方模块验证")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-pit", action="store_true")
    parser.add_argument("--skip-ortho", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--skip-walkforward", action="store_true")
    parser.add_argument("--skip-charts", action="store_true")
    parser.add_argument("--reuse-backtest", action="store_true")
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    t_global = time.time()
    print("=" * 80)
    print("  Strategy A — 全链路官方模块验证")
    print(f"  CJK font: {CJK_FONT}")
    print("=" * 80)

    close, factors = load_factors()
    rets = get_rets(close)
    print(f"  close: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")
    for fn, fp in factors.items():
        print(f"  {fn:30s}: {fp.shape}")

    all_results = None
    if not args.skip_backtest:
        print("\n[1/7] Official backtest:")
        if args.reuse_backtest:
            bp = OUTPUT_DIR / "official_backtest_results.json"
            if bp.exists():
                with open(bp) as f:
                    all_results = json.load(f)
                print("  (loaded from cache)")
            else:
                all_results = backtest_all(close, factors, args.top_k)
        else:
            all_results = backtest_all(close, factors, args.top_k)
        with open(OUTPUT_DIR / "official_backtest_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

    ic_results = None
    if not args.skip_eval:
        print("\n[2/7] IC evaluation:")
        ic_results = run_ic_evaluation(factors, rets)
        with open(OUTPUT_DIR / "official_ic_evaluation.json", "w") as f:
            json.dump(ic_results, f, indent=2)

    if not args.skip_pit:
        print("\n[3/7] PIT audit:")
        run_pit_audit_all(factors, close)

    if not args.skip_ortho:
        print("\n[4/7] Orthogonality:")
        run_orthogonality(factors)

    if not args.skip_walkforward:
        print("\n[5/7] Walk-forward:")
        run_walk_forward(close, factors)

    if not args.skip_bootstrap:
        print("\n[6/7] Bootstrap CI:")
        run_bootstrap_ci(close, factors)

    if not args.skip_charts and all_results:
        print("\n[7/7] Charts:")
        generate_charts(all_results, close, factors, ic_results or {})

    print(f"\n{'=' * 80}")
    print(f"  All done! Total time: {time.time() - t_global:.0f}s")
    print(f"  Outputs → {OUTPUT_DIR}")
    print(f"{'=' * 80}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
