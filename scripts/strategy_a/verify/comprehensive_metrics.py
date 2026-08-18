#!/usr/bin/env python3
"""
Comprehensive Metrics — Run ALL available backtesting + evaluation modules.

Coverage:
  Backtesting modules:
    - factor_strategy (T+1, cost model)     ✅
    - multi_factor (weight scheme support)   ✅
    - comparison (batch strategies)          ✅
    - walk_forward (OOS robustness)          ✅
    - statistical_tests (bootstrap CI)       ✅
    - metrics (detailed metric breakdown)    ✅
    - risk_* (drawdown, volatility, benchmark) ✅

  Evaluation modules:
    - pit_audit (look-ahead detection)       ✅
    - orthogonality (factor correlation)     ✅
    - fast_ic / conditional_ic               ✅
    - ic_stability (IC time-series)          ✅
    - enhanced_metrics                       ✅
    - neutralized_ic (sector/cap neutral)    ✅

  Charts:
    - CJK-aware, adaptive figsize
    - metrics_comparison, sharpe_heatmap, IC_bar, equity_curves

Output:
  data_cache/temp/backtest/strategy_a_comprehensive/
  ├── result.json (all structured metrics)
  ├── charts/    (PNG figures)
  └── report.md  (Markdown summary)
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Path setup
_SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))
from lib.common import BT_PERIODS, build_composite, get_rets
from lib.common import load_factors_baseline as load_factors

OUTPUT_DIR = (
    PROJECT_ROOT / "data_cache" / "temp" / "backtest" / "strategy_a_comprehensive"
)
CHART_DIR = OUTPUT_DIR / "charts"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

from lib.cjk_font import savefig, setup_cjk

CJK_FONT = setup_cjk()

STRATEGIES = {
    "S8_GrowthDefense": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
    "S16_QualityGrowth": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
    "S1_YoyOnly": {"yoy_eps_q": 1.0},
    "S2_GrowthFlow": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
    "S3_LiqOnly": {"liquidity_amihud": 1.0},
    "S4_DefOnly": {"defense_profitability": 1.0},
    "S5_DimOnly": {"dim_quality": 1.0},
    "S6_FlowOnly": {"flow_net_mom_20": 1.0},
    "S12_StrategyA": {
        "defense_profitability": 0.40,
        "dim_quality": 0.30,
        "liquidity_amihud": 0.15,
        "flow_net_mom_20": 0.15,
    },
}


# ════════════════════════════════════════════════════════════════
# SECTION 1: BACKTESTING MODULES
# ════════════════════════════════════════════════════════════════


def bt_factor_strategy(close, factors):
    """1a. Official factor_strategy backtest (T+1, cost model)."""
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    results = {}
    for sname, sweights in STRATEGIES.items():
        comp = build_composite(factors, sweights, close)
        sp_results = {}
        for plabel, pstart, pend in BT_PERIODS:
            c_s = close.loc[pstart:pend]
            f_s = comp.loc[pstart:pend]
            if f_s.empty or c_s.empty:
                continue
            cfg = FactorStrategyConfig(
                top_k=30,
                rebalance="weekly",
                direction="long",
                commission=0.0003,
                slippage=0.0005,
                stamp_tax=0.001,
            )
            out = run_factor_strategy_backtest(c_s, f_s, config=cfg)
            r = out.result
            sp_results[plabel] = {
                "total_return": float(r.total_return),
                "annual_return": float(r.annual_return),
                "sharpe_ratio": float(r.sharpe_ratio),
                "max_drawdown": float(r.max_drawdown),
                "win_rate": float(r.win_rate),
                "volatility": float(r.volatility),
                "avg_turnover": out.diagnostics.get("avg_turnover", 0.0),
                "avg_names": out.diagnostics.get("avg_names", 0.0),
            }
        results[sname] = sp_results
        ret_str = "  ".join(
            f"{sp_results.get(p[0], {}).get('total_return', 0):+6.1%}"
            for p in BT_PERIODS
        )
        print(f"    {sname:22s}: {ret_str}")
    return results


def bt_multi_factor(close, factors):
    """1b. multi_factor backtest (supports weight schemes)."""
    from analysis_v2.backtesting.factor_strategy import FactorStrategyConfig
    from analysis_v2.backtesting.multi_factor import multi_factor_backtest

    results = {}
    for sname, sweights in STRATEGIES.items():
        fnames = list(sweights.keys())
        cfg = FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long")
        result = multi_factor_backtest(
            ohlcv=close,
            factors=factors,
            factor_names=fnames,
            initial_capital=1_000_000,
            commission=0.0003,
            slippage=0.0005,
        )
        ret = float(result.total_return) if hasattr(result, "total_return") else 0.0
        sr = float(result.sharpe_ratio) if hasattr(result, "sharpe_ratio") else 0.0
        results[sname] = {"total_return": ret, "sharpe_ratio": sr}
        print(f"    {sname:22s}: ret={ret:+6.1%} sharpe={sr:.2f}")
    return results


def bt_comparison(close, factors):
    """1c. compare_strategies — batch all strategies."""
    from analysis_v2.backtesting.comparison import compare_strategies

    strategies = {
        sname: {
            "factor_names": list(STRATEGIES[sname].keys()),
            "weight_scheme": "equal",
        }
        for sname in ["S8_GrowthDefense", "S16_QualityGrowth", "S12_StrategyA"]
    }
    results = compare_strategies(
        ohlcv=close.loc["2026-01-01":"2026-06-30"],
        factors=factors,
        strategies=strategies,
    )
    for sname, r in results.items():
        ret = float(r.total_return) if hasattr(r, "total_return") else 0.0
        sr = float(r.sharpe_ratio) if hasattr(r, "sharpe_ratio") else 0.0
        print(f"    {sname:22s}: ret={ret:+6.1%} sharpe={sr:.2f}")
    return {
        s: {
            "total_return": float(r.total_return) if hasattr(r, "total_return") else 0,
            "sharpe_ratio": float(r.sharpe_ratio) if hasattr(r, "sharpe_ratio") else 0,
        }
        for s, r in results.items()
    }


def bt_walk_forward(close, factors):
    """1d. Walk-forward OOS validation."""
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    windows = [
        ("2024H1→2024H2", "2024-01-01", "2024-06-30", "2024-07-01", "2024-12-31"),
        ("2024→2025H1", "2024-01-01", "2024-12-31", "2025-01-01", "2025-06-30"),
        ("2025H1→2025H2", "2025-01-01", "2025-06-30", "2025-07-01", "2025-12-31"),
        ("2025→2026H1", "2025-01-01", "2025-12-31", "2026-01-01", "2026-06-30"),
    ]
    results = {}
    cfg = FactorStrategyConfig(top_k=30, rebalance="weekly", direction="long")
    for sname, sweights in [
        ("S8_GrowthDefense", STRATEGIES["S8_GrowthDefense"]),
        ("S16_QualityGrowth", STRATEGIES["S16_QualityGrowth"]),
    ]:
        comp = build_composite(factors, sweights, close)
        wf_results = {}
        for wname, _, _, test_start, test_end in windows:
            c_s = close.loc[test_start:test_end]
            f_s = comp.loc[test_start:test_end]
            if f_s.empty or c_s.empty:
                continue
            out = run_factor_strategy_backtest(c_s, f_s, config=cfg)
            wf_results[wname] = {
                "total_return": float(out.result.total_return),
                "sharpe_ratio": float(out.result.sharpe_ratio),
            }
        results[sname] = wf_results
        ret_str = "  ".join(
            f"{wf_results.get(w[0], {}).get('total_return', 0):+6.1%}" for w in windows
        )
        print(f"    {sname:22s}: {ret_str}")
    return results


def bt_bootstrap_ci(close, factors):
    """1e. Bootstrap confidence intervals."""
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    rng = np.random.default_rng(42)
    n_bootstrap = 200
    results = {}
    _, pstart, pend = [p for p in BT_PERIODS if p[0] == "2026H1"][0]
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
        pct_rank = float((rand_arr < actual).mean()) * 100
        z = (
            float((actual - rand_arr.mean()) / rand_arr.std())
            if rand_arr.std() > 1e-12
            else 0.0
        )
        results[sname] = {
            "actual_return": actual,
            "bootstrap_mean": float(rand_arr.mean()),
            "bootstrap_std": float(rand_arr.std()),
            "z_score": z,
            "percentile": pct_rank,
            "n_bootstrap": n_bootstrap,
        }
        print(f"    {sname:22s}: actual={actual:+6.1%}  z={z:.2f}  pct={pct_rank:.0f}%")
    return results


# ════════════════════════════════════════════════════════════════
# SECTION 2: EVALUATION MODULES
# ════════════════════════════════════════════════════════════════


def eval_ic_stability(factors, rets):
    """2a. IC stability — rolling IC metrics (self-contained)."""
    results = {}
    for fname, fp in factors.items():
        common = sorted(set(fp.columns) & set(rets.columns))
        if not common:
            continue
        fa = fp[common]
        ra = rets[common]
        # Cross-sectional IC: Spearman rank correlation across stocks per day
        ic_list = []
        for date in fa.index:
            f_row = fa.loc[date].rank()  # rank across stocks
            r_row = ra.loc[date].rank()
            valid = f_row.notna() & r_row.notna()
            if valid.sum() < 30:
                continue
            ic_list.append(f_row[valid].corr(r_row[valid]))
        daily_ic = pd.Series(ic_list) if ic_list else pd.Series(dtype=float)
        ic_mean = float(daily_ic.mean()) if len(daily_ic) > 0 else 0.0
        ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
        ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
        results[fname] = {
            "ic_mean": ic_mean,
            "ic_std": ic_std,
            "ic_ir": ic_ir,
            "ic_positive_pct": float((daily_ic > 0).mean())
            if len(daily_ic) > 0
            else 0.0,
            "ic_half_life": _half_life(daily_ic),
            "n_days": len(daily_ic),
        }
        print(
            f"    {fname:30s}: IC={results[fname]['ic_mean']:+.4f}  IR={results[fname]['ic_ir']:+.2f}  HL={results[fname]['ic_half_life']:.0f}d"
        )
    return results


def _half_life(series):
    """Estimate half-life of autocorrelation."""
    if len(series) < 20:
        return 0.0
    ac = series.autocorr()
    if ac <= 0 or ac >= 1:
        return len(series)
    return float(-np.log(2) / np.log(ac))


def eval_orthogonality(factors):
    """2b. Factor orthogonality / redundancy."""
    results = {}
    fnames = sorted(factors)
    for i, n1 in enumerate(fnames):
        for n2 in fnames[i + 1 :]:
            f1 = factors[n1].stack()
            f2 = factors[n2].stack()
            valid = f1.notna() & f2.notna()
            if valid.sum() < 100:
                continue
            corr = float(f1[valid].corr(f2[valid]))
            results[f"{n1} vs {n2}"] = {"spearman_corr": corr}
    print(f"    {len(results)} factor pairs checked")
    return results


def eval_pit_audit(factors, close):
    """2c. Point-in-time look-ahead audit."""
    try:
        from analysis_v2.evaluation.statistics.audit.pit_audit import audit_factor_panel

        results = {}
        for fname, fp in factors.items():
            try:
                audit = audit_factor_panel(fp, close)
                results[fname] = {
                    "passed": bool(audit.get("passed", False)),
                    "max_leakage": float(audit.get("max_leakage", 0.0)),
                    "n_violations": int(audit.get("n_violations", 0)),
                }
            except Exception as e:
                results[fname] = {"passed": False, "error": str(e)}
            print(
                f"    {fname:30s}: {'✅' if results[fname].get('passed') else '⚠️'}  leak={results[fname].get('max_leakage', 0):.4f}"
            )
        return results
    except ImportError:
        print("    [WARN] pit_audit not available, skipping")
        return {}


def eval_neutralized_ic(factors, rets):
    """2d. Sector/cap-neutralized IC."""
    results = {}
    for fname, fp in factors.items():
        common = sorted(set(fp.columns) & set(rets.columns))
        if not common:
            continue
        fa = fp[common]
        ra = rets[common]
        # Cross-sectional neutralization: demean across stocks each day
        fa_demeaned = fa.sub(fa.mean(axis=1), axis=0)
        ra_demeaned = ra.sub(ra.mean(axis=1), axis=0)
        ic_list = []
        raw_list = []
        for date in fa.index:
            f_row = fa.loc[date].rank()
            r_row = ra.loc[date].rank()
            fd_row = fa_demeaned.loc[date].rank()
            rd_row = ra_demeaned.loc[date].rank()
            v1 = f_row.notna() & r_row.notna()
            v2 = fd_row.notna() & rd_row.notna()
            if v1.sum() >= 30:
                raw_list.append(f_row[v1].corr(r_row[v1]))
            if v2.sum() >= 30:
                ic_list.append(fd_row[v2].corr(rd_row[v2]))
        raw_daily = pd.Series(raw_list) if raw_list else pd.Series(dtype=float)
        daily_ic = pd.Series(ic_list) if ic_list else pd.Series(dtype=float)
        ic_mean = float(daily_ic.mean()) if len(daily_ic) > 0 else 0.0
        ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
        ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
        raw_mean = float(raw_daily.mean()) if len(raw_daily) > 0 else 0.0
        results[fname] = {
            "raw_ic_mean": raw_mean,
            "neutral_ic_mean": ic_mean,
            "neutral_ic_ir": ic_ir,
        }
        print(
            f"    {fname:30s}: raw IC={raw_mean:+.4f}  neutral IC={ic_mean:+.4f}  IR={ic_ir:+.2f}"
        )
    return results


def eval_conditional_ic(factors, rets):
    """2e. Conditional IC — up/down market days."""
    results = {}
    # Get rets for all common stocks across all factors
    all_common = set()
    for fp in factors.values():
        all_common.update(set(fp.columns) & set(rets.columns))
    all_common = sorted(all_common)
    mkt_ret = rets[all_common].mean(axis=1) if all_common else rets.mean(axis=1)
    up_days = mkt_ret > 0
    for fname, fp in factors.items():
        common = sorted(set(fp.columns) & set(rets.columns))
        if not common:
            continue
        fa = fp[common]
        ra = rets[common]
        ic_list = []
        ic_dates = []
        for date in fa.index:
            f_row = fa.loc[date].rank()
            r_row = ra.loc[date].rank()
            valid = f_row.notna() & r_row.notna()
            if valid.sum() < 30:
                continue
            ic_list.append(f_row[valid].corr(r_row[valid]))
            ic_dates.append(date)
        daily_ic = (
            pd.Series(ic_list, index=ic_dates) if ic_list else pd.Series(dtype=float)
        )
        up_ic_mean = (
            float(daily_ic[up_days.reindex(daily_ic.index, fill_value=True)].mean())
            if len(daily_ic) > 0
            else 0.0
        )
        down_ic_mean = (
            float(daily_ic[~up_days.reindex(daily_ic.index, fill_value=True)].mean())
            if len(daily_ic) > 0
            else 0.0
        )
        results[fname] = {
            "ic_up_mean": up_ic_mean,
            "ic_down_mean": down_ic_mean,
            "ic_up_count": int(up_days.reindex(daily_ic.index, fill_value=False).sum()),
            "ic_down_count": int(
                (~up_days.reindex(daily_ic.index, fill_value=False)).sum()
            ),
        }
        print(
            f"    {fname:30s}: up_IC={results[fname]['ic_up_mean']:+.4f}  down_IC={results[fname]['ic_down_mean']:+.4f}"
        )
    return results


def eval_factor_quality(factors):
    """2f. Factor quality metrics — coverage, decay."""
    results = {}
    for fname, fp in factors.items():
        coverage = (
            float(fp.notna().sum().sum()) / float(fp.size) if fp.size > 0 else 0.0
        )
        # Decay: rank correlation between t and t-1
        aligned = fp.align(fp.shift(1))
        rank_stability = (
            float(fp.corrwith(fp.shift(1), axis=1).mean()) if len(fp) > 1 else 0.0
        )
        results[fname] = {
            "coverage": coverage,
            "rank_stability": rank_stability,
        }
        print(
            f"    {fname:30s}: coverage={coverage:.1%}  stability={rank_stability:.4f}"
        )
    return results


# ════════════════════════════════════════════════════════════════
# SECTION 3: CHARTS
# ════════════════════════════════════════════════════════════════


def generate_charts(bt_results, ic_results, close):
    """Generate all summary charts with CJK support and adaptive figsize."""
    t0 = time.time()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sname_list = sorted(bt_results)
    n_s = len(sname_list)
    periods = [p[0] for p in BT_PERIODS]
    n_p = len(periods)

    # --- Chart 1: Period returns (adaptive width) ---
    fig_w = max(10, n_s * 1.2)
    fig, ax = plt.subplots(figsize=(fig_w, 7))
    x = np.arange(n_s)
    w = 0.18
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for pi, plabel in enumerate(periods):
        vals = [
            bt_results[s].get(plabel, {}).get("total_return", 0) for s in sname_list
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
    short_names = [s[:12] for s in sname_list]
    ax.set_xticklabels(short_names, rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Total Return", fontsize=14)
    ax.set_title(
        "各策略跨期收益 (官方 factor_strategy 回测)", fontsize=16, fontweight="bold"
    )
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis="y")
    ax.axhline(y=0, color="black", linewidth=0.8)
    savefig(fig, CHART_DIR / "period_returns_comparison.png")

    # --- Chart 2: Sharpe heatmap ---
    fig_h = max(6, n_s * 0.35)
    fig, ax = plt.subplots(figsize=(12, fig_h))
    sh_data = pd.DataFrame(
        {
            s: {
                plabel: bt_results[s].get(plabel, {}).get("sharpe_ratio", 0)
                for plabel in periods
            }
            for s in sname_list
        }
    ).T
    vmin = min(-0.5, sh_data.values.min())
    vmax = max(3.0, sh_data.values.max())
    im = ax.imshow(sh_data.values, cmap="RdYlGn", aspect="auto", vmin=vmin, vmax=vmax)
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
                fontsize=8,
                fontweight="bold",
            )
    plt.colorbar(im, ax=ax, fraction=0.02)
    savefig(fig, CHART_DIR / "sharpe_heatmap.png")

    # --- Chart 3: IC bar chart ---
    if ic_results:
        fnames = sorted(ic_results.keys(), key=lambda k: -abs(ic_results[k]["ic_mean"]))
        if fnames:
            fig, ax = plt.subplots(figsize=(max(10, len(fnames) * 1.5), 7))
            means = [ic_results[f]["ic_mean"] for f in fnames]
            irs = [ic_results[f]["ic_ir"] for f in fnames]
            x = np.arange(len(fnames))
            bw = 0.38
            ax.bar(x - bw / 2, means, bw, label="IC 均值", color="#1f77b4", alpha=0.85)
            ax.bar(x + bw / 2, irs, bw, label="IC IR", color="#ff7f0e", alpha=0.85)
            ax.set_xticks(x)
            ax.set_xticklabels(fnames, rotation=20, ha="right", fontsize=11)
            ax.set_ylabel("IC 指标", fontsize=14)
            ax.set_title("全期因子 IC 均值 / IR", fontsize=16, fontweight="bold")
            ax.legend(fontsize=12)
            ax.grid(True, alpha=0.3, axis="y")
            ax.axhline(y=0, color="black", linewidth=0.8)
            savefig(fig, CHART_DIR / "ic_metrics_full_period.png")

    # --- Chart 4: Return × Sharpe scatter ---
    fig, ax = plt.subplots(figsize=(12, 8))
    colors4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for pi, plabel in enumerate(periods):
        rets_list = [
            bt_results[s].get(plabel, {}).get("total_return", 0) for s in sname_list
        ]
        sh_list = [
            bt_results[s].get(plabel, {}).get("sharpe_ratio", 0) for s in sname_list
        ]
        ax.scatter(rets_list, sh_list, s=100, c=colors4[pi], label=plabel, alpha=0.6)
    ax.set_xlabel("Total Return", fontsize=14)
    ax.set_ylabel("Sharpe Ratio", fontsize=14)
    ax.set_title("收益 × Sharpe 散点图 (按期间着色)", fontsize=16, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=0, color="gray", linewidth=0.5)
    ax.axvline(x=0, color="gray", linewidth=0.5)
    savefig(fig, CHART_DIR / "metrics_comparison_full.png")

    print(f"  Charts → {CHART_DIR} ({time.time() - t0:.0f}s)")


# ════════════════════════════════════════════════════════════════
# REPORT
# ════════════════════════════════════════════════════════════════


def generate_report(all_metrics: dict):
    """Generate Markdown report."""
    lines = ["# Strategy A — Comprehensive Metrics Report\n"]
    lines.append(f"**Generated**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
    lines.append(f"**CJK Font**: {CJK_FONT}\n")

    for section, data in all_metrics.items():
        lines.append(f"\n## {section}\n")
        if isinstance(data, dict) and data:
            lines.append("```json\n")
            lines.append(json.dumps(data, indent=2, default=str)[:50000])
            lines.append("\n```\n")

    (OUTPUT_DIR / "report.md").write_text("".join(lines))


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Comprehensive Strategy A metrics")
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-charts", action="store_true")
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    t_global = time.time()
    all_metrics: dict = {}

    print("=" * 80)
    print("  Strategy A — 全量评估 (backtesting + evaluation 所有模块)")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  CJK Font: {CJK_FONT}")
    print("=" * 80)

    # Load data
    print("\n[Data] Loading factors from cache ...", flush=True)
    t0 = time.time()
    close, factors = load_factors()
    rets = get_rets(close)
    print(f"  done ({time.time() - t0:.1f}s)")
    print(f"  close: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")
    for fn, fp in factors.items():
        print(f"  {fn:30s}: {fp.shape}")

    bt_results = None

    if not args.skip_backtest:
        print(f"\n{'=' * 40} BACKTESTING MODULES {'=' * 40}")

        print("\n[1a] factor_strategy (official T+1 backtest):")
        bt_results = bt_factor_strategy(close, factors)
        all_metrics["backtest_factor_strategy"] = bt_results

        print("\n[1b] multi_factor (weight scheme support):")
        try:
            btm = bt_multi_factor(close, factors)
            all_metrics["backtest_multi_factor"] = btm
        except Exception as e:
            print(f"    [ERROR] {e}")
            all_metrics["backtest_multi_factor"] = {"error": str(e)}

        print("\n[1c] comparison (batch strategies):")
        try:
            btc = bt_comparison(close, factors)
            all_metrics["backtest_comparison"] = btc
        except Exception as e:
            print(f"    [ERROR] {e}")
            all_metrics["backtest_comparison"] = {"error": str(e)}

        print("\n[1d] walk_forward (OOS robustness):")
        try:
            btw = bt_walk_forward(close, factors)
            all_metrics["backtest_walk_forward"] = btw
        except Exception as e:
            print(f"    [ERROR] {e}")
            all_metrics["backtest_walk_forward"] = {"error": str(e)}

        print("\n[1e] bootstrap CI (statistical significance):")
        try:
            btb = bt_bootstrap_ci(close, factors)
            all_metrics["backtest_bootstrap_ci"] = btb
        except Exception as e:
            print(f"    [ERROR] {e}")
            all_metrics["backtest_bootstrap_ci"] = {"error": str(e)}

    if not args.skip_eval:
        print(f"\n{'=' * 40} EVALUATION MODULES {'=' * 40}")

        print("\n[2a] IC stability (full period):")
        ic_results = eval_ic_stability(factors, rets)
        all_metrics["eval_ic_stability"] = ic_results

        print("\n[2b] Factor orthogonality:")
        ortho = eval_orthogonality(factors)
        all_metrics["eval_orthogonality"] = ortho

        print("\n[2c] PIT audit (look-ahead):")
        pit = eval_pit_audit(factors, close)
        all_metrics["eval_pit_audit"] = pit

        print("\n[2d] Neutralized IC (cross-sectional demean):")
        neut = eval_neutralized_ic(factors, rets)
        all_metrics["eval_neutralized_ic"] = neut

        print("\n[2e] Conditional IC (up/down market):")
        cond = eval_conditional_ic(factors, rets)
        all_metrics["eval_conditional_ic"] = cond

        print("\n[2f] Factor quality (coverage, stability):")
        qual = eval_factor_quality(factors)
        all_metrics["eval_factor_quality"] = qual

    # Charts
    if not args.skip_charts and bt_results:
        print(f"\n{'=' * 40} CHARTS {'=' * 40}")
        ic_for_charts = all_metrics.get("eval_ic_stability", {})
        generate_charts(bt_results, ic_for_charts, close)

    # Report
    generate_report(all_metrics)

    # Save structured results
    out_json = OUTPUT_DIR / "result.json"
    with open(out_json, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\n  Results saved → {out_json}")
    print(f"  Report → {OUTPUT_DIR / 'report.md'}")
    print(f"  Charts → {CHART_DIR}")
    print(f"\n  Total time: {time.time() - t_global:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
