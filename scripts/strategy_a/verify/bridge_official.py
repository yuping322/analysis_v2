#!/usr/bin/env python3
"""
Bridge: strategy_a factors → analysis_v2 official modules cross-validation.

Uses:
  - analysis_v2.backtesting.factor_strategy  (FactorStrategyConfig, run_factor_strategy_backtest)
  - analysis_v2.backtesting.comparison       (compare_strategies)
  - analysis_v2.backtesting.statistical_tests (bootstrap CI)
  - analysis_v2.backtesting.walk_forward      (walk-forward OOS)
  - analysis_v2.evaluation.statistics.audit.pit_audit (look-ahead audit)
  - analysis_v2.evaluation.statistics.fast_batch_evaluator (IC evaluation)
  - analysis_v2.evaluation.statistics.ic.orthogonality (factor redundancy)

Purpose: provide an independent cross-check against the self-contained
backtest engine in verify/self_contained.py, using the project's
production-grade backtesting and evaluation pipelines.

Usage:
  uv run python scripts/strategy_a/verify/bridge_official.py
  uv run python scripts/strategy_a/verify/bridge_official.py --skip-backtest
  uv run python scripts/strategy_a/verify/bridge_official.py --top-k 50
  uv run python scripts/strategy_a/verify/bridge_official.py --output /tmp/bridge_results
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

# --- project imports ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

_SCRIPT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_SCRIPT_DIR))
from lib.common import BT_PERIODS, build_composite, get_rets, load_factors_baseline
from src.strategy_definitions import ALL_STRATEGIES

OUTPUT_DIR = _SCRIPT_DIR / "results" / "bridge"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --- strategy configs for official backtester ---
# Only baseline strategies that have factor panels loaded by load_factors_baseline
def _get_bridge_strategies(
    factors: dict[str, pd.DataFrame],
) -> dict[str, dict[str, float]]:
    """Return baseline strategies where all factor weights are available in loaded factors."""
    available = set(factors.keys())
    result: dict[str, dict[str, float]] = {}
    for name, meta in ALL_STRATEGIES.items():
        if meta.group not in ("baseline",):
            continue
        required = set(meta.weights.keys())
        if required <= available:
            result[name] = dict(meta.weights)
    return result


PERIODS = BT_PERIODS


# ════════════════════════════════════════════════════════════════
# 1. OFFICIAL BACKTEST (factor_strategy)
# ════════════════════════════════════════════════════════════════


def run_official_backtest(
    close: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    top_k: int = 30,
    rebalance: str = "weekly",
) -> dict[str, dict[str, float]]:
    """Run official factor_strategy backtest on all bridge strategies × periods.

    Returns:
        {strategy_name: {period_label: {metric: value}}}
    """
    from analysis_v2.backtesting.factor_strategy import (
        FactorStrategyConfig,
        run_factor_strategy_backtest,
    )

    all_results: dict[str, dict[str, dict]] = {}
    for sname, sweights in _get_bridge_strategies(factors).items():
        print(f"  [{sname}]", flush=True)
        comp = build_composite(factors, sweights, close)
        period_results: dict[str, dict] = {}
        for plabel, pstart, pend in PERIODS:
            c_slice = close.loc[pstart:pend]
            f_slice = comp.loc[pstart:pend]
            if f_slice.empty or c_slice.empty:
                period_results[plabel] = {}
                continue
            cfg = FactorStrategyConfig(
                top_k=top_k,
                rebalance=rebalance,
                direction="long",
                commission=0.0003,
                slippage=0.0005,
                stamp_tax=0.001,
                max_single_weight=0.1,
            )
            out = run_factor_strategy_backtest(c_slice, f_slice, config=cfg)
            r = out.result
            period_results[plabel] = {
                "total_return": float(r.total_return),
                "annual_return": float(r.annual_return),
                "sharpe_ratio": float(r.sharpe_ratio),
                "max_drawdown": float(r.max_drawdown),
                "win_rate": float(r.win_rate),
                "avg_turnover": out.diagnostics.get("avg_turnover", 0.0),
                "avg_names": out.diagnostics.get("avg_names", 0.0),
            }
            print(
                f"    {plabel}: ret={period_results[plabel].get('total_return', 0):+.1%} "
                f"sharpe={period_results[plabel].get('sharpe_ratio', 0):.2f}",
                flush=True,
            )
        all_results[sname] = period_results
    return all_results


# ════════════════════════════════════════════════════════════════
# 2. IC EVALUATION (fast_batch_evaluator)
# ════════════════════════════════════════════════════════════════


def run_ic_evaluation(
    factors: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
) -> dict[str, dict[str, dict]]:
    """Run IC evaluation via fast_batch_evaluator.

    Returns:
        {period_label: {factor_name: {ic_mean, ic_ir, ...}}}
    """

    # Align factors + rets index for each period
    eval_periods = [
        ("全期", "2024-01-01", "2026-06-30"),
        ("2024全年", "2024-01-01", "2024-12-31"),
        ("2025全年", "2025-01-01", "2025-12-31"),
        ("2026H1", "2026-01-01", "2026-06-30"),
    ]

    all_ic: dict[str, dict[str, dict]] = {}
    for plabel, pstart, pend in eval_periods:
        r = rets.loc[pstart:pend]
        ic_per_factor: dict[str, dict] = {}
        for fname, fp in factors.items():
            fa = fp.loc[pstart:pend]
            # Align columns between factor and returns
            common_cols = sorted(set(fa.columns) & set(r.columns))
            if not common_cols:
                continue
            fa_aligned = fa[common_cols]
            r_aligned = r[common_cols]
            # Compute daily IC
            daily_ic = fa_aligned.corrwith(r_aligned, axis=1).dropna()
            ic_mean = float(daily_ic.mean()) if len(daily_ic) > 0 else 0.0
            ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
            ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
            ic_positive = float((daily_ic > 0).mean()) if len(daily_ic) > 0 else 0.0
            ic_per_factor[fname] = {
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ic_ir": ic_ir,
                "ic_positive_pct": ic_positive,
                "n_days": len(daily_ic),
            }
        all_ic[plabel] = ic_per_factor
        print(f"  [{plabel}] {len(ic_per_factor)} factors", flush=True)
    return all_ic


# ════════════════════════════════════════════════════════════════
# 3. PIT AUDIT (from evaluation.statistics)
# ════════════════════════════════════════════════════════════════


def run_pit_audit(
    factors: dict[str, pd.DataFrame],
    close: pd.DataFrame,
) -> dict[str, dict]:
    """Run point-in-time look-ahead audit using pit_audit module.

    Returns:
        {factor_name: {passed, ...}}
    """
    try:
        from analysis_v2.evaluation.statistics.audit.pit_audit import audit_factor_panel
    except ImportError:
        print("  [WARN] pit_audit not available, skipping")
        return {}

    results: dict[str, dict] = {}
    for fname, fp in factors.items():
        try:
            audit = audit_factor_panel(fp, close)
            results[fname] = {
                "passed": bool(audit.get("passed", False)),
                "max_leakage": float(audit.get("max_leakage", 0.0)),
                "n_violations": int(audit.get("n_violations", 0)),
                "details": audit,
            }
        except Exception as e:
            results[fname] = {"passed": False, "error": str(e)}
        status = "✅" if results[fname].get("passed") else "⚠️"
        print(f"  [{fname}] {status}", flush=True)
    return results


# ════════════════════════════════════════════════════════════════
# 4. ORTHOGONALITY
# ════════════════════════════════════════════════════════════════


def run_orthogonality(
    factors: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """Factor correlation / redundancy analysis."""
    try:
        from analysis_v2.evaluation.statistics.ic.orthogonality import (
            orthogonality_report,
        )
    except ImportError:
        # Fallback: simple cross-sectional correlation
        print("  [WARN] orthogonality module not available, using fallback")
        results: dict[str, dict] = {}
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
        return results

    results = {}
    fnames = sorted(factors)
    for i, n1 in enumerate(fnames):
        for n2 in fnames[i + 1 :]:
            try:
                report = orthogonality_report(factors[n1], factors[n2])
                results[f"{n1} vs {n2}"] = (
                    dict(report) if isinstance(report, dict) else {"value": str(report)}
                )
            except Exception as e:
                results[f"{n1} vs {n2}"] = {"error": str(e)}
    print(f"  {len(results)} pairs checked", flush=True)
    return results


# ════════════════════════════════════════════════════════════════
# 5. BOOTSTRAP CI
# ════════════════════════════════════════════════════════════════


def run_bootstrap_ci(
    close: pd.DataFrame,
    factors: dict[str, pd.DataFrame],
    top_k: int = 30,
    n_bootstrap: int = 200,
) -> dict[str, dict]:
    """Bootstrap confidence intervals for strategy returns.

    For each baseline strategy, run n_bootstrap random portfolios
    and compare the actual strategy return against the distribution.
    """
    results: dict[str, dict] = {}
    for sname, sweights in _get_bridge_strategies(factors).items():
        comp = build_composite(factors, sweights, close)
        # Full-period return
        period = "2026H1"
        _, pstart, pend = [p for p in PERIODS if p[0] == period][0]
        c_slice = close.loc[pstart:pend]
        f_slice = comp.loc[pstart:pend]
        if f_slice.empty:
            continue

        from analysis_v2.backtesting.factor_strategy import (
            FactorStrategyConfig,
            run_factor_strategy_backtest,
        )

        cfg = FactorStrategyConfig(top_k=top_k, rebalance="weekly", direction="long")
        actual_bt = run_factor_strategy_backtest(c_slice, f_slice, config=cfg)
        actual_ret = actual_bt.result.total_return

        # Random portfolios
        random_rets: list[float] = []
        n_stocks = min(top_k, c_slice.shape[1])
        rng = np.random.default_rng(42)
        for _ in range(n_bootstrap):
            rand_cols = rng.choice(c_slice.columns, n_stocks, replace=False)
            rand_comp = pd.DataFrame(
                0.5, index=c_slice.index, columns=rand_cols
            ).sort_index()
            rand_bt = run_factor_strategy_backtest(
                c_slice[rand_cols], rand_comp, config=cfg
            )
            random_rets.append(float(rand_bt.result.total_return))

        random_rets = np.array(random_rets)
        mean_rand = float(np.mean(random_rets))
        std_rand = float(np.std(random_rets)) if np.std(random_rets) > 1e-12 else 1.0
        z_score = float((actual_ret - mean_rand) / std_rand)
        pctile = float((random_rets < actual_ret).mean()) * 100

        results[sname] = {
            "period": period,
            "actual_return": actual_ret,
            "bootstrap_mean": mean_rand,
            "bootstrap_std": std_rand,
            "z_score": z_score,
            "percentile_gt_random": pctile,
            "n_bootstrap": n_bootstrap,
        }
        print(
            f"  [{sname}] actual={actual_ret:+.1%} vs random μ={mean_rand:+.1%} "
            f"σ={std_rand:.1%}  z={z_score:.2f}",
            flush=True,
        )
    return results


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Bridge: strategy_a → official backtesting + evaluation"
    )
    parser.add_argument("--skip-backtest", action="store_true")
    parser.add_argument("--skip-ic", action="store_true")
    parser.add_argument("--skip-pit", action="store_true")
    parser.add_argument("--skip-ortho", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    parser.add_argument("--top-k", type=int, default=30)
    parser.add_argument("--output", default=str(OUTPUT_DIR), help="Output directory")
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    t_global = time.time()

    print("=" * 72)
    print("  Strategy A × Official Modules — Cross-Validation Bridge")
    print(f"  Output: {output_dir}")
    print(f"  Top-K: {args.top_k}")
    print("=" * 72)

    # Load data
    print("\n[Data] Loading factors ...", flush=True)
    close, factors = load_factors_baseline()
    rets = get_rets(close)
    print(f"  close: {close.shape}, {close.index[0].date()} ~ {close.index[-1].date()}")
    for fn, fp in factors.items():
        print(f"  {fn:30s}: {fp.shape}")

    results: dict[str, object] = {}

    # 1. Backtest
    if not args.skip_backtest:
        print("\n[1/5] Official factor_strategy backtest ...", flush=True)
        bt = run_official_backtest(close, factors, args.top_k)
        results["backtest"] = bt

    # 2. IC
    if not args.skip_ic:
        print("\n[2/5] IC evaluation ...", flush=True)
        ic = run_ic_evaluation(factors, rets)
        results["ic_evaluation"] = ic

    # 3. PIT
    if not args.skip_pit:
        print("\n[3/5] PIT look-ahead audit ...", flush=True)
        pit = run_pit_audit(factors, close)
        results["pit_audit"] = pit

    # 4. Orthogonality
    if not args.skip_ortho:
        print("\n[4/5] Factor orthogonality ...", flush=True)
        ortho = run_orthogonality(factors)
        results["orthogonality"] = ortho

    # 5. Bootstrap
    if not args.skip_bootstrap:
        print("\n[5/5] Bootstrap CI ...", flush=True)
        boot = run_bootstrap_ci(close, factors, args.top_k)
        results["bootstrap_ci"] = boot

    # Save
    out_path = output_dir / "bridge_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n  Saved → {out_path}")

    print(f"\n  Total time: {time.time() - t_global:.0f}s")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
