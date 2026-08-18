#!/usr/bin/env python3
"""
Comparison Runner — 新因子策略 vs Baseline 的全面对比。

直接从 factors_cache/ 加载数据, 无需 analysis_v2 包初始化。
使用 lib/common 中的共享函数避免重复。

用法：
  uv run python scripts/strategy_a/src/run_comparison.py
  uv run python scripts/strategy_a/src/run_comparison.py --skip-ic
  uv run python scripts/strategy_a/src/run_comparison.py --freqs 5d,10d,20d
  uv run python scripts/strategy_a/src/run_comparison.py --top-k 50
"""

from __future__ import annotations

import warnings

warnings.warn(
    "scripts/strategy_a/src/run_comparison.py is deprecated. Use analysis_v2.ml.platform components instead.",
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

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR.parent))
from lib.common import BT_PERIODS, build_composite
from lib.common import load_factors_extended as load_factors
from src.strategy_definitions import (
    ALL_STRATEGIES,
    StrategyMeta,
    get_strategies_by_group,
)

OUTPUT_DIR = _SCRIPT_DIR.parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── Rebalance ─────────────────────────────────────────────────────────────────


def _rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    if freq == "daily":
        return pd.Series(True, index=index)
    if freq == "weekly":
        return pd.Series(index.weekday == 4, index=index)
    if freq == "monthly":
        return pd.Series(
            index.to_series()
            .dt.to_period("M")
            .ne(index.to_series().dt.to_period("M").shift(-1))
            .to_numpy(),
            index=index,
        )
    try:
        n = int(freq.replace("d", ""))
        return pd.Series(np.arange(len(index)) % n == 0, index=index)
    except (ValueError, AttributeError):
        return pd.Series(True, index=index)


# ── Engine ────────────────────────────────────────────────────────────────────


def run_bt(
    close: pd.DataFrame,
    factor: pd.DataFrame,
    *,
    top_k: int = 30,
    rebalance: str = "weekly",
) -> dict:
    idx = factor.index.intersection(close.index).sort_values()
    cols = factor.columns.intersection(close.columns)
    f = factor.loc[idx, cols].sort_index()
    c = close.loc[idx, cols].sort_index()
    if f.empty or c.empty:
        return {"total_return": 0.0, "sharpe_ratio": 0.0, "max_drawdown": 0.0}
    w = pd.DataFrame(0.0, index=f.index, columns=f.columns)
    for date, row in f.iterrows():
        valid = row.dropna().nlargest(top_k)
        if len(valid) < 10:
            continue
        w.loc[date, valid.index] = 1.0 / len(valid)
    w = w.shift(1).fillna(0.0)
    w = w.where(_rebalance_mask(w.index, rebalance), np.nan).ffill().fillna(0.0)
    rets = c.pct_change(fill_method=None).fillna(0.0)
    gross = (w.shift(1).fillna(0.0) * rets).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    net = gross - turnover * 0.0008
    eq = (1.0 + net).cumprod()
    if len(net) < 2:
        return {"total_return": 0.0, "sharpe_ratio": 0.0}
    yr = len(net) / 252.0
    tr = float(eq.iloc[-1]) - 1.0
    ar = float((1.0 + tr) ** (1.0 / yr) - 1.0) if tr > -1 else -1.0
    vol = float(net.std() * np.sqrt(252))
    sr = float(net.mean() / net.std() * np.sqrt(252)) if net.std() > 1e-12 else 0.0
    dd = float((eq / eq.cummax() - 1.0).min())
    wr = float((net > 0).mean())
    return {
        "total_return": tr,
        "annual_return": ar,
        "sharpe_ratio": sr,
        "max_drawdown": dd,
        "win_rate": wr,
    }


def compute_ic(
    factor: pd.DataFrame, rets: pd.DataFrame, method: str = "spearman"
) -> dict:
    """Compute IC metrics for a factor panel."""
    common_cols = sorted(set(factor.columns) & set(rets.columns))
    if not common_cols:
        return {"ic_mean": 0.0, "ic_ir": 0.0}
    fa = factor[common_cols]
    ra = rets[common_cols]
    daily_ic = fa.corrwith(ra, axis=1).dropna()
    ic_mean = float(daily_ic.mean()) if len(daily_ic) > 0 else 0.0
    ic_std = float(daily_ic.std()) if len(daily_ic) > 1 else 1.0
    ic_ir = float(ic_mean / ic_std * np.sqrt(252)) if ic_std > 1e-12 else 0.0
    return {
        "ic_mean": ic_mean,
        "ic_std": ic_std,
        "ic_ir": ic_ir,
        "ic_positive_pct": float((daily_ic > 0).mean()) if len(daily_ic) > 0 else 0.0,
        "n_days": len(daily_ic),
    }


# ── Full Comparison ───────────────────────────────────────────────────────────


def run_full_comparison(
    freqs: list[str],
    close: pd.DataFrame,
    factor_cache: dict[str, pd.DataFrame],
    strategies: dict[str, StrategyMeta],
    top_k: int = 30,
) -> dict[str, dict]:
    all_results: dict[str, dict] = {}
    for sname, smeta in strategies.items():
        comp = build_composite(factor_cache, dict(smeta.weights), close)
        pl_results: dict[str, dict] = {}
        for plabel, pstart, pend in BT_PERIODS:
            pl_results[plabel] = run_bt(
                close.loc[pstart:pend],
                comp.loc[pstart:pend],
                top_k=top_k,
                rebalance="weekly",
            )
        # IC per factor
        ic_per_factor: dict[str, dict] = {}
        rets = close.pct_change(fill_method=None).fillna(0.0)
        for fname in smeta.factors_needed:
            fp = factor_cache.get(fname)
            if fp is not None:
                ic_per_factor[fname] = compute_ic(fp, rets)
        all_results[sname] = {"periods": pl_results, "ic": ic_per_factor}
    return all_results


def generate_report(all_results: dict[str, dict], output_path: Path):
    """Generate a Markdown report."""
    lines = ["# Strategy Comparison Report\n"]
    for sname, sdata in sorted(all_results.items()):
        m = ALL_STRATEGIES.get(sname)
        lines.append(f"\n## {m.display if m else sname} ({sname})\n")
        lines.append("| Period | Return | Sharpe | DD |\n")
        lines.append("|--------|--------|--------|-----|\n")
        for plabel in [p[0] for p in BT_PERIODS]:
            pd_ = sdata.get("periods", {}).get(plabel, {})
            lines.append(
                f"| {plabel} | {pd_.get('total_return', 0):+.1%} | "
                f"{pd_.get('sharpe_ratio', 0):.2f} | {pd_.get('max_drawdown', 0):.1%} |\n"
            )
        if sdata.get("ic"):
            lines.append("\n**IC**:\n")
            lines.append("| Factor | IC Mean | IC IR | IC+% | Days |\n")
            lines.append("|--------|---------|-------|------|------|\n")
            for fname, ic in sorted(sdata["ic"].items()):
                lines.append(
                    f"| {fname} | {ic['ic_mean']:+.4f} | {ic['ic_ir']:+.2f} | "
                    f"{ic['ic_positive_pct']:.0%} | {ic['n_days']} |\n"
                )
    output_path.write_text("".join(lines))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Strategy comparison runner")
    parser.add_argument("--skip-ic", action="store_true")
    parser.add_argument("--freqs", default="5d,10d,20d", help="Rebalance frequencies")
    parser.add_argument("--top-k", type=int, default=30)
    args = parser.parse_args()

    t0 = time.time()
    close, factor_cache = load_factors()
    freqs = [f.strip() for f in args.freqs.split(",")]

    groups = {
        "baseline": get_strategies_by_group("baseline"),
        "new_factor": get_strategies_by_group("new_factor"),
        "single": get_strategies_by_group("single"),
    }

    all_results: dict = {}
    for gname, gstrategies in groups.items():
        if not gstrategies:
            continue
        print(f"\n[{gname}] {len(gstrategies)} strategies, {len(freqs)} frequencies:")
        gr = run_full_comparison(freqs, close, factor_cache, gstrategies, args.top_k)
        all_results[f"group_{gname}"] = gr
        for sname, sdata in sorted(gr.items()):
            p = sdata.get("periods", {})
            ret_str = "  ".join(
                f"{p.get(pn[0], {}).get('total_return', 0):+6.1%}" for pn in BT_PERIODS
            )
            print(f"  {sname:24s}: {ret_str}")

    # Save
    out_json = OUTPUT_DIR / "comparison_results.json"
    with open(out_json, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nSaved → {out_json}")

    # Generate report
    flat_results: dict[str, dict] = {}
    for ggroup in all_results.values():
        flat_results.update(ggroup)
    generate_report(flat_results, OUTPUT_DIR / "master_comparison.md")

    print(f"  Elapsed: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
