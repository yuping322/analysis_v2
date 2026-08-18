#!/usr/bin/env python3
"""
Full Comparison Runner: All 98+ Strategies × Multiple Periods × Rebalance Frequencies.

Loads market data, computes factor panels (JQ + baseline + strategy_b),
runs compare_all across all registered strategies, and produces comprehensive
comparison tables (Markdown + CSV + JSON).

Usage:
    uv run python scripts/run_full_comparison.py                          # Full run
    uv run python scripts/run_full_comparison.py --quick                  # Subset (1 period, 1 rebalance)
    uv run python scripts/run_full_comparison.py --reuse                  # Reuse cached factor panels
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT = PROJECT_ROOT / "data_cache/temp/comparison"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("run_full_comparison")
warnings.filterwarnings("ignore")


# ── Imports ─────────────────────────────────────────────────────────────


def _load_platform():
    t = time.time()
    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        ALL_STRATEGIES,
    )

    from analysis_v2.ml.platform.components.factors.baseline_factors import (
        BASELINE_FACTORS,
        compute_baseline_factor_panels,
    )
    from analysis_v2.ml.platform.components.factors.jq_factors import (
        JQ_FACTOR_REGISTRY,
        compute_jq_factor_panels,
    )
    from analysis_v2.ml.platform.components.strategy.comparison import (
        compare_all,
        results_to_dataframe,
    )
    from analysis_v2.ml.platform.data.data_adapter import (
        compute_all_factors_b,
        load_raw_market_data,
    )

    logger.info("Platform loaded in %.1fs", time.time() - t)
    return {
        "load_raw_market_data": load_raw_market_data,
        "compute_all_factors_b": compute_all_factors_b,
        "compute_jq_factor_panels": compute_jq_factor_panels,
        "JQ_FACTOR_REGISTRY": JQ_FACTOR_REGISTRY,
        "compute_baseline_factor_panels": compute_baseline_factor_panels,
        "BASELINE_FACTORS": BASELINE_FACTORS,
        "ALL_STRATEGIES": ALL_STRATEGIES,
        "compare_all": compare_all,
        "results_to_dataframe": results_to_dataframe,
    }


# ── Factor Helpers ──────────────────────────────────────────────────────


def compute_all_factor_panels(panels, plat, cache_dir=None):
    """Compute JQ + baseline + strategy B factors from raw market data."""
    all_factors = {}

    # 1. JQ factors
    t = time.time()
    logger.info("Computing %d JQ factors...", len(plat["JQ_FACTOR_REGISTRY"]))
    jqp = plat["compute_jq_factor_panels"](panels)
    all_factors.update(jqp)
    logger.info("JQ: %d factors in %.1fs", len(jqp), time.time() - t)

    # 2. Baseline
    t = time.time()
    cache_dir_sa = PROJECT_ROOT / "scripts/strategy_a/factors_cache"
    blp = _load_factor_parquets(cache_dir_sa, list(plat["BASELINE_FACTORS"].keys()))
    if not blp:
        blp = plat["compute_baseline_factor_panels"](panels)
    all_factors.update(blp)
    logger.info("Baseline: %d factors in %.1fs", len(blp), time.time() - t)

    # 3. Strategy B
    t = time.time()
    sbp = plat["compute_all_factors_b"](panels)
    all_factors.update(sbp)
    logger.info("Strategy B: %d factors in %.1fs", len(sbp), time.time() - t)

    logger.info("Total factor panels: %d", len(all_factors))
    return all_factors


def _load_factor_parquets(cache_dir, names):
    """Load pre-computed factors from parquet files."""
    if not cache_dir.exists():
        return {}
    factors = {}
    for name in names:
        fp = cache_dir / f"{name}.parquet"
        if fp.exists():
            factors[name] = pd.read_parquet(fp).sort_index()
    if factors:
        logger.info("Cache hit: %d/%d", len(factors), len(names))
    return factors


def _load_all_parquets(cache_dir):
    """Load all parquet files from a directory as factor panels."""
    if not cache_dir.exists():
        return {}
    factors = {}
    for fp in sorted(cache_dir.glob("*.parquet")):
        try:
            factors[fp.stem] = pd.read_parquet(fp).sort_index()
        except Exception as e:
            logger.warning("Skipping %s: %s", fp.name, e)
    logger.info("Loaded %d cached panels from %s", len(factors), cache_dir)
    return factors


# ── Markdown Report ─────────────────────────────────────────────────────


def _group_of(meta_dict, name):
    """Look up strategy group."""
    m = meta_dict.get(name)
    return (
        getattr(m, "group", "?")
        if hasattr(m, "group")
        else m.get("group", "?")
        if isinstance(m, dict)
        else "?"
    )


def make_report_md(df, results, strategy_meta, params):
    """Generate full comparison markdown report."""
    lines = [
        "# 策略全面比较报告",
        "",
        f"- **生成**: {datetime.now():%Y-%m-%d %H:%M:%S}",
        f"- **策略数**: {params['strategies']}",
        f"- **时段**: {params['period_label']}",
        f"- **Rebalances**: {params['rebalances_label']}",
        f"- **Top K**: {params['top_k']}",
        f"- **模式**: {params['mode']}",
        f"- **耗时**: {params.get('elapsed_s', 0):.0f}s",
        "",
        "---\n",
    ]

    if df.empty:
        lines.append("*无结果*")
        return "\n".join(lines)

    # ── Top 10 ──
    best = df.groupby("strategy")["total_return"].mean().nlargest(10)
    lines.extend(
        [
            "## 🏆 累计收益 Top 10",
            "",
            "| 排名 | 策略 | 分组 | Sharpe | 总回报 | 最大回撤 | Win Rate |",
            "|------|------|------|--------|--------|----------|----------|",
        ]
    )
    for rank, (sname, ret) in enumerate(best.items(), 1):
        sdf = df[df["strategy"] == sname]
        g = _group_of(strategy_meta, sname)
        sh = float(sdf["sharpe_ratio"].mean()) if "sharpe_ratio" in sdf.columns else 0.0
        md = float(sdf["max_drawdown"].mean()) if "max_drawdown" in sdf.columns else 0.0
        wr = float(sdf["win_rate"].mean()) if "win_rate" in sdf.columns else 0.0
        lines.append(
            f"| {rank} | {sname} | {g} | {sh:.4f} | {ret:.4f} | {md:.4f} | {wr:.4f} |"
        )
    lines.append("")

    # ── Per-period tables ──
    lines.append("---\n## 各期间全部策略对比\n")
    mcols = ["total_return", "sharpe_ratio", "max_drawdown", "win_rate", "avg_turnover"]
    for period in sorted(df["period"].unique()):
        pdf = df[df["period"] == period]
        lines.append(f"### 期间: {period}")
        lines.append("")
        lines.append(
            "| # | 策略 | 分组 | 总回报 | Sharpe | 最大回撤 | Win Rate | 换手率 |"
        )
        lines.append(
            "|---|------|------|--------|--------|----------|---------|--------|"
        )

        seen = set()
        for rk, (_, row) in enumerate(
            pdf.sort_values("total_return", ascending=False).iterrows(), 1
        ):
            sn = row["strategy"]
            if sn in seen:
                continue
            seen.add(sn)
            sd = pdf[pdf["strategy"] == sn]
            g = _group_of(strategy_meta, sn)
            vals = [float(sd[mc].mean()) if mc in sd.columns else 0.0 for mc in mcols]
            lines.append(
                f"| {rk} | {sn} | {g} | {vals[0]:.4f} | {vals[1]:.4f} | "
                f"{vals[2]:.4f} | {vals[3]:.4f} | {vals[4]:.4f} |"
            )
        lines.append("")

    # ── IC ──
    if "_ic_meta" in results:
        lines.extend(
            [
                "---\n## 因子 IC 评估\n",
                "| 因子 | IC Mean | IC Std | IC IR | IC Pos% | N Days |",
                "|------|---------|--------|-------|---------|--------|",
            ]
        )
        for fname, m in sorted(results["_ic_meta"].items()):
            lines.append(
                f"| {fname} | {m.get('ic_mean', 0):.4f} | {m.get('ic_std', 0):.4f} | "
                f"{m.get('ic_ir', 0):.4f} | {m.get('ic_positive_pct', 0):.2%} | {m.get('n_days', 0)} |"
            )
        lines.append("")

    return "\n".join(lines)


# ── Serialization ───────────────────────────────────────────────────────


def _ser(obj):
    if isinstance(obj, dict):
        return {k: _ser(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_ser(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_json(results, path):
    with open(path, "w") as f:
        json.dump(_ser(results), f, indent=2, ensure_ascii=False)


# ── Main ────────────────────────────────────────────────────────────────


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--reuse", action="store_true", help="Reuse cached factor panels")
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--end", default="2026-07-03")
    p.add_argument("--rebalances", default="10d,20d")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = p.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    fc_dir = out_dir / "factor_cache"
    total_t = time.time()

    plat = _load_platform()
    all_strats = dict(plat["ALL_STRATEGIES"])

    # Strategy scope
    if args.quick:
        valid_groups = {
            "baseline",
            "jq",
            "jq_csi1000",
            "jq_csi500",
            "jq_hs300",
            "new_factor",
            "single",
        }
        scope = {
            n: m
            for n, m in all_strats.items()
            if hasattr(m, "weights")
            and m.weights
            and getattr(m, "group", "") in valid_groups
        }
        periods = [("full", "2024-06-01", "2026-07-03")]
        rebalances = ["10d"]
        logger.info("Quick: %d strategies, 1 period, 1 rebalance", len(scope))
    else:
        scope = {
            n: m for n, m in all_strats.items() if hasattr(m, "weights") and m.weights
        }
        periods = [
            ("full", args.start, args.end),
            ("2024H1", "2024-01-01", "2024-06-30"),
            ("2024H2", "2024-07-01", "2024-12-31"),
            ("2025H1", "2025-01-01", "2025-06-30"),
            ("2025H2", "2025-07-01", "2025-12-31"),
        ]
        rebalances = [r.strip() for r in args.rebalances.split(",")]
        logger.info(
            "Full: %d strategies, %d periods, %d rebalances",
            len(scope),
            len(periods),
            len(rebalances),
        )

    # Always load close from market data (needed for backtest)
    t = time.time()
    logger.info("Loading market data %s → %s...", args.start, args.end)
    panels = plat["load_raw_market_data"](start_ymd=args.start, end_ymd=args.end)
    close = panels["close"]
    logger.info(
        "Market data: %d stocks × %d dates (%.1fs)",
        close.shape[1],
        close.shape[0],
        time.time() - t,
    )

    # Factor panels (compute or reuse)
    if args.reuse:
        factor_panels = _load_all_parquets(fc_dir)
        if not factor_panels:
            logger.error("No cached factors at %s; run without --reuse first")
            return 1
        logger.info("Using %d cached factor panels", len(factor_panels))
    else:
        factor_panels = compute_all_factor_panels(panels, plat)
        # Cache
        fc_dir.mkdir(parents=True, exist_ok=True)
        for name, panel in factor_panels.items():
            if panel is not None and not panel.empty:
                try:
                    panel.to_parquet(fc_dir / f"{name}.parquet")
                except Exception:
                    pass
        logger.info("Cached %d factor panels", len(factor_panels))

    # Run comparison
    t = time.time()
    logger.info("Running compare_all (%d strategies)...", len(scope))
    results = plat["compare_all"](
        close=close,
        factor_panels=factor_panels,
        strategies=scope,
        periods=periods,
        rebalances=rebalances,
        top_k=args.top_k,
        include_ic=True,
    )
    logger.info("Comparison done in %.1fs", time.time() - t)

    # Flatten
    df = plat["results_to_dataframe"](results)
    logger.info("Results: %d rows", len(df))

    # Save
    run_id = datetime.now().strftime("comparison_%Y%m%d_%H%M%S")
    elapsed = time.time() - total_t

    jp = out_dir / f"{run_id}.json"
    save_json(results, jp)

    cp = out_dir / f"{run_id}.csv"
    if not df.empty:
        df.to_csv(cp, index=False)

    params = {
        "mode": "quick" if args.quick else "full",
        "strategies": len(scope),
        "period_label": f"{args.start}→{args.end}",
        "rebalances_label": ",".join(rebalances),
        "top_k": args.top_k,
        "elapsed_s": elapsed,
    }
    md_text = make_report_md(df, results, scope, params)
    mp = out_dir / f"{run_id}.md"
    mp.write_text(md_text, encoding="utf-8")

    # Terminal summary
    print()
    print("=" * 80)
    print("  STRATEGY COMPARISON SUMMARY")
    print("=" * 80)
    if not df.empty:
        best = df.groupby("strategy")["total_return"].mean().nlargest(10)
        for rank, (sname, ret) in enumerate(best.items(), 1):
            sdf = df[df["strategy"] == sname]
            sharpe = sdf["sharpe_ratio"].mean()
            mdd = sdf["max_drawdown"].mean()
            print(
                f"  #{rank:2d}  {sname:<50s}  ret={ret:.4f}  sharpe={sharpe:.4f}  mdd={mdd:.4f}"
            )
    print()
    print(f"  Report:   {mp}")
    print(f"  JSON:     {jp}")
    print(f"  CSV:      {cp}")
    print(f"  Total:    {len(df)} rows, {len(scope)} strategies")
    print(f"  Time:     {elapsed:.0f}s")

    logger.info("Done in %.1fs (%.1f min)", elapsed, elapsed / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
