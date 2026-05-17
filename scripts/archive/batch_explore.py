"""Batch GA exploration — run 10 configs in parallel to discover robust factors.

Tests across 4 dimensions:
  A) Factor subsets: value/momentum, volume/price, mean-reversion, etc.
  B) Time periods: 2024H2, 2025H1, 2025H2
  C) Return horizons: T+1, T+5, T+20
  D) Expression complexity: depth 6 vs 8
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
DEFAULT_OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data_cache", "temp", "ga_batch")

# ── Factor groups (from the 44 common cached factors) ──────────────────
FACTOR_GROUPS: dict[str, list[str]] = {
    "value_size": [
        "pe_ratio",
        "pb_ratio",
        "ps_ratio",
        "pcf_ratio",
        "market_cap",
        "circulating_market_cap",
        "natural_log_of_market_cap",
        "cube_of_size",
    ],
    "momentum_roc": [
        "momentum_10",
        "momentum_20",
        "roc_6",
        "roc_12",
        "roc_20",
    ],
    "moving_avg": [
        "ma_5",
        "ma_10",
        "ma_20",
        "ma_60",
        "ma_120",
        "ema_5",
        "ema_12",
        "ema_26",
    ],
    "macd": [
        "macd_dif",
        "macd_dea",
        "macd_hist",
    ],
    "oscillator": [
        "rsi_6",
        "rsi_14",
        "kdj_k",
        "kdj_d",
        "kdj_j",
        "bias_5",
        "bias_10",
        "bias_20",
    ],
    "bollinger": [
        "boll_mid",
        "boll_upper",
        "boll_lower",
    ],
    "volume": [
        "vol_ma_5",
        "vol_ma_10",
        "vol_ma_20",
        "amount_ma_5",
        "amount_ma_10",
        "amount_ma_20",
    ],
    "volatility": [
        "atr_14",
        "volatility_20",
        "volatility_60",
    ],
}

ALL_FACTORS = sorted({f for group in FACTOR_GROUPS.values() for f in group})

# ── 10 exploration configs ─────────────────────────────────────────────
CONFIGS: list[dict[str, Any]] = [
    # ── A. Factor subset experiments (same period, same horizon) ─────
    {
        "name": "A1_value_momentum",
        "desc": "Value + Momentum: size-adjusted price momentum",
        "n_factors": 13,
        "factors": FACTOR_GROUPS["value_size"] + FACTOR_GROUPS["momentum_roc"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A2_volume_price",
        "desc": "Volume + Price: MA cross with volume confirmation",
        "n_factors": 17,
        "factors": FACTOR_GROUPS["volume"]
        + FACTOR_GROUPS["moving_avg"]
        + FACTOR_GROUPS["bollinger"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A3_mean_reversion",
        "desc": "Oscillators: RSI/KDJ/Bias for overbought/oversold signals",
        "n_factors": 11,
        "factors": FACTOR_GROUPS["oscillator"] + FACTOR_GROUPS["bollinger"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "A4_trend_strength",
        "desc": "MACD + MA + Volatility: momentum + ATR confirmation",
        "n_factors": 16,
        "factors": FACTOR_GROUPS["moving_avg"]
        + FACTOR_GROUPS["macd"]
        + FACTOR_GROUPS["momentum_roc"]
        + FACTOR_GROUPS["volatility"],
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    # ── B. Time period experiments (all 44 factors) ──────────────────
    {
        "name": "B1_period_2024H2",
        "desc": "All factors → 2024 H2 (bull market peak)",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2024-07-01",
        "end": "2024-12-31",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "B2_period_2025H1",
        "desc": "All factors → 2025 H1 (recent bull run)",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-01-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "B3_period_2025H2",
        "desc": "All factors → 2025 H2 (most recent period)",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-07-01",
        "end": "2025-12-31",
        "horizon": 1,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    # ── C. Return horizon experiments ────────────────────────────────
    {
        "name": "C1_horizon_T5",
        "desc": "All factors → T+5 weekly return prediction",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 5,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    {
        "name": "C2_horizon_T20",
        "desc": "All factors → T+20 monthly return prediction",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 20,
        "pop": 80,
        "gens": 25,
        "depth": 6,
    },
    # ── D. Complexity experiment ─────────────────────────────────────
    {
        "name": "D1_complex_deep",
        "desc": "All factors → depth 8, larger population",
        "n_factors": len(ALL_FACTORS),
        "factors": ALL_FACTORS,
        "start": "2025-04-01",
        "end": "2025-06-30",
        "horizon": 1,
        "pop": 120,
        "gens": 30,
        "depth": 8,
    },
]


def run_batch_explore(
    dry_run: bool = False,
    parallel: int = 4,
) -> dict:
    """GA网格搜索 x 多期OOS验证，返回结果摘要"""
    output_dir = Path(DEFAULT_OUTPUT_DIR) / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    worker = Path(__file__).resolve().parent / "_run_one_ga.py"

    if dry_run:
        print(
            f"\n{'Name':<25} {'Factors':<8} {'Period':<25} {'H':<4} {'Pop':<5} {'Gen':<5} {'Depth':<6} Description"
        )
        print("-" * 115)
        for cfg in CONFIGS:
            print(
                f"{cfg['name']:<25} {cfg['n_factors']:<8} {cfg['start']}→{cfg['end']:<14} "
                f"T+{cfg['horizon']:<2} {cfg['pop']:<5} {cfg['gens']:<5} {cfg['depth']:<6} {cfg['desc']}"
            )
        print(f"\nOutput: {output_dir}")
        return {
            "dry_run": True,
            "n_configs": len(CONFIGS),
            "output_dir": str(output_dir),
            "configs": CONFIGS,
        }

    print(f"\n{'=' * 60}")
    print(
        f"  Batch GA Exploration — {len(CONFIGS)} configs, {parallel} parallel workers"
    )
    print(f"  Output: {output_dir}")
    print(f"{'=' * 60}\n")

    t_start = time.time()
    processes = []

    for idx, cfg in enumerate(CONFIGS):
        print(f"  Launch [{idx + 1}/{len(CONFIGS)}] {cfg['name']} — {cfg['desc']}")
        proc = subprocess.Popen(
            [sys.executable, str(worker), str(idx), str(output_dir)],
            cwd=Path.cwd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        processes.append((idx, cfg["name"], proc))

        # Throttle: wait for a slot if at limit
        running = [p for p in processes if p[2].poll() is None]
        while len(running) >= parallel:
            time.sleep(2)
            running = [p for p in processes if p[2].poll() is None]

    # Wait for all remaining processes
    print(f"\n  Waiting for {len(processes)} workers to complete...")
    completed = []
    for idx, name, proc in processes:
        stdout, _ = proc.communicate()
        # Print last line of output (contains COMPLETE or ERROR)
        lines = stdout.strip().split("\n") if stdout else []
        for line in lines:
            if "COMPLETE" in line or "ERROR" in line:
                print(f"    {line}")
        completed.append((idx, name, proc.returncode))

    t_end = time.time()
    elapsed = t_end - t_start
    print(f"\n  All workers finished in {elapsed:.0f}s ({elapsed:.1f} min)")

    # Report failures
    failures = [(n, c) for i, n, c in completed if c != 0]
    if failures:
        print(f"\n  ❌ {len(failures)} FAILED:")
        for name, code in failures:
            print(f"    {name} (exit code {code})")

    # Build and print leaderboard
    all_results = load_results(output_dir)
    leaderboard = build_leaderboard(all_results)
    print_report(all_results, leaderboard)

    # Save leaderboard
    lb_path = output_dir / "leaderboard.json"
    with open(lb_path, "w") as f:
        json.dump(leaderboard, f, indent=2, default=str)
    print(f"\n  Leaderboard saved → {lb_path}")

    return {
        "dry_run": False,
        "output_dir": str(output_dir),
        "n_configs": len(CONFIGS),
        "n_completed": len(completed) - len(failures),
        "n_failed": len(failures),
        "failures": [(name, code) for name, code in failures],
        "elapsed_seconds": elapsed,
        "leaderboard_path": str(lb_path),
        "leaderboard_top": leaderboard[:25],
    }


def load_results(output_dir: Path) -> list[dict]:
    """Load all result JSONs from output directory."""
    results = []
    for p in sorted(output_dir.glob("*.json")):
        if p.name == "leaderboard.json":
            continue
        try:
            with open(p) as f:
                results.append(json.load(f))
        except Exception as e:
            print(f"  ⚠ Failed to load {p.name}: {e}")
    return results


def build_leaderboard(results: list[dict]) -> list[dict]:
    """Build unified leaderboard ranked by |IC_IR|."""
    entries = []
    for res in results:
        cfg = res.get("config", {})
        for factor in res.get("best_factors", [])[:3]:
            entries.append(
                {
                    "config": cfg.get("name", "?"),
                    "desc": cfg.get("desc", ""),
                    "expression": factor["expression"],
                    "fitness": factor.get("fitness", 0),
                    "ic_ir": factor.get("ic_ir", 0),
                    "ic_mean": factor.get("ic_mean", 0),
                    "horizon": cfg.get("horizon", 1),
                    "period": f"{cfg.get('start', '?')}→{cfg.get('end', '?')}",
                    "n_factors": len(cfg.get("factors", [])),
                    "depth": cfg.get("depth", 6),
                }
            )
    entries.sort(
        key=lambda e: abs(e["ic_ir"]) if e["ic_ir"] != 0 else e["fitness"], reverse=True
    )
    return entries


def print_report(results: list[dict], leaderboard: list[dict]) -> None:
    """Print comprehensive report with leaderboard and robustness analysis."""
    print(f"\n{'=' * 80}")
    print("  BATCH GA EXPLORATION — FINAL REPORT")
    print(f"{'=' * 80}")

    # Config summary
    print(f"\n  Configs completed: {len(results)}")
    for res in results:
        cfg = res.get("config", {})
        name = cfg.get("name", "?")
        error = res.get("error")
        elapsed = res.get("elapsed", 0)
        n_factors = len(res.get("best_factors", []))
        panel_shape = res.get("panel_shape", ["?", "?"])
        if error:
            print(f"  ❌ {name:<25} ERROR: {error}")
        else:
            gen_run = res.get("n_generations_run", 0)
            mid = " (early stop)" if res.get("early_stopped") else ""
            print(
                f"  ✅ {name:<25} {n_factors:>2} factors | {elapsed:>5.0f}s | panel {panel_shape[0]:>5}×{panel_shape[1]:>2} | {gen_run} gens{mid}"
            )

    # Global leaderboard
    print(f"\n{'─' * 80}")
    print("  GLOBAL LEADERBOARD — Top 25 Factor Expressions")
    print(f"{'─' * 80}")
    print(
        f"  {'Rank':<5} {'Config':<20} {'Expression':<48} {'IC_IR':<8} {'IC':<8} {'H':<3}"
    )
    print(f"  {'─' * 5} {'─' * 20} {'─' * 48} {'─' * 8} {'─' * 8} {'─' * 3}")
    for i, e in enumerate(leaderboard[:25]):
        rank = i + 1
        h = f"T+{e['horizon']}"
        print(
            f"  {rank:<5} {e['config']:<20} {e['expression']:<48} {e['ic_ir']:<8.4f} {e['ic_mean']:<8.4f} {h:<3}"
        )

    # Best per category
    print(f"\n{'─' * 80}")
    print("  BEST PER EXPERIMENT CATEGORY")
    print(f"{'─' * 80}")
    categories = {
        "Factor Subset (A1-A4)": [
            e for e in leaderboard if e["config"].startswith("A")
        ],
        "Time Period (B1-B3)": [e for e in leaderboard if e["config"].startswith("B")],
        "Return Horizon (C1-C2)": [
            e for e in leaderboard if e["config"].startswith("C")
        ],
        "Complexity (D1)": [e for e in leaderboard if e["config"].startswith("D")],
    }
    for cat_name, entries in categories.items():
        top = entries[:2] if entries else []
        if not top:
            continue
        print(f"\n  [{cat_name}]")
        for e in top:
            print(
                f"    {e['expression']:<50} IC_IR={e['ic_ir']:<8.4f} IC={e['ic_mean']:<8.4f}  ({e['config']}, {e['period']})"
            )

    # Robustness — expressions that appear in 2+ configs
    expr_counts: dict[str, dict] = {}
    for e in leaderboard:
        expr = e["expression"]
        if expr not in expr_counts:
            expr_counts[expr] = {"configs": [], "ic_irs": [], "ic_means": []}
        expr_counts[expr]["configs"].append(e["config"])
        expr_counts[expr]["ic_irs"].append(e["ic_ir"])
        expr_counts[expr]["ic_means"].append(e["ic_mean"])

    multi = {k: v for k, v in expr_counts.items() if len(v["configs"]) >= 2}
    if multi:
        sorted_multi = sorted(
            multi.items(),
            key=lambda x: max(abs(v) for v in x[1]["ic_irs"]),
            reverse=True,
        )
        print(f"\n{'─' * 80}")
        print("  ROBUSTNESS — Expressions found in 2+ configs")
        print(f"{'─' * 80}")
        for expr, data in sorted_multi[:10]:
            avg_ic_ir = sum(data["ic_irs"]) / len(data["ic_irs"])
            cfgs = ", ".join(data["configs"])
            print(f"  ⭐ {expr:<50} avg_IC_IR={avg_ic_ir:<7.4f}  [{cfgs}]")
    else:
        print("\n  (No expression appeared in multiple configs)")
