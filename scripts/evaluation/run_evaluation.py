#!/usr/bin/env python3
"""
Consolidated evaluation runner — replaces 5+ redundant scripts.

Subcommands:
  edge-cases   Run edge-case tests (type pollution, missing data, div by zero)
  report       Generate validation report (factor listing by category)
  evaluate     Factor evaluation (delegates to CLI — see note)

Usage:
  python Scripts/evaluation/run_evaluation.py edge-cases
  python Scripts/evaluation/run_evaluation.py report --sample-size 30
  python Scripts/evaluation/run_evaluation.py evaluate --help
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import logging
import random
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

DOCS_DIR = Path(__file__).resolve().parent.parent / "docs"


# ═══════════════════════════════════════════════════════════════════════════
# edge-cases
# ═══════════════════════════════════════════════════════════════════════════

class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.results: List[Tuple[str, bool, str]] = []

    def add(self, name: str, ok: bool, msg: str = ""):
        if ok:
            self.passed += 1
        else:
            self.failed += 1
        self.results.append((name, ok, msg))
        print(f"  {'✓' if ok else '✗'} {name}  {msg}")

    def summary(self):
        print(f"\n{'='*50}\nPassed: {self.passed}  Failed: {self.failed}\n{'='*50}")
        return self.failed == 0


def _run_edge_cases():
    tr = TestResults()

    # 1. Type pollution — string column
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    series_str = pd.Series([100.0, 101.0, "invalid", 103.0] + [105.0]*16, index=dates)
    try:
        r = series_str.rolling(5).mean()
        tr.add("MA_strings", True, f"dtype={r.dtype}")
    except Exception as e:
        tr.add("MA_strings", False, str(e))

    # 2. Type pollution — booleans
    dates2 = pd.date_range("2024-01-01", periods=30, freq="D")
    data = np.random.randn(30) * 10 + 100
    data[5:10] = True
    try:
        r = pd.Series(data, index=dates2).ewm(span=10, adjust=False).mean()
        tr.add("EMA_booleans", True, f"ok, len={len(r)}")
    except Exception as e:
        tr.add("EMA_booleans", False, str(e))

    # 3. RSI with mixed types
    try:
        close = pd.Series(np.where(np.arange(50) % 7 == 0, "x", 100 + np.cumsum(np.random.randn(50))))
        delta = pd.to_numeric(close, errors='coerce').diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        tr.add("RSI_mixed_types", True, f"NaN={rsi.isna().sum()}")
    except Exception as e:
        tr.add("RSI_mixed_types", False, str(e))

    # 4. Missing data — 90% sparse
    dates3 = pd.date_range("2024-01-01", periods=100, freq="D")
    mask = np.random.choice([True, False], size=100, p=[0.9, 0.1])
    prices = np.where(mask, np.nan, 100 + np.cumsum(np.random.randn(100)))
    close = pd.Series(prices, index=dates3)
    try:
        r = close.pct_change().rolling(20).std()
        tr.add("Vol_90pct_missing", True, f"valid={r.notna().sum()}")
    except Exception as e:
        tr.add("Vol_90pct_missing", False, str(e))

    # 5. Division by zero — RSI with flat prices
    flat = pd.Series([100.0] * 30, index=pd.date_range("2024-01-01", periods=30, freq="D"))
    try:
        delta = flat.diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = 100 - 100 / (1 + rs)
        has_inf = np.isinf(rsi).any()
        tr.add("RSI_flat_price", not has_inf, f"inf={has_inf}")
    except Exception as e:
        tr.add("RSI_flat_price", False, str(e))

    # 6. Memory — large loop
    import gc
    try:
        gc.collect()
        objs = [{'data': np.random.randn(100), 'frame': pd.DataFrame(np.random.randn(100, 5))} for _ in range(5000)]
        del objs
        gc.collect()
        tr.add("Memory_alloc", True, "5k objects allocated and freed")
    except Exception as e:
        tr.add("Memory_alloc", False, str(e))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = DOCS_DIR / f"edge_case_test_{ts}.md"
    DOCS_DIR.mkdir(exist_ok=True)
    with open(report, "w") as f:
        f.write("# Edge Case Test Report\n\n")
        for name, ok, msg in tr.results:
            f.write(f"- {'✓' if ok else '✗'} {name}: {msg}\n")
        f.write(f"\nPassed: {tr.passed}  Failed: {tr.failed}\n")
    logger.info("Report: %s", report)
    return 0 if tr.failed == 0 else 1


# ═══════════════════════════════════════════════════════════════════════════
# report
# ═══════════════════════════════════════════════════════════════════════════

def _generate_report(args):
    try:
        from analysis_v2.factors import FactorRegistry
    except ImportError:
        print("FactorRegistry not available. Generating stub report.")
        print("Run this from the project root with proper imports.")
        return 1
    all_factors = []
    for name in FactorRegistry.list_factors():
        f = FactorRegistry.get(name)
        if f:
            all_factors.append({"name": name, "category": getattr(f, "category", "unknown"), "description": getattr(f, "description", "")})
    random.seed(args.seed)
    categories: Dict[str, List[dict]] = {}
    for f in all_factors:
        categories.setdefault(f["category"] or "other", []).append(f)
    sampled = set()
    for cat, flist in categories.items():
        n = max(1, round(len(flist) / max(len(all_factors), 1) * args.sample_size))
        for f in random.sample(flist, min(n, len(flist))):
            sampled.add(f["name"])
    sample = [f for f in all_factors if f["name"] in sampled][:args.sample_size]
    print(f"Total factors: {len(all_factors)}")
    print(f"Sampled: {len(sample)}")
    for f in sample:
        print(f"  {f['name']:40} {f['category']:20} {f.get('description','')[:60]}")
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = DOCS_DIR / f"factor_validation_{ts}.md"
    DOCS_DIR.mkdir(exist_ok=True)
    with open(report, "w") as f:
        f.write(f"# Factor Validation Report\n\nTotal: {len(all_factors)}  Sampled: {len(sample)}\n\n")
    logger.info("Report: %s", report)
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# evaluate (delegation)
# ═══════════════════════════════════════════════════════════════════════════

def _run_evaluate(args):
    print("""
Note: Factor evaluation is now handled by the CLI:
    python -m analysis_v2.cli evaluate [options]

This deprecated runner only finds ~44 factors. The CLI finds all 1200+.
""".strip())
    return 0


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Consolidated evaluation runner")
    sub = p.add_subparsers(dest="subcommand", required=True)

    p_edge = sub.add_parser("edge-cases")
    p_edge.set_defaults(func=_run_edge_cases)

    p_rep = sub.add_parser("report")
    p_rep.add_argument("--sample-size", type=int, default=20)
    p_rep.add_argument("--seed", type=int, default=42)
    p_rep.set_defaults(func=_generate_report)

    p_eval = sub.add_parser("evaluate")
    p_eval.set_defaults(func=_run_evaluate)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
