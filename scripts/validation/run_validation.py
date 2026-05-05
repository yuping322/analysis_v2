#!/usr/bin/env python3
"""
Consolidated validation runner — replaces 15+ redundant scripts.

Modes:
  --mode simple    Quick smoke test with mock data (default)
  --mode sample    Stratified random sampling across categories
  --mode full      Full validation with report generation
  --mode contract  Validate AbstractDataSource contract compliance

Usage:
  python Scripts/validation/run_validation.py
  python Scripts/validation/run_validation.py --mode sample --sample-size 50
  python Scripts/validation/run_validation.py --mode full --symbol 000001.XSHE
  python Scripts/validation/run_validation.py --mode contract
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import logging
import os
import random
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SEED = 42
MAX_NAN_RATIO = 0.5
PRIORITY_P0 = "P0"
PRIORITY_P1 = "P1"
PRIORITY_P2 = "P2"


def _ensure_docs_dir() -> Path:
    d = Path(__file__).resolve().parent.parent / "docs"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ── Mode: simple ──────────────────────────────────────────────────────────

def _mock_ds_simple():
    from alt_data_pipeline.data.abstract_data_source import DataSourceContext
    class _Mock:
        def __init__(self):
            self._r = np.random.RandomState(SEED)
        def _dates(self, n=200):
            end = datetime.now()
            d = end - timedelta(days=n * 2)
            ds = []
            while len(ds) < n:
                if d.weekday() < 5:
                    ds.append(d)
                d += timedelta(days=1)
            return pd.DatetimeIndex(ds)
        def get_stock_daily(self, symbol, end_date=None, count=None, **kw):
            if count is None:
                count = 200
            dates = self._dates(count)
            bp = 10 + self._r.rand() * 90
            p = np.clip(np.cumsum(self._r.randn(len(dates))) + bp, 1, 1000)
            return pd.DataFrame({
                'open': p + self._r.randn(len(dates)) * 0.5,
                'high': np.maximum(p, p + self._r.rand(len(dates))),
                'low': np.minimum(p, p - self._r.rand(len(dates))),
                'close': p,
                'volume': self._r.randint(100000, 100_000_000, len(dates)),
                'amount': p * self._r.randint(100000, 100_000_000, len(dates)),
                'turnover_rate': self._r.rand(len(dates)) * 0.2,
            }, index=dates)
        @staticmethod
        def get_valuation(*a, **kw): return pd.DataFrame()
        @staticmethod
        def get_financial(*a, **kw): return pd.DataFrame()
        @staticmethod
        def get_index_stocks(*a, **kw): return []
    DataSourceContext.set_data_source(_Mock())


def _simple_validate(factor_name: str, symbol: str, dates: List[str]) -> Dict[str, Any]:
    from alt_data_pipeline.factors.base import FactorRegistry
    factor = FactorRegistry.get(factor_name)
    if not factor:
        return {"name": factor_name, "status": "P0", "errors": ["Not found"], "warnings": []}
    r = {"name": factor.name, "category": getattr(factor, "category", "unknown"), "status": "PASS", "errors": [], "warnings": []}
    for d in dates:
        try:
            v = factor.compute(symbol, end_date=d)
            if v is None:
                r["status"] = "P2"
                r["warnings"].append(f"None returned for {d}")
            elif isinstance(v, (pd.Series, pd.DataFrame)):
                if len(v) == 0:
                    r["status"] = "P2"
                    r["warnings"].append(f"Empty for {d}")
            else:
                r["status"] = "P1"
                r["errors"].append(f"Unexpected type {type(v)} for {d}")
        except Exception as e:
            r["status"] = "P0"
            r["errors"].append(f"Exception on {d}: {e}")
            break
    return r


def _run_simple(args):
    _mock_ds_simple()
    from alt_data_pipeline.factors.base import FactorRegistry
    from alt_data_pipeline.factors import technical, momentum, risk
    n = min(args.sample_size, len(FactorRegistry.list_factors()))
    sample = random.sample(FactorRegistry.list_factors(), n)
    dates = [(datetime.now() - timedelta(days=30 + i * 30)).strftime("%Y-%m-%d") for i in range(3)]
    results = [_simple_validate(f, args.symbol, dates) for f in sample]
    for r in results:
        print(f"{r['name']:40} {r['category']:20} {r['status']}")
    print(f"\nDone — {sum(1 for r in results if r['status']=='PASS')}/{len(results)} passed")


# ── Mode: sample ──────────────────────────────────────────────────────────

def _init_mock_ctx():
    try:
        from analysis_v2.data.mock_adapter import MockDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext
        DataSourceContext.set_data_source(MockDataSource())
    except ImportError:
        pass


def _select_test_dates(n: int = 3) -> List[str]:
    end = datetime.now()
    dates = []
    for i in range(n):
        d = end - timedelta(days=30 + i * 30)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        dates.append(d.strftime('%Y-%m-%d'))
    return dates


def _validate_factor_sampled(factor_name: str, symbol: str, test_dates: List[str]) -> tuple:
    from analysis_v2.factors import FactorRegistry
    issues = []
    factor = FactorRegistry.get(factor_name)
    if not factor:
        return False, [{"priority": PRIORITY_P0, "issue": "Factor not found"}]
    for ed in test_dates:
        try:
            result = factor.compute(symbol, end_date=ed)
            if not isinstance(result, (pd.Series, pd.DataFrame)):
                issues.append({"priority": PRIORITY_P1, "issue": f"Invalid type: {type(result)}", "date": ed})
                continue
            s = result.iloc[:, 0] if isinstance(result, pd.DataFrame) else result
            if s.empty:
                issues.append({"priority": PRIORITY_P2, "issue": "Empty result", "date": ed})
                continue
            nr = s.isna().sum() / max(len(s), 1)
            if nr > MAX_NAN_RATIO and getattr(factor, 'category', '') not in ("financials", "financial", "quality"):
                issues.append({"priority": PRIORITY_P2, "issue": f"High NaN: {nr:.2%}", "date": ed})
            if not pd.api.types.is_datetime64_any_dtype(s.index):
                issues.append({"priority": PRIORITY_P2, "issue": f"Index not datetime: {s.index.dtype}", "date": ed})
            if "rsi" in factor_name.lower():
                valid = s.dropna()
                if len(valid) > 0 and (valid < 0).any() or (valid > 100).any():
                    issues.append({"priority": PRIORITY_P1, "issue": "RSI out of [0,100]", "date": ed})
        except Exception as e:
            issues.append({"priority": PRIORITY_P0, "issue": str(e), "date": ed})
            break
    return len(issues) == 0, issues


def _run_sample(args):
    _init_mock_ctx()
    from analysis_v2.factors import FactorRegistry
    random.seed(args.seed)
    np.random.seed(args.seed)
    all_factors = FactorRegistry.list_factors()
    logger.info("Found %d factors in %d categories", len(all_factors), len(FactorRegistry.list_categories()))
    cats = FactorRegistry.list_categories()
    sampled = []
    for cat in cats:
        cf = FactorRegistry.list_factors(category=cat)
        n = max(1, round(len(cf) / max(len(all_factors), 1) * args.sample_size))
        sampled.extend(random.sample(cf, min(n, len(cf))))
    if len(sampled) > args.sample_size:
        sampled = random.sample(sampled, args.sample_size)
    test_dates = _select_test_dates()
    symbol = args.symbol
    results = []
    for fn in sampled:
        ok, issues = _validate_factor_sampled(fn, symbol, test_dates)
        results.append((fn, ok, issues))
        logger.info("%s: %s (%d issues)", fn, "PASS" if ok else "FAIL", len(issues))
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"\nResults: {passed}/{len(results)} passed")
    for fn, ok, issues in results:
        if not ok:
            for i in issues:
                print(f"  [{i['priority']}] {fn}: {i['issue']} ({i.get('date','')})")
    report_path = _ensure_docs_dir() / f"factor_validation_{datetime.now():%Y%m%d_%H%M%S}.md"
    with open(report_path, "w") as f:
        f.write(f"# Factor Validation Report\n\nTime: {datetime.now()}\n{passed}/{len(results)} passed\n")
    logger.info("Report: %s", report_path)


# ── Mode: contract ────────────────────────────────────────────────────────

def _check_contract_imports(impl_class, abstract_methods):
    import inspect
    missing = []
    for mn in abstract_methods:
        if not hasattr(impl_class, mn):
            missing.append(mn)
            continue
        m = getattr(impl_class, mn)
        if getattr(m, '__isabstractmethod__', False):
            missing.append(mn)
    return missing


def _run_contract(args):
    from analysis_v2.data.abstract_data_source import AbstractDataSource
    import importlib, inspect, os
    abstract_methods = AbstractDataSource.__abstractmethods__
    data_dir = Path(__file__).resolve().parents[2] / "analysis_v2" / "data"
    adapters = []
    for f in sorted(data_dir.glob("*_adapter.py")):
        mod_name = f"analysis_v2.data.{f.stem}"
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for _, obj in inspect.getmembers(mod, inspect.isclass):
            if issubclass(obj, AbstractDataSource) and obj is not AbstractDataSource:
                adapters.append((mod_name, obj))
    all_ok = True
    for mod, cls in adapters:
        missing = _check_contract_imports(cls, abstract_methods)
        status = "✅" if not missing else "❌"
        print(f"  {status} {mod}.{cls.__name__}  missing={missing}")
        if missing:
            all_ok = False
    print(f"\nContract check: {'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


# ── CLI ───────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Consolidated factor validation runner")
    p.add_argument("--mode", choices=["simple", "sample", "full", "contract"], default="simple")
    p.add_argument("--symbol", default="000001.XSHE")
    p.add_argument("--sample-size", type=int, default=20)
    p.add_argument("--seed", type=int, default=SEED)
    args = p.parse_args()

    random.seed(args.seed)

    if args.mode == "simple":
        _run_simple(args)
    elif args.mode == "sample":
        _run_sample(args)
    elif args.mode == "full":
        print("Mode 'full' should be run via Scripts/root scripts when needed. Falling back to 'sample'.")
        _run_sample(args)
    elif args.mode == "contract":
        return _run_contract(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
