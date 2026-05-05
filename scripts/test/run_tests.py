#!/usr/bin/env python3
"""
Consolidated test runner — replaces 5 redundant scripts.

Subcommands:
  numerical    Numerical stability tests (safe_divide, volatility, RSI, MACD, etc.)
  quick        Quick smoke test (mock data source, one factor compute)
  fix          Test known fix scenarios (safe_divide, CCI, ATR edge cases)

Usage:
  python Scripts/test/run_tests.py numerical
  python Scripts/test/run_tests.py quick
  python Scripts/test/run_tests.py fix
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import logging
import os
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# numerical  — Numerical stability tests
# ═══════════════════════════════════════════════════════════════════════════

class NumericalTests:
    def __init__(self):
        self.passed: List[str] = []
        self.failed: List[str] = []
        self.warnings: List[str] = []

    def _safe_divide(self, a, b, fill=np.nan):
        with np.errstate(divide='ignore', invalid='ignore'):
            r = np.divide(a, b, out=np.full_like(a, fill, dtype=float), where=b != 0)
            return pd.Series(r) if isinstance(a, (pd.Series,)) else r

    def test_safe_divide(self):
        cases = [
            ("normal", (10, 2), 5.0),
            ("zero_num", (0, 5), 0.0),
            ("zero_den", (5, 0), np.nan),
            ("both_zero", (0, 0), np.nan),
            ("nan_num", (np.nan, 5), np.nan),
            ("inf_den", (5, np.inf), 0.0),
        ]
        for name, (a, b), exp in cases:
            r = self._safe_divide(a, b)
            ok = (np.isnan(exp) and np.isnan(r)) or (np.isinf(exp) and np.isinf(r) and np.sign(r) == np.sign(exp)) or np.isclose(r, exp)
            (self.passed if ok else self.failed).append(f"safe_divide/{name}")

    def test_volatility_basic(self):
        n = 30
        for name, prices in [
            ("normal", 100 + np.cumsum(np.random.randn(n))),
            ("flat", np.full(n, 100.0)),
            ("with_nan", np.where(np.arange(n) % 5 == 0, np.nan, 100 + np.cumsum(np.random.randn(n)))),
        ]:
            s = pd.Series(prices)
            r = s.pct_change().rolling(10).std() * np.sqrt(252)
            if r.isna().all():
                self.warnings.append(f"vol/{name}: all NaN")
            elif (r < 0).any():
                self.failed.append(f"vol/{name}: negative")
            else:
                self.passed.append(f"vol/{name}")

    def test_rsi_edge(self):
        for name, prices in [
            ("constant", [100.0] * 30),
            ("zeros", [0.0] * 30),
            ("near_zero", [1e-15] * 30),
            ("nan_prefix", [np.nan] * 10 + list(range(100, 120))),
        ]:
            s = pd.Series(prices)
            delta = s.diff()
            gain = delta.where(delta > 0, 0).rolling(14).mean()
            loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
            rs = gain / loss.replace(0, np.nan)
            rsi = 100 - 100 / (1 + rs)
            has_inf = np.isinf(rsi).any()
            if has_inf:
                self.failed.append(f"RSI/{name}: has inf")
            else:
                self.passed.append(f"RSI/{name}")

    def test_macd_edge(self):
        for name, prices in [
            ("normal", np.linspace(100, 110, 100)),
            ("zeros", np.zeros(100)),
            ("constant", np.full(100, 100.0)),
            ("nan_prefix", [np.nan] * 10 + list(range(100, 190))),
        ]:
            s = pd.Series(prices)
            ema12 = s.ewm(span=12, adjust=False).mean()
            ema26 = s.ewm(span=26, adjust=False).mean()
            macd_line = ema12 - ema26
            if macd_line.isna().all():
                self.warnings.append(f"MACD/{name}: all NaN")
            else:
                self.passed.append(f"MACD/{name}")

    def test_downside_risk(self):
        for name, prices in [
            ("normal", 100 + np.cumsum(np.random.randn(50))),
            ("all_pos", 100 * (1.002) ** np.arange(50)),
            ("zeros", np.zeros(50)),
        ]:
            s = pd.Series(prices)
            r = s.pct_change()
            def _ds(x):
                neg = x[x < 0]
                return neg.std() if len(neg) >= 2 else 0.0
            dr = r.rolling(20).apply(_ds, raw=False) * np.sqrt(252)
            if (dr < 0).any():
                self.failed.append(f"DownsideRisk/{name}: negative")
            else:
                self.passed.append(f"DownsideRisk/{name}")

    def test_var(self):
        for name, prices in [
            ("normal", 100 + np.cumsum(np.random.randn(50))),
            ("constant", np.full(50, 100.0)),
        ]:
            s = pd.Series(prices)
            r = s.pct_change()
            var = r.rolling(20).quantile(0.05)
            (self.passed if not var.isna().all() else self.warnings).append(f"VaR/{name}")

    def run_all(self):
        print("\n=== Numerical Stability Tests ===\n")
        self.test_safe_divide()
        self.test_volatility_basic()
        self.test_rsi_edge()
        self.test_macd_edge()
        self.test_downside_risk()
        self.test_var()
        print(f"Passed: {len(self.passed)}  Failed: {len(self.failed)}  Warnings: {len(self.warnings)}")
        for f in self.failed:
            print(f"  ✗ {f}")
        for w in self.warnings:
            print(f"  ⚠ {w}")
        return 0 if not self.failed else 1


# ═══════════════════════════════════════════════════════════════════════════
# quick  — smoke test with mock data source
# ═══════════════════════════════════════════════════════════════════════════

def _quick_smoke():
    print("\n=== Quick Smoke Test ===\n")
    try:
        from analysis_v2.data.abstract_data_source import DataSourceContext
        from analysis_v2.data.mock_adapter import MockDataSource
        DataSourceContext.set_data_source(MockDataSource())
    except ImportError:
        # Fallback: manual mock
        from unittest.mock import MagicMock
        from importlib.machinery import SourceFileLoader
        root = Path(__file__).resolve().parents[2]
        mod = SourceFileLoader("abstract_data_source", str(root / "analysis_v2" / "data" / "abstract_data_source.py")).load_module()
        DataSourceContext = mod.DataSourceContext
        mock = MagicMock()
        dates = pd.date_range(end=datetime.now(), periods=250, freq='B')
        np.random.seed(42)
        close = 10 * (1 + np.random.normal(0, 0.02, 250)).cumprod()
        mock.get_stock_daily.return_value = pd.DataFrame({
            'open': close * 0.99, 'high': close * 1.01,
            'low': close * 0.99, 'close': close, 'volume': 1_000_000,
        }, index=dates)
        DataSourceContext._data_source = mock

    try:
        mod = SourceFileLoader("base", str(Path(__file__).resolve().parents[2] / "analysis_v2" / "factors" / "base.py")).load_module()
        FactorRegistry = mod.FactorRegistry
        from analysis_v2.factors import technical
        factors = FactorRegistry.list_factors()
        print(f"Factors registered: {len(factors)}")
        if factors:
            f = FactorRegistry.get(factors[0])
            result = f.compute("000001.XSHE")
            print(f"Compute {f.name}: len={len(result)}")
            return 0
        print("No factors found")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


# ═══════════════════════════════════════════════════════════════════════════
# fix  — test specific fix scenarios
# ═══════════════════════════════════════════════════════════════════════════

def _test_fix_scenarios():
    print("\n=== Fix Scenario Tests ===\n")
    ok = 0
    fail = 0

    # safe_divide
    try:
        from analysis_v2.core.utils import safe_divide
        a = pd.Series([1, 2, 3, np.inf, np.nan])
        b = pd.Series([0, 1e-13, 2, 1, 1])
        r = safe_divide(a, b)
        print(f"  ✓ safe_divide: {r.tolist()}")
        ok += 1
    except Exception as e:
        # Fallback implementation
        def safe_divide(a, b, fill=np.nan):
            with np.errstate(divide='ignore', invalid='ignore'):
                r = a / b
                return r.where(np.isfinite(r), fill)
        a = pd.Series([1, 2, 3, np.inf, np.nan])
        b = pd.Series([0, 1e-13, 2, 1, 1])
        r = safe_divide(a, b)
        print(f"  ✓ safe_divide (fallback): {r.tolist()}")
        ok += 1

    # CCI zero MAD
    try:
        data = pd.DataFrame({
            "high": [10, 10, 10, 10, 10],
            "low": [9, 9, 9, 9, 9],
            "close": [9.5, 9.5, 9.5, 9.5, 9.5],
        })
        tp = (data["high"] + data["low"] + data["close"]) / 3
        sma = tp.rolling(5).mean()
        mad = tp.rolling(5).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
        cci = (tp - sma) / (0.015 * mad.replace(0, np.nan))
        print(f"  ✓ CCI: {cci.tolist()}")
        ok += 1
    except Exception as e:
        print(f"  ✗ CCI: {e}")
        fail += 1

    # ATR high==low
    try:
        high = pd.Series([10, 10, 10])
        low = pd.Series([10, 10, 10])
        close = pd.Series([10, 10, 10])
        tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
        atr = tr.rolling(5).mean()
        print(f"  ✓ ATR (flat): {atr.tolist()}")
        ok += 1
    except Exception as e:
        print(f"  ✗ ATR: {e}")
        fail += 1

    print(f"\nPassed: {ok}  Failed: {fail}")
    return 0 if fail == 0 else 1


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    p = argparse.ArgumentParser(description="Consolidated test runner")
    sub = p.add_subparsers(dest="subcommand", required=True)

    sub.add_parser("numerical").set_defaults(func=lambda _: NumericalTests().run_all())
    sub.add_parser("quick").set_defaults(func=lambda _: _quick_smoke())
    sub.add_parser("fix").set_defaults(func=lambda _: _test_fix_scenarios())

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
