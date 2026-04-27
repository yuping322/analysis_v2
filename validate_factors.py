#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册因子中随机抽样，验证其计算是否正常。
发现运行时的崩溃、NaN 泛滥、时间对齐等问题。
"""
import sys
import os
import random
import traceback
from datetime import datetime, timedelta
from collections import defaultdict

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np

# Initialize mock data source
from analysis_v2.data.mock_adapter import init_mock_data_source
init_mock_data_source(seed=42)

# Import factor registry - this triggers all factor registrations
from analysis_v2.factors.base import FactorRegistry, FactorBase

def main():
    random.seed(42)

    # ── Step 1: Explore factor registry ──
    all_factors = FactorRegistry.list_factors()
    categories = FactorRegistry.list_categories()

    print(f"Total registered factors: {len(all_factors)}")
    print(f"Categories: {sorted(categories)}")

    # Build category -> factors mapping
    category_map = defaultdict(list)
    for name in all_factors:
        factor = FactorRegistry.get(name)
        if factor:
            cat = factor.category or "unknown"
            category_map[cat].append(name)

    print("\nFactors per category:")
    for cat in sorted(category_map.keys()):
        print(f"  {cat}: {len(category_map[cat])}")

    # ── Step 2: Random sampling ──
    # Select 20 factors from different categories
    sampled_factors = []
    cats_sorted = sorted(category_map.keys())

    # Stratified sampling: at least 1 from each category with factors
    for cat in cats_sorted:
        factors_in_cat = category_map[cat]
        if len(factors_in_cat) <= 2:
            sampled_factors.extend(factors_in_cat)
        else:
            n_from_cat = min(3, max(1, int(20 * len(factors_in_cat) / len(all_factors))))
            selected = random.sample(factors_in_cat, n_from_cat)
            sampled_factors.extend(selected)

    # Cap at 20
    if len(sampled_factors) > 20:
        sampled_factors = random.sample(sampled_factors, 20)

    # Remove duplicates
    sampled_factors = list(dict.fromkeys(sampled_factors))

    # If still less than 20, fill from remaining
    remaining = [f for f in all_factors if f not in sampled_factors]
    while len(sampled_factors) < 20 and remaining:
        sampled_factors.append(random.choice(remaining))
        remaining = [f for f in remaining if f not in sampled_factors]

    print(f"\nSampled {len(sampled_factors)} factors for validation:")
    for f in sampled_factors:
        factor = FactorRegistry.get(f)
        cat = factor.category if factor else "?"
        print(f"  [{cat}] {f}")

    # ── Step 3: Select test dates ──
    test_dates = ["2026-03-20", "2026-02-13", "2025-12-15"]
    test_symbol = "000001.XSHE"

    print(f"\nTest symbol: {test_symbol}")
    print(f"Test dates: {test_dates}")

    # ── Step 4: Execute factor computation ──
    results = []
    issues_p0 = []  # Crashes
    issues_p1 = []  # Value/type errors
    issues_p2 = []  # Boundary issues

    for factor_name in sampled_factors:
        for test_date in test_dates:
            result_entry = {
                "factor": factor_name,
                "date": test_date,
                "status": "OK",
                "return_type": None,
                "length": 0,
                "nan_ratio": 0.0,
                "min_val": None,
                "max_val": None,
                "issue": None,
                "issue_detail": None,
                "priority": None,
            }

            factor = FactorRegistry.get(factor_name)
            if factor is None:
                result_entry["status"] = "NOT_FOUND"
                result_entry["issue"] = "Factor not found in registry"
                result_entry["priority"] = "P0"
                issues_p0.append(result_entry.copy())
                results.append(result_entry)
                continue

            try:
                computed = factor.compute(test_symbol, end_date=test_date)

                # Check return type
                if isinstance(computed, pd.DataFrame):
                    result_entry["return_type"] = "DataFrame"
                    if computed.empty:
                        result_entry["status"] = "EMPTY"
                        result_entry["issue"] = "Returned empty DataFrame"
                        result_entry["priority"] = "P2"
                        issues_p2.append(result_entry.copy())
                    else:
                        result_entry["length"] = len(computed)
                        nan_ratio = computed.isna().sum().sum() / (computed.shape[0] * computed.shape[1]) if computed.shape[0] > 0 else 1.0
                        result_entry["nan_ratio"] = round(nan_ratio, 4)
                        result_entry["min_val"] = float(computed.min().min()) if not computed.empty else None
                        result_entry["max_val"] = float(computed.max().max()) if not computed.empty else None

                        # Check for NaN flooding (except for financial factors)
                        is_financial = factor.category in ("financials", "financial")
                        if nan_ratio > 0.5 and not is_financial:
                            result_entry["status"] = "HIGH_NAN"
                            result_entry["issue"] = f"NaN ratio {nan_ratio:.1%} exceeds 50%"
                            result_entry["priority"] = "P2"
                            issues_p2.append(result_entry.copy())
                        elif computed.shape[1] > 100:
                            # Unusually many columns
                            result_entry["status"] = "EXCESSIVE_COLUMNS"
                            result_entry["issue"] = f"Too many columns: {computed.shape[1]}"
                            result_entry["priority"] = "P2"
                            issues_p2.append(result_entry.copy())
                        else:
                            result_entry["status"] = "OK"

                elif isinstance(computed, pd.Series):
                    result_entry["return_type"] = "Series"
                    if computed.empty:
                        result_entry["status"] = "EMPTY"
                        result_entry["issue"] = "Returned empty Series"
                        result_entry["priority"] = "P2"
                        issues_p2.append(result_entry.copy())
                    else:
                        result_entry["length"] = len(computed)
                        nan_ratio = computed.isna().sum() / len(computed) if len(computed) > 0 else 1.0
                        result_entry["nan_ratio"] = round(nan_ratio, 4)
                        result_entry["min_val"] = float(computed.min()) if len(computed) > 0 else None
                        result_entry["max_val"] = float(computed.max()) if len(computed) > 0 else None

                        # Check for NaN flooding
                        is_financial = factor.category in ("financials", "financial")
                        if nan_ratio > 0.5 and not is_financial:
                            result_entry["status"] = "HIGH_NAN"
                            result_entry["issue"] = f"NaN ratio {nan_ratio:.1%} exceeds 50%"
                            result_entry["priority"] = "P2"
                            issues_p2.append(result_entry.copy())
                        else:
                            # Check value range for known bounded factors
                            name_lower = factor_name.lower()
                            if "rsi" in name_lower or "stoch" in name_lower or "willr" in name_lower:
                                # RSI and Stochastic should be 0-100
                                valid_min = computed.min()
                                valid_max = computed.max()
                                if valid_max > 105 or valid_min < -5:
                                    result_entry["status"] = "OUT_OF_RANGE"
                                    result_entry["issue"] = f"RSI-like factor out of 0-100 range: [{valid_min:.2f}, {valid_max:.2f}]"
                                    result_entry["priority"] = "P1"
                                    issues_p1.append(result_entry.copy())
                            elif "cci" in name_lower:
                                # CCI is typically -200 to +200
                                valid_max = computed.max()
                                if abs(valid_max) > 500:
                                    result_entry["status"] = "OUT_OF_RANGE"
                                    result_entry["issue"] = f"CCI-like factor exceeds ±500: max={valid_max:.2f}"
                                    result_entry["priority"] = "P2"
                                    issues_p2.append(result_entry.copy())
                            else:
                                result_entry["status"] = "OK"

                else:
                    result_entry["return_type"] = type(computed).__name__
                    result_entry["status"] = "WRONG_TYPE"
                    result_entry["issue"] = f"Unexpected return type: {type(computed).__name__}"
                    result_entry["priority"] = "P1"
                    issues_p1.append(result_entry.copy())

                # Check index type for Series
                if isinstance(computed, (pd.Series, pd.DataFrame)) and not (
                    isinstance(computed, pd.DataFrame) and computed.empty
                ):
                    idx = computed.index if isinstance(computed, pd.Series) else computed.index
                    if not isinstance(idx, pd.DatetimeIndex):
                        result_entry["status"] = "BAD_INDEX"
                        result_entry["issue"] = f"Index is not DatetimeIndex: {type(idx).__name__}"
                        result_entry["priority"] = "P2"
                        issues_p2.append(result_entry.copy())

            except Exception as e:
                result_entry["status"] = "ERROR"
                result_entry["issue"] = f"{type(e).__name__}: {str(e)[:200]}"
                result_entry["issue_detail"] = traceback.format_exc()[:500]
                result_entry["priority"] = "P0"
                issues_p0.append(result_entry.copy())

            results.append(result_entry)

    # ── Step 5: Generate summary statistics ──
    total_tests = len(results)
    ok_count = sum(1 for r in results if r["status"] == "OK")
    error_count = sum(1 for r in results if r["status"] == "ERROR")
    empty_count = sum(1 for r in results if r["status"] == "EMPTY")
    high_nan_count = sum(1 for r in results if r["status"] == "HIGH_NAN")
    out_of_range_count = sum(1 for r in results if r["status"] == "OUT_OF_RANGE")
    other_count = total_tests - ok_count - error_count - empty_count - high_nan_count - out_of_range_count

    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total factor-date combinations tested: {total_tests}")
    print(f"  OK: {ok_count} ({ok_count/total_tests*100:.1f}%)")
    print(f"  ERROR (P0): {error_count}")
    print(f"  EMPTY (P2): {empty_count}")
    print(f"  HIGH_NAN (P2): {high_nan_count}")
    print(f"  OUT_OF_RANGE (P1): {out_of_range_count}")
    print(f"  Other: {other_count}")

    print(f"\nP0 Issues (Crashes/Exceptions): {len(issues_p0)}")
    for issue in issues_p0:
        print(f"  - [{issue['factor']}] ({issue['date']}): {issue['issue']}")

    print(f"\nP1 Issues (Value/Type Errors): {len(issues_p1)}")
    for issue in issues_p1:
        print(f"  - [{issue['factor']}] ({issue['date']}): {issue['issue']}")

    print(f"\nP2 Issues (Boundary/NaN): {len(issues_p2)}")
    for issue in issues_p2:
        print(f"  - [{issue['factor']}] ({issue['date']}): {issue['issue']}")

    # ── Step 6: Coverage analysis ──
    print(f"\nCategory coverage:")
    tested_cats = set()
    for r in results:
        factor = FactorRegistry.get(r["factor"])
        if factor:
            tested_cats.add(factor.category)
    all_cats = set(FactorRegistry.list_categories())
    print(f"  Tested: {sorted(tested_cats)}")
    print(f"  Missing: {sorted(all_cats - tested_cats)}")
    print(f"  Coverage: {len(tested_cats)}/{len(all_cats)} ({len(tested_cats)/max(len(all_cats),1)*100:.1f}%)")

    return results, {
        "total_tests": total_tests,
        "ok_count": ok_count,
        "error_count": error_count,
        "empty_count": empty_count,
        "high_nan_count": high_nan_count,
        "out_of_range_count": out_of_range_count,
        "p0_count": len(issues_p0),
        "p1_count": len(issues_p1),
        "p2_count": len(issues_p2),
        "category_coverage": f"{len(tested_cats)}/{len(all_cats)}",
        "total_factors": len(all_factors),
        "sampled_count": len(sampled_factors),
        "categories": sorted(categories),
    }

if __name__ == "__main__":
    results, summary = main()

    # Save results to JSON for report generation
    import json
    output_dir = os.path.dirname(os.path.abspath(__file__))
    json_path = os.path.join(output_dir, "validation_results.json")
    with open(json_path, "w") as f:
        json.dump({
            "results": results,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }, f, indent=2, default=str)
    print(f"\nResults saved to: {json_path}")
