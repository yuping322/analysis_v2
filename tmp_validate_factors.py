#!/usr/bin/env python3
import sys
import os
import random
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120


def get_trading_dates(start, end):
    from datetime import datetime, timedelta
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04",
        "2025-04-04", "2025-05-01", "2025-05-02", "2025-05-05",
        "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20",
        "2026-04-06", "2026-04-07",
        "2026-05-01", "2026-05-04", "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01", "2026-10-02", "2026-10-05", "2026-10-06", "2026-10-07",
    }
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    trading = []
    while current <= end_dt:
        if current.weekday() < 5:
            ds = current.strftime("%Y-%m-%d")
            if ds not in holidays:
                trading.append(ds)
        current += timedelta(days=1)
    return trading


def main():
    print("=== Factor Validation ===")

    from analysis_v2.factors.base import FactorRegistry
    from analysis_v2.data.mock_adapter import MockDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    import numpy as np
    import pandas as pd

    random.seed(RANDOM_SEED)

    all_trading = get_trading_dates(DATE_START, DATE_END)
    selected_days = random.sample(all_trading, NUM_DAYS)
    selected_days.sort()
    print(f"Selected days: {selected_days}")

    all_factor_names = sorted(FactorRegistry.list_factors())
    print(f"Total factors: {len(all_factor_names)}")

    all_categories = []
    for n in all_factor_names:
        try:
            f = FactorRegistry.get(n)
            cat = getattr(f, 'category', 'unknown')
            if cat not in all_categories:
                all_categories.append(cat)
        except Exception:
            pass
    all_categories = sorted(all_categories)
    preferred = [c for c in all_categories if c not in ('qlib', 'alpha101', 'alpha191')]
    preferred = preferred + ['qlib', 'alpha101', 'alpha191']

    results = []

    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    def select_factors_by_category(all_factors, num, categories):
        by_cat = defaultdict(list)
        for name in all_factors:
            try:
                f = FactorRegistry.get(name)
                cat = getattr(f, 'category', 'unknown') if f else 'unknown'
                by_cat[cat].append(name)
            except Exception:
                by_cat['unknown'].append(name)
        available = [c for c in categories if c in by_cat]
        if not available:
            available = sorted(by_cat.keys())
        selected = []
        used_names = set()
        rounds = (num // max(len(available), 1)) + 2
        for r in range(rounds):
            if len(selected) >= num:
                break
            for cat in available:
                if len(selected) >= num:
                    break
                pool = [n for n in by_cat[cat] if n not in used_names]
                if not pool:
                    continue
                pick = random.choice(pool)
                selected.append(pick)
                used_names.add(pick)
        return selected[:num]

    for day in selected_days:
        factors = select_factors_by_category(all_factor_names, FACTORS_PER_DAY, preferred)
        print(f"\nDay {day}: factors={len(factors)}")
        for factor_name in factors:
            status = "passed"
            errors = []
            warnings = []
            details = {}
            category = "unknown"
            severity = "none"

            try:
                factor_obj = FactorRegistry.get(factor_name)
                category = getattr(factor_obj, 'category', 'unknown') if factor_obj else 'unknown'
                result = factor_obj.compute(SYMBOL, end_date=day, count=MIN_HISTORY)

                if not isinstance(result, (pd.Series, pd.DataFrame)):
                    errors.append(f"bad_type: {type(result).__name__}")
                    status = "failed"
                    severity = "P1"
                else:
                    if isinstance(result, pd.Series):
                        details["length"] = len(result)
                        details["nan_ratio"] = round(float(result.isna().sum()) / max(len(result), 1), 4)
                        non_nan = result.dropna()
                        if len(non_nan) > 0:
                            details["min"] = round(float(non_nan.min()), 6)
                            details["max"] = round(float(non_nan.max()), 6)
                    elif isinstance(result, pd.DataFrame):
                        details["shape"] = list(result.shape)
                        details["columns"] = list(result.columns)
                    if len(result) > 0 and isinstance(result, pd.Series):
                        nan_ratio = result.isna().sum() / len(result)
                        if nan_ratio > 0.9:
                            warnings.append(f"high_nan: {nan_ratio:.2%}")
                    if len(result) > 0:
                        idx = result.index
                        if len(idx) > 0:
                            last_date = idx[-1]
                            last_str = last_date.strftime("%Y-%m-%d") if isinstance(last_date, pd.Timestamp) else str(last_date)
                            if last_str != day:
                                warnings.append(f"time_alignment: last={last_str} != expected={day}")

                if len(warnings) > 0:
                    status = "warned"
                    severity = "P2"

            except Exception as e:
                errors.append(f"exception: {str(e)[:200]}")
                status = "failed"
                severity = "P0"
                details["exception"] = str(e)[:500]

            results.append({
                "factor": factor_name,
                "category": category,
                "date": day,
                "status": status,
                "errors": errors,
                "warnings": warnings,
                "severity": severity,
                "details": details,
            })

    # Generate report
    now = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "docs", f"factor-validation-{now}.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    total = len(results)
    passed = sum(1 for r in results if r['status'] == 'passed')
    warned = sum(1 for r in results if r['status'] == 'warned')
    failed = sum(1 for r in results if r['status'] == 'failed')
    pass_rate = (passed + warned) / total * 100 if total > 0 else 0

    cat_stats = defaultdict(lambda: {'total': 0, 'pass': 0, 'warn': 0, 'fail': 0})
    for r in results:
        c = r['category']
        cat_stats[c]['total'] += 1
        if r['status'] == 'passed':
            cat_stats[c]['pass'] += 1
        elif r['status'] == 'warned':
            cat_stats[c]['warn'] += 1
        else:
            cat_stats[c]['fail'] += 1

    error_types = defaultdict(int)
    for r in results:
        for err in r['errors']:
            etype = err.split(':')[0] if ':' in err else err
            error_types[etype] += 1
        for w in r['warnings']:
            etype = w.split(':')[0] if ':' in w else w
            error_types[etype] += 1

    sev_dist = defaultdict(int)
    for r in results:
        if r['severity']:
            sev_dist[r['severity']] += 1

    failed_factors = [r for r in results if r['status'] == 'failed']
    warned_factors = [r for r in results if r['status'] == 'warned']

    with open(report_path, 'w') as f:
        f.write("# Factor Random Sampling Validation Report\n\n")
        f.write(f"**Execution Time:** {now}\n")
        f.write(f"**Random Seed:** {RANDOM_SEED}\n")
        f.write(f"**Date Range:** {DATE_START} ~ {DATE_END}\n")
        f.write(f"**Sampling Plan:** {NUM_DAYS} trading days x {FACTORS_PER_DAY} factors/day = {NUM_DAYS * FACTORS_PER_DAY} total\n")
        f.write(f"**Test Symbol:** {SYMBOL}\n")
        f.write(f"**History Length:** {MIN_HISTORY} trading days\n")
        f.write(f"\n---\n\n")
        f.write("## 1. Sampling Statistics\n\n")
        f.write(f"| Metric | Value |\n")
        f.write(f"|--------|-------|\n")
        f.write(f"| Total Samples | {total} |\n")
        f.write(f"| Passed | {passed} ({passed/total*100:.1f}%) |\n")
        f.write(f"| Warned | {warned} ({warned/total*100:.1f}%) |\n")
        f.write(f"| Failed | {failed} ({failed/total*100:.1f}%) |\n")
        f.write(f"| Pass Rate (incl. warnings) | {pass_rate:.1f}% |\n")
        f.write(f"\n")
        f.write("### 1.1 Trading Day Distribution\n\n")
        for day in selected_days:
            day_results = [r for r in results if r['date'] == day]
            day_failed = sum(1 for r in day_results if r['status'] == 'failed')
            f.write(f"- **{day}**: {len(day_results)} factors, {day_failed} failed\n")
        f.write(f"\n")
        f.write("### 1.2 Category Pass Rates\n\n")
        f.write("| Category | Total | Pass | Warn | Fail | Pass Rate |\n")
        f.write("|----------|-------|------|------|------|-----------|\n")
        for c in sorted(cat_stats.keys()):
            s = cat_stats[c]
            rate = (s['pass'] + s['warn']) / s['total'] * 100 if s['total'] > 0 else 0
            f.write(f"| {c} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |\n")
        f.write(f"\n")

        if error_types:
            f.write("### 1.3 Error/Warning Type Distribution\n\n")
            f.write("| Type | Count |\n")
            f.write("|------|-------|\n")
            for etype, count in sorted(error_types.items(), key=lambda x: -x[1]):
                f.write(f"| {etype} | {count} |\n")
            f.write(f"\n")

        if failed_factors:
            f.write("---\n\n")
            f.write("## 2. Failed Factor Details\n\n")
            for r in failed_factors:
                f.write(f"- **{r['factor']}** ({r['category']}, {r['date']})\n")
                if r['errors']:
                    for e in r['errors']:
                        f.write(f"  - {e}\n")
                if 'exception' in r['details']:
                    f.write(f"  - Exception: {r['details']['exception']}\n")
                f.write("\n")

        if warned_factors:
            f.write("---\n\n")
            f.write("## 3. Warned Factor Details\n\n")
            for r in warned_factors:
                f.write(f"- **{r['factor']}** ({r['category']}, {r['date']})\n")
                if r['warnings']:
                    for w in r['warnings']:
                        f.write(f"  - {w}\n")
                f.write("\n")

    print(f"\nValidation complete!")
    print(f"Report: {report_path}")
    print(f"Passed: {passed}, Warned: {warned}, Failed: {failed}")

    return report_path


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

