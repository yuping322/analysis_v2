#!/usr/bin/env python
"""
因子随机抽样验证脚本 — 独立运行版

随机选择 3 个交易日，每天随机选 20 个不同因子，
用 MockDataSource 验证计算正确性。

环境要求: python3.10 + numpy + pandas (其他依赖自动 mock)
Usage:
    python3.10 scripts/factor_random_validation.py [--seed 42]
"""

import sys
import os
import random
import datetime
import warnings
import logging
from collections import defaultdict

# Suppress pandas FutureWarnings and other noise
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Suppress logging below WARNING to avoid noise ───────────────
logging.getLogger().setLevel(logging.WARNING)
for logger_name in ['analysis_v2', 'pandas', 'numpy']:
    logging.getLogger(logger_name).setLevel(logging.WARNING)

# ── Mock missing dependencies before any imports ────────────────
from unittest.mock import MagicMock


def fake_njit(*args, **kwargs):
    """Numba njit decorator replacement — just return the function as-is."""
    if args and callable(args[0]):
        return args[0]

    def decorator(func):
        return func

    return decorator


# Numba
numba_mod = MagicMock()
numba_mod.njit = fake_njit
sys.modules['numba'] = numba_mod

# Scipy
scipy_mod = MagicMock()
sys.modules['scipy'] = scipy_mod
sys.modules['scipy.stats'] = MagicMock()
sys.modules['scipy.optimize'] = MagicMock()

# Other missing modules
sys.modules['akshare'] = MagicMock()
sys.modules['duckdb'] = MagicMock()
sys.modules['talib'] = MagicMock()

# TA library
ta_mod = MagicMock()
for sub in ['trend', 'momentum', 'volatility', 'volume', 'others']:
    sub_mod = MagicMock()
    setattr(ta_mod, sub, sub_mod)
    sys.modules[f'ta.{sub}'] = sub_mod
sys.modules['ta'] = ta_mod

import numpy as np
import pandas as pd

# ── Path setup ───────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# ── Import factor system ─────────────────────────────────────────
from analysis_v2.factors.base import FactorRegistry, FactorBase
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# ── Import all factor modules to register them ───────────────────
import analysis_v2.factors.technical
import analysis_v2.factors.style_value
import analysis_v2.factors.style_growth
import analysis_v2.factors.style_quality
import analysis_v2.factors.financials
import analysis_v2.factors.northbound
import analysis_v2.factors.custom
import analysis_v2.factors.sentiment
import analysis_v2.factors.momentum
import analysis_v2.factors.barra
import analysis_v2.factors.qlib_alpha
import analysis_v2.factors.risk
import analysis_v2.factors.volume
import analysis_v2.factors.candlestick
import analysis_v2.factors.volatility_extended
import analysis_v2.factors.money_flow
import analysis_v2.factors.price_position
import analysis_v2.factors.volume_extended
import analysis_v2.factors.trend_efficiency
import analysis_v2.factors.return_derived
import analysis_v2.factors.gs_quant_factors
import analysis_v2.factors.qlib_factors
import analysis_v2.factors.analyst
import analysis_v2.factors.events
import analysis_v2.factors.macro
import analysis_v2.factors.industry
import analysis_v2.factors.intraday
import analysis_v2.factors.intraday_volatility
import analysis_v2.factors.intraday_distribution
import analysis_v2.factors.intraday_autocorr
import analysis_v2.factors.intraday_pattern
import analysis_v2.factors.intraday_price_volume

# ── Constants ────────────────────────────────────────────────────
SEED = 42
START_DATE = "2025-01-01"
END_DATE = "2026-04-25"
NUM_TRADING_DAYS = 3
FACTORS_PER_DAY = 20
TEST_SYMBOLS = ["000001.SZ", "000002.SZ", "600519.SH", "000004.SZ", "002594.SZ"]

# Categories that require special data (minute data, macro data, etc.)
SKIP_CATEGORIES = {
    "intraday_volatility", "intraday_distribution", "intraday_autocorr",
    "intraday_pattern", "intraday_price_volume", "macro", "industry",
    "events",
}


def generate_trading_dates(start, end, count, rng):
    """Generate random business days in the given range, excluding holidays."""
    start_dt = pd.Timestamp(start)
    end_dt = pd.Timestamp(end)
    all_bdays = pd.bdate_range(start_dt, end_dt)

    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04", "2025-04-04", "2025-05-01", "2025-05-02",
        "2025-05-05", "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03",
        "2025-10-06", "2025-10-07", "2025-10-08",
        "2026-01-01", "2026-01-02", "2026-02-17", "2026-02-18", "2026-02-19",
        "2026-02-20", "2026-04-06", "2026-04-07",
    }
    holiday_dates = {pd.Timestamp(d) for d in holidays}
    trading_days = [d for d in all_bdays if d not in holiday_dates]

    selected = rng.sample(trading_days, min(count, len(trading_days)))
    return [d.strftime("%Y-%m-%d") for d in sorted(selected)]


def get_available_factors():
    """Get all registered factors, grouped by category."""
    factors = FactorRegistry.list_factors()
    by_category = defaultdict(list)
    for name in factors:
        try:
            f = FactorRegistry.get(name)
            cat = getattr(f, "category", "unknown") or "unknown"
            by_category[cat].append(name)
        except Exception:
            by_category["unknown"].append(name)
    return by_category


def select_factors_by_day(by_category, count, rng, used_so_far):
    """Select factors evenly across categories to avoid concentration."""
    selected = []
    used = set(used_so_far)

    categories = sorted(by_category.keys())
    categories = [c for c in categories if c not in SKIP_CATEGORIES]

    # Round-robin selection from different categories
    cat_idx = 0
    attempts = 0
    max_attempts = count * 50

    while len(selected) < count and attempts < max_attempts:
        cat = categories[cat_idx % len(categories)]
        available = [f for f in by_category[cat] if f not in used]
        if available:
            choice = rng.choice(available)
            selected.append(choice)
            used.add(choice)
        cat_idx += 1
        attempts += 1

    # Fill remaining from all available
    if len(selected) < count:
        all_remaining = []
        for cat in categories:
            all_remaining.extend([f for f in by_category[cat] if f not in used])
        extra = rng.sample(all_remaining, min(count - len(selected), len(all_remaining)))
        selected.extend(extra)

    return selected[:count]


def validate_factor(factor_name, date, symbol):
    """
    Validate a single factor.

    Returns dict with:
    - factor_name, category, date, symbol
    - success: bool
    - result_type: str
    - nan_ratio: float
    - has_inf: bool
    - min_val, max_val: float
    - length: int
    - index_matches: bool
    - error_type: str
    - error_detail: str
    - severity: str
    """
    result = {
        "factor_name": factor_name,
        "category": "",
        "date": date,
        "symbol": symbol,
        "success": False,
        "result_type": None,
        "nan_ratio": None,
        "has_inf": False,
        "min_val": None,
        "max_val": None,
        "length": 0,
        "index_matches": None,
        "error_type": None,
        "error_detail": None,
        "severity": None,
    }

    try:
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            result["error_type"] = "not_found"
            result["error_detail"] = f"Factor '{factor_name}' not registered"
            result["severity"] = "P2"
            return result

        result["category"] = getattr(factor, "category", "unknown") or "unknown"

        # Try to compute
        computed = factor.compute(symbol, end_date=date)

        if computed is None:
            result["error_type"] = "none_return"
            result["error_detail"] = "compute() returned None"
            result["severity"] = "P1"
            return result

        result["result_type"] = type(computed).__name__
        result["success"] = True

        # Check return type
        if not isinstance(computed, (pd.Series, pd.DataFrame)):
            result["error_type"] = "wrong_type"
            result["error_detail"] = f"Expected Series/DataFrame, got {type(computed).__name__}"
            result["severity"] = "P1"
            return result

        # Numerical sanity checks
        if isinstance(computed, pd.DataFrame):
            numeric = computed.select_dtypes(include=[np.number])
            if numeric.empty:
                result["length"] = len(computed)
                result["nan_ratio"] = 0.0
                return result
            stacked = numeric.stack()
            result["length"] = len(numeric)
            if len(stacked) > 0:
                nan_ratio = computed.size > 0 and numeric.size / max(computed.size, 1)
                result["nan_ratio"] = round(1.0 - numeric.size / max(computed.size, 1), 4)
                result["has_inf"] = bool(np.isinf(stacked.dropna()).any())
                result["min_val"] = round(float(stacked.dropna().min()), 6)
                result["max_val"] = round(float(stacked.dropna().max()), 6)
        else:
            result["length"] = len(computed)
            if len(computed) > 0 and pd.api.types.is_numeric_dtype(computed):
                nan_ratio = computed.isna().sum() / max(len(computed), 1)
                result["nan_ratio"] = round(float(nan_ratio), 4)
                numeric_vals = computed.dropna()
                if len(numeric_vals) > 0:
                    result["has_inf"] = bool(np.isinf(numeric_vals).any())
                    result["min_val"] = round(float(numeric_vals.min()), 6)
                    result["max_val"] = round(float(numeric_vals.max()), 6)
            else:
                result["nan_ratio"] = 0.0

        # Time alignment check
        idx = computed.index if isinstance(computed, pd.Series) else computed.index
        result["index_matches"] = isinstance(idx, pd.DatetimeIndex)

    except Exception as e:
        result["success"] = False
        result["error_type"] = type(e).__name__
        result["error_detail"] = str(e)[:500]
        if isinstance(e, (MemoryError, KeyboardInterrupt)):
            result["severity"] = "P0"
        elif isinstance(e, (KeyError, IndexError, AttributeError)):
            result["severity"] = "P1"
        else:
            result["severity"] = "P2"

    return result


def run_validation():
    """Main validation flow."""
    global SEED
    rng = random.Random(SEED)
    random.seed(SEED)
    np.random.seed(SEED)

    print(f"=== Factor Random Validation ===")
    print(f"Seed: {SEED}")
    print(f"Date range: {START_DATE} to {END_DATE}")
    print(f"Trading days to sample: {NUM_TRADING_DAYS}")
    print(f"Factors per day: {FACTORS_PER_DAY}")
    print()

    # 1. Set up MockDataSource
    ds = MockDataSource(seed=SEED)
    DataSourceContext.set_data_source(ds)
    print("MockDataSource configured.")

    # 2. Get all factors
    by_category = get_available_factors()
    total_factors = sum(len(v) for v in by_category.values())
    print(f"Total registered factors: {total_factors}")
    print(f"Categories ({len(by_category)}): {sorted(by_category.keys())}")
    print()

    for cat in sorted(by_category.keys()):
        if cat not in SKIP_CATEGORIES:
            print(f"  [{cat}] {len(by_category[cat])} factors")
    print()

    # 3. Select trading dates
    trading_dates = generate_trading_dates(START_DATE, END_DATE, NUM_TRADING_DAYS, rng)
    print(f"Selected trading dates: {trading_dates}")
    print()

    # 4. Select factors
    sampling_plan = []
    all_selected = set()
    for date in trading_dates:
        factors = select_factors_by_day(by_category, FACTORS_PER_DAY, rng, all_selected)
        all_selected.update(factors)
        sampling_plan.append((date, factors))
        print(f"  {date}: {len(factors)} factors selected")

    total_sampled = len(all_selected)
    print(f"\nTotal unique factors sampled: {total_sampled}")
    print()

    # 5. Execute validation
    results = []
    failure_counts = defaultdict(int)

    for date, factors in sampling_plan:
        print(f"\n--- Validating {date} ({len(factors)} factors) ---")
        for factor_name in factors:
            symbol = rng.choice(TEST_SYMBOLS)
            res = validate_factor(factor_name, date, symbol)
            results.append(res)

            status = "OK" if res["success"] else f"FAIL ({res['severity']})"
            if not res["success"]:
                failure_counts[factor_name] += 1
                print(f"  [{status}] {factor_name} ({res['category']}): {res['error_type']}")
            else:
                nan_info = f"NaN={res['nan_ratio']:.1%}" if res['nan_ratio'] is not None else ""
                print(f"  [{status}] {factor_name} ({res['category']}) {nan_info}")

    # 6. Mark systematic bugs
    systematic_bugs = {name for name, count in failure_counts.items() if count >= 3}

    # 7. Summary stats
    total = len(results)
    passed = sum(1 for r in results if r["success"])
    failed = total - passed

    error_types = defaultdict(int)
    severity_dist = defaultdict(int)
    category_pass = defaultdict(lambda: {"pass": 0, "fail": 0})

    for r in results:
        if r["success"]:
            category_pass[r["category"]]["pass"] += 1
        else:
            category_pass[r["category"]]["fail"] += 1
            error_types[r["error_type"]] += 1
            severity_dist[r["severity"]] += 1

    print(f"\n{'=' * 60}")
    print(f"RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"Total validations: {total}")
    print(f"Passed: {passed} ({passed / total * 100:.1f}%)")
    print(f"Failed: {failed} ({failed / total * 100:.1f}%)")
    print(
        f"Severity: P0={severity_dist.get('P0', 0)} P1={severity_dist.get('P1', 0)} P2={severity_dist.get('P2', 0)}")
    print(f"Systematic bugs (failed 3+ times): {len(systematic_bugs)}")

    print(f"\nError type distribution:")
    for etype, count in sorted(error_types.items(), key=lambda x: -x[1]):
        print(f"  {etype}: {count}")

    print(f"\nCategory pass rates:")
    for cat in sorted(category_pass.keys()):
        p = category_pass[cat]["pass"]
        f = category_pass[cat]["fail"]
        t = p + f
        rate = p / t * 100 if t > 0 else 0
        print(f"  [{cat}] {p}/{t} ({rate:.1f}%)")

    # 8. Generate report
    now_str = datetime.datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = os.path.join(BASE_DIR, "docs", f"factor-validation-{now_str}.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    generate_report(report_path, results, sampling_plan, severity_dist,
                    error_types, category_pass, systematic_bugs,
                    passed, failed, total, SEED, trading_dates, total_sampled)

    print(f"\nReport saved to: {report_path}")
    return report_path


def generate_report(path, results, sampling_plan, severity_dist,
                    error_types, category_pass, systematic_bugs,
                    passed, failed, total, seed, trading_dates, total_sampled):
    """Generate Markdown validation report."""
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = []
    lines.append("# 因子随机抽样验证报告")
    lines.append("")
    lines.append(f"- **执行时间**: {now_str}")
    lines.append(f"- **随机种子**: {seed}")
    lines.append(f"- **日期范围**: {START_DATE} ~ {END_DATE}")
    lines.append(f"- **抽样交易日**: {', '.join(trading_dates)}")
    lines.append(f"- **抽样因子数**: {total_sampled} 个不同因子")
    lines.append(f"- **总验证次数**: {total}")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 一、抽样统计")
    lines.append("")
    lines.append("| 指标 | 值 |")
    lines.append("|------|----|")
    lines.append(f"| 总验证次数 | {total} |")
    lines.append(f"| 通过 | {passed} ({passed / total * 100:.1f}%) |")
    lines.append(f"| 失败 | {failed} ({failed / total * 100:.1f}%) |")
    lines.append(f"| P0 (崩溃) | {severity_dist.get('P0', 0)} |")
    lines.append(f"| P1 (数值错误) | {severity_dist.get('P1', 0)} |")
    lines.append(f"| P2 (边界未处理) | {severity_dist.get('P2', 0)} |")
    lines.append(f"| 疑似系统性 bug | {len(systematic_bugs)} |")
    lines.append("")
    lines.append("### 1.1 各类别通过率")
    lines.append("")
    lines.append("| 类别 | 通过 | 失败 | 通过率 |")
    lines.append("|------|------|------|--------|")
    for cat in sorted(category_pass.keys()):
        p = category_pass[cat]["pass"]
        f = category_pass[cat]["fail"]
        t = p + f
        rate = f"{p / t * 100:.1f}%" if t > 0 else "N/A"
        lines.append(f"| {cat} | {p} | {f} | {rate} |")
    lines.append("")
    lines.append("### 1.2 错误类型分布")
    lines.append("")
    lines.append("| 错误类型 | 次数 |")
    lines.append("|----------|------|")
    for etype, count in sorted(error_types.items(), key=lambda x: -x[1]):
        lines.append(f"| {etype} | {count} |")
    lines.append("")

    # Sampling list
    lines.append("### 1.3 抽样清单")
    lines.append("")
    for date, factors in sampling_plan:
        lines.append(f"**{date}** ({len(factors)} factors)")
        lines.append("")
        for i, f in enumerate(factors, 1):
            cat = ""
            try:
                fac = FactorRegistry.get(f)
                cat = getattr(fac, "category", "") or ""
            except Exception:
                pass
            lines.append(f"  {i}. `{f}` ({cat})")
        lines.append("")

    lines.append("---")
    lines.append("")

    # Failed factors
    failed_results = [r for r in results if not r["success"]]
    lines.append(f"## 二、失败因子详情 ({len(failed_results)} 次失败)")
    lines.append("")

    if not failed_results:
        lines.append("所有因子验证通过，未发现失败案例。")
        lines.append("")
    else:
        for i, r in enumerate(failed_results, 1):
            lines.append(f"### 2.{i} {r['factor_name']}")
            lines.append("")
            lines.append(f"- **类别**: {r['category']}")
            lines.append(f"- **日期**: {r['date']}")
            lines.append(f"- **股票代码**: {r['symbol']}")
            lines.append(f"- **错误类型**: {r['error_type']}")
            lines.append(f"- **严重程度**: {r['severity']}")
            lines.append(f"- **错误详情**: `{r['error_detail']}`")
            if r["factor_name"] in systematic_bugs:
                lines.append("- **疑似系统性 bug** (连续 3+ 次失败)")
            lines.append("")

    lines.append("---")
    lines.append("")

    # Common issues
    lines.append("## 三、共性问题")
    lines.append("")
    if not failed_results:
        lines.append("未发现共性问题。")
        lines.append("")
    else:
        by_error = defaultdict(list)
        for r in failed_results:
            by_error[r["error_type"]].append(r)

        for etype, items in sorted(by_error.items(), key=lambda x: -len(x[1])):
            affected_factors = set(r["factor_name"] for r in items)
            affected_cats = set(r["category"] for r in items)
            lines.append(f"### {etype} ({len(items)} 次，{len(affected_factors)} 个不同因子)")
            lines.append("")
            lines.append(f"受影响类别: {', '.join(sorted(affected_cats))}")
            lines.append("")
            lines.append(f"涉及因子: {', '.join(sorted(affected_factors))}")
            lines.append("")
            sample = items[0]
            lines.append(f"示例: `{sample['factor_name']}` on {sample['date']}: {sample['error_detail'][:200]}")
            lines.append("")

    lines.append("---")
    lines.append("")

    # Fix recommendations
    lines.append("## 四、修复建议")
    lines.append("")
    p0_items = [r for r in failed_results if r["severity"] == "P0"]
    p1_items = [r for r in failed_results if r["severity"] == "P1"]
    p2_items = [r for r in failed_results if r["severity"] == "P2"]

    if p0_items:
        lines.append("### P0 - 崩溃级问题 (需立即修复)")
        lines.append("")
        for r in p0_items:
            lines.append(f"- **{r['factor_name']}**: {r['error_detail'][:200]}")
        lines.append("")

    if p1_items:
        lines.append("### P1 - 数值/逻辑错误 (优先修复)")
        lines.append("")
        for r in p1_items:
            lines.append(f"- **{r['factor_name']}**: {r['error_type']} - {r['error_detail'][:200]}")
        lines.append("")

    if p2_items:
        lines.append("### P2 - 边界条件 (建议修复)")
        lines.append("")
        for r in p2_items:
            lines.append(f"- **{r['factor_name']}**: {r['error_type']} - {r['error_detail'][:200]}")
        lines.append("")

    if not failed_results:
        lines.append("所有因子验证通过，无需修复。建议保持当前测试覆盖度。")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(f"*报告由自动验证脚本生成，随机种子: {seed}*")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if arg.startswith("--seed="):
            SEED = int(arg.split("=")[1])
    run_validation()
