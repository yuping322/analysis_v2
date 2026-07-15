#!/usr/bin/env python3
"""因子验证脚本 — 支持三种运行模式:

heavy      (default) 重验证: mock + 实际计算 + 完整报告
scheduled             定时任务: 无 mock, 简化检查
lightweight           轻量: 代码结构分析, 不执行计算
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from unittest.mock import MagicMock

# ═══════════════════════════════════════════════════════════════════
# 共享基础设施
# ═══════════════════════════════════════════════════════════════════

RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120


def _project_root() -> str:
    """从 __file__ 正确上溯三级到仓库根目录 (修复原文件的路径 bug)"""
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _report_path(root: str) -> str:
    # 使用 core/config.py 的 TEMP_REPORTS_DIR 常量而非硬编码路径拼接
    # （CLAUDE.md 脚本开发规范：禁止硬编码路径）。root 参数保留仅为
    # 兼容旧调用方，报告统一写入 data_cache/temp/reports/validation/。
    from ..core.config import TEMP_REPORTS_DIR

    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    d = TEMP_REPORTS_DIR / "validation"
    d.mkdir(parents=True, exist_ok=True)
    return str(d / f"factor-validation-{now}.md")


# ═══════════════════════════════════════════════════════════════════
# Mock 基础设施（取 v2 + fixed 并集）
# ═══════════════════════════════════════════════════════════════════


class _NumbaMock:
    @staticmethod
    def njit(*a, **kw):
        def deco(f):
            return f

        return deco

    @staticmethod
    def jit(*a, **kw):
        def deco(f):
            return f

        return deco


def _make_scipy_mock():
    sc = MagicMock()
    sc.stats = MagicMock()
    sc.optimize = MagicMock()
    sc.ndimage = MagicMock()
    sig_mod = MagicMock()
    sig_mod.argrelextrema = lambda *a, **kw: MagicMock()
    sc.signal = sig_mod
    sc.linalg = MagicMock()
    sc.spatial = MagicMock()
    sc.interpolate = MagicMock()
    sc.integrate = MagicMock()
    sc.special = MagicMock()
    return sc


def _install_mocks() -> None:
    """在导入项目代码前安装所有必要 mock"""
    # pyarrow — 在 store/parquet.py 和 pandas 中早期导入
    pa_mock = MagicMock()
    pa_mock.__version__ = "15.0.0"
    for sub in (
        "parquet",
        "compute",
        "types",
        "util",
        "feather",
        "csv",
        "json",
        "hdfs",
        "ipc",
    ):
        setattr(pa_mock, sub, MagicMock())
        sys.modules[f"pyarrow.{sub}"] = getattr(pa_mock, sub)
    sys.modules["pyarrow"] = pa_mock

    # scipy
    sc = _make_scipy_mock()
    sys.modules["scipy"] = sc
    for sub in (
        "stats",
        "optimize",
        "ndimage",
        "signal",
        "linalg",
        "spatial",
        "interpolate",
        "integrate",
        "special",
    ):
        sys.modules[f"scipy.{sub}"] = getattr(sc, sub)

    # numba
    sys.modules["numba"] = _NumbaMock()

    # talib
    talib_mod = MagicMock()
    talib_mod.abstract = MagicMock()
    talib_mod.stream = MagicMock()
    sys.modules["talib"] = talib_mod
    sys.modules["talib.abstract"] = talib_mod.abstract
    sys.modules["talib.stream"] = talib_mod.stream

    # talib_wrapper — 自定义包装, 设 talib_available = False
    taw = MagicMock()
    taw.__all__ = []
    taw.talib_available = False
    sys.modules["analysis_v2.indicators.talib_wrapper"] = taw

    # jk2bt + data_adapters
    jk = MagicMock()
    jk.data_adapters = MagicMock()
    sys.modules["jk2bt"] = jk
    sys.modules["jk2bt.data_adapters"] = jk.data_adapters

    # 其余缺失模块（sys.modules 占位 stub，注入 None 以跳过实际导入；非真实数据读取）
    # allowlisted: sys.modules stub list
    for m in [
        "akshare",
        "duckdb",
        "ta",
        "openpyxl",
        "sklearn",
        "joblib",
        "psutil",
        "requests",
        "redis",
        "pymongo",
        "sqlalchemy",
        "clickhouse_driver",
        "loguru",
        "tqdm",
        "matplotlib",
        "matplotlib.pyplot",
        "matplotlib.testing",
        "matplotlib.testing.conftest",
        "pyqlib",
        "qlib",
        "hypothesis",
        "osqp",
        "jupyter_lsp",
        "jupyter_server",
        "numpy._core._multiarray_tests",
        "scipy_doctest",
        "pytest_run_parallel",
        "curl_cffi",
        "IPython",
    ]:
        if m not in sys.modules:
            sys.modules[m] = MagicMock()


# ═══════════════════════════════════════════════════════════════════
# 共享工具函数
# ═══════════════════════════════════════════════════════════════════


def get_trading_dates(start, end):
    holidays = {
        "2025-01-01",
        "2025-01-28",
        "2025-01-29",
        "2025-01-30",
        "2025-01-31",
        "2025-02-03",
        "2025-02-04",
        "2025-04-04",
        "2025-05-01",
        "2025-05-02",
        "2025-05-05",
        "2025-06-02",
        "2025-10-01",
        "2025-10-02",
        "2025-10-03",
        "2025-10-06",
        "2025-10-07",
        "2025-10-08",
        "2026-01-01",
        "2026-01-02",
        "2026-02-17",
        "2026-02-18",
        "2026-02-19",
        "2026-02-20",
        "2026-04-06",
        "2026-04-07",
        "2026-05-01",
        "2026-05-04",
        "2026-05-05",
        "2026-06-19",
        "2026-09-25",
        "2026-10-01",
        "2026-10-02",
        "2026-10-05",
        "2026-10-06",
        "2026-10-07",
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


def select_factors_by_category(all_factors, num, categories, factor_registry):
    by_cat = defaultdict(list)
    for name in all_factors:
        f = factor_registry.get(name)
        cat = getattr(f, "category", "unknown") if f else "unknown"
        by_cat[cat].append(name)
    available = [c for c in categories if c in by_cat]
    if not available:
        available = sorted(by_cat.keys())
    selected = []
    used_names = set()
    rounds = (num // max(len(available), 1)) + 2
    for _ in range(rounds):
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


# ═══════════════════════════════════════════════════════════════════
# 模式 1: 重验证 (原 v1/v2/fixed)
# ═══════════════════════════════════════════════════════════════════


def check_no_exception(factor_name, factor_obj, date, count=MIN_HISTORY):
    try:
        result = factor_obj.compute(SYMBOL, end_date=date, count=count)
        return True, result, None
    except Exception as e:
        return False, None, str(e)


def check_return_type(result):
    import pandas as pd

    if result is None:
        return False, "Returned None"
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        return False, f"Returned {type(result).__name__}"
    return True, None


def check_numerical(result):
    import numpy as np
    import pandas as pd

    issues = []
    if isinstance(result, pd.Series):
        values = result.dropna()
        if len(result) > 0:
            nan_ratio = result.isna().sum() / len(result)
            if nan_ratio > 0.9:
                issues.append(f"high_nan:{nan_ratio:.2%}")
        if len(values) > 0:
            if np.isinf(values).any():
                issues.append("inf_values")
            if (values == 0).all() and len(values) > 50:
                issues.append("all_zeros")
    elif isinstance(result, pd.DataFrame):
        for col in result.columns:
            values = result[col].dropna()
            if len(result[col]) > 0:
                nan_ratio = result[col].isna().sum() / len(result[col])
                if nan_ratio > 0.9:
                    issues.append(f"high_nan_{col}:{nan_ratio:.2%}")
            if len(values) > 0:
                if np.isinf(values).any():
                    issues.append(f"inf_values_{col}")
    return len(issues) == 0, issues


def check_time_alignment(result, expected_date):
    import pandas as pd

    if result is None or (
        isinstance(result, (pd.Series, pd.DataFrame)) and result.empty
    ):
        return True, "empty_result"
    idx = result.index
    if len(idx) == 0:
        return True, "empty_index"
    last_date = idx[-1]
    if isinstance(last_date, pd.Timestamp):
        last_str = last_date.strftime("%Y-%m-%d")
    else:
        last_str = str(last_date)
    if last_str != expected_date:
        return False, f"last={last_str}!=expected={expected_date}"
    return True, None


def check_boundary_condition(factor_name, factor_obj, date):
    try:
        factor_obj.compute(SYMBOL, end_date=date, count=5)
        return True, "ok"
    except Exception as e:
        return False, f"boundary_fail:{str(e)[:200]}"


def run_heavy(output_dir: str | None = None) -> tuple[str, list]:
    random.seed(RANDOM_SEED)
    import pandas as pd

    from analysis_v2.data.abstract_data_source import DataSourceContext
    from analysis_v2.data.mock_adapter import MockDataSource
    from analysis_v2.factors.base import FactorRegistry

    all_trading = get_trading_dates(DATE_START, DATE_END)
    selected_days = random.sample(all_trading, NUM_DAYS)
    selected_days.sort()
    print(f"Selected trading days: {selected_days}")

    all_factor_names = sorted(FactorRegistry.list_factors())
    print(f"Total registered factors: {len(all_factor_names)}")

    all_categories = sorted(
        set(
            getattr(FactorRegistry.get(n), "category", "unknown")
            for n in all_factor_names
        )
    )
    preferred = [c for c in all_categories if c not in ("qlib", "alpha101", "alpha191")]
    preferred = preferred + ["qlib", "alpha101", "alpha191"]

    results = []

    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    for day in selected_days:
        factors = select_factors_by_category(
            all_factor_names, FACTORS_PER_DAY, preferred, FactorRegistry
        )
        print(f"\nDay {day}: {len(factors)} factors selected")

        for factor_name in factors:
            factor_obj = FactorRegistry.get(factor_name)
            category = (
                getattr(factor_obj, "category", "unknown") if factor_obj else "unknown"
            )

            record = {
                "factor": factor_name,
                "category": category,
                "date": day,
                "status": "pending",
                "errors": [],
                "warnings": [],
                "severity": None,
                "details": {},
            }

            ok, result, exc = check_no_exception(factor_name, factor_obj, day)
            if not ok:
                record["status"] = "failed"
                record["errors"].append(f"exception:{exc[:200]}")
                record["severity"] = "P0"
                record["details"]["exception"] = exc[:500]
                results.append(record)
                continue

            type_ok, type_err = check_return_type(result)
            if not type_ok:
                record["status"] = "failed"
                record["errors"].append(f"bad_type:{type_err}")
                record["severity"] = "P1"
                results.append(record)
                continue

            if isinstance(result, pd.Series):
                record["details"]["length"] = len(result)
                record["details"]["nan_ratio"] = round(
                    float(result.isna().sum()) / max(len(result), 1), 4
                )
                non_nan = result.dropna()
                if len(non_nan) > 0:
                    record["details"]["min"] = round(float(non_nan.min()), 6)
                    record["details"]["max"] = round(float(non_nan.max()), 6)
            elif isinstance(result, pd.DataFrame):
                record["details"]["shape"] = list(result.shape)
                record["details"]["columns"] = list(result.columns)

            num_ok, num_issues = check_numerical(result)
            if not num_ok:
                record["warnings"].extend(num_issues)

            time_ok, time_err = check_time_alignment(result, day)
            if not time_ok:
                record["warnings"].append(f"time_alignment:{time_err}")

            bound_ok, bound_msg = check_boundary_condition(factor_name, factor_obj, day)
            if not bound_ok:
                record["warnings"].append(f"boundary:{bound_msg[:100]}")

            if record["errors"]:
                record["status"] = "failed"
                for err in record["errors"]:
                    if err.startswith("exception:"):
                        record["severity"] = "P0"
                    elif err.startswith("bad_type:"):
                        record["severity"] = "P1"
            elif record["warnings"]:
                record["status"] = "warned"
                for w in record["warnings"]:
                    if ("high_nan" in w and "0.95" in w) or "inf_values" in w:
                        record["severity"] = "P1"
                        break
                if record["severity"] is None:
                    record["severity"] = "P2"
            else:
                record["status"] = "passed"
                record["severity"] = "none"

            results.append(record)

    report_path = _report_path(output_dir or _project_root())

    total = len(results)
    passed = sum(1 for r in results if r["status"] == "passed")
    warned = sum(1 for r in results if r["status"] == "warned")
    failed = sum(1 for r in results if r["status"] == "failed")
    pass_rate = (passed + warned) / total * 100 if total > 0 else 0

    cat_stats = defaultdict(lambda: {"total": 0, "pass": 0, "warn": 0, "fail": 0})
    for r in results:
        c = r["category"]
        cat_stats[c]["total"] += 1
        if r["status"] == "passed":
            cat_stats[c]["pass"] += 1
        elif r["status"] == "warned":
            cat_stats[c]["warn"] += 1
        else:
            cat_stats[c]["fail"] += 1

    error_types = defaultdict(int)
    for r in results:
        for err in r["errors"]:
            etype = err.split(":")[0] if ":" in err else err
            error_types[etype] += 1
        for w in r["warnings"]:
            etype = w.split(":")[0] if ":" in w else w
            error_types[etype] += 1

    sev_dist = defaultdict(int)
    for r in results:
        if r["severity"]:
            sev_dist[r["severity"]] += 1

    failed_factors = [r for r in results if r["status"] == "failed"]
    warned_factors = [r for r in results if r["status"] == "warned"]

    cat_fail_rates = {}
    for c, s in cat_stats.items():
        rate = s["fail"] / s["total"] * 100 if s["total"] > 0 else 0
        cat_fail_rates[c] = rate
    problematic_cats = [
        (c, r) for c, r in sorted(cat_fail_rates.items(), key=lambda x: -x[1]) if r > 50
    ]

    error_patterns = defaultdict(list)
    for r in failed_factors:
        for err in r["errors"]:
            pattern = err.split(":")[0] if ":" in err else err[:50]
            error_patterns[pattern].append(r["factor"])

    now = datetime.now().strftime("%Y-%m-%d-%H%M")

    with open(report_path, "w") as f:
        f.write("# Factor Random Sampling Validation Report\n\n")
        f.write(f"**Execution Time:** {now}\n")
        f.write(f"**Random Seed:** {RANDOM_SEED}\n")
        f.write(f"**Date Range:** {DATE_START} ~ {DATE_END}\n")
        f.write(
            f"**Sampling Plan:** {NUM_DAYS} trading days x {FACTORS_PER_DAY} factors/day = {NUM_DAYS * FACTORS_PER_DAY} total\n"
        )
        f.write(f"**Test Symbol:** {SYMBOL}\n")
        f.write(f"**History Length:** {MIN_HISTORY} trading days\n")
        f.write("\n---\n\n")

        f.write("## 1. Sampling Statistics\n\n")
        f.write("| Metric | Value |\n|--------|-------|\n")
        f.write(f"| Total Samples | {total} |\n")
        f.write(f"| Passed | {passed} ({passed / total * 100:.1f}%) |\n")
        f.write(f"| Warned | {warned} ({warned / total * 100:.1f}%) |\n")
        f.write(f"| Failed | {failed} ({failed / total * 100:.1f}%) |\n")
        f.write(f"| Pass Rate (incl. warnings) | {pass_rate:.1f}% |\n\n")

        f.write("### 1.1 Trading Day Distribution\n\n")
        for day in selected_days:
            day_results = [r for r in results if r["date"] == day]
            day_failed = sum(1 for r in day_results if r["status"] == "failed")
            f.write(f"- **{day}**: {len(day_results)} factors, {day_failed} failed\n")
        f.write("\n")

        f.write("### 1.2 Category Pass Rates\n\n")
        f.write(
            "| Category | Total | Pass | Warn | Fail | Pass Rate |\n|----------|-------|------|------|------|-----------|\n"
        )
        for c in sorted(cat_stats.keys()):
            s = cat_stats[c]
            rate = (s["pass"] + s["warn"]) / s["total"] * 100 if s["total"] > 0 else 0
            f.write(
                f"| {c} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |\n"
            )
        f.write("\n")

        if error_types:
            f.write("### 1.3 Error/Warning Type Distribution\n\n")
            f.write("| Type | Count | Description |\n|------|-------|-------------|\n")
            type_desc = {
                "exception": "Computation throws an exception",
                "bad_type": "Return value is not Series/DataFrame",
                "high_nan": "NaN ratio exceeds 90%",
                "time_alignment": "Result index does not match expected date",
                "inf_values": "Result contains infinity values",
                "all_zeros": "All non-NaN values are zero",
                "boundary": "Fails with insufficient input data",
            }
            for etype, count in sorted(error_types.items(), key=lambda x: -x[1]):
                f.write(f"| {etype} | {count} | {type_desc.get(etype, etype)} |\n")
            f.write("\n")

        f.write("### 1.4 Severity Distribution\n\n")
        f.write("| Level | Count | Meaning |\n|-------|-------|---------|\n")
        for level in ["P0", "P1", "P2", "none"]:
            cnt = sev_dist.get(level, 0)
            meaning = {
                "P0": "Crash - computation throws exception",
                "P1": "Numerical error - wrong type, infinity, empty output",
                "P2": "Boundary not handled - high NaN ratio, time misalignment",
                "none": "No issues detected",
            }.get(level, level)
            f.write(f"| {level} | {cnt} | {meaning} |\n")
        f.write("\n")

        if failed_factors:
            f.write("---\n\n## 2. Failed Factor Details\n\n")
            f.write(f"**Total Failed:** {len(failed_factors)}\n\n")
            for i, r in enumerate(failed_factors, 1):
                f.write(f"### 2.{i} {r['factor']} ({r['category']})\n\n")
                f.write(f"- **Date:** {r['date']}\n")
                f.write(f"- **Severity:** {r['severity']}\n")
                f.write("- **Errors:**\n")
                for err in r["errors"]:
                    f.write(f"  - `{err}`\n")
                if r.get("details", {}).get("exception"):
                    f.write("- **Exception Detail:**\n")
                    f.write(f"  ```\n  {r['details']['exception'][:300]}\n  ```\n")
                f.write("\n")

        if warned_factors:
            f.write("---\n\n## 3. Warned Factors\n\n")
            f.write(f"**Total Warned:** {len(warned_factors)}\n\n")
            for i, r in enumerate(warned_factors, 1):
                f.write(f"### 3.{i} {r['factor']} ({r['category']})\n\n")
                f.write(f"- **Date:** {r['date']}\n")
                f.write(f"- **Severity:** {r['severity']}\n")
                f.write("- **Warnings:**\n")
                for w in r["warnings"]:
                    f.write(f"  - `{w}`\n")
                if r.get("details"):
                    details_str = json.dumps(
                        {k: v for k, v in r["details"].items() if k != "exception"},
                        default=str,
                    )
                    f.write(f"- **Details:** {details_str}\n")
                f.write("\n")

        f.write("---\n\n## 4. Common Issues and Patterns\n\n")
        if problematic_cats:
            f.write("### 4.1 Problematic Categories (>50% failure rate)\n\n")
            for c, rate in problematic_cats:
                f.write(
                    f"- **{c}**: {rate:.0f}% failure rate ({cat_stats[c]['fail']}/{cat_stats[c]['total']})\n"
                )
            f.write("\n")
        if error_patterns:
            f.write("### 4.2 Recurring Error Patterns\n\n")
            for pattern, factors in sorted(
                error_patterns.items(), key=lambda x: -len(x[1])
            ):
                f.write(
                    f"- **{pattern}** ({len(factors)} factors): {', '.join(factors[:5])}{'...' if len(factors) > 5 else ''}\n"
                )
            f.write("\n")

        f.write("---\n\n## 5. Fix Priority Recommendations\n\n")
        f.write("| Priority | Count | Action |\n|----------|-------|--------|\n")
        p0_count = sev_dist.get("P0", 0)
        if p0_count > 0:
            f.write(
                f"| P0 (Critical) | {p0_count} | Fix immediately - crashes block all downstream usage |\n"
            )
        p1_count = sev_dist.get("P1", 0)
        if p1_count > 0:
            f.write(
                f"| P1 (High) | {p1_count} | Fix soon - numerical errors produce incorrect signals |\n"
            )
        p2_count = sev_dist.get("P2", 0)
        if p2_count > 0:
            f.write(
                f"| P2 (Medium) | {p2_count} | Plan fix - edge case handling improvements |\n"
            )
        f.write("\n### 5.1 Specific Recommendations\n\n")
        rec_num = 1
        if problematic_cats:
            cat_names = ", ".join(c for c, _ in problematic_cats)
            f.write(
                f"{rec_num}. **Review {cat_names} modules**: These categories show systematic failures that likely stem from shared implementation issues (missing data handling, incorrect talib calls, etc.)\n\n"
            )
            rec_num += 1
        if error_patterns.get("exception"):
            f.write(
                f"{rec_num}. **Add try/except guards**: Multiple factors throw unhandled exceptions when computing. Consider adding defensive error handling in the base compute path.\n\n"
            )
            rec_num += 1
        if error_patterns.get("high_nan"):
            f.write(
                f"{rec_num}. **Improve NaN handling**: High NaN ratios suggest lookback window misalignment or division-by-zero scenarios that should be handled gracefully.\n\n"
            )
            rec_num += 1
        if error_patterns.get("time_alignment"):
            f.write(
                f"{rec_num}. **Fix date alignment**: Some factors return results with incorrect end dates, indicating data fetch count vs. computation index mismatch.\n\n"
            )
            rec_num += 1
        if not error_patterns and not problematic_cats:
            f.write(
                f"{rec_num}. All sampled factors passed validation. Continue monitoring as new factors are added.\n\n"
            )
            rec_num += 1

        f.write("---\n\n*Report generated automatically by factor validation script*\n")
        f.write(f"*Random seed: {RANDOM_SEED} - results are reproducible*\n")

    print(f"\n{'=' * 60}")
    print("Validation complete!")
    print(f"  Total: {total}, Passed: {passed}, Warned: {warned}, Failed: {failed}")
    print(f"  Pass rate: {pass_rate:.1f}%")
    print(f"  Report: {report_path}")
    print(f"{'=' * 60}")

    return report_path, results


# ═══════════════════════════════════════════════════════════════════
# 模式 2: 定时验证 (原 scheduled)
# ═══════════════════════════════════════════════════════════════════


def run_scheduled(output_dir: str | None = None) -> str:
    random.seed(RANDOM_SEED)
    import pandas as pd

    from analysis_v2.factors import FactorRegistry

    registry = FactorRegistry()
    all_factors = registry.list_factors()
    print(f"Total registered factors: {len(all_factors)}")

    num_samples = min(20, len(all_factors))
    sampled_factors = random.sample(all_factors, num_samples)
    print(f"Sampled factors: {sampled_factors}")

    test_dates = ["2020-01-02", "2020-06-01", "2021-01-04"]
    test_symbol = "000001.XSHE"

    results = []
    issues = []

    for factor_name in sampled_factors:
        print(f"\nTesting factor: {factor_name}")
        factor_info = registry.get_factor(factor_name)

        try:
            factor_cls = factor_info["cls"]
            factor_instance = factor_cls()
            result = factor_instance.compute(
                start_date="2019-12-01", end_date="2021-01-31", securities=[test_symbol]
            )

            valid = True
            issues_found = []

            if not isinstance(result, (pd.Series, pd.DataFrame)):
                valid = False
                issues_found.append(f"Return type invalid: {type(result)}")
                issues.append(
                    {
                        "priority": "P1",
                        "factor": factor_name,
                        "issue": f"Invalid return type {type(result)}",
                    }
                )

            if isinstance(result, pd.DataFrame) and result.empty:
                valid = False
                issues_found.append("Result is empty DataFrame")
                issues.append(
                    {"priority": "P1", "factor": factor_name, "issue": "Empty result"}
                )
            if isinstance(result, pd.Series) and result.empty:
                valid = False
                issues_found.append("Result is empty Series")
                issues.append(
                    {"priority": "P1", "factor": factor_name, "issue": "Empty result"}
                )

            if valid:
                if isinstance(result, pd.DataFrame):
                    nan_ratio = result.isna().mean().mean()
                else:
                    nan_ratio = result.isna().mean()
                if nan_ratio > 0.5:
                    issues_found.append(f"High NaN ratio: {nan_ratio:.2%}")
                    issues.append(
                        {
                            "priority": "P2",
                            "factor": factor_name,
                            "issue": f"High NaN ratio {nan_ratio:.2%}",
                        }
                    )

            results.append(
                {
                    "factor": factor_name,
                    "status": "PASS" if valid else "FAIL",
                    "issues": "; ".join(issues_found),
                    "category": factor_info.get("category", "unknown"),
                }
            )

        except Exception as e:
            print(f"Factor {factor_name} failed with exception: {e}")
            results.append(
                {
                    "factor": factor_name,
                    "status": "FAIL",
                    "issues": f"Exception: {e!s}",
                    "category": factor_info.get("category", "unknown"),
                }
            )
            issues.append(
                {"priority": "P0", "factor": factor_name, "issue": f"Exception: {e!s}"}
            )

    # 生成中文报告
    root = output_dir or _project_root()
    report_path = _report_path(root)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- 执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- 抽样因子数: {len(sampled_factors)}\n")
        f.write(f"- 测试标的: {test_symbol}\n")
        f.write("- 测试日期范围: 2019-12-01 ~ 2021-01-31\n\n")
        f.write("## 验证结果统计\n\n")
        f.write(pd.DataFrame(results).to_markdown(index=False))
        f.write("\n\n")
        f.write("## 发现的问题\n\n")
        if issues:
            df_issues = pd.DataFrame(issues)
            priority_order = {"P0": 0, "P1": 1, "P2": 2}
            df_issues["priority_order"] = df_issues["priority"].map(priority_order)
            df_issues = df_issues.sort_values("priority_order").drop(
                "priority_order", axis=1
            )
            f.write(df_issues.to_markdown(index=False))
        else:
            f.write("✅ 未发现问题！\n")

    print(f"\nReport saved to: {report_path}")
    return report_path


# ═══════════════════════════════════════════════════════════════════
# 模式 3: 轻量分析 (原 lightweight)
# ═══════════════════════════════════════════════════════════════════


_LIGHTWEIGHT_SELF_EXCLUDE = {
    "__init__.py",
    "base.py",
    "factory.py",
    "run_validation.py",
}


def _list_factor_files(factors_dir: str) -> list[str]:
    return sorted(
        fn
        for fn in os.listdir(factors_dir)
        if fn.endswith(".py") and fn not in _LIGHTWEIGHT_SELF_EXCLUDE
    )


def _analyze_factor_file(filepath: str, filename: str) -> dict:
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    factors = []
    for pattern in (
        r'@FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
        r'FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
    ):
        for match in re.findall(pattern, content):
            if match not in factors:
                factors.append(match)

    if "qlib_alpha" in filename:
        for match in re.findall(r"class\s+(Alpha\w+)\s*\(", content):
            factors.append(f"qlib_alpha_{match}")

    return {
        "file": filename,
        "category": filename.replace(".py", ""),
        "factors": factors,
        "factor_count": len(factors),
        "lines_of_code": len(content.split("\n")),
    }


def run_lightweight(output_dir: str | None = None) -> str:
    random.seed(RANDOM_SEED)
    root = output_dir or _project_root()
    factors_dir = os.path.join(root, "analysis_v2", "factors")
    report_path = _report_path(root)

    print("=" * 60)
    print("Lightweight Factor Validation Analysis")
    print("=" * 60)

    factor_files = _list_factor_files(factors_dir)
    print(f"Found {len(factor_files)} factor module files")

    all_results = []
    all_factors: list[tuple[str, str]] = []
    category_counts: dict[str, int] = defaultdict(int)

    for filename in factor_files:
        result = _analyze_factor_file(os.path.join(factors_dir, filename), filename)
        all_results.append(result)
        all_factors.extend((f, result["category"]) for f in result["factors"])
        category_counts[result["category"]] += result["factor_count"]
        print(
            f"  {filename}: {result['factor_count']} factors, {result['lines_of_code']} LOC"
        )

    total_factors = len(all_factors)
    print(f"\nTotal factors found: {total_factors}")
    print(f"Categories: {sorted(category_counts.keys())}")

    num_samples = min(20, total_factors)
    print(f"\nSampling {num_samples} factors...")
    sampled = (
        random.sample(all_factors, num_samples)
        if total_factors > num_samples
        else all_factors
    )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- **执行时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **随机种子:** {RANDOM_SEED}\n")
        f.write(f"- **因子模块数量:** {len(factor_files)}\n")
        f.write(f"- **总因子数量:** {total_factors}\n\n")
        f.write("## 按分类统计\n\n| 分类 | 因子数量 |\n|------|----------|\n")
        f.writelines(
            f"| {cat} | {count} |\n"
            for cat, count in sorted(category_counts.items(), key=lambda x: -x[1])
        )
        f.write("\n## 抽样因子列表\n\n| 因子名称 | 分类 |\n|----------|------|\n")
        f.writelines(
            f"| {factor_name} | {cat} |\n" for factor_name, cat in sorted(sampled)
        )
        f.write("\n## 模块详情\n\n")
        for result in sorted(all_results, key=lambda x: -x["factor_count"]):
            f.write(f"### {result['file']}\n\n")
            f.write(f"- **分类:** {result['category']}\n")
            f.write(f"- **因子数量:** {result['factor_count']}\n")
            f.write(f"- **代码行数:** {result['lines_of_code']}\n")
            if result["factors"]:
                f.write(f"- **因子示例:** {', '.join(result['factors'][:5])}\n")
                if len(result["factors"]) > 5:
                    f.write(f"  (和其他 {len(result['factors']) - 5} 个因子)\n")
            f.write("\n")
        f.write("---\n\n*报告自动生成 - 此为轻量级验证，未执行实际因子计算*\n")

    print(f"\n✅ Report generated: {report_path}")
    print("=" * 60)
    return report_path


# ═══════════════════════════════════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="因子验证工具")
    parser.add_argument(
        "--mode", choices=["heavy", "scheduled", "lightweight"], default="heavy"
    )
    parser.add_argument(
        "--output-dir", help="报告输出目录（默认: data_cache/temp/validation）"
    )
    args = parser.parse_args()

    random.seed(RANDOM_SEED)

    if args.mode == "heavy":
        _install_mocks()
        run_heavy(args.output_dir)
    elif args.mode == "scheduled":
        run_scheduled(args.output_dir)
    else:
        run_lightweight(args.output_dir)
