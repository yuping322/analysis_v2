#!/usr/bin/env python3
"""
简化版因子验证脚本 - 只测试因子注册情况，不依赖数据源
"""

import os
import sys
import random
import logging
from datetime import datetime
from collections import defaultdict
from unittest.mock import MagicMock

# Mock scipy
class MockScipy:
    stats = MagicMock()
    stats.norm = MagicMock()
    stats.norm.pdf = MagicMock(return_value=0.5)
    stats.norm.cdf = MagicMock(return_value=0.5)
    stats.rankdata = MagicMock(return_value=[1,2,3])
    stats.linregress = MagicMock(return_value=MagicMock(slope=0.01, intercept=0.1, rvalue=0.5))
    stats.spearmanr = MagicMock(return_value=MagicMock(statistic=0.5, pvalue=0.05))
    stats.mstats = MagicMock()
    signal = MagicMock()
    linalg = MagicMock()
    optimize = MagicMock()
    interpolate = MagicMock()
    sparse = MagicMock()
    special = MagicMock()
    ndimage = MagicMock()
    cluster = MagicMock()
    fft = MagicMock()
    integrate = MagicMock()
    io = MagicMock()
sys.modules['scipy'] = MockScipy()
sys.modules['scipy.stats'] = MockScipy().stats
sys.modules['scipy.signal'] = MockScipy().signal
sys.modules['scipy.linalg'] = MockScipy().linalg
sys.modules['scipy.optimize'] = MockScipy().optimize
sys.modules['scipy.interpolate'] = MockScipy().interpolate
sys.modules['scipy.sparse'] = MockScipy().sparse
sys.modules['scipy.special'] = MockScipy().special
sys.modules['scipy.ndimage'] = MockScipy().ndimage
sys.modules['scipy.cluster'] = MockScipy().cluster
sys.modules['scipy.fft'] = MockScipy().fft
sys.modules['scipy.integrate'] = MockScipy().integrate
sys.modules['scipy.io'] = MockScipy().io

# Mock statsmodels
class MockStatsmodels:
    stats = MagicMock()
    stats.multitest = MagicMock()
    api = MagicMock()
sys.modules['statsmodels'] = MockStatsmodels()
sys.modules['statsmodels.stats'] = MockStatsmodels().stats
sys.modules['statsmodels.stats.multitest'] = MockStatsmodels().stats.multitest
sys.modules['statsmodels.api'] = MockStatsmodels().api

# Mock pyarrow properly
class MockPyArrow:
    __version__ = "15.0.0"
    DataType = MagicMock()
    types = MagicMock()
    compute = MagicMock()
    parquet = MagicMock()
    fs = MagicMock()
sys.modules['pyarrow'] = MockPyArrow()

# Mock evaluation module that causes matplotlib imports
sys.modules['analysis_v2.evaluation'] = MagicMock()
sys.modules['analysis_v2.evaluation.core'] = MagicMock()
sys.modules['analysis_v2.evaluation.reporting'] = MagicMock()
sys.modules['analysis_v2.evaluation.fdr'] = MagicMock()
sys.modules['analysis_v2.evaluation.metrics'] = MagicMock()
sys.modules['analysis_v2.evaluation.visualization'] = MagicMock()

# Mocks for other missing optional dependencies
for m in ['akshare', 'duckdb', 'jk2bt', 'ta', 'openpyxl', 'sklearn', 'joblib',
          'psutil', 'requests', 'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
          'loguru', 'tqdm', 'pyqlib', 'qlib', 'hypothesis', 'osqp',
          'jupyter_lsp', 'jupyter_server', 'numpy._core._multiarray_tests',
          'scipy_doctest', 'pytest_run_parallel', 'curl_cffi', 'IPython',
          'gs_quant', 'gs_quant.common', 'cvxpy', 'fastparquet',
          'pandas_market_calendars', 'exchange_calendars',
          'matplotlib', 'matplotlib.pyplot', 'plotly', 'numba',
          'xarray', 'networkx', 'lightgbm', 'xgboost', 'catboost',
          'torch', 'torch.nn', 'torch.optim', 'tensorflow', 'keras',
          'transformers', 'datasets', 'tokenizers', 'pywt', 'nptyping',
          'beartype', 'pyarrow']:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# Make matplotlib a package-like mock
if 'matplotlib' in sys.modules:
    plt_mock = MagicMock()
    sys.modules['matplotlib.pyplot'] = plt_mock
    sys.modules['matplotlib.cm'] = MagicMock()
    sys.modules['matplotlib.colors'] = MagicMock()

# Mock talib
talib_wrapper_mod = MagicMock()
talib_wrapper_mod._TALIB_AVAILABLE = False
talib_wrapper_mod.__all__ = []
sys.modules['analysis_v2.indicators.talib_wrapper'] = talib_wrapper_mod
talib_mod = MagicMock()
talib_mod.abstract = MagicMock()
talib_mod.stream = MagicMock()
sys.modules['talib'] = talib_mod
sys.modules['talib.abstract'] = talib_mod.abstract
sys.modules['talib.stream'] = talib_mod.stream

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 问题优先级定义
PRIORITY_P0 = "P0"  # 崩溃/异常
PRIORITY_P1 = "P1"  # 数值错误或类型错误
PRIORITY_P2 = "P2"  # 边界条件问题

# Constants for the full validation
RANDOM_SEED = 42
SYMBOL = "000001.XSHE"
DATE_START = "2025-01-01"
DATE_END = "2026-04-25"
NUM_DAYS = 3
FACTORS_PER_DAY = 20
MIN_HISTORY = 120


def get_trading_dates(start, end):
    from datetime import timedelta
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


def select_factors_by_category(all_factors, num, categories, FactorRegistry):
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


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始因子验证（完整版 - 抽样计算）")
    logger.info("=" * 60)

    issues = []
    results = []

    try:
        # 导入因子模块
        logger.info("正在导入因子模块...")
        from analysis_v2.factors import FactorRegistry
        from analysis_v2.data.mock_adapter import MockDataSource
        from analysis_v2.data.abstract_data_source import DataSourceContext
        import numpy as np
        import pandas as pd
        logger.info("因子模块导入成功")
    except Exception as e:
        logger.error("因子模块导入失败: %s", e, exc_info=True)
        issues.append({
            "priority": PRIORITY_P0,
            "factor": "模块导入",
            "category": "system",
            "description": "模块导入失败: %s" % e
        })
        # 生成失败报告
        generate_failure_report(issues)
        return 1

    # Set up mock data source
    ds = MockDataSource(seed=RANDOM_SEED)
    DataSourceContext.set_data_source(ds)

    random.seed(RANDOM_SEED)

    try:
        # Get all factors and categories
        categories = FactorRegistry.list_categories()
        all_factor_names = sorted(FactorRegistry.list_factors())
        total_factors = len(all_factor_names)
        logger.info("发现 %d 个因子，分布在 %d 个类别中", total_factors, len(categories))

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
        preferred_categories = [c for c in all_categories if c not in ('qlib', 'alpha101', 'alpha191')]
        preferred_categories = preferred_categories + ['qlib', 'alpha101', 'alpha191']

        # Get trading days
        all_trading_days = get_trading_dates(DATE_START, DATE_END)
        selected_days = random.sample(all_trading_days, NUM_DAYS)
        selected_days.sort()
        logger.info("Selected trading days: %s", selected_days)

        # Validate for each day
        for day in selected_days:
            selected_factors = select_factors_by_category(all_factor_names, FACTORS_PER_DAY, preferred_categories, FactorRegistry)
            logger.info("Day %s: %d factors selected", day, len(selected_factors))

            for factor_name in selected_factors:
                try:
                    factor_obj = FactorRegistry.get(factor_name)
                    category = getattr(factor_obj, 'category', 'unknown') if factor_obj else 'unknown'

                    # Check 1: compute without exception
                    try:
                        result = factor_obj.compute(SYMBOL, end_date=day, count=MIN_HISTORY)
                    except Exception as e:
                        issues.append({
                            "priority": PRIORITY_P0,
                            "factor": factor_name,
                            "category": category,
                            "description": f"compute() failed: {str(e)[:200]}"
                        })
                        results.append({
                            "factor": factor_name, "category": category, "date": day,
                            "status": "failed", "severity": "P0"
                        })
                        continue

                    # Check 2: return type
                    if not isinstance(result, (pd.Series, pd.DataFrame)):
                        issues.append({
                            "priority": PRIORITY_P1,
                            "factor": factor_name, "category": category,
                            "description": f"bad return type: {type(result).__name__}"
                        })
                        results.append({
                            "factor": factor_name, "category": category, "date": day,
                            "status": "failed", "severity": "P1"
                        })
                        continue

                    # Check 3: numerical issues
                    numerical_issues = []
                    if isinstance(result, pd.Series):
                        if len(result) > 0:
                            nan_ratio = result.isna().sum() / len(result)
                            if nan_ratio > 0.9:
                                numerical_issues.append(f"high_nan ({nan_ratio:.2%})")
                        non_nan = result.dropna()
                        if len(non_nan) > 0:
                            if np.isinf(non_nan).any():
                                numerical_issues.append("inf_values")
                    elif isinstance(result, pd.DataFrame):
                        for col in result.columns:
                            if len(result[col]) > 0:
                                nan_ratio = result[col].isna().sum() / len(result[col])
                                if nan_ratio > 0.9:
                                    numerical_issues.append(f"high_nan_{col} ({nan_ratio:.2%})")
                            non_nan = result[col].dropna()
                            if len(non_nan) > 0:
                                if np.isinf(non_nan).any():
                                    numerical_issues.append(f"inf_values_{col}")

                    if numerical_issues:
                        issues.append({
                            "priority": PRIORITY_P2, "factor": factor_name,
                            "category": category,
                            "description": f"numerical issues: {', '.join(numerical_issues)}"
                        })

                    # Check 4: time alignment
                    time_ok = True
                    time_desc = ""
                    if result is not None and not result.empty:
                        idx = result.index
                        if len(idx) > 0:
                            last_date = idx[-1]
                            last_str = last_date.strftime("%Y-%m-%d") if isinstance(last_date, pd.Timestamp) else str(last_date)
                            if last_str != day:
                                time_ok = False
                                time_desc = f"time misalignment: last date {last_str}, expected {day}"

                    if not time_ok:
                        issues.append({
                            "priority": PRIORITY_P2, "factor": factor_name,
                            "category": category, "description": time_desc
                        })

                    # Check boundary condition
                    try:
                        _ = factor_obj.compute(SYMBOL, end_date=day, count=5)
                    except Exception as e:
                        issues.append({
                            "priority": PRIORITY_P2, "factor": factor_name,
                            "category": category,
                            "description": f"boundary fail (count=5): {str(e)[:200]}"
                        })

                    results.append({
                        "factor": factor_name, "category": category, "date": day,
                        "status": "passed" if not numerical_issues and time_ok else "warned",
                        "severity": "none" if not numerical_issues and time_ok else "P2"
                    })

                except Exception as e:
                    issues.append({
                        "priority": PRIORITY_P1,
                        "factor": factor_name,
                        "category": "unknown",
                        "description": "获取因子失败: %s" % e
                    })
                    results.append({
                        "factor": factor_name,
                        "category": "unknown",
                        "date": day,
                        "status": "failed",
                        "severity": "P1"
                    })

    except Exception as e:
        logger.error("获取因子列表失败: %s", e, exc_info=True)
        issues.append({
            "priority": PRIORITY_P0,
            "factor": "注册表",
            "category": "system",
            "description": "获取因子列表失败: %s" % e
        })

    # 生成报告
    logger.info("正在生成报告...")
    report_path = generate_full_report(categories, selected_days, results, issues)

    logger.info("=" * 60)
    logger.info("验证完成")
    logger.info("  - 检查因子: %d", len(results))
    logger.info("  - 发现问题: %d", len(issues))
    logger.info("  - 报告: %s", report_path)
    logger.info("=" * 60)

    # 返回退出码
    p0_issues = [i for i in issues if i['priority'] == PRIORITY_P0]
    return 1 if p0_issues else 0


def generate_full_report(categories, selected_days, results, issues):
    """生成完整验证报告"""
    if not os.path.exists("docs"):
        os.makedirs("docs")
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    filename = f"factor-validation-{timestamp}.md"
    filepath = os.path.join("docs", filename)

    # Stats
    p0_issues = [i for i in issues if i['priority'] == PRIORITY_P0]
    p1_issues = [i for i in issues if i['priority'] == PRIORITY_P1]
    p2_issues = [i for i in issues if i['priority'] == PRIORITY_P2]
    passed = sum(1 for r in results if r['status'] == 'passed')
    warned = sum(1 for r in results if r['status'] == 'warned')
    failed = sum(1 for r in results if r['status'] == 'failed')
    total = len(results)
    pass_rate = (passed + warned)/total*100 if total > 0 else 0

    # Category stats
    cat_stats = defaultdict(lambda: {'total':0, 'pass':0, 'warn':0, 'fail':0})
    for r in results:
        cat = r['category']
        cat_stats[cat]['total'] +=1
        if r['status'] == 'passed': cat_stats[cat]['pass'] +=1
        elif r['status'] == 'warned': cat_stats[cat]['warn'] +=1
        else: cat_stats[cat]['fail'] +=1

    md_content = "# Factor Random Sampling Validation Report\n\n"
    md_content += f"**Execution Time**: {datetime.now().isoformat()}\n"
    md_content += f"**Random Seed**: {RANDOM_SEED}\n"
    md_content += f"**Date Range**: {DATE_START} ~ {DATE_END}\n"
    md_content += f"**Sampling Plan**: {NUM_DAYS} trading days x {FACTORS_PER_DAY} factors/day = {NUM_DAYS * FACTORS_PER_DAY} total\n"
    md_content += f"**Test Symbol**: {SYMBOL}\n"
    md_content += f"**History Length**: {MIN_HISTORY} trading days\n"
    md_content += "\n---\n\n"

    md_content += "## 1. Sampling Statistics\n\n"
    md_content += "| Metric | Value |\n"
    md_content += "|--------|-------|\n"
    md_content += f"| Total Samples | {total} |\n"
    md_content += f"| Passed | {passed} ({passed/total*100:.1f}%) |\n"
    md_content += f"| Warned | {warned} ({warned/total*100:.1f}%) |\n"
    md_content += f"| Failed | {failed} ({failed/total*100:.1f}%) |\n"
    md_content += f"| Pass Rate (incl. warnings) | {pass_rate:.1f}% |\n"
    md_content += "\n"

    md_content += "### 1.1 Trading Day Distribution\n\n"
    for day in selected_days:
        day_results = [r for r in results if r['date'] == day]
        day_failed = sum(1 for r in day_results if r['status'] == 'failed')
        md_content += f"- **{day}**: {len(day_results)} factors, {day_failed} failed\n"
    md_content += "\n"

    md_content += "### 1.2 Category Pass Rates\n\n"
    md_content += "| Category | Total | Pass | Warn | Fail | Pass Rate |\n"
    md_content += "|----------|-------|------|------|------|-----------|\n"
    for c in sorted(cat_stats.keys()):
        s = cat_stats[c]
        rate = (s['pass'] + s['warn'])/s['total']*100 if s['total']>0 else 0
        md_content += f"| {c} | {s['total']} | {s['pass']} | {s['warn']} | {s['fail']} | {rate:.1f}% |\n"
    md_content += "\n"

    md_content += "### 1.3 Severity Distribution\n\n"
    md_content += "| Level | Count | Meaning |\n"
    md_content += "|-------|-------|---------|\n"
    sev_counts = defaultdict(int)
    for r in results: sev_counts[r['severity']] +=1
    for level in ['P0','P1','P2','none']:
        meaning = {'P0': 'Crash - computation throws exception',
                   'P1': 'Numerical error - wrong type, etc.',
                   'P2': 'Boundary issues - high NaN, time alignment, etc.',
                   'none': 'No issues'}.get(level, level)
        md_content += f"| {level} | {sev_counts.get(level,0)} | {meaning} |\n"
    md_content += "\n"

    if issues:
        md_content += "---\n\n## 2. Issues Found\n\n"
        for p, title in [(PRIORITY_P0, 'P0 - Crash/Exception'), (PRIORITY_P1, 'P1 - Numerical Error'), (PRIORITY_P2, 'P2 - Boundary Issue')]:
            p_issues = [i for i in issues if i['priority'] == p]
            md_content += f"### {title} ({len(p_issues)})\n\n"
            if p_issues:
                md_content += "| Factor | Category | Description |\n"
                md_content += "|--------|----------|-------------|\n"
                for issue in p_issues:
                    md_content += f"| {issue['factor']} | {issue['category']} | {issue['description']} |\n"
            else:
                md_content += f"No {p} issues\n"
            md_content += "\n"

    md_content += "---\n\n## 3. Detailed Results\n\n"
    for day in selected_days:
        md_content += f"### Day: {day}\n\n"
        day_results = [r for r in results if r['date'] == day]
        md_content += "| Factor | Category | Status | Severity |\n"
        md_content += "|--------|----------|--------|----------|\n"
        for r in day_results:
            md_content += f"| {r['factor']} | {r['category']} | {r['status']} | {r['severity']} |\n"
        md_content += "\n"

    md_content += "---\n\n"
    md_content += "*Report generated automatically by factor validation script*\n"
    md_content += f"*Random seed: {RANDOM_SEED} - results are reproducible*\n"

    with open(filepath, 'w') as f:
        f.write(md_content)
    logger.info("Report saved to %s", filepath)
    return filepath


def generate_failure_report(issues):
    """生成失败报告"""
    if not os.path.exists("docs"):
        os.makedirs("docs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = "factor_validation_failed_%s.md" % timestamp
    filepath = os.path.join("docs", filename)

    md_content = "# 因子验证报告 - 失败\n\n"
    md_content += "生成时间: %s\n\n" % datetime.now().isoformat()
    md_content += "## 问题\n\n"

    for issue in issues:
        md_content += "- **%s**: %s\n" % (issue['priority'], issue['description'])

    with open(filepath, 'w') as f:
        f.write(md_content)

    logger.info("失败报告已保存到: %s", filepath)


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

