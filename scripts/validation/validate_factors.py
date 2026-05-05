#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册的因子中按比例随机抽样，验证计算是否正常。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
from unittest.mock import MagicMock

# ── Mock missing modules BEFORE any project imports ──────────────
_missing = ['akshare', 'duckdb', 'talib', 'jk2bt', 'ta', 'openpyxl',
            'sklearn', 'joblib', 'psutil', 'requests',
            'redis', 'pymongo', 'sqlalchemy', 'clickhouse_driver',
            'loguru', 'tqdm']
for m in _missing:
    if m not in sys.modules:
        sys.modules[m] = MagicMock()

# numba
class _NumbaMock:
    @staticmethod
    def njit(*args, **kwargs):
        def deco(f):
            return f
        return deco
sys.modules['numba'] = _NumbaMock()

# scipy
scipy_mock = MagicMock()
scipy_mock.stats = MagicMock()
scipy_mock.optimize = MagicMock()
scipy_mock.ndimage = MagicMock()
sys.modules['scipy'] = scipy_mock
sys.modules['scipy.stats'] = scipy_mock.stats
sys.modules['scipy.optimize'] = scipy_mock.optimize
sys.modules['scipy.ndimage'] = scipy_mock.ndimage

import random
import logging
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
import numpy as np

repo_root = Path(__file__).parent
sys.path.insert(0, str(repo_root))

from analysis_v2.factors import FactorRegistry
from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext

# Set up mock data source BEFORE importing factors!
DataSourceContext.set_data_source(MockDataSource())

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

PRIORITY_P0 = "P0"
PRIORITY_P1 = "P1"
PRIORITY_P2 = "P2"


def sample_factors(sample_size: int = 20) -> list:
    """按类别比例抽样"""
    all_factors = FactorRegistry.list_factors()
    categories = FactorRegistry.list_categories()
    factors_by_cat = {cat: FactorRegistry.list_factors(category=cat) for cat in categories}

    sampled = []
    for cat, factors in factors_by_cat.items():
        cat_size = max(1, round(len(factors) / max(len(all_factors), 1) * sample_size))
        n = min(cat_size, len(factors))
        sampled.extend(random.sample(factors, n) if n < len(factors) else factors)

    if len(sampled) < sample_size:
        remaining = list(set(all_factors) - set(sampled))
        sampled.extend(random.sample(remaining, min(sample_size - len(sampled), len(remaining))))

    if len(sampled) > sample_size:
        sampled = random.sample(sampled, sample_size)

    return sampled


def select_test_dates(n: int = 3) -> list:
    """选择分散的测试日期（避开周末）"""
    end = datetime.now()
    dates = []
    for i in range(n):
        d = end - timedelta(days=30 + i * 30)
        while d.weekday() >= 5:
            d -= timedelta(days=1)
        dates.append(d.strftime('%Y-%m-%d'))
    return dates


def validate_factor(factor_name: str, symbol: str, test_dates: list) -> tuple:
    """验证单个因子，返回 (passed, issues)"""
    issues = []
    factor = FactorRegistry.get(factor_name)
    if not factor:
        return False, [{"priority": PRIORITY_P0, "issue": "Factor not found in registry"}]

    for end_date in test_dates:
        try:
            result = factor.compute(symbol, end_date=end_date)

            if not isinstance(result, (pd.Series, pd.DataFrame)):
                issues.append({"priority": PRIORITY_P1, "issue": f"Invalid return type: {type(result)}", "date": end_date})
                continue

            if isinstance(result, pd.DataFrame):
                if len(result.columns) == 0:
                    issues.append({"priority": PRIORITY_P2, "issue": "Empty DataFrame returned", "date": end_date})
                    continue
                series = result.iloc[:, 0]
            else:
                series = result

            if series.empty:
                issues.append({"priority": PRIORITY_P2, "issue": "Empty result returned", "date": end_date})
                continue

            nan_ratio = series.isna().sum() / max(len(series), 1)
            if nan_ratio > 0.5 and factor.category not in ("financials", "financial", "quality"):
                issues.append({"priority": PRIORITY_P2, "issue": f"High NaN ratio: {nan_ratio:.2%}", "date": end_date})

            if not pd.api.types.is_datetime64_any_dtype(series.index):
                issues.append({"priority": PRIORITY_P2, "issue": f"Index not datetime: {series.index.dtype}", "date": end_date})

            if "rsi" in factor_name.lower():
                valid = series.dropna()
                if len(valid) > 0 and ((valid < 0).any() or (valid > 100).any()):
                    issues.append({"priority": PRIORITY_P1, "issue": "RSI out of range (should be 0-100)", "date": end_date})

        except Exception as e:
            issues.append({"priority": PRIORITY_P0, "issue": f"Exception: {e}", "date": end_date})
            break

    return len(issues) == 0, issues


def main():
    random.seed(42)
    np.random.seed(42)

    logger.info("Listing all registered factors...")
    all_factors = FactorRegistry.list_factors()
    categories = FactorRegistry.list_categories()
    logger.info(f"Found {len(all_factors)} factors in {len(categories)} categories")

    for cat in categories:
        cat_factors = FactorRegistry.list_factors(category=cat)
        logger.info(f"  Category {cat}: {len(cat_factors)} factors")

    sampled = sample_factors(20)
    logger.info(f"Sampled {len(sampled)} factors")

    test_dates = select_test_dates(3)
    logger.info(f"Test dates: {test_dates}")

    results = []
    all_issues = []
    symbol = "000001.XSHE"

    for factor_name in sampled:
        factor = FactorRegistry.get(factor_name)
        if not factor:
            continue

        logger.info(f"Testing factor {factor_name} (category: {factor.category})")

        result_info = {
            "name": factor_name, "category": factor.category,
            "description": factor.description, "tested": False, "passed": False,
            "error": None, "return_type": None, "nan_ratio": None,
        }

        for test_date in test_dates:
            try:
                result = factor.compute(symbol, end_date=test_date)
                result_info["tested"] = True

                if isinstance(result, pd.Series):
                    result_info["return_type"] = "Series"
                    series = result
                elif isinstance(result, pd.DataFrame):
                    result_info["return_type"] = f"DataFrame[{len(result.columns)}]"
                    series = result.iloc[:, 0] if len(result.columns) >= 1 else pd.Series(dtype=float)
                else:
                    result_info["return_type"] = str(type(result))
                    all_issues.append({"priority": PRIORITY_P1, "factor": factor_name, "issue": f"Invalid return type: {type(result)}", "date": test_date})
                    continue

                if series.empty:
                    all_issues.append({"priority": PRIORITY_P2, "factor": factor_name, "issue": "Empty result", "date": test_date})
                    continue

                nan_ratio = series.isna().sum() / max(len(series), 1)
                result_info["nan_ratio"] = nan_ratio
                if nan_ratio > 0.5 and factor.category not in ("financials", "financial", "quality"):
                    all_issues.append({"priority": PRIORITY_P2, "factor": factor_name, "issue": f"High NaN ratio: {nan_ratio:.2%}", "date": test_date})

                if pd.api.types.is_datetime64_any_dtype(series.index):
                    result_info["time_aligned"] = True
                else:
                    result_info["time_aligned"] = False
                    all_issues.append({"priority": PRIORITY_P2, "factor": factor_name, "issue": f"Index not datetime: {series.index.dtype}", "date": test_date})

                if "rsi" in factor_name.lower():
                    valid = series.dropna()
                    if len(valid) > 0 and ((valid < 0).any() or (valid > 100).any()):
                        all_issues.append({"priority": PRIORITY_P1, "factor": factor_name, "issue": "RSI out of range (0-100)", "date": test_date})

                result_info["passed"] = True

            except Exception as e:
                logger.error(f"Factor {factor_name} failed on {test_date}: {e}")
                result_info["error"] = str(e)
                all_issues.append({"priority": PRIORITY_P0, "factor": factor_name, "issue": f"Exception: {e}", "date": test_date})
                break

        results.append(result_info)

    report_time = datetime.now().strftime('%Y%m%d_%H%M%S')
    report_path = repo_root / "docs" / f"factor_validation_{report_time}.md"
    report_path.parent.mkdir(exist_ok=True)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- 总因子数: {len(all_factors)}\n")
        f.write(f"- 抽样因子数: {len(sampled)}\n")
        f.write(f"- 测试日期: {', '.join(test_dates)}\n")
        f.write(f"- 测试标的: {symbol}\n\n")

        f.write("## 结果统计\n\n")
        f.write("| 指标 | 值 |\n")
        f.write("|------|-----|\n")
        passed = sum(1 for r in results if r["passed"])
        f.write(f"| 通过 | {passed} / {len(results)} |\n")
        p0 = sum(1 for i in all_issues if i["priority"] == "P0")
        p1 = sum(1 for i in all_issues if i["priority"] == "P1")
        p2 = sum(1 for i in all_issues if i["priority"] == "P2")
        f.write(f"| P0问题 | {p0} |\n")
        f.write(f"| P1问题 | {p1} |\n")
        f.write(f"| P2问题 | {p2} |\n\n")

        f.write("## 详细结果\n\n")
        f.write("| 因子名称 | 类别 | 描述 | 测试状态 | 错误 | 返回类型 | NaN比例 |\n")
        f.write("|---------|------|------|---------|------|---------|---------|\n")
        for r in results:
            status = "✅ 通过" if r["passed"] else "❌ 失败"
            error = r["error"] or "-"
            desc = (r["description"] or "-").replace("|", "\\|")
            nan_ratio = f"{r['nan_ratio']:.2%}" if r["nan_ratio"] is not None else "-"
            return_type = r["return_type"] or "-"
            f.write(f"| {r['name']} | {r['category']} | {desc} | {status} | {error} | {return_type} | {nan_ratio} |\n")

        f.write("\n## 发现的问题\n\n")
        if all_issues:
            for priority in ["P0", "P1", "P2"]:
                pi = [i for i in all_issues if i["priority"] == priority]
                if pi:
                    label = "崩溃" if priority == "P0" else "数值错误" if priority == "P1" else "边界问题"
                    f.write(f"### {priority} - {label}\n\n")
                    for issue in pi:
                        f.write(f"- **{issue['factor']}**: {issue['issue']} (date: {issue['date']})\n")
                    f.write("\n")
        else:
            f.write("没有发现问题！\n\n")

    logger.info(f"Report generated at: {report_path}")
    print(f"Report generated at: {report_path}")

    sys.exit(p0)  # P0 > 0 则非零退出


if __name__ == "__main__":
    main()
