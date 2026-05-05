#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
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
from datetime import datetime, timedelta
from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / "build" / "lib"))

# ── FIRST: Setup the mock data source before importing any factors! ──
from importlib.machinery import SourceFileLoader
data_dir = os.path.join(str(project_root), "analysis_v2", "data")
sys.path.insert(0, data_dir)
abstract_module_path = os.path.join(data_dir, "abstract_data_source.py")
abstract_module = SourceFileLoader("abstract_data_source", abstract_module_path).load_module()
DataSourceContext = abstract_module.DataSourceContext

class MockDataSource:
    @staticmethod
    def get_stock_daily(symbol, end_date=None, count=250):
        if end_date is None:
            end_date = datetime.now()
        else:
            end_date = pd.to_datetime(end_date)
        dates = pd.date_range(end=end_date, periods=count, freq='B')
        np.random.seed(42)
        base_price = 10.0
        returns = np.random.normal(0, 0.02, count)
        close = base_price * (1 + returns).cumprod()
        high = close * (1 + np.random.uniform(0, 0.03, count))
        low = close * (1 - np.random.uniform(0, 0.03, count))
        open_ = low + np.random.uniform(0, 1, count) * (high - low)
        volume = np.random.randint(1000000, 10000000, count)
        return pd.DataFrame({
            'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume
        }, index=dates)
    @staticmethod
    def get_valuation(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_financial(*args, **kwargs): return pd.DataFrame()
    @staticmethod
    def get_index_stocks(*args, **kwargs): return []
    @staticmethod
    def get_industry(*args, **kwargs): return pd.DataFrame()

# Directly set the data source without relying on set_data_source method
DataSourceContext._data_source = MockDataSource()

# 问题优先级
PRIORITY_P0 = "P0"  # 崩溃/异常
PRIORITY_P1 = "P1"  # 数值错误或类型错误
PRIORITY_P2 = "P2"  # 边界条件问题（高NaN、时间不对齐等）


def get_registered_factors() -> List[Dict[str, Any]]:
    """
    获取所有已注册的因子

    Returns:
        因子信息列表，每个元素包含 name, category, description
    """
    from analysis_v2.factors import FactorRegistry

    factors = []
    for name in FactorRegistry.list_factors():
        factor = FactorRegistry.get(name)
        if factor:
            factors.append({
                "name": name,
                "category": factor.category,
                "description": factor.description,
                "class": factor.__class__.__name__
            })
    return factors


def select_sample_factors(factors: List[Dict[str, Any]], n: int = 20, seed: int = 42) -> List[Dict[str, Any]]:
    """
    随机抽样因子

    Args:
        factors: 所有因子列表
        n: 抽样数量
        seed: 随机种子

    Returns:
        抽样后的因子列表
    """
    random.seed(seed)

    # 按类别分组，尽量从不同类别抽样
    categories = {}
    for f in factors:
        cat = f["category"] or "other"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(f)

    # 打乱并抽样
    sample = []
    for cat, cat_factors in categories.items():
        random.shuffle(cat_factors)
        sample.extend(cat_factors)

    # 取前 n 个
    return sample[:min(n, len(sample))]


def select_test_dates(n: int = 3) -> List[str]:
    """
    选择测试日期

    Args:
        n: 日期数量

    Returns:
        日期字符串列表，格式 YYYY-MM-DD
    """
    # 选择最近的几个交易日（假设今天是 2026-05-02）
    base_date = datetime(2026, 5, 2)
    dates = []

    for i in range(n):
        # 往回推，跳过周末
        test_date = base_date - timedelta(days=i * 7 + 1)
        # 如果是周末，往前调整
        while test_date.weekday() >= 5:
            test_date -= timedelta(days=1)
        dates.append(test_date.strftime("%Y-%m-%d"))

    return dates


def validate_factor(factor_name: str, symbol: str, test_dates: List[str]) -> Tuple[bool, List[Dict[str, Any]]]:
    """
    验证单个因子

    Args:
        factor_name: 因子名称
        symbol: 测试标的
        test_dates: 测试日期列表

    Returns:
        (是否通过, 问题列表)
    """
    from analysis_v2.factors import FactorRegistry, compute_factor

    issues = []
    factor = FactorRegistry.get(factor_name)

    if factor is None:
        issues.append({
            "priority": PRIORITY_P0,
            "issue": "Factor not found in registry",
            "details": f"Factor {factor_name} could not be retrieved"
        })
        return False, issues

    for end_date in test_dates:
        try:
            # 计算因子
            result = compute_factor(factor_name, symbol, end_date=end_date)

            # 检查返回类型
            if not isinstance(result, (pd.Series, pd.DataFrame)):
                issues.append({
                    "priority": PRIORITY_P1,
                    "issue": "Invalid return type",
                    "date": end_date,
                    "details": f"Expected Series or DataFrame, got {type(result)}"
                })
                continue

            # 检查索引是否为日期类型
            if isinstance(result, pd.Series):
                series_to_check = result
            else:
                if len(result.columns) > 0:
                    series_to_check = result.iloc[:, 0]
                else:
                    issues.append({
                        "priority": PRIORITY_P1,
                        "issue": "Empty DataFrame returned",
                        "date": end_date,
                        "details": "DataFrame has no columns"
                    })
                    continue

            # 检查 NaN 比例
            if len(series_to_check) > 0:
                nan_ratio = series_to_check.isna().sum() / len(series_to_check)
                if nan_ratio > 0.5:
                    issues.append({
                        "priority": PRIORITY_P2,
                        "issue": "High NaN ratio",
                        "date": end_date,
                        "details": f"NaN ratio: {nan_ratio:.2%}"
                    })

            # 检查索引
            if not pd.api.types.is_datetime64_any_dtype(series_to_check.index):
                issues.append({
                    "priority": PRIORITY_P2,
                    "issue": "Index not datetime type",
                    "date": end_date,
                    "details": f"Index dtype: {series_to_check.index.dtype}"
                })

            # 检查值域（针对特定因子）
            if factor_name in ["rsi_6", "rsi_14"]:
                valid_mask = (series_to_check >= 0) & (series_to_check <= 100)
                invalid_count = (~valid_mask).sum()
                if invalid_count > 0:
                    issues.append({
                        "priority": PRIORITY_P1,
                        "issue": "Value out of expected range",
                        "date": end_date,
                        "details": f"RSI should be 0-100, found {invalid_count} invalid values"
                    })

        except Exception as e:
            issues.append({
                "priority": PRIORITY_P0,
                "issue": "Exception during computation",
                "date": end_date,
                "details": f"{type(e).__name__}: {str(e)}"
            })

    return len(issues) == 0, issues


def main():
    """主函数"""
    print("=" * 80)
    print("因子随机抽样验证")
    print("=" * 80)
    print()

    # 配置
    TEST_SYMBOL = "000001.XSHE"
    SAMPLE_SIZE = 20
    RANDOM_SEED = 42

    # 1. 获取已注册因子
    print("[1/5] 获取已注册因子...")
    try:
        all_factors = get_registered_factors()
        print(f"  发现 {len(all_factors)} 个因子")
        categories = {}
        for f in all_factors:
            cat = f["category"] or "other"
            categories[cat] = categories.get(cat, 0) + 1
        for cat, count in categories.items():
            print(f"    - {cat}: {count} 个")
    except Exception as e:
        print(f"  错误: {e}")
        return

    print()

    # 2. 随机抽样
    print("[2/5] 随机抽样因子...")
    sample_factors = select_sample_factors(all_factors, SAMPLE_SIZE, RANDOM_SEED)
    print(f"  抽样 {len(sample_factors)} 个因子:")
    for f in sample_factors:
        print(f"    - {f['name']} ({f['category']}): {f['description']}")

    print()

    # 3. 选择测试日期
    print("[3/5] 选择测试日期...")
    test_dates = select_test_dates(3)
    print(f"  测试日期: {', '.join(test_dates)}")

    print()

    # 4. 执行验证
    print("[4/5] 执行因子验证...")
    results = []
    all_issues = []

    for i, factor_info in enumerate(sample_factors, 1):
        factor_name = factor_info["name"]
        print(f"  [{i}/{len(sample_factors)}] 验证 {factor_name}...", end=" ", flush=True)

        passed, issues = validate_factor(factor_name, TEST_SYMBOL, test_dates)

        if passed:
            print("✓ 通过")
        else:
            print(f"✗ 发现 {len(issues)} 个问题")

        results.append({
            "factor": factor_info,
            "passed": passed,
            "issues": issues
        })

        for issue in issues:
            all_issues.append({
                "factor": factor_name,
                "category": factor_info["category"],
                **issue
            })

    print()

    # 5. 生成报告
    print("[5/5] 生成验证报告...")

    # 统计
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed

    p0_issues = [i for i in all_issues if i["priority"] == PRIORITY_P0]
    p1_issues = [i for i in all_issues if i["priority"] == PRIORITY_P1]
    p2_issues = [i for i in all_issues if i["priority"] == PRIORITY_P2]

    # 生成报告
    report_lines = []
    report_lines.append("# 因子随机抽样验证报告")
    report_lines.append("")
    report_lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report_lines.append(f"**随机种子**: {RANDOM_SEED}")
    report_lines.append(f"**测试标的**: {TEST_SYMBOL}")
    report_lines.append("")
    report_lines.append("## 摘要")
    report_lines.append("")
    report_lines.append(f"- 总因子数: {len(all_factors)}")
    report_lines.append(f"- 抽样因子数: {total}")
    report_lines.append(f"- 通过: {passed} ({passed/total*100:.1f}%)")
    report_lines.append(f"- 失败: {failed} ({failed/total*100:.1f}%)")
    report_lines.append("")
    report_lines.append("### 问题统计")
    report_lines.append("")
    report_lines.append(f"- P0 (崩溃/异常): {len(p0_issues)}")
    report_lines.append(f"- P1 (数值错误): {len(p1_issues)}")
    report_lines.append(f"- P2 (边界问题): {len(p2_issues)}")
    report_lines.append("")
    report_lines.append("## 抽样因子列表")
    report_lines.append("")
    report_lines.append("| 因子名称 | 类别 | 描述 | 状态 |")
    report_lines.append("|---------|------|------|------|")
    for r in results:
        status = "✓ 通过" if r["passed"] else f"✗ 失败 ({len(r['issues'])} 问题)"
        report_lines.append(f"| {r['factor']['name']} | {r['factor']['category']} | {r['factor']['description']} | {status} |")
    report_lines.append("")

    if all_issues:
        report_lines.append("## 问题详情")
        report_lines.append("")

        # P0 问题
        if p0_issues:
            report_lines.append("### P0 - 崩溃/异常")
            report_lines.append("")
            report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
            report_lines.append("|------|------|------|------|")
            for issue in p0_issues:
                report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
            report_lines.append("")

        # P1 问题
        if p1_issues:
            report_lines.append("### P1 - 数值错误")
            report_lines.append("")
            report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
            report_lines.append("|------|------|------|------|")
            for issue in p1_issues:
                report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
            report_lines.append("")

        # P2 问题
        if p2_issues:
            report_lines.append("### P2 - 边界问题")
            report_lines.append("")
            report_lines.append("| 因子 | 问题 | 日期 | 详情 |")
            report_lines.append("|------|------|------|------|")
            for issue in p2_issues:
                report_lines.append(f"| {issue['factor']} | {issue['issue']} | {issue.get('date', '-')} | {issue['details']} |")
            report_lines.append("")

    report_content = "\n".join(report_lines)

    # 保存报告
    report_dir = project_root / "docs"
    report_dir.mkdir(exist_ok=True)
    report_file = report_dir / f"factor-validation-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"

    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"  报告已保存到: {report_file}")
    print()
    print("=" * 80)
    print("验证完成!")
    print(f"通过: {passed}/{total}, 问题: {len(all_issues)}")
    print("=" * 80)

    # 打印报告摘要
    print()
    print("报告摘要:")
    print()
    print(report_content)


if __name__ == "__main__":
    main()
