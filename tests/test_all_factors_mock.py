"""
全量因子测试 - 使用 Mock 数据源

测试所有已注册的因子是否能正常计算。

Note: This is a standalone script, not a pytest test module.
Run directly: python tests/test_all_factors_mock.py
"""

import sys
import traceback
from datetime import datetime

import pandas as pd
import numpy as np

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry

import pytest
pytestmark = pytest.mark.skip(reason="Standalone script, not a pytest test module")


def setup_mock_datasource():
    """设置 Mock 数据源"""
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)
    print(f"MockDataSource 设置完成")
    return ds


def get_all_factors():
    """获取所有已注册的因子"""
    all_factors = FactorRegistry.list_factors()
    print(f"共注册了 {len(all_factors)} 个因子")
    return all_factors


def test_factor(factor_name, symbol="000001.XSHE", end_date="2024-06-30"):
    """测试单个因子"""
    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return {"status": "NOT_FOUND", "error": "Factor not found in registry"}

    try:
        result = factor.compute(symbol, end_date=end_date)
        if isinstance(result, pd.DataFrame):
            return {
                "status": "OK",
                "rows": len(result),
                "cols": list(result.columns),
                "shape": result.shape,
                "has_nan": result.isna().any().any() if not result.empty else False,
            }
        elif isinstance(result, pd.Series):
            return {
                "status": "OK",
                "length": len(result),
                "name": result.name,
                "has_nan": result.isna().any(),
            }
        else:
            return {
                "status": "OK",
                "type": str(type(result)),
            }
    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e),
            "error_type": type(e).__name__,
        }


def test_factor_batch(factor_name, symbols=None, end_date="2024-06-30"):
    """测试批量计算"""
    if symbols is None:
        symbols = ["000001.XSHE", "000002.XSHE", "600000.XSHG"]

    factor = FactorRegistry.get(factor_name)
    if factor is None:
        return {"status": "NOT_FOUND", "error": "Factor not found in registry"}

    try:
        if hasattr(factor, 'compute_batch'):
            result = factor.compute_batch(symbols, end_date=end_date)
            if isinstance(result, pd.DataFrame):
                return {
                    "status": "OK",
                    "shape": result.shape,
                    "cols": list(result.columns),
                    "has_nan": result.isna().any().any() if not result.empty else False,
                }
        return {"status": "SKIPPED", "reason": "No compute_batch method"}
    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e),
            "error_type": type(e).__name__,
        }


def run_all_factors_test():
    """运行所有因子测试"""
    print("=" * 80)
    print("全量因子测试 - Mock 数据源")
    print("=" * 80)
    print()

    ds = setup_mock_datasource()

    factors = get_all_factors()

    print()
    print(f"测试参数:")
    print(f"  Symbol: 000001.XSHE")
    print(f"  End Date: 2024-06-30")
    print()

    results = {}
    errors = []
    warnings = []

    for i, factor_name in enumerate(factors):
        if (i + 1) % 20 == 0:
            print(f"进度: {i + 1}/{len(factors)} ...")

        result = test_factor(factor_name)
        results[factor_name] = result

        if result["status"] == "ERROR":
            errors.append((factor_name, result))
        elif result["status"] == "NOT_FOUND":
            errors.append((factor_name, result))
        elif result.get("has_nan", False):
            warnings.append((factor_name, result, "Has NaN values"))
        elif result.get("status") == "OK" and result.get("has_nan", False):
            warnings.append((factor_name, result, "Contains NaN"))

    print()
    print("=" * 80)
    print("测试结果汇总")
    print("=" * 80)

    ok_count = sum(1 for r in results.values() if r.get("status") == "OK")
    error_count = len(errors)
    warning_count = len(warnings)

    print(f"\n总计: {len(factors)} 个因子")
    print(f"  ✅ 正常: {ok_count}")
    print(f"  ❌ 错误: {error_count}")
    print(f"  ⚠️  警告: {warning_count}")

    if errors:
        print()
        print("=" * 80)
        print("错误详情 (ERROR)")
        print("=" * 80)
        for factor_name, result in errors:
            print(f"\n❌ {factor_name}")
            print(f"   Status: {result['status']}")
            if "error" in result:
                print(f"   Error: {result['error']}")
            if "error_type" in result:
                print(f"   Error Type: {result['error_type']}")

    if warnings:
        print()
        print("=" * 80)
        print("警告详情 (WARNING)")
        print("=" * 80)
        for factor_name, result, reason in warnings[:20]:
            print(f"\n⚠️  {factor_name}")
            print(f"   Reason: {reason}")
            if result.get("has_nan"):
                print(f"   Contains NaN: Yes")

    print()
    print("=" * 80)
    print("错误因子列表 (可用于调试)")
    print("=" * 80)
    if errors:
        for factor_name, _ in errors:
            print(f"  - {factor_name}")
    else:
        print("  无")

    return results, errors, warnings


def test_factor_categories():
    """按类别测试因子"""
    print()
    print("=" * 80)
    print("按类别测试因子")
    print("=" * 80)

    factors = get_all_factors()

    categories = {}
    for name in factors:
        factor = FactorRegistry.get(name)
        cat = getattr(factor, 'category', 'unknown') if factor else 'unknown'
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)

    for cat, names in sorted(categories.items()):
        print(f"\n{cat}: {len(names)} 个因子")
        cat_errors = []
        for name in names[:5]:
            result = test_factor(name)
            if result.get("status") != "OK":
                cat_errors.append(name)
        if len(names) > 5:
            print(f"  ... (还有 {len(names) - 5} 个)")
        if cat_errors:
            print(f"  错误: {cat_errors}")


if __name__ == "__main__":
    results, errors, warnings = run_all_factors_test()
    test_factor_categories()

    print()
    if errors:
        print(f"测试完成: {len(errors)} 个错误")
        sys.exit(1)
    else:
        print("测试完成: 所有因子正常")
        sys.exit(0)
