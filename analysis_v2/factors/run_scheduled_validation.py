from __future__ import annotations

#!/usr/bin/env python3
"""
因子随机抽样验证 - 定时任务执行脚本
"""
import os
import random
import sys
from datetime import datetime

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from analysis_v2.factors import FactorRegistry


def main():
    # Set random seed
    random.seed(42)
    np.random.seed(42)

    # Get all registered factors
    registry = FactorRegistry()
    all_factors = registry.list_factors()
    print(f"Total registered factors: {len(all_factors)}")

    # Sample factors (20 total, from different categories)
    num_samples = min(20, len(all_factors))
    sampled_factors = random.sample(all_factors, num_samples)
    print(f"Sampled factors: {sampled_factors}")

    # Test dates - pick 3 historical trading days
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

            # Run compute()
            # Note: We'll use date range covering our test dates
            result = factor_instance.compute(
                start_date="2019-12-01", end_date="2021-01-31", securities=[test_symbol]
            )

            # Validate
            valid = True
            issues_found = []

            # Check return type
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

            # Check if result is empty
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

            # Check NaN ratio (if not empty)
            if valid:
                if isinstance(result, pd.DataFrame):
                    nan_ratio = result.isna().mean().mean()
                else:
                    nan_ratio = result.isna().mean()

                # Skip financial factors for strict NaN check? For now just check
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

    # Generate report
    report_name = f"factor-validation-{datetime.now().strftime('%Y-%m-%d-%H%M')}.md"
    report_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "data_cache",
        "temp",
        "validation",
        report_name,
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- 执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- 抽样因子数: {len(sampled_factors)}\n")
        f.write(f"- 测试标的: {test_symbol}\n")
        f.write("- 测试日期范围: 2019-12-01 ~ 2021-01-31\n\n")

        f.write("## 验证结果统计\n\n")
        df_results = pd.DataFrame(results)
        f.write(df_results.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 发现的问题\n\n")
        if issues:
            df_issues = pd.DataFrame(issues)
            # Sort by priority: P0 > P1 > P2
            priority_order = {"P0": 0, "P1": 1, "P2": 2}
            df_issues["priority_order"] = df_issues["priority"].map(priority_order)
            df_issues = df_issues.sort_values("priority_order").drop(
                "priority_order", axis=1
            )
            f.write(df_issues.to_markdown(index=False))
        else:
            f.write("✅ 未发现问题！\n")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
