from __future__ import annotations

#!/usr/bin/env python3
"""
轻量级因子验证 - 不执行实际计算，只分析代码结构
"""
import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime

# Add project root to path
project_root = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
sys.path.insert(0, project_root)

# Constants
RANDOM_SEED = 42
NUM_SAMPLE_FACTORS = 20
FACTORS_DIR = os.path.join(project_root, "analysis_v2", "factors")


def list_factor_files():
    """List all factor module files."""
    factor_files = []
    for filename in os.listdir(FACTORS_DIR):
        if filename.endswith(".py") and filename not in (
            "__init__.py",
            "base.py",
            "factory.py",
            "run_validation.py",
            "run_validation_fixed.py",
            "run_scheduled_validation.py",
            "run_validation_v2.py",
            "run_lightweight_validation.py",
        ):
            factor_files.append(filename)
    return sorted(factor_files)


def analyze_factor_file(filename):
    """Analyze a factor module file to find factors."""
    filepath = os.path.join(FACTORS_DIR, filename)
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    factors = []
    category = filename.replace(".py", "")

    # Look for @FactorRegistry.register decorator
    register_patterns = [
        r'@FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
        r'FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
    ]

    for pattern in register_patterns:
        matches = re.findall(pattern, content)
        for match in matches:
            if match not in factors:
                factors.append(match)

    # Look for QLIB alpha factors
    if "qlib_alpha" in filename:
        alpha_pattern = r"class\s+(Alpha\w+)\s*\("
        matches = re.findall(alpha_pattern, content)
        for match in matches:
            factors.append(f"qlib_alpha_{match}")

    return {
        "file": filename,
        "category": category,
        "factors": factors,
        "factor_count": len(factors),
        "lines_of_code": len(content.split("\n")),
    }


def main():
    random.seed(RANDOM_SEED)

    print("=" * 60)
    print("Lightweight Factor Validation Analysis")
    print("=" * 60)

    # Analyze all factor files
    factor_files = list_factor_files()
    print(f"Found {len(factor_files)} factor module files")

    all_results = []
    all_factors = []
    category_counts = defaultdict(int)

    for filename in factor_files:
        result = analyze_factor_file(filename)
        all_results.append(result)
        all_factors.extend([(f, result["category"]) for f in result["factors"]])
        category_counts[result["category"]] += result["factor_count"]
        print(
            f"  {filename}: {result['factor_count']} factors, {result['lines_of_code']} LOC"
        )

    total_factors = len(all_factors)
    print(f"\nTotal factors found: {total_factors}")
    print(f"Categories: {sorted(category_counts.keys())}")

    # Sample factors
    print(f"\nSampling {min(NUM_SAMPLE_FACTORS, total_factors)} factors...")
    if total_factors > NUM_SAMPLE_FACTORS:
        sampled = random.sample(all_factors, NUM_SAMPLE_FACTORS)
    else:
        sampled = all_factors

    # Generate report
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = os.path.join(
        project_root,
        "data_cache",
        "temp",
        "validation",
        f"factor-validation-{timestamp}.md",
    )
    os.makedirs(os.path.dirname(report_path), exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- **执行时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **随机种子:** {RANDOM_SEED}\n")
        f.write(f"- **因子模块数量:** {len(factor_files)}\n")
        f.write(f"- **总因子数量:** {total_factors}\n\n")

        f.write("## 按分类统计\n\n")
        f.write("| 分类 | 因子数量 |\n")
        f.write("|------|----------|\n")
        f.writelines(
            f"| {cat} | {count} |\n"
            for cat, count in sorted(category_counts.items(), key=lambda x: -x[1])
        )
        f.write("\n")

        f.write("## 抽样因子列表\n\n")
        f.write("| 因子名称 | 分类 |\n")
        f.write("|----------|------|\n")
        f.writelines(
            f"| {factor_name} | {category} |\n"
            for factor_name, category in sorted(sampled)
        )
        f.write("\n")

        f.write("## 模块详情\n\n")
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

        f.write("---\n\n")
        f.write("*报告自动生成 - 此为轻量级验证，未执行实际因子计算*\n")

    print(f"\n✅ Report generated: {report_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
