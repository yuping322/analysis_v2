
"""
因子随机抽样验证脚本
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import os
import random
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Tuple, Union
import pandas as pd
import numpy as np

# Add the project root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Import our factor system
try:
    from alt_data_pipeline.factors import FactorRegistry
    logger.info("Successfully imported FactorRegistry")
except ImportError as e:
    logger.error(f"Failed to import FactorRegistry: {e}")
    sys.exit(1)

# Constants
SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
MAX_NAN_RATIO = 0.5
DOCS_DIR = os.path.join(os.path.dirname(__file__), "docs")

# Create docs directory if not exists
os.makedirs(DOCS_DIR, exist_ok=True)


def get_test_dates(n_dates: int = 3) -> List[str]:
    """生成测试日期列表"""
    end_date = datetime.now()
    dates = []
    for i in range(n_dates):
        date = end_date - timedelta(days=30 + i * 7)
        dates.append(date.strftime("%Y-%m-%d"))
    return dates


def validate_factor(factor, symbol: str, test_dates: List[str]) -> Dict[str, Any]:
    """验证单个因子"""
    result = {
        "name": factor.name,
        "category": factor.category,
        "description": getattr(factor, "description", ""),
        "status": "PASS",
        "errors": [],
        "warnings": []
    }

    for date in test_dates:
        try:
            logger.info(f"Computing {factor.name} for {symbol} at {date}")
            value = factor.compute(symbol, end_date=date)

            # Check return type
            if not isinstance(value, (pd.Series, pd.DataFrame)):
                result["status"] = "P1"
                result["errors"].append(f"Invalid return type: {type(value)}, expected Series/DataFrame")
                continue

            # Check if empty
            if value.empty:
                result["status"] = "P2"
                result["warnings"].append(f"Returned empty result for date {date}")
                continue

            # Check index type
            if not isinstance(value.index, pd.DatetimeIndex):
                result["status"] = "P2"
                result["warnings"].append(f"Index is not DatetimeIndex: {type(value.index)}")

            # Check NaN ratio (skip financial factors)
            if factor.category != "financials":
                if isinstance(value, pd.Series):
                    nan_ratio = value.isna().mean()
                else:
                    nan_ratio = value.isna().mean().mean()
                if nan_ratio > MAX_NAN_RATIO:
                    result["status"] = "P2"
                    result["warnings"].append(f"High NaN ratio: {nan_ratio:.2%} for date {date}")

            # Check value ranges for known factors
            if "rsi" in factor.name.lower():
                if isinstance(value, pd.Series):
                    min_val, max_val = value.min(), value.max()
                else:
                    min_val, max_val = value.min().min(), value.max().max()
                if min_val < 0 or max_val > 100:
                    result["status"] = "P1"
                    result["errors"].append(f"RSI out of range: min={min_val}, max={max_val}")

        except Exception as e:
            logger.error(f"Factor {factor.name} failed: {e}")
            result["status"] = "P0"
            result["errors"].append(f"Exception: {str(e)} for date {date}")
            break  # Stop at first error

    return result


def main():
    random.seed(SEED)

    # Get all factors
    all_factor_names = FactorRegistry.list_factors()
    logger.info(f"Found {len(all_factor_names)} registered factors")

    # Group factors by category
    factors_by_category = {}
    for name in all_factor_names:
        factor = FactorRegistry.get(name)
        if factor:
            cat = factor.category or "uncategorized"
            if cat not in factors_by_category:
                factors_by_category[cat] = []
            factors_by_category[cat].append(factor)

    logger.info(f"Factor categories: {list(factors_by_category.keys())}")

    # Sample factors across categories
    sampled_factors = []
    categories = list(factors_by_category.keys())
    random.shuffle(categories)

    while len(sampled_factors) < SAMPLE_SIZE and any(len(factors_by_category[cat]) > 0 for cat in categories):
        for cat in categories:
            if len(factors_by_category[cat]) > 0 and len(sampled_factors) < SAMPLE_SIZE:
                factor = factors_by_category[cat].pop(random.randint(0, len(factors_by_category[cat]) - 1))
                sampled_factors.append(factor)

    logger.info(f"Sampled {len(sampled_factors)} factors for validation")

    # Get test dates
    test_dates = get_test_dates()
    logger.info(f"Test dates: {test_dates}")

    # Validate factors
    validation_results = []
    for factor in sampled_factors:
        try:
            result = validate_factor(factor, TEST_SYMBOL, test_dates)
            validation_results.append(result)
            logger.info(f"Factor {factor.name} validation: {result['status']}")
        except Exception as e:
            logger.error(f"Failed to validate {factor.name}: {e}")
            validation_results.append({
                "name": factor.name,
                "category": factor.category,
                "status": "P0",
                "errors": [f"Fatal error: {str(e)}"],
                "warnings": []
            })

    # Generate report
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_filename = f"factor-validation-{timestamp}.md"
    report_path = os.path.join(DOCS_DIR, report_filename)

    # Create report content
    report_lines = [
        "# 因子随机抽样验证报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 抽样计划",
        "",
        f"- 抽样数量: {SAMPLE_SIZE}",
        f"- 测试标的: {TEST_SYMBOL}",
        f"- 测试日期: {', '.join(test_dates)}",
        f"- 随机种子: {SEED}",
        "",
        "## 验证结果统计",
        "",
    ]

    # Count by status
    status_counts = {}
    for res in validation_results:
        status = res["status"]
        status_counts[status] = status_counts.get(status, 0) + 1

    for status in ["P0", "P1", "P2", "PASS"]:
        count = status_counts.get(status, 0)
        report_lines.append(f"- {status}: {count}")

    report_lines.append("")
    report_lines.append("## 问题详情")
    report_lines.append("")

    for res in validation_results:
        if res["status"] != "PASS":
            report_lines.append(f"### {res['name']} ({res['category']})")
            report_lines.append(f"- **状态**: {res['status']}")
            if res["description"]:
                report_lines.append(f"- **描述**: {res['description']}")
            if res["errors"]:
                report_lines.append("- **错误**:")
                for err in res["errors"]:
                    report_lines.append(f"  - {err}")
            if res["warnings"]:
                report_lines.append("- **警告**:")
                for warn in res["warnings"]:
                    report_lines.append(f"  - {warn}")
            report_lines.append("")

    # Write report
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    logger.info(f"Report generated: {report_path}")
    print(f"Report generated: {report_path}")

    # Print summary to console
    print("\n=== Validation Summary ===")
    for res in validation_results:
        print(f"{res['name']:40} {res['category']:20} {res['status']}")


if __name__ == "__main__":
    main()
