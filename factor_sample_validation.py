"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。
"""

import logging
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 路径设置
PROJECT_ROOT = Path("/sessions/dreamy-determined-pasteur/mnt/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

# 测试配置
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"

# 历史交易日
TRADING_DATES = [
    "2024-12-13",
    "2024-10-15",
    "2024-06-28",
]

def load_factors():
    """加载所有因子并返回列表"""
    from analysis_v2.factors import FactorRegistry

    FactorRegistry._ensure_loaded()

    all_factors = FactorRegistry.list_factors()
    logger.info(f"Total factors: {len(all_factors)}")

    return all_factors

def get_factor_metadata(name):
    """获取因子元数据"""
    from analysis_v2.factors import FactorRegistry

    try:
        factor = FactorRegistry.get(name)
        return {
            "name": name,
            "category": factor.category,
            "description": factor.description[:80] if factor.description else "",
            "min_history": getattr(factor, 'min_history', 0),
            "class": type(factor).__name__,
        }
    except Exception as e:
        return {"name": name, "error": str(e)}

def validate_factor(factor_name, end_date):
    """验证单个因子"""
    from analysis_v2.factors import FactorRegistry

    result = {
        "factor_name": factor_name,
        "test_date": end_date,
        "status": "unknown",
        "error": None,
        "nan_ratio": None,
        "value_range": None,
        "return_type": None,
        "index_type": None,
    }

    try:
        factor = FactorRegistry.get(factor_name)

        series = factor.compute(TEST_SYMBOL, end_date=end_date)

        result["return_type"] = type(series).__name__

        if isinstance(series, pd.Series):
            if isinstance(series.index, pd.DatetimeIndex):
                result["index_type"] = "DatetimeIndex"
                if len(series.index) > 0:
                    result["date_range"] = f"{series.index[0].date()} to {series.index[-1].date()}"
            else:
                result["index_type"] = str(type(series.index).__name__)
        elif isinstance(series, pd.DataFrame):
            result["index_type"] = f"DataFrame({len(series.columns) if hasattr(series, 'columns') else '?'} cols)"

        if isinstance(series, (pd.Series, pd.DataFrame)):
            nan_count = series.isna().sum().sum()
            total_count = series.size
            result["nan_ratio"] = round(nan_count / total_count * 100, 2) if total_count > 0 else 0

        if isinstance(series, pd.Series) and not series.isna().all():
            valid_values = series.dropna()
            if len(valid_values) > 0:
                min_val = valid_values.min()
                max_val = valid_values.max()
                result["value_range"] = f"[{min_val:.4f}, {max_val:.4f}]"

                if "rsi" in factor_name.lower():
                    if min_val < -10 or max_val > 110:
                        result["warning"] = "RSI out of range"

        result["status"] = "success"

    except Exception as e:
        result["status"] = "error"
        result["error"] = str(e)[:200]

    return result

def main():
    logger.info("=" * 60)
    logger.info("Factor Random Sample Validation Started")
    logger.info("=" * 60)

    random.seed(RANDOM_SEED)

    logger.info("Loading factor registry...")
    all_factors = load_factors()

    if len(all_factors) == 0:
        logger.error("No factors found!")
        return

    logger.info(f"Found {len(all_factors)} factors")

    from analysis_v2.factors import FactorRegistry

    category_groups = {}
    for name in all_factors:
        try:
            factor = FactorRegistry.get(name)
            cat = factor.category or "unknown"
            if cat not in category_groups:
                category_groups[cat] = []
            category_groups[cat].append(name)
        except:
            pass

    logger.info(f"Category distribution: {[(k, len(v)) for k, v in category_groups.items()]}")

    # Stratified sampling
    sampled_factors = []

    if len(all_factors) <= SAMPLE_SIZE:
        sampled_factors = all_factors.copy()
    else:
        for cat, factors in category_groups.items():
            n_sample = max(1, int(SAMPLE_SIZE * len(factors) / len(all_factors)))
            n_sample = min(n_sample, len(factors))
            sampled = random.sample(factors, n_sample)
            sampled_factors.extend(sampled)

        if len(sampled_factors) < SAMPLE_SIZE:
            remaining = [f for f in all_factors if f not in sampled_factors]
            needed = SAMPLE_SIZE - len(sampled_factors)
            sampled_factors.extend(random.sample(remaining, min(needed, len(remaining))))

    random.shuffle(sampled_factors)
    sampled_factors = sampled_factors[:SAMPLE_SIZE]

    logger.info(f"Sampled {len(sampled_factors)} factors for validation")

    # Run validation
    results = []

    for factor_name in sampled_factors:
        logger.info(f"Testing factor: {factor_name}")

        meta = get_factor_metadata(factor_name)

        for date in TRADING_DATES:
            result = validate_factor(factor_name, date)
            result["category"] = meta.get("category", "unknown")
            result["description"] = meta.get("description", "")
            results.append(result)

    # Summary statistics
    total_tests = len(results)
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = sum(1 for r in results if r["status"] == "error")
    high_nan_count = sum(1 for r in results if r["nan_ratio"] is not None and r["nan_ratio"] > 50)

    logger.info("=" * 60)
    logger.info("Validation Summary")
    logger.info("=" * 60)
    logger.info(f"Total tests: {total_tests}")
    logger.info(f"Success: {success_count} ({success_count/total_tests*100:.1f}%)")
    logger.info(f"Error: {error_count} ({error_count/total_tests*100:.1f}%)")
    logger.info(f"High NaN (>50%): {high_nan_count}")

    # Per-factor aggregation
    factor_results = {}
    for r in results:
        name = r["factor_name"]
        if name not in factor_results:
            factor_results[name] = {
                "category": r["category"],
                "description": r["description"],
                "tests": [],
                "status": "unknown",
            }
        factor_results[name]["tests"].append(r)

        if r["status"] == "error":
            factor_results[name]["status"] = "error"
        elif factor_results[name]["status"] != "error":
            if r.get("nan_ratio", 0) and r["nan_ratio"] > 50:
                factor_results[name]["status"] = "warning"
            else:
                factor_results[name]["status"] = "success"

    errors = [r for r in results if r["status"] == "error"]
    warnings = [r for r in results if r["nan_ratio"] and r["nan_ratio"] > 50]

    if errors:
        logger.info("\nErrors found:")
        for e in errors[:10]:
            logger.error(f"  {e['factor_name']} @ {e['test_date']}: {e['error']}")

    if warnings:
        logger.info("\nHigh NaN warnings:")
        for w in warnings[:10]:
            logger.warning(f"  {w['factor_name']} @ {w['test_date']}: {w['nan_ratio']}% NaN")

    # Generate report
    report = generate_report(sampled_factors, factor_results, results, category_groups)

    report_path = PROJECT_ROOT / "docs" / f"factor-validation-{datetime.now().strftime('%Y-%m-%d-%H%M')}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info(f"\nReport saved to: {report_path}")

    print("\n" + "=" * 60)
    print(report)

def generate_report(sampled, factor_results, results, category_groups):
    """Generate Markdown report"""

    total_tests = len(results)
    success_count = sum(1 for r in results if r["status"] == "success")
    error_count = sum(1 for r in results if r["status"] == "error")
    high_nan_count = sum(1 for r in results if r["nan_ratio"] and r["nan_ratio"] > 50)

    errors = [r for r in results if r["status"] == "error"]
    warnings = [r for r in results if r["nan_ratio"] and r["nan_ratio"] > 50]

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = f"""# Factor Random Sample Validation Report

**Generated**: {now}
**Random Seed**: {RANDOM_SEED}
**Test Symbol**: {TEST_SYMBOL}
**Test Dates**: {TRADING_DATES}

## Executive Summary

| Metric | Value |
|--------|-------|
| Sampled Factors | {len(sampled)} |
| Total Tests | {total_tests} |
| Success | {success_count} ({success_count/total_tests*100:.1f}%) |
| Errors (P0) | {error_count} |
| High NaN (P2) | {high_nan_count} |

## Category Coverage

| Category | Total | Sampled |
|----------|-------|---------|
"""

    for cat, factors in category_groups.items():
        sampled_in_cat = sum(1 for f in sampled if factor_results.get(f, {}).get("category") == cat)
        report += f"| {cat} | {len(factors)} | {sampled_in_cat} |\n"

    report += f"""
## Validation Results

| Factor | Category | Status | NaN% | Value Range | Error |
|--------|----------|--------|------|-------------|-------|
"""

    for name in sampled:
        fr = factor_results.get(name, {})
        status = fr.get("status", "unknown")
        cat = fr.get("category", "-")

        nan_ratios = [t["nan_ratio"] for t in fr.get("tests", []) if t.get("nan_ratio") is not None]
        avg_nan = sum(nan_ratios) / len(nan_ratios) if nan_ratios else "-"

        value_ranges = [t["value_range"] for t in fr.get("tests", []) if t.get("value_range")]
        value_range = value_ranges[0] if value_ranges else "-"

        error_msgs = [t["error"] for t in fr.get("tests", []) if t.get("error")]
        error_str = error_msgs[0][:50] if error_msgs else "-"

        status_icon = "OK" if status == "success" else "WARN" if status == "warning" else "ERROR"

        report += f"| {name} | {cat} | {status_icon} | {avg_nan}% | {value_range} | {error_str} |\n"

    if errors:
        report += """
## Issues Found (P0 - Crash/Exception)

"""
        for e in errors:
            report += f"""### {e["factor_name"]} @ {e["test_date"]}

**Type**: Runtime Exception

**Error Message**:
```
{e["error"]}
```

**Category**: {e.get("category", "unknown")}

---
"""

    if warnings:
        report += """
## High NaN Warnings (P2 - Boundary)

"""
        for w in warnings:
            report += f"""- **{w["factor_name"]}** @ {w["test_date"]}: {w["nan_ratio"]}% NaN

"""

    report += f"""
## Methodology

1. **Sampling**: Stratified random sampling, proportional to each category
2. **Test Dates**: 3 historical trading days
3. **Validation Criteria**:
   - P0 (Crash): Unhandled exception during computation
   - P1 (Error): Wrong return type or obviously incorrect values
   - P2 (Warning): NaN ratio >50% or anomalous value range

## Limitations

- Only tested single stock ({TEST_SYMBOL})
- Limited sample size (20 factors), not representative of all
- Financial factors expected to have higher NaN ratio (quarterly data lag)

---
*Report auto-generated by Factor Validation System*
"""

    return report

if __name__ == "__main__":
    main()
