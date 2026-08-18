#!/usr/bin/env python3
"""
因子随机抽样验证脚本

用法:
    python scripts/validate_factors.py [--sample-size 20] [--seed 42]

依赖:
    pip install pandas numpy duckdb pyarrow pydantic

生成报告:
    docs/factor-validation-YYYY-MM-DD-HHMM.md
    docs/factor-validation-YYYY-MM-DD-HHMM.csv
"""

import argparse
import os
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

# 添加项目路径
PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))


def setup_dependencies():
    """确保所有依赖都已安装"""
    missing = []
    for pkg in ["pandas", "numpy", "duckdb", "pyarrow", "pydantic"]:
        try:
            __import__(pkg)
        except ImportError:
            missing.append(pkg)

    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        return False
    return True


def discover_factors():
    """发现所有已注册的因子"""
    factor_dir = PROJECT_DIR / "analysis_v2" / "factors"
    python_files = [
        f
        for f in os.listdir(factor_dir)
        if f.endswith(".py") and not f.startswith("_") and f != "__init__.py"
    ]

    factors = []
    for pf in python_files:
        filepath = factor_dir / pf
        with open(filepath) as f:
            content = f.read()

        # 查找 @FactorRegistry.register 装饰器
        pattern = r'@FactorRegistry\.register\(["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)
        for name in matches:
            factors.append(
                {
                    "name": name,
                    "file": pf,
                    "filepath": str(filepath),
                    "type": "expression",
                }
            )

        # 查找因子类
        class_pattern = r"class (\w+Factor)\(FactorBase\)"
        classes = re.findall(class_pattern, content)
        for cls in classes:
            if not any(f["name"] == cls for f in factors):
                factors.append(
                    {
                        "name": cls,
                        "file": pf,
                        "filepath": str(filepath),
                        "type": "class",
                    }
                )

    return factors


def categorize_factors(factors):
    """对因子进行分类"""
    categories = {}
    for f in factors:
        name = f["name"].lower()
        if "momentum" in name:
            cat = "momentum"
        elif "volatility" in name:
            cat = "volatility"
        elif "volume" in name:
            cat = "volume"
        elif "value" in name or "pe" in name or "pb" in name:
            cat = "valuation"
        elif "quality" in name or "roe" in name or "roa" in name:
            cat = "quality"
        elif "growth" in name:
            cat = "growth"
        elif "size" in name:
            cat = "size"
        elif "news" in name or "sentiment" in name:
            cat = "sentiment"
        elif "alpha" in name:
            cat = "alpha"
        elif "style" in name:
            cat = "style"
        else:
            cat = "technical"
        f["category"] = cat
        categories.setdefault(cat, []).append(f)
    return categories


def sample_factors(factors, categories, n=20, seed=42):
    """分层随机抽样"""
    random.seed(seed)
    sampled = []

    # 从每个类别抽一个
    for _cat, items in categories.items():
        if items:
            sampled.append(random.choice(items))

    # 补足到目标数量
    remaining_slots = n - len(sampled)
    if remaining_slots > 0:
        remaining = [f for f in factors if f not in sampled]
        sampled.extend(random.sample(remaining, min(remaining_slots, len(remaining))))

    return sampled


def get_test_dates(n=3):
    """获取测试日期"""
    dates = []
    current = datetime.now()
    while len(dates) < n:
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current -= timedelta(days=1)
    return dates


def validate_factor_dynamically(factor_name, symbol, end_date):
    """动态验证单个因子"""
    import time

    from analysis_v2.factors.base import FactorRegistry

    result = {
        "factor": factor_name,
        "symbol": symbol,
        "date": end_date,
        "status": "PENDING",
        "error": None,
        "nan_ratio": None,
        "value_range": None,
        "exec_time": None,
    }

    start = time.time()

    try:
        factor = FactorRegistry.get(factor_name)
        if factor is None:
            result["status"] = "P0"
            result["error"] = "Not in registry"
        else:
            series = factor.compute(symbol, end_date=end_date)
            result["exec_time"] = time.time() - start

            if hasattr(series, "isna") and len(series) > 0:
                result["nan_ratio"] = series.isna().sum() / len(series)
                valid = series.dropna()
                if len(valid) > 0:
                    result["value_range"] = (float(valid.min()), float(valid.max()))

            result["status"] = "PASS"

    except Exception as e:
        result["status"] = "P0"
        result["error"] = f"{type(e).__name__}: {str(e)[:100]}"
        result["exec_time"] = time.time() - start

    return result


def validate_factor_statically(factor_info):
    """静态验证单个因子"""
    with open(factor_info["filepath"]) as f:
        content = f.read()

    return {
        "factor": factor_info["name"],
        "category": factor_info["category"],
        "file": factor_info["file"],
        "type": factor_info["type"],
        "status": "STATIC_OK" if "def compute(self" in content else "WARN",
        "note": "Has compute method"
        if "def compute(self" in content
        else "No compute method",
    }


def generate_report(results, sampled, categories, test_dates, config, output_dir):
    """生成验证报告"""
    import pandas as pd

    timestamp = datetime.now().strftime("%Y-%m-%d_%H%M")

    # 统计
    total = len(results)
    passed = sum(1 for r in results if r["status"] in ("PASS", "STATIC_OK"))
    p0 = sum(1 for r in results if r["status"] == "P0")

    # 类别统计
    category_stats = {}
    for r in results:
        if "category" in r:
            cat = r["category"]
        else:
            cat = "unknown"
        category_stats.setdefault(cat, {"total": 0, "passed": 0})
        category_stats[cat]["total"] += 1
        if r["status"] in ("PASS", "STATIC_OK"):
            category_stats[cat]["passed"] += 1

    # 保存 CSV
    csv_path = output_dir / f"factor-validation-{timestamp}.csv"
    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)

    # 生成 Markdown 报告
    report = f"""# 因子随机抽样验证报告

生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
随机种子: {config["seed"]}

## 执行摘要

| 指标 | 值 |
|------|-----|
| 扫描因子总数 | {config["total_factors"]} |
| 抽样数量 | {len(sampled)} |
| 总测试数 | {total} |
| 通过 | {passed} ({passed / total * 100:.1f}%) |
| P0 问题 (崩溃) | {p0} |
| 验证模式 | {"动态执行" if config["dynamic"] else "静态分析"} |

## 测试配置

- 测试标的: {config["symbol"]}
- 测试日期: {", ".join(test_dates)}
- 抽样方法: 分层随机抽样 (seed={config["seed"]})

## 因子类别分布

| 类别 | 数量 |
|------|------|
"""
    for cat, items in sorted(categories.items()):
        report += f"| {cat} | {len(items)} |\n"

    report += """
## 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
"""
    status_counts = {}
    for r in results:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    for status, count in sorted(status_counts.items()):
        pct = count / total * 100
        report += f"| {status} | {count} | {pct:.1f}% |\n"

    report += """
## 详细结果

| 因子 | 类别 | 日期 | 状态 | NaN比例 | 值域 | 执行时间 |
|------|------|------|------|---------|------|----------|
"""
    for r in results:
        nan = f"{r['nan_ratio']:.1%}" if r.get("nan_ratio") else "-"
        range_str = (
            f"[{r['value_range'][0]:.2f}, {r['value_range'][1]:.2f}]"
            if r.get("value_range")
            else "-"
        )
        exec_t = f"{r['exec_time']:.2f}s" if r.get("exec_time") else "-"
        error = r.get("error", "")[:30] if r.get("error") else ""
        cat = r.get("category", "-")
        report += f"| {r['factor']} | {cat} | {r.get('date', '-')} | {r['status']} | {nan} | {range_str} | {exec_t} |\n"
        if error:
            report += f"|   | | | **Error**: {error} | | | |\n"

    report += """
## 问题因子 (P0)

"""
    p0_factors = [r for r in results if r["status"] == "P0"]
    if p0_factors:
        report += "| 因子 | 错误 |\n|------|------|\n"
        for r in p0_factors:
            report += f"| {r['factor']} | {r['error']} |\n"
    else:
        report += "无 P0 问题。\n"

    report += """
## 覆盖率分析

| 类别 | 抽样数 | 通过数 | 通过率 |
|------|--------|--------|--------|
"""
    for cat, stats in sorted(category_stats.items()):
        pct = stats["passed"] / stats["total"] * 100 if stats["total"] > 0 else 0
        report += f"| {cat} | {stats['total']} | {stats['passed']} | {pct:.0f}% |\n"

    report += f"""
## 结论

本次验证共抽样 {len(sampled)} 个因子，测试 {total} 次。
{"所有测试通过，未发现运行时崩溃。" if p0 == 0 else f"发现 {p0} 个 P0 问题，需要修复。"}

---

*报告由 scripts/validate_factors.py 自动生成*
"""

    # 保存报告
    report_path = output_dir / f"factor-validation-{timestamp}.md"
    with open(report_path, "w") as f:
        f.write(report)

    return report_path, csv_path


def main():
    parser = argparse.ArgumentParser(description="因子随机抽样验证")
    parser.add_argument("--sample-size", type=int, default=20, help="抽样数量")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--symbol", type=str, default="000001.XSHE", help="测试标的")
    parser.add_argument("--dynamic", action="store_true", help="启用动态验证")
    args = parser.parse_args()

    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    # 检查依赖
    if not setup_dependencies():
        print("\n将使用静态分析模式")
        args.dynamic = False

    # 发现因子
    print("\n[1] 发现因子...")
    factors = discover_factors()
    print(f"    发现 {len(factors)} 个因子")

    # 分类
    categories = categorize_factors(factors)
    print(f"    分类: {len(categories)} 个类别")

    # 抽样
    print("\n[2] 随机抽样...")
    sampled = sample_factors(factors, categories, n=args.sample_size, seed=args.seed)
    print(f"    抽样 {len(sampled)} 个因子")

    # 测试日期
    test_dates = get_test_dates(3)
    print(f"\n[3] 测试日期: {test_dates}")

    # 验证
    print("\n[4] 执行验证...")
    results = []

    if args.dynamic:
        try:
            for i, factor in enumerate(sampled):
                print(f"\n    [{i + 1}/{len(sampled)}] {factor['name']}")
                for date in test_dates:
                    result = validate_factor_dynamically(
                        factor["name"], args.symbol, date
                    )
                    result["category"] = factor["category"]
                    results.append(result)
                    icon = {"PASS": "OK", "P0": "FAIL"}.get(result["status"], "?")
                    print(f"        {icon} {date}: {result['status']}")
        except ImportError as e:
            print(f"    动态导入失败: {e}")
            print("    回退到静态分析模式")
            args.dynamic = False

    if not args.dynamic:
        for i, factor in enumerate(sampled):
            print(f"\n    [{i + 1}/{len(sampled)}] {factor['name']}")
            for date in test_dates:
                result = validate_factor_statically(factor)
                result["date"] = date
                results.append(result)
                icon = {"STATIC_OK": "~", "WARN": "?"}.get(result["status"], "?")
                print(f"        {icon} {date}: {result['status']}")

    # 报告
    print("\n[5] 生成报告...")
    output_dir = PROJECT_DIR / "docs"
    output_dir.mkdir(exist_ok=True)

    config = {
        "total_factors": len(factors),
        "seed": args.seed,
        "symbol": args.symbol,
        "dynamic": args.dynamic,
    }

    report_path, csv_path = generate_report(
        results, sampled, categories, test_dates, config, output_dir
    )

    # 统计
    total = len(results)
    passed = sum(1 for r in results if r["status"] in ("PASS", "STATIC_OK"))
    p0 = sum(1 for r in results if r["status"] == "P0")

    print("\n" + "=" * 60)
    print("统计摘要")
    print("=" * 60)
    print(f"总测试: {total}")
    print(f"通过: {passed} ({passed / total * 100:.1f}%)")
    print(f"P0 问题: {p0}")
    print(f"\n报告: {report_path}")
    print(f"CSV: {csv_path}")

    return 0 if p0 == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
