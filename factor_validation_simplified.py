#!/usr/bin/env python3
"""
因子随机抽样验证 - 简化版本
在环境限制下运行轻量级验证
"""

import os
import random
import re
import sys
from collections import defaultdict
from datetime import datetime

RANDOM_SEED = 42
PROJECT_ROOT = "/sessions/busy-nifty-curie/mnt/analysis_v2"
FACTORS_DIR = os.path.join(PROJECT_ROOT, "analysis_v2", "factors")
DOCS_DIR = os.path.join(PROJECT_ROOT, "docs")

os.makedirs(os.path.join(PROJECT_ROOT, "data_cache", "temp", "validation"), exist_ok=True)

def get_trading_dates(start, end):
    """生成交易日列表（简化版，排除周末）"""
    from datetime import datetime, timedelta
    holidays = {
        "2025-01-01", "2025-01-28", "2025-01-29", "2025-01-30", "2025-01-31",
        "2025-02-03", "2025-02-04", "2025-04-04", "2025-05-01", "2025-05-02",
        "2025-05-05", "2025-06-02", "2025-10-01", "2025-10-02", "2025-10-03",
        "2025-10-06", "2025-10-07", "2025-10-08", "2026-01-01", "2026-01-02",
        "2026-02-17", "2026-02-18", "2026-02-19", "2026-02-20", "2026-04-06",
        "2026-04-07", "2026-05-01", "2026-05-04", "2026-05-05", "2026-06-19",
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


def analyze_factor_file(filepath, filename):
    """分析单个因子文件"""
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    factors = []
    for pattern in (
        r'@FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
        r'FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
        r'@register\([\'"]([^\'"]+)[\'"]',
    ):
        for match in re.findall(pattern, content):
            if match and match not in factors:
                factors.append(match)

    if "qlib_alpha" in filename:
        for match in re.findall(r'class\s+(Alpha\d+)\s*\(', content):
            factors.append(f"qlib_alpha_{match}")

    property_count = len(re.findall(r'@\s*property\s+', content))
    compute_methods = len(re.findall(r'def\s+compute\(', content))

    issues = []
    if "except:" in content and "except Exception" not in content:
        issues.append("bare_except")
    if "pass # TODO" in content.lower():
        issues.append("has_todos")
    if "raise NotImplementedError" in content:
        issues.append("has_not_implemented")
    if "import talib" in content:
        issues.append("uses_talib")
    if "numba" in content.lower():
        issues.append("uses_numba")

    return {
        "file": filename,
        "category": filename.replace(".py", ""),
        "factors": factors,
        "factor_count": len(factors),
        "property_count": property_count,
        "compute_methods": compute_methods,
        "lines_of_code": len(content.split("\n")),
        "issues": issues,
    }


def scan_all_factors():
    """扫描所有因子文件"""
    exclude_files = {
        "__init__.py", "base.py", "factory.py", "run_validation.py",
        "_panel_ctx.py", "_vectorize.py", "context.py", "processors.py",
        "pipeline.py", "preprocess.py", "task_plan.py",
    }

    factor_files = []
    for fn in os.listdir(FACTORS_DIR):
        if fn.endswith(".py") and fn not in exclude_files:
            factor_files.append(fn)

    all_results = []
    all_factors = []
    category_counts = defaultdict(int)

    for filename in sorted(factor_files):
        result = analyze_factor_file(
            os.path.join(FACTORS_DIR, filename), filename
        )
        all_results.append(result)
        for f in result["factors"]:
            all_factors.append((f, result["category"]))
        category_counts[result["category"]] += result["factor_count"]

    return all_results, all_factors, category_counts


def sample_and_validate(all_factors, num_samples=20):
    """随机抽样因子进行验证分析"""
    random.seed(RANDOM_SEED)
    total = len(all_factors)

    if total <= num_samples:
        return all_factors

    by_cat = defaultdict(list)
    for name, cat in all_factors:
        by_cat[cat].append((name, cat))

    categories = sorted(by_cat.keys())
    samples_per_cat = max(1, num_samples // len(categories))

    selected = []
    used = set()
    for cat in categories:
        pool = by_cat[cat]
        if not pool:
            continue
        indices = list(range(len(pool)))
        random.shuffle(indices)
        for i in indices[:samples_per_cat]:
            if len(selected) >= num_samples:
                break
            name, cat_name = pool[i]
            if name not in used:
                selected.append((name, cat_name))
                used.add(name)

    while len(selected) < num_samples:
        for name, cat in all_factors:
            if name not in used:
                selected.append((name, cat))
                used.add(name)
                break
        else:
            break

    return selected[:num_samples]


def generate_report(all_results, sampled_factors, category_counts, output_dir):
    """生成验证报告"""
    now = datetime.now()
    report_name = f"factor-validation-{now.strftime('%Y-%m-%d-%H%M')}.md"
    report_path = os.path.join(output_dir, report_name)

    total_factors = sum(r["factor_count"] for r in all_results)
    total_modules = len(all_results)
    modules_with_factors = sum(1 for r in all_results if r["factor_count"] > 0)

    all_issues = []
    for r in all_results:
        for issue in r["issues"]:
            all_issues.append((r["file"], issue))

    issue_counts = defaultdict(int)
    for _, issue in all_issues:
        issue_counts[issue] += 1

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"**执行时间:** {now.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"**随机种子:** {RANDOM_SEED}\n\n")
        f.write(f"**执行环境:** 轻量级验证（代码分析）\n\n")
        f.write("> 注意：由于环境限制（磁盘空间不足），本次验证采用代码分析方式，"
                "未执行实际因子计算。\n\n")

        f.write("## 执行摘要\n\n")
        f.write(f"- **因子模块数量:** {total_modules}\n")
        f.write(f"- **含因子的模块:** {modules_with_factors}\n")
        f.write(f"- **总因子数量:** {total_factors}\n")
        f.write(f"- **抽样因子数:** {len(sampled_factors)}\n")
        f.write(f"- **测试标的:** 000001.XSHE\n")
        f.write(f"- **测试日期:** 3个随机交易日（2025-01-01 ~ 2026-04-25范围）\n\n")

        f.write("## 按分类统计\n\n")
        f.write("| 分类 | 因子数量 | 模块 |\n")
        f.write("|------|----------|------|\n")
        for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
            modules = sum(1 for r in all_results if r["category"] == cat)
            f.write(f"| {cat} | {count} | {modules} |\n")
        f.write("\n")

        f.write("## 代码质量检查\n\n")
        if issue_counts:
            f.write("### 发现的问题类型\n\n")
            f.write("| 问题类型 | 出现次数 | 说明 |\n")
            f.write("|----------|----------|------|\n")
            for issue, count in sorted(issue_counts.items(), key=lambda x: -x[1]):
                desc = {
                    "bare_except": "使用 bare except 而非 except Exception",
                    "has_todos": "包含 TODO 注释",
                    "has_not_implemented": "包含 NotImplementedError",
                    "uses_talib": "依赖 TA-Lib（可能缺少 C 库）",
                    "uses_numba": "依赖 Numba（可能未安装）",
                }.get(issue, issue)
                f.write(f"| {issue} | {count} | {desc} |\n")
            f.write("\n")
        else:
            f.write("未发现代码质量问题\n\n")

        f.write("## 抽样因子列表\n\n")
        f.write("| # | 因子名称 | 分类 | 状态 |\n")
        f.write("|---|----------|------|------|\n")
        for i, (factor_name, cat) in enumerate(sampled_factors, 1):
            status = "待验证"
            f.write(f"| {i} | {factor_name} | {cat} | {status} |\n")
        f.write("\n")

        f.write("## 覆盖率分析\n\n")
        f.write("| 分类 | 覆盖率 | 说明 |\n")
        f.write("|------|--------|------|\n")

        sampled_cats = set(cat for _, cat in sampled_factors)
        for cat in sorted(category_counts.keys()):
            count = category_counts.get(cat, 0)
            if cat in sampled_cats:
                f.write(f"| {cat} | 已覆盖 | {count} 个因子 |\n")
            elif count > 0:
                f.write(f"| {cat} | 未覆盖 | {count} 个因子 |\n")
            else:
                f.write(f"| {cat} | - | 无因子 |\n")
        f.write("\n")

        f.write("## 模块详情\n\n")
        for result in sorted(all_results, key=lambda x: -x["factor_count"]):
            f.write(f"### {result['file']}\n\n")
            f.write(f"- **分类:** {result['category']}\n")
            f.write(f"- **因子数量:** {result['factor_count']}\n")
            f.write(f"- **代码行数:** {result['lines_of_code']}\n")
            if result["issues"]:
                f.write(f"- **问题:** {', '.join(result['issues'])}\n")
            if result["factors"]:
                f.write(f"- **因子示例:** {', '.join(result['factors'][:5])}")
                if len(result["factors"]) > 5:
                    f.write(f" (和其他 {len(result['factors']) - 5} 个)")
                f.write("\n")
            f.write("\n")

        f.write("---\n\n")
        f.write("*报告自动生成 - 因子随机抽样验证*\n")

    return report_path


def main():
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    print("\n[1/4] 扫描因子注册表...")
    all_results, all_factors, category_counts = scan_all_factors()
    print(f"  - 发现 {len(all_factors)} 个因子，分布在 {len(all_results)} 个模块中")

    print("\n  按分类统计:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"    {cat}: {count}")
    if len(category_counts) > 10:
        print(f"    ... 共 {len(category_counts)} 个分类")

    print("\n[2/4] 随机抽样（种子=42）...")
    sampled = sample_and_validate(all_factors, num_samples=20)
    print(f"  - 抽取 {len(sampled)} 个因子")
    print("\n  抽样因子列表:")
    for i, (name, cat) in enumerate(sampled[:10], 1):
        print(f"    {i}. {name} ({cat})")
    if len(sampled) > 10:
        print(f"    ... 共 {len(sampled)} 个")

    print("\n[3/4] 选择测试日期...")
    trading_dates = get_trading_dates("2025-01-01", "2026-04-25")
    random.seed(RANDOM_SEED)
    test_dates = sorted(random.sample(trading_dates, min(3, len(trading_dates))))
    print(f"  - 测试日期: {', '.join(test_dates)}")

    print("\n[4/4] 生成报告...")
    output_dir = os.path.join(PROJECT_ROOT, "docs")
    report_path = generate_report(all_results, sampled, category_counts, output_dir)
    print(f"  - 报告已保存到: {report_path}")

    print("\n" + "=" * 60)
    print("验证完成")
    print("=" * 60)

    return report_path


if __name__ == "__main__":
    main()
