#!/usr/bin/env python3
"""因子随机抽样验证脚本"""
import sys
import random
from datetime import datetime, timedelta
from pathlib import Path
import pandas as pd
WORKTREE_DIR = "/sessions/vibrant-wonderful-davinci/mnt/analysis_v2"
sys.path.insert(0, WORKTREE_DIR)
from analysis_v2.factors import FactorRegistry

def get_all_factors():
    FactorRegistry._ensure_loaded()
    factors = FactorRegistry.list_factors()
    categories = {}
    for f in factors:
        info = FactorRegistry.__factors.get(f)
        if info:
            cat = info.category or "unknown"
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(f)
    return factors, categories

def sample_factors(factors, categories, n=20, seed=42):
    random.seed(seed)
    category_factors = {}
    for f in factors:
        info = FactorRegistry.__factors.get(f)
        cat = info.category if info else "unknown"
        if cat not in category_factors:
            category_factors[cat] = []
        category_factors[cat].append(f)
    total = len(factors)
    sampled = []
    for cat, cat_factors in category_factors.items():
        cat_ratio = len(cat_factors) / total
        cat_n = max(1, round(n * cat_ratio))
        cat_n = min(cat_n, len(cat_factors))
        sampled_cat = random.sample(cat_factors, cat_n)
        sampled.extend([(f, cat) for f in sampled_cat])
    if len(sampled) > n:
        random.shuffle(sampled)
        sampled = sampled[:n]
    return sampled

def get_test_dates(n=3):
    end_date = datetime(2024, 12, 31)
    dates = []
    for i in range(n):
        date = end_date - timedelta(days=i * 20)
        dates.append(date.strftime("%Y-%m-%d"))
    return dates

def validate_factor(factor_name, securities, dates):
    from analysis_v2.factors import create_factor
    results = []
    for date in dates:
        try:
            factor = create_factor(factor_name)
            if factor is None:
                results.append({"factor": factor_name, "date": date, "status": "P0", "error": "create_factor returned None", "nan_ratio": None, "return_type": None})
                continue
            result = factor.compute(securities=securities, start_date=date, end_date=date)
            if result is None:
                results.append({"factor": factor_name, "date": date, "status": "P1", "error": "compute returned None", "nan_ratio": None, "return_type": None})
                continue
            if isinstance(result, pd.Series):
                result_df = result.to_frame(name=factor_name)
            elif isinstance(result, pd.DataFrame):
                result_df = result
            else:
                results.append({"factor": factor_name, "date": date, "status": "P1", "error": f"Unexpected return type: {type(result)}", "nan_ratio": None, "return_type": str(type(result))})
                continue
            nan_ratio = result_df.isna().sum().sum() / result_df.size if result_df.size > 0 else 1.0
            if len(result_df) > 0:
                first_idx = result_df.index[0]
                if not isinstance(first_idx, (str, pd.Timestamp, datetime)):
                    results.append({"factor": factor_name, "date": date, "status": "P2", "error": f"Unexpected index type: {type(first_idx)}", "nan_ratio": nan_ratio, "return_type": "DataFrame"})
                    continue
            lower = result_df.min().min()
            upper = result_df.max().max()
            results.append({"factor": factor_name, "date": date, "status": "OK", "error": None, "nan_ratio": nan_ratio, "return_type": "DataFrame", "value_range": f"[{lower:.4f}, {upper:.4f}]"})
        except Exception as e:
            results.append({"factor": factor_name, "date": date, "status": "P0", "error": str(e)[:200], "nan_ratio": None, "return_type": None})
    return results

def generate_report(results, sampled_factors, execution_info):
    report = []
    report.append("# 因子随机抽样验证报告")
    report.append(f"\n**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"\n**工作目录**: {WORKTREE_DIR}")
    report.append(f"\n**随机种子**: {execution_info['seed']}")
    total_tests = len(results)
    ok_count = sum(1 for r in results if r["status"] == "OK")
    p0_count = sum(1 for r in results if r["status"] == "P0")
    p1_count = sum(1 for r in results if r["status"] == "P1")
    p2_count = sum(1 for r in results if r["status"] == "P2")
    report.append("\n\n## 执行摘要")
    report.append(f"\n| 指标 | 值 |")
    report.append("|------|-----|")
    report.append(f"| 总测试数 | {total_tests} |")
    report.append(f"| 通过 | {ok_count} |")
    report.append(f"| P0 错误 | {p0_count} |")
    report.append(f"| P1 错误 | {p1_count} |")
    report.append(f"| P2 警告 | {p2_count} |")
    report.append(f"| 通过率 | {ok_count/total_tests*100:.1f}% |")
    unique_factors = len(set(r["factor"] for r in results))
    report.append(f"\n**抽样因子数**: {unique_factors}")
    report.append(f"\n**测试日期**: {', '.join(execution_info['dates'])}")
    report.append(f"\n**测试标的**: {', '.join(execution_info['securities'])}")
    report.append("\n\n## 发现的问题")
    p0_issues = [r for r in results if r["status"] == "P0"]
    if p0_issues:
        report.append("\n### P0 - 崩溃/异常")
        for issue in p0_issues:
            report.append(f"\n**因子**: `{issue['factor']}` | **日期**: {issue['date']}")
            report.append(f"\n错误: {issue['error']}")
    p1_issues = [r for r in results if r["status"] == "P1"]
    if p1_issues:
        report.append("\n### P1 - 数值/类型错误")
        for issue in p1_issues:
            report.append(f"\n**因子**: `{issue['factor']}` | **日期**: {issue['date']}")
            report.append(f"\n错误: {issue['error']}")
    p2_issues = [r for r in results if r["status"] == "P2"]
    if p2_issues:
        report.append("\n### P2 - 边界条件问题")
        for issue in p2_issues:
            report.append(f"\n**因子**: `{issue['factor']}` | **日期**: {issue['date']}")
            if issue['nan_ratio']:
                report.append(f"\nNaN比例: {issue['nan_ratio']:.2%}")
            report.append(f"\n错误: {issue['error']}")
    high_nan = [r for r in results if r.get("nan_ratio") and r["nan_ratio"] > 0.5 and r["status"] == "OK"]
    if high_nan:
        report.append("\n### 高 NaN 比例因子（>50%）")
        for issue in high_nan:
            report.append(f"\n**因子**: `{issue['factor']}` | **日期**: {issue['date']} | NaN: {issue['nan_ratio']:.2%}")
    report.append("\n\n## 详细验证结果")
    report.append("\n| 因子 | 日期 | 状态 | NaN比例 | 返回类型 | 值域 |")
    report.append("|------|------|------|--------|----------|------|")
    for r in sorted(results, key=lambda x: (x["status"] != "OK", x["status"], x["factor"])):
        nan_str = f"{r['nan_ratio']:.2%}" if r.get("nan_ratio") is not None else "N/A"
        value_range = r.get("value_range", "N/A")
        report.append(f"| {r['factor']} | {r['date']} | {r['status']} | {nan_str} | {r['return_type']} | {value_range} |")
    report.append("\n\n## 类别覆盖率分析")
    all_categories = {}
    for f, cat in sampled_factors:
        if cat not in all_categories:
            all_categories[cat] = {"sampled": 0, "passed": 0}
        all_categories[cat]["sampled"] += 1
    for r in results:
        if r["status"] == "OK":
            for f, cat in sampled_factors:
                if f == r["factor"]:
                    all_categories[cat]["passed"] += 1
                    break
    report.append("\n| 类别 | 抽样数 | 通过数 | 通过率 |")
    report.append("|------|--------|--------|--------|")
    for cat, stats in sorted(all_categories.items()):
        rate = stats["passed"] / stats["sampled"] * 100 if stats["sampled"] > 0 else 0
        report.append(f"| {cat} | {stats['sampled']} | {stats['passed']} | {rate:.1f}% |")
    return "\n".join(report)

def main():
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)
    print("\n[1/5] 设置执行环境...")
    securities = ["000001.XSHE", "000002.XSHE"]
    dates = get_test_dates(3)
    seed = 42
    print(f"    测试标的: {securities}")
    print(f"    测试日期: {dates}")
    print("\n[2/5] 探索因子注册表...")
    factors, categories = get_all_factors()
    print(f"    总因子数: {len(factors)}")
    print(f"    类别数: {len(categories)}")
    for cat, cat_factors in list(categories.items())[:5]:
        print(f"    - {cat}: {len(cat_factors)} 个因子")
    if len(categories) > 5:
        print(f"    ... 还有 {len(categories) - 5} 个类别")
    print("\n[3/5] 随机抽样...")
    sampled = sample_factors(factors, categories, n=20, seed=seed)
    print(f"    抽样数: {len(sampled)}")
    print("\n[4/5] 执行因子计算验证...")
    all_results = []
    for i, (factor_name, category) in enumerate(sampled):
        print(f"    [{i+1}/{len(sampled)}] 验证 {factor_name} ({category})...", end=" ", flush=True)
        results = validate_factor(factor_name, securities, dates)
        all_results.extend(results)
        if any(r["status"] == "P0" for r in results):
            print("P0")
        elif any(r["status"] == "P1" for r in results):
            print("P1")
        elif any(r["status"] == "P2" for r in results):
            print("P2")
        else:
            print("OK")
    print("\n[5/5] 生成报告...")
    execution_info = {"seed": seed, "dates": dates, "securities": securities}
    report = generate_report(all_results, sampled, execution_info)
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = Path(WORKTREE_DIR) / "docs" / f"factor-validation-{timestamp}.md"
    report_path.write_text(report)
    print(f"    报告已保存: {report_path}")
    total = len(all_results)
    ok = sum(1 for r in all_results if r["status"] == "OK")
    p0 = sum(1 for r in all_results if r["status"] == "P0")
    p1 = sum(1 for r in all_results if r["status"] == "P1")
    p2 = sum(1 for r in all_results if r["status"] == "P2")
    print("\n" + "=" * 60)
    print("验证完成")
    print("=" * 60)
    print(f"总测试数: {total}")
    print(f"通过: {ok} ({ok/total*100:.1f}%)")
    print(f"P0 错误: {p0}")
    print(f"P1 错误: {p1}")
    print(f"P2 警告: {p2}")
    print(f"\n报告: {report_path}")
    return report_path

if __name__ == "__main__":
    main()
