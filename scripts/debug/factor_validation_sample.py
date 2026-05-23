#!/usr/bin/env python3
"""
因子随机抽样验证脚本

执行步骤：
1. 探索因子注册表
2. 随机抽样20个因子
3. 测试3个历史交易日
4. 分类问题(P0/P1/P2)
5. 生成验证报告
"""

from __future__ import annotations

import random
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

# 添加项目路径
import sys
from pathlib import Path as P

PROJECT_ROOT = P("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.factors import FactorRegistry
from analysis_v2.core.config import DEFAULT_COUNT

# 设置随机种子
random.seed(42)

# 测试标的
TEST_SYMBOL = "000001.XSHE"

# 测试日期（3个历史交易日）
END_DATES = ["2024-01-15", "2024-06-20", "2024-12-15"]

# NaN 阈值（非财务因子）
NAN_THRESHOLD = 0.5


def explore_factors() -> dict:
    """探索因子注册表，返回按类别分组的因子列表"""
    categories = {}
    all_factors = []

    for name in FactorRegistry.list_factors():
        try:
            factor = FactorRegistry.get(name)
            cat = factor.category or "unknown"
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(name)
            all_factors.append(name)
        except ValueError:
            continue

    return {
        "categories": categories,
        "all_factors": all_factors,
        "total_count": len(all_factors),
    }


def sample_factors(categories: dict, n: int = 20) -> list[tuple[str, str]]:
    """从不同类别中随机抽样因子"""
    sampled = []

    # 按类别分层抽样
    for cat, factors in categories.items():
        if random.random() < 0.3:  # 每个类别有30%概率被选中
            n_sample = max(1, len(factors) // 5)
            for f in random.sample(factors, min(n_sample, len(factors))):
                sampled.append((f, cat))

    # 如果抽样不足，随机补充
    if len(sampled) < n:
        all_flat = [(f, categories.get(f, "unknown")) for cat_list in categories.values() for f in cat_list]
        existing = {f for f, _ in sampled}
        remaining = [(f, c) for f, c in all_flat if f not in existing]
        sampled.extend(random.sample(remaining, min(n - len(sampled), len(remaining))))

    return sampled[:n]


def validate_factor(factor_name: str, category: str, end_date: str) -> dict:
    """验证单个因子"""
    result = {
        "name": factor_name,
        "category": category,
        "end_date": end_date,
        "status": "PASS",
        "priority": None,
        "error": None,
        "nan_ratio": None,
        "index_type": None,
        "value_range": None,
        "details": {},
    }

    try:
        factor = FactorRegistry.get(factor_name)
        series = factor.compute(TEST_SYMBOL, end_date=end_date)

        # 1. 类型检查
        if not isinstance(series, (pd.Series, pd.DataFrame)):
            result["status"] = "FAIL"
            result["priority"] = "P1"
            result["error"] = f"返回类型错误: {type(series)}"
            return result

        # 转换为 Series 处理
        if isinstance(series, pd.DataFrame):
            if series.empty:
                result["status"] = "FAIL"
                result["priority"] = "P1"
                result["error"] = "返回空DataFrame"
                return result
            series = series.iloc[:, 0]

        # 2. NaN 比例检查
        nan_ratio = series.isna().sum() / len(series) if len(series) > 0 else 1.0
        result["nan_ratio"] = nan_ratio

        # 财务因子允许更高 NaN 比例
        if category in ("financial", "quality", "guosheng"):
            nan_limit = 0.8
        else:
            nan_limit = NAN_THRESHOLD

        if nan_ratio > nan_limit:
            result["status"] = "FAIL"
            result["priority"] = "P2"
            result["error"] = f"NaN比例过高: {nan_ratio:.2%}"
            return result

        # 3. 索引类型检查
        if not series.empty:
            idx = series.index
            if hasattr(idx, 'dtype'):
                if pd.api.types.is_datetime64_any_dtype(idx):
                    result["index_type"] = "datetime"
                else:
                    result["status"] = "WARN"
                    result["priority"] = "P2"
                    result["error"] = f"索引类型异常: {idx.dtype}"
                    result["details"]["index_dtype"] = str(idx.dtype)

        # 4. 值域合理性检查
        valid_data = series.dropna()
        if len(valid_data) > 0:
            min_val = valid_data.min()
            max_val = valid_data.max()

            # 特殊值域检查
            if factor_name.lower().startswith("rsi"):
                if max_val > 150 or min_val < -50:
                    result["status"] = "WARN"
                    result["priority"] = "P2"
                    result["error"] = f"RSI值域异常: [{min_val:.2f}, {max_val:.2f}]"
            elif factor_name.lower().startswith("macd"):
                if not np.isfinite(max_val) or not np.isfinite(min_val):
                    result["status"] = "WARN"
                    result["priority"] = "P2"
                    result["error"] = "MACD包含非有限值"
            elif category == "volatility":
                if max_val > 10:  # 年化波动率异常
                    result["details"]["high_volatility"] = True

            result["value_range"] = (float(min_val), float(max_val))

        # 5. 有限值检查
        if not np.isfinite(valid_data).all():
            result["status"] = "WARN"
            result["priority"] = "P2"
            result["error"] = "包含inf或NaN以外的非有限值"

    except Exception as e:
        result["status"] = "FAIL"
        result["priority"] = "P0"
        result["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        result["details"]["traceback"] = traceback.format_exc()

    return result


def run_validation():
    """执行完整验证流程"""
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    # Step 1: 探索因子注册表
    print("\n[1/5] 探索因子注册表...")
    explore_result = explore_factors()
    print(f"  总因子数: {explore_result['total_count']}")
    print(f"  类别数: {len(explore_result['categories'])}")

    for cat, factors in explore_result["categories"].items():
        print(f"    - {cat}: {len(factors)} 个")

    # Step 2: 随机抽样
    print("\n[2/5] 随机抽样20个因子...")
    sampled = sample_factors(explore_result["categories"], n=20)
    print(f"  抽中 {len(sampled)} 个因子:")

    # 按类别统计抽样
    sampled_by_cat = {}
    for name, cat in sampled:
        if cat not in sampled_by_cat:
            sampled_by_cat[cat] = []
        sampled_by_cat[cat].append(name)

    for cat, factors in sampled_by_cat.items():
        print(f"    {cat}: {factors}")

    # Step 3: 执行因子计算
    print("\n[3/5] 执行因子计算验证...")
    all_results = []

    for factor_name, category in sampled:
        print(f"\n  验证因子: {factor_name}")
        factor_results = []

        for end_date in END_DATES:
            result = validate_factor(factor_name, category, end_date)
            factor_results.append(result)

            status_icon = {
                "PASS": "✓",
                "FAIL": "✗",
                "WARN": "~",
            }.get(result["status"], "?")

            if result["error"]:
                print(f"    {status_icon} {end_date}: {result['error']}")
            else:
                print(f"    {status_icon} {end_date}: nan_ratio={result['nan_ratio']:.2%}")

        all_results.append(factor_results)

    # Step 4: 分类统计
    print("\n[4/5] 问题分类统计...")
    issues = []
    for factor_results in all_results:
        for result in factor_results:
            if result["status"] != "PASS" and result["error"]:
                issues.append(result)

    # 按优先级分组
    p0_issues = [i for i in issues if i["priority"] == "P0"]
    p1_issues = [i for i in issues if i["priority"] == "P1"]
    p2_issues = [i for i in issues if i["priority"] == "P2"]

    print(f"\n  P0 (崩溃/异常): {len(p0_issues)} 个")
    print(f"  P1 (数值/类型错误): {len(p1_issues)} 个")
    print(f"  P2 (边界条件问题): {len(p2_issues)} 个")

    # Step 5: 生成报告
    print("\n[5/5] 生成验证报告...")

    report = generate_report(explore_result, sampled, all_results, issues)

    # 保存报告
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = docs_dir / f"factor-validation-{timestamp}.md"

    report_path.write_text(report)
    print(f"  报告已保存: {report_path}")

    return report, report_path


def generate_report(explore_result, sampled, all_results, issues) -> str:
    """生成 Markdown 格式的验证报告"""

    # 计算统计
    total_tests = sum(len(r) for r in all_results)
    passed = sum(1 for r in all_results for res in r if res["status"] == "PASS")
    failed = sum(1 for r in all_results for res in r if res["status"] == "FAIL")
    warned = sum(1 for r in all_results for res in r if res["status"] == "WARN")

    p0_issues = [i for i in issues if i["priority"] == "P0"]
    p1_issues = [i for i in issues if i["priority"] == "P1"]
    p2_issues = [i for i in issues if i["priority"] == "P2"]

    report = f"""# 因子随机抽样验证报告

生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 执行摘要

| 指标 | 值 |
|------|-----|
| 总因子数 | {explore_result['total_count']} |
| 抽样因子数 | {len(sampled)} |
| 测试用例数 | {total_tests} |
| 通过 | {passed} ({passed/total_tests*100:.1f}%) |
| 失败 | {failed} ({failed/total_tests*100:.1f}%) |
| 警告 | {warned} ({warned/total_tests*100:.1f}%) |

## 抽样计划

从以下类别中随机抽样：

| 类别 | 因子数 | 抽样数 |
|------|--------|--------|
"""

    sampled_by_cat = {}
    for name, cat in sampled:
        if cat not in sampled_by_cat:
            sampled_by_cat[cat] = []
        sampled_by_cat[cat].append(name)

    for cat in sorted(sampled_by_cat.keys()):
        factors = sampled_by_cat[cat]
        total_in_cat = len(explore_result["categories"].get(cat, []))
        report += f"| {cat} | {total_in_cat} | {len(factors)} |\n"

    report += f"\n抽样详情：\n\n"
    for cat in sorted(sampled_by_cat.keys()):
        factors = sampled_by_cat[cat]
        report += f"- **{cat}**: {', '.join(factors)}\n"

    report += f"""

## 验证结果

### 结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| PASS | {passed} | {passed/total_tests*100:.1f}% |
| FAIL | {failed} | {failed/total_tests*100:.1f}% |
| WARN | {warned} | {warned/total_tests*100:.1f}% |

### 测试详情

| 因子 | 类别 | 日期 | 状态 | NaN比例 | 错误信息 |
|------|------|------|------|---------|----------|
"""

    for factor_results in all_results:
        first = True
        for result in factor_results:
            row_name = result["name"] if first else ""
            row_cat = result["category"] if first else ""
            report += f"| {row_name} | {row_cat} | {result['end_date']} | {result['status']} | {result['nan_ratio']:.2%} | {result['error'] or '-'} |\n"
            first = False
        report += f"|------|------|------|------|---------|\n"

    report += f"""

## 发现的问题

### P0: 崩溃/异常 ({len(p0_issues)} 个)

"""
    if p0_issues:
        report += "| 因子 | 日期 | 错误信息 |\n"
        report += "|------|------|----------|\n"
        for issue in p0_issues:
            report += f"| {issue['name']} | {issue['end_date']} | {issue['error']} |\n"
    else:
        report += "未发现 P0 问题。\n"

    report += f"""

### P1: 数值/类型错误 ({len(p1_issues)} 个)

"""
    if p1_issues:
        report += "| 因子 | 日期 | 错误信息 |\n"
        report += "|------|------|----------|\n"
        for issue in p1_issues:
            report += f"| {issue['name']} | {issue['end_date']} | {issue['error']} |\n"
    else:
        report += "未发现 P1 问题。\n"

    report += f"""

### P2: 边界条件问题 ({len(p2_issues)} 个)

"""
    if p2_issues:
        report += "| 因子 | 日期 | 错误信息 |\n"
        report += "|------|------|----------|\n"
        for issue in p2_issues:
            report += f"| {issue['name']} | {issue['end_date']} | {issue['error']} |\n"
    else:
        report += "未发现 P2 问题。\n"

    report += f"""

## 覆盖率分析

### 按类别统计

| 类别 | 总因子数 | 抽样数 | 覆盖率 | 通过率 |
|------|----------|--------|--------|--------|
"""

    for cat in sorted(sampled_by_cat.keys()):
        total_in_cat = len(explore_result["categories"].get(cat, []))
        sampled_in_cat = len(sampled_by_cat[cat])
        coverage = sampled_in_cat / total_in_cat * 100 if total_in_cat > 0 else 0

        # 计算通过率
        cat_results = [r for factor_results in all_results
                       for r in factor_results
                       if r['category'] == cat]
        cat_passed = sum(1 for r in cat_results if r['status'] == 'PASS')
        cat_total = len(cat_results)
        pass_rate = cat_passed / cat_total * 100 if cat_total > 0 else 0

        report += f"| {cat} | {total_in_cat} | {sampled_in_cat} | {coverage:.1f}% | {pass_rate:.1f}% |\n"

    report += f"""

## 建议

"""
    if p0_issues:
        report += "1. **紧急**: 存在 P0 崩溃问题，优先修复崩溃的因子\n"
    if p1_issues:
        report += "2. 检查 P1 数值/类型错误，可能涉及数据源问题或计算逻辑缺陷\n"
    if p2_issues:
        report += "3. 关注 P2 边界条件问题，考虑增加数据预热或特殊值处理\n"
    if not issues:
        report += "1. 所有测试通过，继续保持代码质量\n"

    report += f"""

## 执行环境

- Python: {sys.version.split()[0]}
- 随机种子: 42
- 测试标的: {TEST_SYMBOL}
- 测试日期: {', '.join(END_DATES)}
"""

    return report


if __name__ == "__main__":
    report, path = run_validation()
    print(f"\n报告已生成: {path}")