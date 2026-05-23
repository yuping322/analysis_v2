#!/usr/bin/env python3
"""
因子随机抽样验证 - 定时任务模式

从已注册的因子中随机抽样，验证其计算是否正常。
运行模式: scheduled (无 mock, 实际计算 + 简化检查)
"""

from __future__ import annotations

import os
import random
import sys
from collections import defaultdict
from datetime import datetime

# ── 路径设置 ──────────────────────────────────────────────────────
ROOT = "/Users/fengzhi/Downloads/git2/analysis_v2"
sys.path.insert(0, ROOT)

RANDOM_SEED = 42
TEST_SYMBOL = "000001.XSHE"
NUM_SAMPLES = 20
TEST_DATES = ["2020-01-02", "2020-06-01", "2021-01-04"]

EXCLUDE_CATEGORIES = {"qlib", "alpha101", "alpha191"}


def get_trading_dates(start: str, end: str) -> list[str]:
    """生成交易日列表（排除周末和已知节假日）。"""
    from datetime import datetime, timedelta

    holidays = {
        "2020-01-01", "2020-01-24", "2020-01-27", "2020-01-28", "2020-01-29",
        "2020-01-30", "2020-04-06", "2020-05-01", "2020-05-04", "2020-05-05",
        "2020-06-25", "2020-06-26", "2020-10-01", "2020-10-02", "2020-10-05",
        "2020-10-06", "2020-10-07", "2020-10-08",
        "2021-01-01", "2021-02-11", "2021-02-12", "2021-02-15", "2021-02-16",
        "2021-02-17", "2021-04-05", "2021-05-03", "2021-05-04", "2021-05-05",
        "2021-06-14", "2021-09-20", "2021-09-21", "2021-10-01", "2021-10-04",
        "2021-10-05", "2021-10-06",
        "2022-01-03", "2022-01-31", "2022-02-01", "2022-02-02", "2022-02-03",
        "2022-02-04", "2022-04-04", "2022-04-05", "2022-05-03", "2022-05-04",
        "2022-06-03", "2022-09-13", "2022-10-03", "2022-10-04", "2022-10-05",
        "2022-10-06", "2022-10-07",
    }
    dates = []
    cur = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")
    while cur <= end_dt:
        if cur.weekday() < 5:
            ds = cur.strftime("%Y-%m-%d")
            if ds not in holidays:
                dates.append(ds)
        cur += timedelta(days=1)
    return dates


def select_factors_by_category(all_factors: list, num: int, factor_registry) -> list[str]:
    """按类别分层抽样，确保覆盖多个类别。"""
    by_cat = defaultdict(list)
    for name in all_factors:
        try:
            f = factor_registry.get(name)
            cat = getattr(f, "category", "unknown") if f else "unknown"
            by_cat[cat].append(name)
        except Exception:
            by_cat["unknown"].append(name)

    # 排除不关心的类别
    available = [c for c in sorted(by_cat.keys()) if c not in EXCLUDE_CATEGORIES]
    if not available:
        available = sorted(by_cat.keys())

    # 分层抽样
    selected = []
    used = set()
    rounds = (num // max(len(available), 1)) + 2
    for _ in range(rounds):
        if len(selected) >= num:
            break
        for cat in available:
            if len(selected) >= num:
                break
            pool = [n for n in by_cat[cat] if n not in used]
            if not pool:
                continue
            pick = random.choice(pool)
            selected.append(pick)
            used.add(pick)
    return selected[:num]


def check_factor(factor_name: str, factor_obj, date: str) -> dict:
    """检查单个因子的计算结果。"""
    record = {
        "factor": factor_name,
        "date": date,
        "status": "PASS",
        "issues": [],
        "severity": None,
        "details": {},
    }

    try:
        result = factor_obj.compute(
            TEST_SYMBOL,
            end_date=date,
            start_date="2019-12-01",
        )
    except Exception as e:
        record["status"] = "FAIL"
        record["severity"] = "P0"
        record["issues"].append(f"Exception: {str(e)[:200]}")
        return record

    # 类型检查
    import pandas as pd
    if result is None:
        record["status"] = "FAIL"
        record["severity"] = "P1"
        record["issues"].append("Returned None")
        return record

    if not isinstance(result, (pd.Series, pd.DataFrame)):
        record["status"] = "FAIL"
        record["severity"] = "P1"
        record["issues"].append(f"Invalid return type: {type(result).__name__}")
        return record

    # 空值检查
    is_empty = result.empty if hasattr(result, "empty") else len(result) == 0
    if is_empty:
        record["status"] = "FAIL"
        record["severity"] = "P1"
        record["issues"].append("Empty result")
        return record

    # NaN 比例检查
    if isinstance(result, pd.DataFrame):
        nan_ratio = result.isna().mean().mean()
    else:
        nan_ratio = result.isna().mean()

    if nan_ratio > 0.5:
        record["status"] = "FAIL"
        record["severity"] = "P2"
        record["issues"].append(f"High NaN ratio: {nan_ratio:.2%}")

    # 记录详情
    record["details"]["nan_ratio"] = round(float(nan_ratio), 4)
    if isinstance(result, pd.Series):
        non_nan = result.dropna()
        if len(non_nan) > 0:
            record["details"]["min"] = round(float(non_nan.min()), 6)
            record["details"]["max"] = round(float(non_nan.max()), 6)

    return record


def run_validation() -> tuple[str, list]:
    """执行因子验证。"""
    random.seed(RANDOM_SEED)

    print("=" * 60)
    print("因子随机抽样验证 - 定时任务模式")
    print("=" * 60)

    # 导入因子注册表
    from analysis_v2.factors import FactorRegistry

    # 获取所有因子
    all_factors = FactorRegistry.list_factors()
    print(f"总注册因子数: {len(all_factors)}")

    # 按类别统计
    cat_counts = defaultdict(int)
    for f in all_factors:
        try:
            inst = FactorRegistry.get(f)
            cat_counts[getattr(inst, "category", "unknown")] += 1
        except Exception:
            cat_counts["unknown"] += 1

    print("\n按类别分布:")
    for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {cnt}")

    # 分层抽样 20 个因子
    sampled = select_factors_by_category(all_factors, NUM_SAMPLES, FactorRegistry)
    print(f"\n抽样 {len(sampled)} 个因子: {sampled[:5]}...")

    # 选择 3 个历史交易日
    trading_days = get_trading_dates("2020-01-01", "2021-12-31")
    # 随机选3个分散的日期
    random.shuffle(trading_days)
    test_dates = sorted(random.sample(trading_days, min(3, len(trading_days))))
    print(f"测试日期: {test_dates}")

    # 执行验证
    results = []
    for date in test_dates:
        print(f"\n--- 测试日期: {date} ---")
        day_results = []
        for factor_name in sampled:
            try:
                factor_obj = FactorRegistry.get(factor_name)
            except Exception as e:
                print(f"  {factor_name}: 无法获取因子实例 - {e}")
                continue

            record = check_factor(factor_name, factor_obj, date)
            day_results.append(record)

            status_icon = {
                "PASS": "✓",
                "FAIL": "✗",
            }.get(record["status"], "?")
            print(f"  {status_icon} {factor_name}: {record['status']}", end="")
            if record["issues"]:
                print(f" - {record['issues'][0][:60]}")
            else:
                print()

        results.extend(day_results)

    # 统计结果
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")

    # 按问题类型分组
    p0_issues = [r for r in results if r["severity"] == "P0"]
    p1_issues = [r for r in results if r["severity"] == "P1"]
    p2_issues = [r for r in results if r["severity"] == "P2"]

    print(f"\n{'=' * 60}")
    print(f"验证完成:")
    print(f"  总测试: {total}")
    print(f"  通过: {passed} ({passed/total*100:.1f}%)" if total else "")
    print(f"  失败: {failed} ({failed/total*100:.1f}%)" if total else "")
    print(f"  P0 (崩溃): {len(p0_issues)}")
    print(f"  P1 (数值错误): {len(p1_issues)}")
    print(f"  P2 (边界问题): {len(p2_issues)}")

    # 生成报告
    now_str = datetime.now().strftime("%Y%m%d-%H%M")
    docs_dir = os.path.join(ROOT, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    report_path = os.path.join(docs_dir, f"factor-validation-{now_str}.md")

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"**执行时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**随机种子:** {RANDOM_SEED} (结果可复现)\n")
        f.write(f"**测试标的:** {TEST_SYMBOL}\n")
        f.write(f"**测试日期:** {test_dates}\n")
        f.write(f"**抽样数量:** {NUM_SAMPLES} 个因子\n\n")

        f.write("---\n\n")

        f.write("## 1. 执行环境\n\n")
        f.write(f"- **工作目录:** {ROOT}\n")
        f.write(f"- **因子总数:** {len(all_factors)}\n")
        f.write(f"- **运行模式:** scheduled (简化验证)\n\n")

        f.write("### 1.1 类别分布\n\n")
        f.write("| 类别 | 因子数量 |\n|------|----------|\n")
        for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
            f.write(f"| {cat} | {cnt} |\n")
        f.write("\n")

        f.write("### 1.2 抽样因子列表\n\n")
        sampled_cats = {}
        for fn in sampled:
            try:
                inst = FactorRegistry.get(fn)
                cat = getattr(inst, "category", "unknown")
            except Exception:
                cat = "unknown"
            sampled_cats[fn] = cat

        f.write("| 因子名称 | 类别 |\n|----------|------|\n")
        for fn, cat in sorted(sampled_cats.items()):
            f.write(f"| {fn} | {cat} |\n")
        f.write("\n")

        f.write("---\n\n")

        f.write("## 2. 验证结果统计\n\n")
        f.write("| 指标 | 数量 | 比例 |\n|------|------|------|\n")
        f.write(f"| 总测试数 | {total} | 100% |\n")
        f.write(f"| 通过 (PASS) | {passed} | {passed/total*100:.1f}% |\n" if total else "")
        f.write(f"| 失败 (FAIL) | {failed} | {failed/total*100:.1f}% |\n\n" if total else "")

        f.write("### 2.1 优先级分布\n\n")
        f.write("| 优先级 | 含义 | 数量 |\n|-------|------|------|\n")
        f.write(f"| P0 | 崩溃/未捕获异常 | {len(p0_issues)} |\n")
        f.write(f"| P1 | 数值/类型错误 | {len(p1_issues)} |\n")
        f.write(f"| P2 | 边界条件问题 | {len(p2_issues)} |\n\n")

        f.write("### 2.2 测试日期分布\n\n")
        for date in test_dates:
            date_results = [r for r in results if r["date"] == date]
            date_failed = sum(1 for r in date_results if r["status"] == "FAIL")
            f.write(f"- **{date}**: {len(date_results)} 测试, {date_failed} 失败\n")
        f.write("\n")

        if p0_issues:
            f.write("---\n\n")
            f.write("## 3. P0 问题 (崩溃)\n\n")
            f.write(f"**总计:** {len(p0_issues)} 个\n\n")
            for i, r in enumerate(p0_issues, 1):
                f.write(f"### 3.{i} {r['factor']}\n\n")
                f.write(f"- **日期:** {r['date']}\n")
                f.write("- **问题:**\n")
                for issue in r["issues"]:
                    f.write(f"  - `{issue}`\n")
                f.write("\n")

        if p1_issues:
            f.write("---\n\n")
            f.write("## 4. P1 问题 (数值/类型错误)\n\n")
            f.write(f"**总计:** {len(p1_issues)} 个\n\n")
            for i, r in enumerate(p1_issues, 1):
                f.write(f"### 4.{i} {r['factor']}\n\n")
                f.write(f"- **日期:** {r['date']}\n")
                f.write("- **问题:**\n")
                for issue in r["issues"]:
                    f.write(f"  - `{issue}`\n")
                f.write("\n")

        if p2_issues:
            f.write("---\n\n")
            f.write("## 5. P2 问题 (边界条件)\n\n")
            f.write(f"**总计:** {len(p2_issues)} 个\n\n")
            for i, r in enumerate(p2_issues, 1):
                f.write(f"### 5.{i} {r['factor']}\n\n")
                f.write(f"- **日期:** {r['date']}\n")
                f.write(f"- **NaN比例:** {r['details'].get('nan_ratio', 'N/A')}\n")
                f.write("- **问题:**\n")
                for issue in r["issues"]:
                    f.write(f"  - `{issue}`\n")
                f.write("\n")

        f.write("---\n\n")
        f.write("## 6. 覆盖率分析\n\n")

        covered_cats = set(sampled_cats.values())
        f.write(f"- **覆盖类别数:** {len(covered_cats)} / {len(cat_counts)}\n")
        f.write(f"- **覆盖率:** {len(covered_cats)/len(cat_counts)*100:.1f}%\n\n")

        f.write("---\n\n")
        f.write("*报告自动生成 - 定时任务模式*\n")

    print(f"\n报告已生成: {report_path}")
    print("=" * 60)

    return report_path, results


if __name__ == "__main__":
    run_validation()