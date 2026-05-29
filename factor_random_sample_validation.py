#!/usr/bin/env python3
"""
因子随机抽样验证脚本 - 完整版
"""

import os
import sys
import random
import traceback
from datetime import datetime, date
from pathlib import Path

# 设置路径
os.chdir("/sessions/charming-nice-goldberg/mnt/analysis_v2")
sys.path.insert(0, "/sessions/charming-nice-goldberg/mnt/analysis_v2")

from analysis_v2.factors import FactorRegistry

# 配置
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
TRADING_DATES = ["2024-12-13", "2024-10-15", "2024-06-28"]

def get_all_registered_factors():
    """获取所有已注册的因子"""
    FactorRegistry._ensure_loaded()
    with FactorRegistry._lock:
        factors = list(FactorRegistry._FactorRegistry__factors.keys())
    return factors

def get_factor_info(name):
    """获取因子元信息"""
    with FactorRegistry._lock:
        factor = FactorRegistry._FactorRegistry__factors.get(name)
        if factor:
            return {
                "name": factor.name,
                "category": getattr(factor, 'category', 'unknown'),
                "doc": factor.__doc__[:100] if factor.__doc__ else None,
            }
    return None

def validate_factor(name, test_dates):
    """验证单个因子"""
    results = {
        "name": name,
        "status": "pending",
        "errors": [],
        "warnings": [],
        "details": {},
    }

    try:
        # 获取因子实例
        factor = FactorRegistry.get(name)
        if factor is None:
            results["status"] = "P0-error"
            results["errors"].append("FactorRegistry.get() returned None")
            return results

        # 尝试计算
        for test_date in test_dates:
            try:
                result = factor.compute(symbol=TEST_SYMBOL, end_date=test_date)

                # 检查返回类型
                if result is None:
                    results["warnings"].append(f"{test_date}: 返回 None")
                    continue

                # 检查是否为 pandas Series 或 DataFrame
                import pandas as pd
                if not isinstance(result, (pd.Series, pd.DataFrame)):
                    results["errors"].append(f"{test_date}: 返回类型错误 {type(result)}")
                    continue

                # 检查 NaN 比例
                if isinstance(result, pd.Series):
                    nan_ratio = result.isna().mean()
                    results["details"][test_date] = {
                        "shape": len(result),
                        "nan_ratio": nan_ratio,
                        "dtypes": str(result.dtype),
                    }
                    if nan_ratio > 0.5:
                        results["warnings"].append(f"{test_date}: NaN比例 {nan_ratio:.1%}")

                    # 检查索引类型
                    if len(result) > 0:
                        idx = result.index[0]
                        if not isinstance(idx, (date, datetime, type(pd.Timestamp.today()), str)):
                            results["warnings"].append(f"{test_date}: 索引类型异常 {type(idx)}")

                        # 检查值域
                        valid = result.dropna()
                        if len(valid) > 0:
                            max_val = valid.max()
                            min_val = valid.min()
                            results["details"][test_date]["range"] = (float(min_val), float(max_val))

                            # RSI 类因子检查
                            if "rsi" in name.lower() and (max_val > 100 or min_val < 0):
                                results["errors"].append(f"{test_date}: RSI 值域异常 [{min_val:.2f}, {max_val:.2f}]")
                else:
                    results["details"][test_date] = {
                        "shape": result.shape,
                        "nan_ratio": result.isna().mean().mean(),
                    }

            except Exception as e:
                results["errors"].append(f"{test_date}: {str(e)}")

        # 确定最终状态
        if results["errors"]:
            if any("crash" in e.lower() or "traceback" in e.lower() for e in results["errors"]):
                results["status"] = "P0-crash"
            else:
                results["status"] = "P1-error"
        elif results["warnings"]:
            results["status"] = "P2-warning"
        else:
            results["status"] = "pass"

    except Exception as e:
        results["status"] = "P0-crash"
        results["errors"].append(f"Import/Init: {str(e)}")
        results["traceback"] = traceback.format_exc()

    return results

def generate_report(validation_results, sampled_factors, categories, all_factors):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")

    # 统计
    total = len(validation_results)
    pass_count = sum(1 for r in validation_results if r["status"] == "pass")
    p0_count = sum(1 for r in validation_results if r["status"] == "P0-crash")
    p1_count = sum(1 for r in validation_results if r["status"] == "P1-error")
    p2_count = sum(1 for r in validation_results if r["status"] == "P2-warning")
    pending_count = sum(1 for r in validation_results if r["status"] == "pending")

    report = f"""# Factor Random Sample Validation Report

**Generated**: {now}
**Random Seed**: {RANDOM_SEED}
**Test Symbol**: {TEST_SYMBOL}
**Test Dates**: {TRADING_DATES}

## Execution Summary

| Metric | Value |
|--------|-------|
| Total Registered Factors | {len(all_factors)} |
| Sampled Factors | {len(sampled_factors)} |
| Categories Covered | {len(categories)} |
| **Pass** | {pass_count} |
| **P0 - Crash** | {p0_count} |
| **P1 - Error** | {p1_count} |
| **P2 - Warning** | {p2_count} |
| **Pending** | {pending_count} |

## Results Table

| # | Factor | Status | Errors | Warnings |
|---|--------|--------|--------|----------|
"""
    for i, r in enumerate(validation_results):
        errors_str = len(r.get("errors", []))
        warnings_str = len(r.get("warnings", []))
        status_icon = {
            "pass": "PASS",
            "P0-crash": "P0",
            "P1-error": "P1",
            "P2-warning": "P2",
            "pending": "N/A",
        }.get(r["status"], "?")

        report += f"| {i+1} | `{r['name']}` | {status_icon} | {errors_str} | {warnings_str} |\n"

    # 问题列表
    report += f"""
## Issues Detail

### P0 - Crash (Critical)
"""
    crash_issues = [r for r in validation_results if r["status"] == "P0-crash"]
    if crash_issues:
        for r in crash_issues:
            report += f"\n#### `{r['name']}`\n"
            for err in r.get("errors", []):
                report += f"- {err}\n"
            if r.get("traceback"):
                report += f"\n```\n{r['traceback'][:500]}...\n```\n"
    else:
        report += "\n*无崩溃问题*\n"

    report += f"""
### P1 - Error (Numeric/Type)
"""
    error_issues = [r for r in validation_results if r["status"] == "P1-error"]
    if error_issues:
        for r in error_issues:
            report += f"\n#### `{r['name']}`\n"
            for err in r.get("errors", []):
                report += f"- {err}\n"
    else:
        report += "\n*无错误问题*\n"

    report += f"""
### P2 - Warning (Boundary)
"""
    warning_issues = [r for r in validation_results if r["status"] == "P2-warning"]
    if warning_issues:
        for r in warning_issues:
            report += f"\n#### `{r['name']}`\n"
            for warn in r.get("warnings", []):
                report += f"- {warn}\n"
            for date_key, details in r.get("details", {}).items():
                if "nan_ratio" in details:
                    report += f"  - {date_key}: NaN={details['nan_ratio']:.1%}, Shape={details.get('shape', 'N/A')}\n"
    else:
        report += "\n*无警告问题*\n"

    report += f"""
## Category Coverage

| Category | Sampled | Pass | P0 | P1 | P2 |
|----------|---------|------|----|----|-----|
"""
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1])):
        sampled = [f for f in factors if f in [r["name"] for r in validation_results]]
        pass_c = sum(1 for r in validation_results if r["status"] == "pass" and r["name"] in sampled)
        p0_c = sum(1 for r in validation_results if r["status"] == "P0-crash" and r["name"] in sampled)
        p1_c = sum(1 for r in validation_results if r["status"] == "P1-error" and r["name"] in sampled)
        p2_c = sum(1 for r in validation_results if r["status"] == "P2-warning" and r["name"] in sampled)
        report += f"| {cat} | {len(sampled)} | {pass_c} | {p0_c} | {p1_c} | {p2_c} |\n"

    report += f"""
## Validation Methodology

1. **抽样策略**: 分层随机抽样，确保各分类因子都被覆盖
2. **测试标的**: {TEST_SYMBOL}
3. **测试日期**: {TRADING_DATES}
4. **验收标准**:
   - P0: 计算过程崩溃/未捕获异常
   - P1: 返回类型错误或数值明显错误
   - P2: NaN比例>50%或时间索引不对齐
   - Pass: 无明显问题

---
*Report auto-generated: {timestamp}*
"""

    # 保存报告
    report_path = Path("/sessions/charming-nice-goldberg/mnt/analysis_v2/docs") / f"factor-validation-{timestamp}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"\n报告已保存: {report_path}")

    return report_path, report

def main():
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    # 获取所有已注册因子
    print("\n[1/4] 加载因子注册表...")
    all_factors = get_all_registered_factors()
    print(f"   已注册因子总数: {len(all_factors)}")

    # 分类统计
    categories = {}
    for name in all_factors:
        info = get_factor_info(name)
        cat = info.get("category", "unknown") if info else "unknown"
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)

    print("\n   因子类别分布:")
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1]))[:10]:
        print(f"     - {cat}: {len(factors)}")
    if len(categories) > 10:
        print(f"     ... 共 {len(categories)} 个类别")

    # 分层抽样
    print("\n[2/4] 分层随机抽样...")
    random.seed(RANDOM_SEED)
    sampled = []
    total = len(all_factors)

    for cat, factors in categories.items():
        n_sample = max(1, int(SAMPLE_SIZE * len(factors) / total))
        n_sample = min(n_sample, len(factors))
        sampled.extend(random.sample(factors, n_sample))

    # 补充到目标数量
    if len(sampled) < SAMPLE_SIZE:
        remaining = [f for f in all_factors if f not in sampled]
        needed = SAMPLE_SIZE - len(sampled)
        sampled.extend(random.sample(remaining, min(needed, len(remaining))))

    random.shuffle(sampled)
    sampled = sampled[:SAMPLE_SIZE]

    print(f"   抽样数量: {len(sampled)}")
    print(f"   抽样因子: {', '.join(sampled[:5])}...")

    # 验证每个因子
    print("\n[3/4] 执行因子计算验证...")
    validation_results = []

    for i, name in enumerate(sampled):
        print(f"   [{i+1}/{len(sampled)}] 验证 {name}...", end=" ")
        result = validate_factor(name, TRADING_DATES)
        status_icon = {
            "pass": "PASS",
            "P0-crash": "P0",
            "P1-error": "P1",
            "P2-warning": "P2",
            "pending": "N/A",
        }.get(result["status"], "?")
        print(f"{status_icon} {result['status']}")
        validation_results.append(result)

        if result["status"] == "P0-crash":
            print(f"      ERR: {result.get('errors', [])[0][:80]}")

    # 生成报告
    print("\n[4/4] 生成验证报告...")
    report_path, report_content = generate_report(validation_results, sampled, categories, all_factors)

    # 打印摘要
    pass_count = sum(1 for r in validation_results if r["status"] == "pass")
    p0_count = sum(1 for r in validation_results if r["status"] == "P0-crash")
    p1_count = sum(1 for r in validation_results if r["status"] == "P1-error")
    p2_count = sum(1 for r in validation_results if r["status"] == "P2-warning")

    print("\n" + "=" * 60)
    print("验证结果摘要")
    print("=" * 60)
    print(f"  通过: {pass_count}/{len(sampled)}")
    print(f"  P0崩溃: {p0_count}")
    print(f"  P1错误: {p1_count}")
    print(f"  P2警告: {p2_count}")
    print(f"\n完整报告: {report_path}")

    return 0 if p0_count == 0 else 1

if __name__ == "__main__":
    sys.exit(main())
