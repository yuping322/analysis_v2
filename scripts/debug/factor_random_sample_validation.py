"""
因子随机抽样验证脚本
从已注册因子中随机抽样，验证其计算是否正常。
"""
import random
import logging
import sys
import traceback
from datetime import datetime

import pandas as pd

# Setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("factor_validation")

# Import after logging setup
from analysis_v2.factors import FactorRegistry, compute_factor

# ── 配置 ──────────────────────────────────────────────────────────
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
# 3个历史交易日
TEST_DATES = ["2024-12-31", "2025-01-15", "2025-03-14"]

# ── 辅助函数 ──────────────────────────────────────────────────────

def classify_factor(factor_name: str) -> tuple[str, bool]:
    """返回 (category, is_financial)"""
    try:
        f = FactorRegistry.get(factor_name)
        cat = f.category or "unknown"
        # 财务类因子允许更高 NaN 比例
        is_financial = cat in ("financial", "quality", "valuation", "growth", "guosheng", "analyst", "commercial")
        return cat, is_financial
    except Exception:
        return "unknown", False


def validate_result(factor_name: str, result, category: str, is_financial: bool) -> list[dict]:
    """验证计算结果，返回问题列表"""
    issues = []

    # 1. 类型检查
    if not isinstance(result, (pd.Series, pd.DataFrame)):
        issues.append({
            "severity": "P1",
            "type": "type_error",
            "factor": factor_name,
            "category": category,
            "message": f"返回类型错误: {type(result).__name__}，期望 pd.Series 或 pd.DataFrame",
        })
        return issues

    # 2. 空数据检查
    if isinstance(result, pd.Series) and result.empty:
        issues.append({
            "severity": "P1",
            "type": "empty_result",
            "factor": factor_name,
            "category": category,
            "message": "返回空 Series",
        })
        return issues

    if isinstance(result, pd.DataFrame) and result.empty:
        issues.append({
            "severity": "P1",
            "type": "empty_result",
            "factor": factor_name,
            "category": category,
            "message": "返回空 DataFrame",
        })
        return issues

    # 3. 索引类型检查
    if isinstance(result, (pd.Series, pd.DataFrame)) and not result.empty:
        idx = result.index
        # 检查是否为日期类型（兼容两种索引名）
        if isinstance(idx, pd.DatetimeIndex) or (
            hasattr(result, "index") and result.index.name in ("date", "date_")
        ):
            pass  # OK
        elif not pd.api.types.is_datetime64_any_dtype(idx):
            # 尝试解析
            try:
                pd.to_datetime(idx, errors="coerce")
            except Exception:
                issues.append({
                    "severity": "P2",
                    "type": "index_type",
                    "factor": factor_name,
                    "category": category,
                    "message": f"索引不是日期类型: {type(idx).__name__}",
                })

        # 4. NaN 检查
        if isinstance(result, pd.Series):
            nan_ratio = result.isna().sum() / len(result)
        else:
            nan_ratio = result.isna().sum().sum() / (result.shape[0] * result.shape[1])

        max_nan_ratio = 0.80 if is_financial else 0.50
        if nan_ratio > max_nan_ratio:
            issues.append({
                "severity": "P2",
                "type": "excessive_nan",
                "factor": factor_name,
                "category": category,
                "message": f"NaN 比例过高: {nan_ratio:.1%} (阈值: {max_nan_ratio:.0%})",
            })

        # 5. 值域检查（简单规则）
        if isinstance(result, pd.Series):
            valid_data = result.dropna()
            if len(valid_data) > 0:
                values = valid_data.values
                # RSI 类（名称含 rsi）
                if "rsi" in factor_name.lower():
                    if (valid_data > 100).any() or (valid_data < 0).any():
                        issues.append({
                            "severity": "P1",
                            "type": "value_range",
                            "factor": factor_name,
                            "category": category,
                            "message": f"RSI 值超出 [0, 100] 范围: [{values.min():.2f}, {values.max():.2f}]",
                        })
                # 动量类（名称含 momentum/return）
                if "momentum" in factor_name.lower() or "return" in factor_name.lower():
                    if abs(valid_data.median()) > 10:  # 超过 10 倍的收益率不太正常
                        issues.append({
                            "severity": "P2",
                            "type": "suspicious_value",
                            "factor": factor_name,
                            "category": category,
                            "message": f"动量因子中位数异常: {valid_data.median():.2f}",
                        })
                # 价格类因子（非对数）
                if any(kw in factor_name.lower() for kw in ["price", "close"]) and "return" not in factor_name.lower():
                    if (valid_data < 0).any():
                        issues.append({
                            "severity": "P2",
                            "type": "suspicious_value",
                            "factor": factor_name,
                            "category": category,
                            "message": f"价格因子含负值: [{values.min():.2f}, {values.max():.2f}]",
                        })

    return issues


def main():
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")

    logger.info("=" * 60)
    logger.info("因子随机抽样验证")
    logger.info("=" * 60)

    # 1. 获取所有因子
    all_factors = FactorRegistry.list_factors()
    logger.info("注册因子总数: %d", len(all_factors))

    # 2. 按类别统计
    categories = FactorRegistry.list_categories()
    logger.info("因子类别: %s", sorted(categories))

    # 3. 过滤掉 AI/qlib/alpha 前缀（按任务要求）
    filtered_factors = [
        f for f in all_factors
        if not f.startswith("ai_") and not f.startswith("qlib_alpha") and not f.startswith("alpha")
    ]
    logger.info("过滤后因子数: %d (排除 ai_/qlib_alpha/alpha 前缀)", len(filtered_factors))

    # 4. 随机抽样
    random.seed(RANDOM_SEED)
    if len(filtered_factors) <= SAMPLE_SIZE:
        sampled = filtered_factors
    else:
        sampled = random.sample(filtered_factors, SAMPLE_SIZE)
    logger.info("抽样数: %d", len(sampled))

    # 5. 执行验证
    results = []
    all_issues = []

    for factor_name in sampled:
        category, is_financial = classify_factor(factor_name)
        logger.info("  验证: %s [%s]", factor_name, category)

        for date in TEST_DATES:
            try:
                result = compute_factor(factor_name, TEST_SYMBOL, end_date=date)
                issues = validate_result(factor_name, result, category, is_financial)

                # 基本信息
                if isinstance(result, pd.Series):
                    n_rows = len(result)
                    n_nan = int(result.isna().sum())
                elif isinstance(result, pd.DataFrame):
                    n_rows, n_cols = result.shape
                    n_nan = int(result.isna().sum().sum())
                else:
                    n_rows, n_nan = 0, 0

                results.append({
                    "factor": factor_name,
                    "category": category,
                    "is_financial": is_financial,
                    "date": date,
                    "status": "OK" if not issues else "ISSUES",
                    "n_rows": n_rows,
                    "n_nan": n_nan,
                    "nan_ratio": n_nan / max(n_rows, 1),
                    "has_result": not (isinstance(result, (pd.Series, pd.DataFrame)) and result.empty),
                    "result_type": type(result).__name__,
                })

                all_issues.extend(issues)

            except Exception as e:
                tb = traceback.format_exc()
                logger.error("  崩溃: %s [%s] %s — %s", factor_name, date, type(e).__name__, e)
                results.append({
                    "factor": factor_name,
                    "category": category,
                    "is_financial": is_financial,
                    "date": date,
                    "status": "P0_CRASH",
                    "n_rows": 0,
                    "n_nan": 0,
                    "nan_ratio": 0.0,
                    "has_result": False,
                    "result_type": type(e).__name__,
                })
                all_issues.append({
                    "severity": "P0",
                    "type": "crash",
                    "factor": factor_name,
                    "category": category,
                    "date": date,
                    "message": f"{type(e).__name__}: {e}",
                    "traceback": tb,
                })

    # 6. 统计
    df_results = pd.DataFrame(results)
    ok_count = (df_results["status"] == "OK").sum()
    issue_count = (df_results["status"] == "ISSUES").sum()
    crash_count = (df_results["status"] == "P0_CRASH").sum()
    total = len(df_results)

    logger.info("\n" + "=" * 60)
    logger.info("验证结果统计:")
    logger.info("  总验证次数: %d", total)
    logger.info("  正常 (OK):      %d (%.1f%%)", ok_count, ok_count/total*100)
    logger.info("  有问题 (ISSUES): %d (%.1f%%)", issue_count, issue_count/total*100)
    logger.info("  崩溃 (P0):      %d (%.1f%%)", crash_count, crash_count/total*100)

    # 按类别统计
    logger.info("\n按类别统计:")
    cat_stats = df_results.groupby("category").agg(
        total=("status", "count"),
        ok=("status", lambda x: (x == "OK").sum()),
        issues=("status", lambda x: (x == "ISSUES").sum()),
        crash=("status", lambda x: (x == "P0_CRASH").sum()),
    ).reset_index()
    for _, row in cat_stats.iterrows():
        logger.info("  %-20s total=%2d  OK=%2d  issues=%2d  crash=%2d",
                    row["category"], row["total"], row["ok"], row["issues"], row["crash"])

    # P0/P1/P2 问题统计
    p0_issues = [i for i in all_issues if i["severity"] == "P0"]
    p1_issues = [i for i in all_issues if i["severity"] == "P1"]
    p2_issues = [i for i in all_issues if i["severity"] == "P2"]

    logger.info("\n问题分类:")
    logger.info("  P0 (崩溃/异常): %d", len(p0_issues))
    logger.info("  P1 (数值/类型错误): %d", len(p1_issues))
    logger.info("  P2 (边界条件): %d", len(p2_issues))

    # 7. 生成报告
    report_path = f"/Users/fengzhi/Downloads/git2/analysis_v2/docs/factor-validation-{timestamp}.md"

    # 按优先级排序
    issue_type_order = {"crash": 0, "type_error": 1, "empty_result": 2, "value_range": 3,
                        "excessive_nan": 4, "index_type": 5, "suspicious_value": 6}
    sorted_issues = sorted(all_issues, key=lambda x: (issue_type_order.get(x["type"], 99), x["factor"]))

    report_lines = [
        "# 因子随机抽样验证报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**验证环境**: analysis_v2",
        f"**随机种子**: {RANDOM_SEED}",
        f"**测试标的**: {TEST_SYMBOL}",
        f"**测试日期**: {', '.join(TEST_DATES)}",
        "",
        "## 1. 抽样计划",
        "",
        f"- 注册因子总数: {len(all_factors)}",
        f"- 过滤后因子数: {len(filtered_factors)} (排除 ai_/qlib_alpha/alpha 前缀)",
        f"- 抽样数: {len(sampled)}",
        "",
        "## 2. 验证结果统计",
        "",
        "| 状态 | 次数 | 占比 |",
        "|------|------|------|",
        f"| 正常 (OK) | {ok_count} | {ok_count/total*100:.1f}% |",
        f"| 有问题 (ISSUES) | {issue_count} | {issue_count/total*100:.1f}% |",
        f"| 崩溃 (P0) | {crash_count} | {crash_count/total*100:.1f}% |",
        "",
        "## 3. 按类别统计",
        "",
        "| 类别 | 总计 | 正常 | 有问题 | 崩溃 |",
        "|------|------|------|--------|------|",
    ]

    for _, row in cat_stats.iterrows():
        report_lines.append(
            f"| {row['category']} | {row['total']} | {row['ok']} | {row['issues']} | {row['crash']} |"
        )

    report_lines.extend([
        "",
        "## 4. 问题列表",
        "",
        f"- **P0 (崩溃/异常)**: {len(p0_issues)} 个",
        f"- **P1 (数值/类型错误)**: {len(p1_issues)} 个",
        f"- **P2 (边界条件)**: {len(p2_issues)} 个",
        "",
    ])

    if sorted_issues:
        report_lines.extend([
            "| 优先级 | 类型 | 因子 | 类别 | 日期 | 说明 |",
            "|--------|------|------|------|------|------|",
        ])
        for issue in sorted_issues:
            msg = issue["message"].replace("|", "\\|")[:80]
            date_str = issue.get("date", "-")
            report_lines.append(
                f"| {issue['severity']} | {issue['type']} | {issue['factor']} | "
                f"{issue.get('category', '-')} | {date_str} | {msg} |"
            )
    else:
        report_lines.append("*未发现任何问题*")

    report_lines.extend([
        "",
        "## 5. 抽样因子详情",
        "",
        "| 因子 | 类别 | 日期 | 状态 | 行数 | NaN数 | NaN比例 | 类型 |",
        "|------|------|------|-------|------|-------|--------|------|",
    ])

    for _, row in df_results.iterrows():
        nan_pct = f"{row['nan_ratio']:.1%}"
        report_lines.append(
            f"| {row['factor']} | {row['category']} | {row['date']} | "
            f"{row['status']} | {row['n_rows']} | {row['n_nan']} | "
            f"{nan_pct} | {row['result_type']} |"
        )

    report_lines.extend([
        "",
        "## 6. 覆盖率分析",
        "",
        f"- 覆盖类别数: {df_results['category'].nunique()} / {len(categories)}",
        f"- 抽样因子数: {df_results['factor'].nunique()} / {len(filtered_factors)} ({df_results['factor'].nunique()/len(filtered_factors)*100:.1f}%)",
        "",
        "## 7. 发现的 P0/P1 问题详情",
        "",
    ])

    p0p1_issues = [i for i in sorted_issues if i["severity"] in ("P0", "P1")]
    if p0p1_issues:
        for issue in p0p1_issues:
            report_lines.append(f"### {issue['severity']}: {issue['factor']} — {issue['type']}")
            report_lines.append("")
            report_lines.append(f"- **类别**: {issue.get('category', '-')}")
            if issue.get("date"):
                report_lines.append(f"- **日期**: {issue['date']}")
            report_lines.append(f"- **说明**: {issue['message']}")
            if issue.get("traceback"):
                tb_lines = issue["traceback"].strip().split("\n")
                # 只保留最后 5 行
                report_lines.append("```")
                for line in tb_lines[-5:]:
                    report_lines.append(line)
                report_lines.append("```")
            report_lines.append("")
    else:
        report_lines.append("*无 P0/P1 问题*")

    report_content = "\n".join(report_lines)

    try:
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_content)
        logger.info("\n报告已保存: %s", report_path)
    except Exception as e:
        logger.error("保存报告失败: %s", e)
        # 打印到 stdout
        print("\n" + report_content)

    return report_path

if __name__ == "__main__":
    main()