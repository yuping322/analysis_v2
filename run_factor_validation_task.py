DEPRECATION WARNING
This script has been migrated to the CLI.
Use instead: analysis-v2 factor validate/analysis-v2 factor compute
Original script content preserved at: scripts/validate/ or scripts/factor/

#!/usr/bin/env python3
"""
因子随机抽样验证 - 定时任务执行脚本
"""
import sys
import os
from datetime import datetime
import random
import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, project_root)

from analysis_v2.factors import FactorRegistry

def main():
    # 固定随机种子以确保可复现
    random.seed(42)
    np.random.seed(42)

    # 获取所有注册的因子
    all_factors = FactorRegistry.list_factors()
    all_categories = FactorRegistry.list_categories()
    print(f"总注册因子数: {len(all_factors)}")
    print(f"因子类别: {all_categories}")

    # 按类别分组因子
    factors_by_category = {}
    for cat in all_categories:
        factors_by_category[cat] = FactorRegistry.list_factors(category=cat)
        print(f"  {cat}: {len(factors_by_category[cat])} 个因子")

    # 从不同类别随机抽样 20 个因子
    num_samples = min(20, len(all_factors))
    sampled_factors = []

    # 确保从每个类别至少抽一些（如果类别足够）
    categories_list = list(all_categories)
    random.shuffle(categories_list)

    remaining = num_samples
    for cat in categories_list:
        if remaining <= 0:
            break
        cat_factors = factors_by_category[cat]
        if not cat_factors:
            continue
        sample_count = min(max(1, num_samples // len(categories_list)), len(cat_factors), remaining)
        sampled_factors.extend(random.sample(cat_factors, sample_count))
        remaining -= sample_count

    # 如果还没凑够，从所有因子中随机补充
    if remaining > 0:
        remaining_factors = [f for f in all_factors if f not in sampled_factors]
        if remaining_factors:
            sampled_factors.extend(random.sample(remaining_factors, min(remaining, len(remaining_factors))))

    # 去重并确保数量
    sampled_factors = list(dict.fromkeys(sampled_factors))[:num_samples]
    print(f"\n抽样因子 ({len(sampled_factors)} 个):")
    for factor in sampled_factors:
        factor_obj = FactorRegistry.get(factor)
        print(f"  - {factor} (类别: {factor_obj.category})")

    # 测试日期 - 选 3 个历史交易日
    test_dates = ["2020-01-02", "2020-06-01", "2021-01-04"]
    test_symbol = "000001.XSHE"

    print(f"\n测试标的: {test_symbol}")
    print(f"测试日期范围: {test_dates[0]} ~ {test_dates[-1]}")

    results = []
    issues = []

    for factor_name in sampled_factors:
        print(f"\n测试因子: {factor_name}")
        try:
            factor = FactorRegistry.get(factor_name)

            # 执行 compute() - 使用结束日期测试
            result = factor.compute(test_symbol, end_date=test_dates[-1])

            # 验证
            valid = True
            issues_found = []

            # 检查返回类型
            if not isinstance(result, (pd.Series, pd.DataFrame)):
                valid = False
                issues_found.append(f"返回类型无效: {type(result)}")
                issues.append({"priority": "P1", "factor": factor_name, "issue": f"无效返回类型 {type(result)}"})

            # 检查结果是否为空
            if isinstance(result, pd.DataFrame) and result.empty:
                valid = False
                issues_found.append("结果为空 DataFrame")
                issues.append({"priority": "P1", "factor": factor_name, "issue": "空结果"})
            if isinstance(result, pd.Series) and result.empty:
                valid = False
                issues_found.append("结果为空 Series")
                issues.append({"priority": "P1", "factor": factor_name, "issue": "空结果"})

            # 检查 NaN 比例（如果不为空）
            if valid:
                if isinstance(result, pd.DataFrame):
                    nan_ratio = result.isna().mean().mean()
                else:
                    nan_ratio = result.isna().mean()

                # 财务因子可能有更高的 NaN，暂时统一检查
                if nan_ratio > 0.5:
                    issues_found.append(f"高 NaN 比例: {nan_ratio:.2%}")
                    issues.append({"priority": "P2", "factor": factor_name, "issue": f"高 NaN 比例 {nan_ratio:.2%}"})

                # 检查索引是否为日期类型
                if isinstance(result, pd.DataFrame):
                    if not isinstance(result.index, pd.DatetimeIndex):
                        issues_found.append("索引不是日期类型")
                        issues.append({"priority": "P2", "factor": factor_name, "issue": "索引不是日期类型"})
                else:
                    if not isinstance(result.index, pd.DatetimeIndex):
                        issues_found.append("索引不是日期类型")
                        issues.append({"priority": "P2", "factor": factor_name, "issue": "索引不是日期类型"})

                # 检查值范围合理性（针对一些已知因子）
                if valid and not issues_found:
                    # 检查是否有 inf 值
                    if isinstance(result, pd.DataFrame):
                        has_inf = result.isin([np.inf, -np.inf]).any().any()
                    else:
                        has_inf = result.isin([np.inf, -np.inf]).any()

                    if has_inf:
                        issues_found.append("包含 inf 值")
                        issues.append({"priority": "P1", "factor": factor_name, "issue": "包含 inf 值"})

            results.append({
                "factor": factor_name,
                "category": factor.category,
                "status": "PASS" if valid and not issues_found else "FAIL",
                "issues": "; ".join(issues_found) if issues_found else "无",
                "nan_ratio": nan_ratio if valid else None
            })

            if valid and not issues_found:
                print(f"  ✓ 通过")
            else:
                print(f"  ✗ 失败: {'; '.join(issues_found)}")

        except Exception as e:
            logger.exception(f"因子 {factor_name} 执行异常")
            results.append({
                "factor": factor_name,
                "category": getattr(FactorRegistry.get(factor_name), 'category', 'unknown') if factor_name in all_factors else 'unknown',
                "status": "FAIL",
                "issues": f"异常: {str(e)}",
                "nan_ratio": None
            })
            issues.append({"priority": "P0", "factor": factor_name, "issue": f"异常: {str(e)}"})
            print(f"  ✗ 异常: {str(e)}")

    # 生成报告
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_name = f"factor-validation-{timestamp}.md"
    report_dir = os.path.join(project_root, 'docs')
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, report_name)

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- **执行时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **随机种子:** 42\n")
        f.write(f"- **抽样因子数:** {len(sampled_factors)}\n")
        f.write(f"- **总注册因子数:** {len(all_factors)}\n")
        f.write(f"- **测试标的:** {test_symbol}\n")
        f.write(f"- **测试结束日期:** {test_dates[-1]}\n\n")

        f.write("## 按类别统计\n\n")
        f.write("| 类别 | 因子数量 |\n")
        f.write("|------|----------|\n")
        for cat in sorted(all_categories):
            f.write(f"| {cat} | {len(factors_by_category[cat])} |\n")
        f.write("\n")

        f.write("## 验证结果\n\n")
        df_results = pd.DataFrame(results)
        # 重新排列列顺序
        columns = ["factor", "category", "status", "issues"]
        if "nan_ratio" in df_results.columns:
            columns.append("nan_ratio")
        df_results = df_results[columns]
        f.write(df_results.to_markdown(index=False))
        f.write("\n\n")

        f.write("## 发现的问题\n\n")
        if issues:
            df_issues = pd.DataFrame(issues)
            # 按优先级排序：P0 > P1 > P2
            priority_order = {"P0": 0, "P1": 1, "P2": 2}
            df_issues["priority_order"] = df_issues["priority"].map(priority_order)
            df_issues = df_issues.sort_values("priority_order").drop("priority_order", axis=1)
            f.write(df_issues.to_markdown(index=False))
            f.write("\n\n")

            # 统计优先级分布
            priority_counts = df_issues["priority"].value_counts().sort_index()
            f.write("### 问题优先级分布\n\n")
            for priority, count in priority_counts.items():
                f.write(f"- **{priority}**: {count} 个问题\n")
        else:
            f.write("✅ 未发现问题！\n\n")

        f.write("---\n\n")
        f.write("*报告自动生成*\n")

    print(f"\n✅ 验证完成！")
    print(f"报告已保存至: {report_path}")

    # 打印摘要
    pass_count = sum(1 for r in results if r["status"] == "PASS")
    print(f"\n摘要:")
    print(f"  通过: {pass_count}/{len(results)}")
    print(f"  失败: {len(results) - pass_count}/{len(results)}")
    if issues:
        print(f"  问题:")
        for priority in ["P0", "P1", "P2"]:
            count = sum(1 for i in issues if i["priority"] == priority)
            if count > 0:
                print(f"    {priority}: {count}")

if __name__ == "__main__":
    main()

