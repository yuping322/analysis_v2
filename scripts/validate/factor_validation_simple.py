
#!/usr/bin/env python3
"""
简化版因子验证脚本 - 只测试因子注册情况，不依赖数据源
"""

import os
import sys
import random
import logging
from datetime import datetime

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 问题优先级定义
PRIORITY_P0 = "P0"  # 崩溃/异常
PRIORITY_P1 = "P1"  # 数值错误或类型错误
PRIORITY_P2 = "P2"  # 边界条件问题

def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始因子验证（简化版 - 仅检查注册）")
    logger.info("=" * 60)

    issues = []
    results = []

    try:
        # 导入因子模块
        logger.info("正在导入因子模块...")
        from analysis_v2.factors import FactorRegistry, FactorBase
        logger.info("因子模块导入成功")
    except Exception as e:
        logger.error("因子模块导入失败: %s", e, exc_info=True)
        issues.append({
            "priority": PRIORITY_P0,
            "factor": "模块导入",
            "category": "system",
            "description": "模块导入失败: %s" % e
        })
        # 生成失败报告
        generate_failure_report(issues)
        return 1

    try:
        # 获取所有因子
        logger.info("正在获取已注册因子...")
        categories = FactorRegistry.list_categories()
        factor_dict = {}
        for cat in categories:
            factors = FactorRegistry.list_factors(category=cat)
            if factors:
                factor_dict[cat] = factors

        if not factor_dict:
            logger.warning("没有发现已注册的因子")
            issues.append({
                "priority": PRIORITY_P2,
                "factor": "注册表",
                "category": "system",
                "description": "没有发现已注册的因子"
            })
        else:
            total_factors = sum(len(f) for f in factor_dict.values())
            logger.info("发现 %d 个因子，分布在 %d 个类别中", total_factors, len(factor_dict))
            for cat, factors in factor_dict.items():
                logger.info("  - %s: %d 个", cat, len(factors))
                for factor_name in factors:
                    try:
                        factor = FactorRegistry.get(factor_name)
                        results.append({
                            "factor": factor_name,
                            "category": cat,
                            "success": True,
                            "has_name": bool(getattr(factor, 'name', None)),
                            "has_category": bool(getattr(factor, 'category', None)),
                            "has_compute": hasattr(factor, 'compute')
                        })
                    except Exception as e:
                        issues.append({
                            "priority": PRIORITY_P1,
                            "factor": factor_name,
                            "category": cat,
                            "description": "获取因子失败: %s" % e
                        })
                        results.append({
                            "factor": factor_name,
                            "category": cat,
                            "success": False,
                            "error": str(e)
                        })

    except Exception as e:
        logger.error("获取因子列表失败: %s", e, exc_info=True)
        issues.append({
            "priority": PRIORITY_P0,
            "factor": "注册表",
            "category": "system",
            "description": "获取因子列表失败: %s" % e
        })

    # 生成报告
    logger.info("正在生成报告...")
    report_path = generate_report(factor_dict, results, issues)

    logger.info("=" * 60)
    logger.info("验证完成")
    logger.info("  - 检查因子: %d", len(results))
    logger.info("  - 发现问题: %d", len(issues))
    logger.info("  - 报告: %s", report_path)
    logger.info("=" * 60)

    # 返回退出码
    p0_issues = [i for i in issues if i['priority'] == PRIORITY_P0]
    return 1 if p0_issues else 0


def generate_report(factor_dict, results, issues):
    """生成验证报告"""
    if not os.path.exists("docs"):
        os.makedirs("docs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = "factor_validation_%s.md" % timestamp
    filepath = os.path.join("docs", filename)

    # 统计
    p0_issues = [i for i in issues if i['priority'] == PRIORITY_P0]
    p1_issues = [i for i in issues if i['priority'] == PRIORITY_P1]
    p2_issues = [i for i in issues if i['priority'] == PRIORITY_P2]
    success_count = sum(1 for r in results if r['success'])

    # 构建 Markdown
    md_content = "# 因子验证报告\n\n"
    md_content += "生成时间: %s\n" % datetime.now().isoformat()
    md_content += "版本: 简化版（仅检查注册）\n\n"

    md_content += "## 执行摘要\n\n"
    md_content += "| 指标 | 数值 |\n"
    md_content += "|------|------|\n"
    md_content += "| 总因子数 | %d |\n" % len(results)
    md_content += "| 成功检查 | %d |\n" % success_count
    md_content += "| 发现问题 | %d |\n\n" % len(issues)

    md_content += "## 因子分布\n\n"

    if factor_dict:
        md_content += "| 类别 | 因子数量 |\n"
        md_content += "|------|----------|\n"
        for cat in sorted(factor_dict.keys()):
            factors = factor_dict[cat]
            md_content += "| %s | %d |\n" % (cat, len(factors))

    md_content += "\n## 发现的问题\n\n"

    md_content += "### P0 - 崩溃/异常 (%d)\n\n" % len(p0_issues)
    if p0_issues:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in p0_issues:
            md_content += "| %s | %s | %s |\n" % (issue['factor'], issue['category'], issue['description'])
    else:
        md_content += "无 P0 问题\n"

    md_content += "\n### P1 - 数值错误或类型错误 (%d)\n\n" % len(p1_issues)
    if p1_issues:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in p1_issues:
            md_content += "| %s | %s | %s |\n" % (issue['factor'], issue['category'], issue['description'])
    else:
        md_content += "无 P1 问题\n"

    md_content += "\n### P2 - 边界条件问题 (%d)\n\n" % len(p2_issues)
    if p2_issues:
        md_content += "| 因子 | 类别 | 描述 |\n"
        md_content += "|------|------|------|\n"
        for issue in p2_issues:
            md_content += "| %s | %s | %s |\n" % (issue['factor'], issue['category'], issue['description'])
    else:
        md_content += "无 P2 问题\n"

    md_content += "\n## 所有已注册因子\n\n"

    if factor_dict:
        for cat in sorted(factor_dict.keys()):
            factors = factor_dict[cat]
            md_content += "### %s\n\n" % cat
            md_content += "- " + "\n- ".join(sorted(factors)) + "\n\n"

    # 写入文件
    with open(filepath, 'w') as f:
        f.write(md_content.encode('utf-8'))

    logger.info("报告已保存到: %s", filepath)
    return filepath


def generate_failure_report(issues):
    """生成失败报告"""
    if not os.path.exists("docs"):
        os.makedirs("docs")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = "factor_validation_failed_%s.md" % timestamp
    filepath = os.path.join("docs", filename)

    md_content = "# 因子验证报告 - 失败\n\n"
    md_content += "生成时间: %s\n\n" % datetime.now().isoformat()
    md_content += "## 问题\n\n"

    for issue in issues:
        md_content += "- **%s**: %s\n" % (issue['priority'], issue['description'])

    with open(filepath, 'w') as f:
        f.write(md_content.encode('utf-8'))

    logger.info("失败报告已保存到: %s", filepath)


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

