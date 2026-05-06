
#!/usr/bin/env python3
"""
因子分析脚本 - 直接扫描源代码文件，不依赖导入
"""

import os
import re
import logging
from datetime import datetime
from glob import glob

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def find_factor_files(base_dir):
    """查找所有因子相关文件"""
    pattern = os.path.join(base_dir, "analysis_v2", "factors", "*.py")
    files = glob(pattern)
    # 排除 __init__.py 和其他非因子文件
    excluded = ["__init__.py", "base.py", "factory.py", "pipeline.py", "preprocess.py", "api.py"]
    factor_files = [f for f in files if os.path.basename(f) not in excluded]
    return sorted(factor_files)

def analyze_factor_file(filepath):
    """分析单个因子文件"""
    factors = []
    issues = []

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        filename = os.path.basename(filepath)
        category = filename.replace('.py', '')

        # 查找 @FactorRegistry.register 装饰器
        register_pattern = r'@FactorRegistry\.register\s*\(\s*[\'"]([^\'"]+)[\'"]'
        matches = re.finditer(register_pattern, content)
        for match in matches:
            factor_name = match.group(1)
            factors.append({
                "name": factor_name,
                "category": category,
                "source_file": filename
            })

        # 查找 register_expression 调用
        expr_pattern = r'FactorRegistry\.register_expression\s*\(\s*[\'"]([^\'"]+)[\'"]'
        expr_matches = re.finditer(expr_pattern, content)
        for match in expr_matches:
            factor_name = match.group(1)
            factors.append({
                "name": factor_name,
                "category": category,
                "source_file": filename,
                "type": "expression"
            })

        # 查找 register_all_talib 等批量注册
        if 'register_all_talib' in content:
            factors.append({
                "name": "[talib_factors]",
                "category": category,
                "source_file": filename,
                "note": "批量注册的 TA-Lib 因子"
            })

    except Exception as e:
        issues.append({
            "file": filename,
            "error": str(e)
        })

    return factors, issues

def main():
    """主函数"""
    base_dir = os.path.dirname(os.path.abspath(__file__))

    logger.info("=" * 60)
    logger.info("开始因子分析")
    logger.info("=" * 60)

    # 查找因子文件
    factor_files = find_factor_files(base_dir)
    logger.info("发现 %d 个因子文件", len(factor_files))

    all_factors = []
    all_issues = []

    # 分析每个文件
    for filepath in factor_files:
        filename = os.path.basename(filepath)
        logger.info("分析: %s", filename)
        factors, issues = analyze_factor_file(filepath)
        all_factors.extend(factors)
        all_issues.extend(issues)

    # 按类别分组
    factor_dict = {}
    for factor in all_factors:
        cat = factor['category']
        if cat not in factor_dict:
            factor_dict[cat] = []
        factor_dict[cat].append(factor)

    # 生成报告
    report_path = generate_report(base_dir, factor_dict, all_factors, all_issues, factor_files)

    logger.info("=" * 60)
    logger.info("分析完成")
    logger.info("  - 发现因子: ~%d", len(all_factors))
    logger.info("  - 因子文件: %d", len(factor_files))
    logger.info("  - 报告: %s", report_path)
    logger.info("=" * 60)

    return 0

def generate_report(base_dir, factor_dict, all_factors, all_issues, factor_files):
    """生成报告"""
    docs_dir = os.path.join(base_dir, "docs")
    if not os.path.exists(docs_dir):
        os.makedirs(docs_dir)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = "factor_validation_%s.md" % timestamp
    filepath = os.path.join(docs_dir, filename)

    md_content = "# 因子验证报告\n\n"
    md_content += "生成时间: %s\n" % datetime.now().isoformat()
    md_content += "版本: 源代码扫描版\n\n"

    md_content += "## 执行摘要\n\n"
    md_content += "| 指标 | 数值 |\n"
    md_content += "|------|------|\n"
    md_content += "| 因子文件数 | %d |\n" % len(factor_files)
    md_content += "| 发现因子(约) | %d |\n" % len(all_factors)
    md_content += "| 类别数 | %d |\n\n" % len(factor_dict)

    md_content += "## 因子文件列表\n\n"
    for filepath in factor_files:
        md_content += "- %s\n" % os.path.basename(filepath)

    md_content += "\n## 因子分布\n\n"
    md_content += "| 类别 | 因子数量 |\n"
    md_content += "|------|----------|\n"
    for cat in sorted(factor_dict.keys()):
        factors = factor_dict[cat]
        md_content += "| %s | %d |\n" % (cat, len(factors))

    md_content += "\n## 因子详情\n\n"
    for cat in sorted(factor_dict.keys()):
        factors = factor_dict[cat]
        md_content += "### %s\n\n" % cat
        for factor in factors:
            line = "- %s" % factor['name']
            if 'note' in factor:
                line += " (%s)" % factor['note']
            md_content += line + "\n"
        md_content += "\n"

    if all_issues:
        md_content += "## 发现的问题\n\n"
        for issue in all_issues:
            md_content += "- **%s**: %s\n" % (issue['file'], issue['error'])

    with open(filepath, 'w') as f:
        f.write(md_content)

    logger.info("报告已保存到: %s", filepath)
    return filepath

if __name__ == "__main__":
    exit_code = main()

