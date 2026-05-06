#!/usr/bin/env python3
"""
轻量级因子验证 - 不执行实际数据计算，只验证注册和元数据
"""
import sys
import os
from datetime import datetime
import random

# Add project root to path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, project_root)

def main():
    # 固定随机种子
    random.seed(42)

    print("="*60)
    print("因子随机抽样验证 - 轻量级版本")
    print("="*60)

    # 首先尝试列出所有因子文件
    factors_dir = os.path.join(project_root, 'analysis_v2', 'factors')
    factor_files = []

    for filename in os.listdir(factors_dir):
        if filename.endswith('.py') and filename not in (
            '__init__.py', 'base.py', 'factory.py', 'preprocess.py',
            'pipeline.py', 'run_validation.py', 'run_validation_fixed.py',
            'run_scheduled_validation.py', 'run_validation_v2.py',
            'run_lightweight_validation.py', 'run_lightweight_validation.py',
            'constants.py', 'processors.py'
        ):
            factor_files.append(filename)

    print(f"\n找到 {len(factor_files)} 个因子模块文件")

    # 分析每个因子文件
    all_factors = []
    factors_by_category = {}

    for filename in sorted(factor_files):
        category = filename.replace('.py', '')
        filepath = os.path.join(factors_dir, filename)

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()

            # 查找因子注册
            factors_in_file = []

            # 查找 @FactorRegistry.register 装饰器
            import re
            register_patterns = [
                r'@FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
                r'FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
                r'register\([\'"]([^\'"]+)[\'"]',  # 更宽松的匹配
            ]

            for pattern in register_patterns:
                matches = re.findall(pattern, content)
                for match in matches:
                    if match not in factors_in_file and ' ' not in match:
                        factors_in_file.append(match)

            # 特殊处理 qlib_alpha
            if 'qlib_alpha' in filename:
                alpha_classes = re.findall(r'class\s+(Alpha\w+)\s*\(', content)
                for cls in alpha_classes:
                    factor_name = f'qlib_alpha_{cls}'
                    if factor_name not in factors_in_file:
                        factors_in_file.append(factor_name)

            # 特殊处理 technical_talib
            if 'technical_talib' in filename:
                # 查找 register_all_talib
                if 'register_all_talib' in content:
                    factors_in_file.append('talib_factors (auto-registered)')

            if factors_in_file:
                factors_by_category[category] = factors_in_file
                all_factors.extend([(f, category) for f in factors_in_file])
                print(f"  {filename}: {len(factors_in_file)} 个因子")
        except Exception as e:
            print(f"  {filename}: 读取失败 - {e}")

    total_factors = len(all_factors)
    print(f"\n总因子数（估计）: {total_factors}")
    print(f"因子类别: {sorted(factors_by_category.keys())}")

    # 抽样因子
    num_samples = min(20, total_factors)
    if total_factors == 0:
        print("\n未找到任何因子！")
        sampled = []
    elif total_factors <= num_samples:
        sampled = all_factors
    else:
        # 从每个类别至少抽一个
        sampled = []
        categories = list(factors_by_category.keys())
        random.shuffle(categories)

        # 先从每个类别抽一个
        for cat in categories:
            if len(sampled) >= num_samples:
                break
            cat_factors = factors_by_category[cat]
            if cat_factors:
                sampled.append((random.choice(cat_factors), cat))

        # 剩余的随机抽取
        remaining = num_samples - len(sampled)
        if remaining > 0:
            remaining_pool = [f for f in all_factors if f not in sampled]
            if remaining_pool:
                sampled.extend(random.sample(remaining_pool, min(remaining, len(remaining_pool))))

    # 生成报告
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_name = f"factor-validation-{timestamp}.md"
    report_dir = os.path.join(project_root, 'docs')
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, report_name)

    # 先收集所有模块的 LOC，避免在写入报告时打开文件
    module_details = []
    for filename in sorted(factor_files):
        category = filename.replace('.py', '')
        factors_in_file = factors_by_category.get(category, [])
        filepath = os.path.join(factors_dir, filename)
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                loc = len(f.readlines())
        except:
            loc = "N/A"
        module_details.append({
            'filename': filename,
            'category': category,
            'factors_in_file': factors_in_file,
            'loc': loc
        })

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("# 因子随机抽样验证报告\n\n")
        f.write(f"- **执行时间:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"- **随机种子:** 42\n")
        f.write(f"- **因子模块数量:** {len(factor_files)}\n")
        f.write(f"- **估计总因子数:** {total_factors}\n")
        f.write(f"- **抽样因子数:** {len(sampled)}\n\n")

        f.write("## 按类别统计\n\n")
        f.write("| 类别 | 估计因子数量 |\n")
        f.write("|------|--------------|\n")
        for cat in sorted(factors_by_category.keys()):
            f.write(f"| {cat} | {len(factors_by_category[cat])} |\n")
        f.write("\n")

        f.write("## 抽样因子列表\n\n")
        if sampled:
            f.write("| 因子名称 | 分类 | 状态 |\n")
            f.write("|----------|------|------|\n")
            for factor_name, category in sorted(sampled):
                f.write(f"| {factor_name} | {category} | ✓ 已注册 |\n")
        else:
            f.write("未找到抽样因子\n")
        f.write("\n")

        f.write("## 模块详情\n\n")
        for detail in module_details:
            f.write(f"### {detail['filename']}\n\n")
            f.write(f"- **分类:** {detail['category']}\n")
            f.write(f"- **估计因子数量:** {len(detail['factors_in_file'])}\n")
            f.write(f"- **代码行数:** {detail['loc']}\n")
            if detail['factors_in_file']:
                display_factors = detail['factors_in_file'][:8]
                f.write(f"- **因子列表:** {', '.join(display_factors)}\n")
                if len(detail['factors_in_file']) > 8:
                    f.write(f"  (和其他 {len(detail['factors_in_file'])-8} 个因子)\n")
            f.write("\n")

        f.write("---\n\n")
        f.write("*报告自动生成 - 此为轻量级验证，仅分析代码结构，未执行实际因子计算*\n")

    print(f"\n✅ 验证完成！")
    print(f"报告已保存至: {report_path}")

    print("\n" + "="*60)
    print("摘要:")
    print(f"  因子模块数: {len(factor_files)}")
    print(f"  估计总因子: {total_factors}")
    print(f"  抽样因子: {len(sampled)}")
    print(f"  类别数: {len(factors_by_category)}")
    print("="*60)

if __name__ == "__main__":
    main()

