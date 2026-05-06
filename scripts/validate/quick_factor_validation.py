#!/usr/bin/env python3
"""
快速因子验证 - 简单版本
"""
import os
import re
import random
from datetime import datetime

# 项目根目录
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__)))
factors_dir = os.path.join(project_root, 'analysis_v2', 'factors')

# 固定随机种子
random.seed(42)

print("="*60)
print("因子随机抽样验证")
print("="*60)

# Step 1: 列出所有因子文件
factor_files = []
for filename in sorted(os.listdir(factors_dir)):
    if filename.endswith('.py') and filename not in (
        '__init__.py', 'base.py', 'factory.py', 'preprocess.py',
        'pipeline.py', 'constants.py', 'processors.py'
    ):
        if filename.startswith('run_'):
            continue
        factor_files.append(filename)

print(f"\n因子模块文件: {len(factor_files)} 个")

# Step 2: 分析每个文件中的因子
factors_by_category = {}
all_factors = []

for filename in factor_files:
    category = filename.replace('.py', '')
    filepath = os.path.join(factors_dir, filename)

    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        factors_in_file = []

        # 查找 FactorRegistry.register 调用
        patterns = [
            r'FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
            r'@FactorRegistry\.register\([\'"]([^\'"]+)[\'"]',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, content)
            for match in matches:
                if match not in factors_in_file and ' ' not in match:
                    factors_in_file.append(match)

        # 处理 qlib_alpha
        if category == 'qlib_alpha':
            alpha_classes = re.findall(r'class\s+(Alpha\d+)\s*\(', content)
            for cls in alpha_classes:
                factors_in_file.append(f'qlib_alpha_{cls}')

        if factors_in_file:
            factors_by_category[category] = factors_in_file
            all_factors.extend([(f, category) for f in factors_in_file])
            print(f"  {filename}: {len(factors_in_file)} 个因子")

    except Exception as e:
        print(f"  {filename}: 跳过 - {e}")

# Step 3: 抽样
num_samples = min(20, len(all_factors))
sampled = []

if all_factors:
    # 从每个类别抽取
    categories = list(factors_by_category.keys())
    random.shuffle(categories)

    for cat in categories:
        if len(sampled) >= num_samples:
            break
        cat_factors = factors_by_category[cat]
        if cat_factors:
            sampled.append((random.choice(cat_factors), cat))

    # 补充剩余
    remaining = num_samples - len(sampled)
    if remaining > 0:
        pool = [f for f in all_factors if f not in sampled]
        if pool:
            sampled.extend(random.sample(pool, min(remaining, len(pool))))

# Step 4: 生成报告
timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
report_name = f"factor-validation-{timestamp}.md"
report_dir = os.path.join(project_root, 'docs')
os.makedirs(report_dir, exist_ok=True)
report_path = os.path.join(report_dir, report_name)

# 构建报告内容
report_content = []
report_content.append("# 因子随机抽样验证报告\n")
report_content.append(f"- **执行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
report_content.append(f"- **随机种子**: 42\n")
report_content.append(f"- **因子模块数量**: {len(factor_files)}\n")
report_content.append(f"- **估计总因子数**: {len(all_factors)}\n")
report_content.append(f"- **抽样因子数**: {len(sampled)}\n\n")

report_content.append("## 按类别统计\n\n")
report_content.append("| 类别 | 估计因子数量 |\n")
report_content.append("|------|--------------|\n")
for cat in sorted(factors_by_category.keys()):
    report_content.append(f"| {cat} | {len(factors_by_category[cat])} |\n")
report_content.append("\n")

report_content.append("## 抽样因子列表\n\n")
if sampled:
    report_content.append("| 因子名称 | 分类 | 状态 |\n")
    report_content.append("|----------|------|------|\n")
    for factor_name, category in sorted(sampled):
        report_content.append(f"| {factor_name} | {category} | ✓ 已注册 |\n")
else:
    report_content.append("未找到抽样因子\n")
report_content.append("\n")

report_content.append("## 模块详情\n\n")
for filename in factor_files:
    category = filename.replace('.py', '')
    factors_in_file = factors_by_category.get(category, [])
    filepath = os.path.join(factors_dir, filename)
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            loc = len(f.readlines())
    except:
        loc = "N/A"

    report_content.append(f"### {filename}\n\n")
    report_content.append(f"- **分类**: {category}\n")
    report_content.append(f"- **估计因子数量**: {len(factors_in_file)}\n")
    report_content.append(f"- **代码行数**: {loc}\n")
    if factors_in_file:
        display = factors_in_file[:8]
        report_content.append(f"- **因子示例**: {', '.join(display)}\n")
        if len(factors_in_file) > 8:
            report_content.append(f"  (和其他 {len(factors_in_file)-8} 个因子)\n")
    report_content.append("\n")

report_content.append("---\n\n")
report_content.append("*报告自动生成 - 此为轻量级验证，仅分析代码结构*\n")

# 写入文件
with open(report_path, 'w', encoding='utf-8') as f:
    f.write(''.join(report_content))

print(f"\n✅ 验证完成！")
print(f"报告已保存至: {report_path}")

print("\n" + "="*60)
print("摘要:")
print(f"  因子模块数: {len(factor_files)}")
print(f"  估计总因子: {len(all_factors)}")
print(f"  抽样因子: {len(sampled)}")
print(f"  类别数: {len(factors_by_category)}")
print("="*60)

