#!/usr/bin/env python3
"""生成验证报告 - 简化版"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import sys
import random
from datetime import datetime, timedelta
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

print("正在获取因子列表...")
from analysis_v2.factors import FactorRegistry

all_factors = []
skipped = 0
for name in FactorRegistry.list_factors():
    factor = FactorRegistry.get(name)
    if factor:
        all_factors.append({
            "name": name,
            "category": factor.category,
            "description": factor.description
        })
    else:
        skipped += 1

print(f"发现 {len(all_factors)} 个已注册因子", end="")
if skipped:
    print(f" ({skipped} 个因子无法获取，已跳过)")
else:
    print()

# 抽样（按类别比例）
random.seed(42)
sample_size = min(20, len(all_factors))
categories = {}
for f in all_factors:
    cat = f["category"] or "other"
    if cat not in categories:
        categories[cat] = []
    categories[cat].append(f)

sampled = set()
total = len(all_factors)
for cat, cat_factors in sorted(categories.items()):
    n = max(1, round(len(cat_factors) / total * sample_size))
    selected = random.sample(cat_factors, min(n, len(cat_factors)))
    sampled.update(f["name"] for f in selected)

if len(sampled) < sample_size:
    remaining = [f for f in all_factors if f["name"] not in sampled]
    additional = random.sample(remaining, min(sample_size - len(sampled), len(remaining)))
    sampled.update(f["name"] for f in additional)

sample_factors = [f for f in all_factors if f["name"] in sampled][:sample_size]

print(f"\n抽样 {len(sample_factors)} 个因子")
for f in sample_factors:
    print(f"  - {f['name']} ({f['category']})")

# 生成报告
report_lines = []
report_lines.append("# 因子随机抽样验证报告")
report_lines.append("")
report_lines.append(f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
report_lines.append("**状态**: 抽样统计完成（详细计算验证需访问数据源）")
report_lines.append("")
report_lines.append("## 摘要")
report_lines.append("")
report_lines.append(f"- 总因子数: {len(all_factors)}")
report_lines.append(f"- 抽样因子数: {len(sample_factors)}")
report_lines.append("")
report_lines.append("## 因子类别分布")
report_lines.append("")
categories = {}
for f in all_factors:
    cat = f["category"] or "other"
    categories[cat] = categories.get(cat, 0) + 1
for cat, count in sorted(categories.items()):
    report_lines.append(f"- {cat}: {count} 个")
report_lines.append("")
report_lines.append("## 抽样因子列表")
report_lines.append("")
report_lines.append("| 因子名称 | 类别 | 描述 |")
report_lines.append("|---------|------|------|")
for f in sample_factors:
    report_lines.append(f"| {f['name']} | {f['category']} | {f['description']} |")
report_lines.append("")

# 保存报告
report_dir = project_root / "docs"
report_dir.mkdir(exist_ok=True)
report_file = report_dir / f"factor-validation-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"

with open(report_file, "w", encoding="utf-8") as f:
    f.write("\n".join(report_lines))

print(f"\n报告已保存到: {report_file}")

print("\n" + "=" * 80)
print("报告内容:")
print("=" * 80)
print("\n".join(report_lines))
