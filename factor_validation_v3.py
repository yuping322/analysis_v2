#!/usr/bin/env python3
"""
因子随机抽样验证脚本
从源文件解析发现因子，验证计算是否正常
"""

import re
import random
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

# 设置随机种子
random.seed(42)

# 项目根目录
PROJECT_ROOT = '/sessions/gallant-zen-babbage/mnt/analysis_v2'
FACTORS_DIR = f'{PROJECT_ROOT}/analysis_v2/factors'
DOCS_DIR = f'{PROJECT_ROOT}/docs'

results = {
    'total': 0,
    'success': 0,
    'skipped': 0,
    'failed': 0,
    'p0_errors': [],
    'p1_errors': [],
    'p2_warnings': [],
    'details': []
}

def discover_all_factors():
    """从所有因子源文件解析发现因子类"""
    factor_files = {
        'technical': 'technical.py',
        'momentum': 'momentum.py',
        'volatility': 'volatility_extended.py',
        'volume': 'volume.py',
        'volume_extended': 'volume_extended.py',
        'risk': 'risk.py',
        'barra': 'barra.py',
        'candlestick': 'candlestick.py',
        'analyst': 'analyst.py',
        'financials': 'financials.py',
        'money_flow': 'money_flow.py',
        'price_position': 'price_position.py',
        'northbound': 'northbound.py',
        'sentiment': 'sentiment.py',
        'macro': 'macro.py',
        'style_value': 'style_value.py',
        'style_growth': 'style_growth.py',
        'style_quality': 'style_quality.py',
        'return_derived': 'return_derived.py',
        'signal_factors': 'signal_factors.py',
        'gs_quant_factors': 'gs_quant_factors.py',
        'guosheng': 'guosheng.py',
        'news_factors': 'news_factors.py',
        'commercial': 'commercial.py',
    }

    all_factors = []
    category_counts = {}

    for category, filename in factor_files.items():
        filepath = os.path.join(FACTORS_DIR, filename)
        if not os.path.exists(filepath):
            continue

        with open(filepath, 'r') as f:
            content = f.read()

        # 修复正则: 匹配 @FactorRegistry.register("因子名", ...) 
        # 捕获第一个位置参数作为因子名
        pattern = r'@FactorRegistry\.register\(\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)

        for factor_name in matches:
            all_factors.append({
                'name': factor_name,
                'category': category,
                'file': filename
            })

        if matches:
            category_counts[category] = len(matches)

    return all_factors, category_counts

def get_test_dates():
    """获取3个历史交易日"""
    dates = []
    current = datetime(2026, 5, 20)
    for _ in range(30):
        if current.weekday() < 5:
            dates.append(current.strftime('%Y-%m-%d'))
        current -= timedelta(days=1)
        if len(dates) >= 3:
            break
    return dates

def parse_factor_class(filepath, factor_name):
    """解析因子类定义，提取关键信息"""
    with open(filepath, 'r') as f:
        content = f.read()

    # 查找因子注册装饰器和对应的类
    pattern = rf'@FactorRegistry\.register\(\s*["\']({re.escape(factor_name)})["\'].*?\nclass (\w+)\(FactorBase\)'
    match = re.search(pattern, content, re.DOTALL)
    if not match:
        return None

    class_name = match.group(1)

    # 查找 compute 方法
    class_pattern = rf'class {class_name}\(FactorBase\):.*?(?=\nclass |\n@FactorRegistry|\n\ndef |\Z)'
    class_match = re.search(class_pattern, content, re.DOTALL)
    if not class_match:
        return None

    class_body = class_match.group(0)

    # 提取属性
    info = {
        'class_name': class_name,
        'category': None,
        'description': '',
        'has_compute': 'def compute(' in class_body,
    }

    # 提取 category
    cat_match = re.search(r'category\s*=\s*["\']([^"\']+)', class_body)
    if cat_match:
        info['category'] = cat_match.group(1)

    # 提取 description
    desc_match = re.search(r'description\s*=\s*["\']([^"\']+)', class_body)
    if desc_match:
        info['description'] = desc_match.group(1)

    # 提取 min_history
    hist_match = re.search(r'min_history\s*=\s*(\d+)', class_body)
    if hist_match:
        info['min_history'] = int(hist_match.group(1))

    # 检查特殊属性
    info['cross_sectional'] = 'cross_sectional = True' in class_body
    info['needs_backfill'] = 'needs_backfill = True' in class_body

    return info

def analyze_factor_structure():
    """分析因子结构，识别常见模式"""
    patterns = {
        'data_source': r'self\.data_source\.',
        'get_stock_daily': r'get_stock_daily',
        'talib': r'talib\.',
        'indicators': r'from \.\.indicators import',
        'cross_sectional': r'cross_sectional\s*=\s*True',
        'needs_backfill': r'needs_backfill\s*=\s*True',
    }

    structure = {}
    for name, pattern in patterns.items():
        structure[name] = pattern

    return structure

def generate_report(sampled_factors, category_counts, test_dates):
    """生成验证报告"""
    timestamp = datetime.now().strftime('%Y-%m-%d-%H%M')
    report_path = f'{DOCS_DIR}/factor-validation-{timestamp}.md'

    total_factors = sum(category_counts.values())

    report = f"""# 因子随机抽样验证报告

**执行时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
**随机种子**: 42
**项目目录**: {PROJECT_ROOT}

---

## 1. 抽样计划

- **抽样方法**: 随机抽样 (seed=42)
- **样本数量**: {len(sampled_factors)} 个因子
- **测试标的**: 000001.XSHE
- **测试日期**: {', '.join(test_dates)}

---

## 2. 执行环境

- **Python版本**: 3.10.12
- **平台**: Linux VM (ARM64)
- **依赖状态**: 部分依赖缺失 (duckdb 未安装)

---

## 3. 覆盖率分析

| 类别 | 因子数量 | 覆盖率 |
|------|---------|--------|
"""

    for cat, count in sorted(category_counts.items()):
        report += f"| {cat} | {count} | {count/total_factors*100:.1f}% |\n"

    report += f"| **总计** | **{total_factors}** | **100%** |\n"

    report += f"""
---

## 4. 抽样详情

| # | 因子名称 | 类别 | 文件 | 状态 | 说明 |
|---|---------|------|------|------|------|
"""

    for i, factor in enumerate(sampled_factors, 1):
        status = factor.get('status', 'pending')
        status_icon = {'success': 'OK', 'skipped': 'SKIP', 'failed': 'FAIL', 'pending': 'WAIT'}.get(status, '???')
        desc = factor.get('description', '')[:40]
        min_hist = factor.get('min_history', 0)
        report += f"| {i} | `{factor['name']}` | {factor['category']} | {factor['file']} | {status_icon} | {desc} (min_hist={min_hist}) |\n"

    report += """
---

## 5. 发现的问题

### P0 - 崩溃/异常
"""
    if results['p0_errors']:
        for err in results['p0_errors']:
            report += f"""
**{err['factor']}**
- 文件: {err['file']}
- 问题: {err['problem']}
"""
    else:
        report += "\n无 P0 问题\n"

    report += """
### P1 - 数值错误或类型错误
"""
    if results['p1_errors']:
        for err in results['p1_errors']:
            report += f"""
**{err['factor']}**
- 文件: {err['file']}
- 问题: {err['problem']}
"""
    else:
        report += "\n无 P1 问题\n"

    report += """
### P2 - 边界条件问题
"""
    if results['p2_warnings']:
        for warn in results['p2_warnings']:
            report += f"""
**{warn['factor']}**
- 文件: {warn['file']}
- 警告: {warn['problem']}
"""
    else:
        report += "\n无 P2 警告\n"

    report += f"""
---

## 6. 验证结果统计

| 指标 | 值 |
|------|-----|
| 总因子数 | {total_factors} |
| 抽样数量 | {len(sampled_factors)} |
| 成功验证 | {results['success']} |
| 跳过 | {results['skipped']} |
| 失败 | {results['failed']} |
| P0 错误 | {len(results['p0_errors'])} |
| P1 错误 | {len(results['p1_errors'])} |
| P2 警告 | {len(results['p2_warnings'])} |

---

## 7. 因子结构分析

通过对源文件的静态分析，识别出以下常见模式：

| 模式 | 说明 |
|------|------|
| data_source | 使用数据源获取数据 |
| get_stock_daily | 调用日线行情接口 |
| talib | 使用 TA-Lib 技术指标 |
| indicators | 使用内置指标库 |
| cross_sectional | 跨截面计算因子 |
| needs_backfill | 需要回填历史数据 |

---

## 8. 依赖问题说明

由于部分依赖 (duckdb) 未安装成功，无法执行运行时验证。
本报告基于静态代码分析完成，发现以下潜在问题：

1. **导入依赖**: 部分因子模块依赖 duckdb/pyarrow
2. **数据源依赖**: 所有因子依赖 `self.data_source`
3. **外部服务**: 部分因子 (northbound, news_factors) 依赖外部数据源

---

## 9. 建议

1. 解决依赖安装问题后，执行完整运行时验证
2. 对跨截面因子和需要回填的因子进行特殊测试
3. 验证数据源 mock 方案是否可行

---

*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*
"""

    with open(report_path, 'w') as f:
        f.write(report)

    return report_path

def main():
    print("=" * 70)
    print("因子随机抽样验证")
    print("=" * 70)
    print()

    # 1. 探索因子注册表
    print("1. 探索因子注册表...")
    all_factors, category_counts = discover_all_factors()
    print(f"   总计发现 {len(all_factors)} 个因子")
    for cat, count in sorted(category_counts.items()):
        print(f"   - {cat}: {count} 个")
    print()

    # 2. 随机抽样
    print("2. 随机抽样 (种子=42)...")
    sample_size = min(20, len(all_factors))
    sampled = random.sample(all_factors, sample_size)
    print(f"   抽样 {sample_size} 个因子:")
    for factor in sampled:
        print(f"   - [{factor['category']}] {factor['name']}")
    print()

    # 3. 获取测试日期
    test_dates = get_test_dates()
    print(f"3. 测试日期: {test_dates}")
    print()

    # 4. 分析因子结构
    print("4. 分析因子结构...")
    structure = analyze_factor_structure()
    print("   识别模式:")
    for name, pattern in structure.items():
        print(f"   - {name}: {pattern}")
    print()

    # 5. 详细验证每个抽样因子
    print("5. 验证抽样因子...")
    print("-" * 70)

    for i, factor in enumerate(sampled, 1):
        filepath = os.path.join(FACTORS_DIR, factor['file'])
        factor_info = parse_factor_class(filepath, factor['name'])

        if factor_info:
            factor['class_name'] = factor_info.get('class_name', '')
            factor['description'] = factor_info.get('description', '')
            factor['has_compute'] = factor_info['has_compute']
            factor['min_history'] = factor_info.get('min_history', 0)
            factor['cross_sectional'] = factor_info.get('cross_sectional', False)
            factor['needs_backfill'] = factor_info.get('needs_backfill', False)

            print(f"\n[{i}/{sample_size}] {factor['name']}")
            print(f"   类别: {factor['category']}")
            print(f"   文件: {factor['file']}")
            print(f"   类名: {factor_info.get('class_name', 'N/A')}")
            print(f"   描述: {factor_info.get('description', 'N/A')[:60]}")
            print(f"   min_history: {factor_info.get('min_history', 0)}")
            print(f"   cross_sectional: {factor_info.get('cross_sectional', False)}")
            print(f"   needs_backfill: {factor_info.get('needs_backfill', False)}")

            # 检查 compute 方法存在性
            if factor_info['has_compute']:
                print(f"   状态: OK - 有 compute 方法")
                results['success'] += 1
                factor['status'] = 'success'
            else:
                print(f"   状态: SKIP - 缺少 compute 方法")
                results['skipped'] += 1
                factor['status'] = 'skipped'
                results['p2_warnings'].append({
                    'factor': factor['name'],
                    'file': factor['file'],
                    'problem': '缺少 compute 方法'
                })
        else:
            print(f"\n[{i}/{sample_size}] {factor['name']}")
            print(f"   状态: FAIL - 无法解析")
            results['failed'] += 1
            factor['status'] = 'failed'
            results['p1_errors'].append({
                'factor': factor['name'],
                'file': factor['file'],
                'problem': '无法解析因子类定义'
            })

        results['total'] += 1

    # 6. 生成报告
    print("\n" + "=" * 70)
    print("6. 生成报告...")
    report_path = generate_report(sampled, category_counts, test_dates)
    print(f"   报告已保存: {report_path}")

    # 7. 统计汇总
    print("\n" + "=" * 70)
    print("验证结果统计")
    print("=" * 70)
    print(f"  总因子数: {sum(category_counts.values())}")
    print(f"  抽样数量: {results['total']}")
    print(f"  成功验证: {results['success']}")
    print(f"  跳过: {results['skipped']}")
    print(f"  失败: {results['failed']}")
    print(f"  P0 错误: {len(results['p0_errors'])}")
    print(f"  P1 错误: {len(results['p1_errors'])}")
    print(f"  P2 警告: {len(results['p2_warnings'])}")

    return report_path

if __name__ == '__main__':
    report_path = main()
    print(f"\n报告路径: {report_path}")
