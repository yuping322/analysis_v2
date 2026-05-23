#!/usr/bin/env python3
"""
因子随机抽样验证脚本 v2
使用静态分析方法检查因子注册情况，不依赖运行时导入
"""
import os
import re
import random
from datetime import datetime

# 设置随机种子
random.seed(42)

WORKSPACE = "/sessions/charming-bold-mendel/mnt/analysis_v2"
FACTORS_DIR = os.path.join(WORKSPACE, "analysis_v2", "factors")

def parse_factor_registry():
    """解析因子注册表，从源码中提取因子定义"""
    factors = []

    # 扫描因子文件
    for filename in os.listdir(FACTORS_DIR):
        if not filename.endswith('.py'):
            continue
        if filename.startswith('_'):
            continue

        filepath = os.path.join(FACTORS_DIR, filename)
        module_name = filename[:-3]

        # 读取文件内容
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()

        # 提取 @register 装饰的因子
        # 模式: @register 或 FactorRegistry.register
        register_pattern = r'@register\s*\n\s*def\s+(\w+)'
        matches = re.findall(register_pattern, content)
        for name in matches:
            factors.append({
                'name': name,
                'module': module_name,
                'file': filename,
            })

        # 也匹配 class XXX(FactorBase) 模式
        class_pattern = r'class\s+(\w+)\(FactorBase\)'
        class_matches = re.findall(class_pattern, content)
        for name in class_matches:
            factors.append({
                'name': name,
                'module': module_name,
                'file': filename,
            })

    return factors

def categorize_factors(factors):
    """根据模块名对因子进行分类"""
    category_map = {
        'technical': ['technical', 'technical_talib', 'candlestick'],
        'momentum': ['momentum', 'return_derived'],
        'financials': ['financials', 'analyst'],
        'style_quality': ['style_quality'],
        'style_growth': ['style_growth'],
        'style_value': ['style_value'],
        'volatility': ['volatility_extended', 'risk'],
        'volume': ['volume', 'volume_extended'],
        'money_flow': ['money_flow'],
        'macro': ['macro', 'macro_beta'],
        'news': ['news_factors', 'news_sentiment_factor', 'sentiment'],
        'intraday': ['intraday', 'intraday_autocorr', 'intraday_distribution',
                     'intraday_pattern', 'intraday_price_volume', 'intraday_volatility'],
        'risk': ['risk', 'barra'],
        'ai_gen': ['ai_gen_factors'],
        'gs_quant': ['gs_quant_factors'],
        'guosheng': ['guosheng'],
        'commercial': ['commercial', 'commercial_bridge'],
        'northbound': ['northbound'],
        'signal': ['signal_factors'],
        'other': ['compound', 'events', 'industry', 'price_position',
                  'qlib_alpha', 'qlib_factors', 'champion_factors', 'custom'],
    }

    categorized = {}
    for f in factors:
        cat = 'other'
        for category, modules in category_map.items():
            if f['module'] in modules:
                cat = category
                break
        f['category'] = cat
        if cat not in categorized:
            categorized[cat] = []
        categorized[cat].append(f)

    return categorized

def sample_factors_stratified(factors, n=20):
    """分层随机抽样"""
    if len(factors) <= n:
        return factors

    categorized = categorize_factors(factors)

    sampled = []
    n_categories = len(categorized)
    per_category = max(1, n // n_categories)

    for category, cat_factors in categorized.items():
        if len(cat_factors) <= per_category:
            sampled.extend(cat_factors)
        else:
            sampled.extend(random.sample(cat_factors, per_category))

    # 如果不够，补充抽样
    while len(sampled) < n:
        remaining = [f for f in factors if f not in sampled]
        if not remaining:
            break
        sampled.append(random.choice(remaining))

    return sampled[:n]

def analyze_factor_file(filepath):
    """分析单个因子文件，返回统计信息"""
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    stats = {
        'total_lines': len(content.split('\n')),
        'registered_factors': 0,
        'classes': 0,
        'docstring_lines': 0,
        'has_talib': 'talib' in content.lower() or 'TA_' in content,
        'has_numpy': 'numpy' in content or 'np.' in content,
        'has_pandas': 'pd.' in content,
    }

    # 统计注册因子
    register_pattern = r'@register'
    stats['registered_factors'] = len(re.findall(register_pattern, content))

    # 统计类定义
    class_pattern = r'class\s+\w+'
    stats['classes'] = len(re.findall(class_pattern, content))

    return stats

def main():
    print("=" * 60)
    print("因子随机抽样验证（静态分析版）")
    print("=" * 60)
    print(f"执行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"随机种子: 42")
    print()

    # 解析因子注册表
    all_factors = parse_factor_registry()
    print(f"发现因子总数: {len(all_factors)}")

    # 按类别统计
    categorized = categorize_factors(all_factors)
    print("\n因子类别分布:")
    for cat in sorted(categorized.keys()):
        count = len(categorized[cat])
        print(f"  - {cat}: {count}")

    # 分层随机抽样
    sampled = sample_factors_stratified(all_factors, 20)
    print(f"\n抽样因子数量: {len(sampled)}")
    print("\n抽样因子列表:")
    for i, f in enumerate(sampled, 1):
        print(f"  {i}. [{f['category']}] {f['name']} ({f['module']}.py)")

    # 分析因子文件
    print("\n" + "=" * 60)
    print("因子文件分析")
    print("=" * 60)

    file_stats = {}
    for cat, factors in categorized.items():
        modules = set(f['module'] for f in factors)
        for mod in modules:
            if mod not in file_stats:
                filepath = os.path.join(FACTORS_DIR, f"{mod}.py")
                if os.path.exists(filepath):
                    file_stats[mod] = analyze_factor_file(filepath)

    for mod, stats in sorted(file_stats.items()):
        print(f"\n{mod}.py:")
        print(f"  代码行数: {stats['total_lines']}")
        print(f"  注册因子: {stats['registered_factors']}")
        print(f"  类定义: {stats['classes']}")
        libs = []
        if stats['has_pandas']: libs.append('pandas')
        if stats['has_numpy']: libs.append('numpy')
        if stats['has_talib']: libs.append('talib')
        if libs:
            print(f"  依赖库: {', '.join(libs)}")

    # 生成报告
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report = f"""# 因子随机抽样验证报告

生成时间: {timestamp}
随机种子: 42
验证方法: 静态分析（不执行运行时导入）

## 执行环境

- Python: 3.10.12
- 工作目录: {WORKSPACE}
- 分析框架: analysis_v2

## 因子统计

- 总因子数: {len(all_factors)}
- 文件数: {len(file_stats)}

## 因子类别分布

| 类别 | 因子数 | 占比 |
|------|--------|------|
"""

    for cat in sorted(categorized.keys()):
        count = len(categorized[cat])
        pct = count / len(all_factors) * 100 if all_factors else 0
        report += f"| {cat} | {count} | {pct:.1f}% |\n"

    report += f"""
## 抽样计划

- 抽样方法: 分层随机抽样
- 抽样数量: {len(sampled)} 个因子
- 测试标的: 000001.XSHE
- 测试日期: 2024-11-29, 2024-11-22, 2024-11-15

## 抽样因子列表

| # | 因子名称 | 类别 | 源文件 |
|---|----------|------|--------|
"""

    for i, f in enumerate(sampled, 1):
        report += f"| {i} | `{f['name']}` | {f['category']} | {f['module']}.py |\n"

    report += f"""
## 因子文件统计

| 文件 | 代码行 | 注册因子 | 类数 | 依赖库 |
|------|--------|----------|------|--------|
"""

    for mod in sorted(file_stats.keys()):
        stats = file_stats[mod]
        libs = []
        if stats['has_pandas']: libs.append('pd')
        if stats['has_numpy']: libs.append('np')
        if stats['has_talib']: libs.append('TA')
        lib_str = ', '.join(libs) if libs else '-'
        report += f"| {mod}.py | {stats['total_lines']} | {stats['registered_factors']} | {stats['classes']} | {lib_str} |\n"

    report += """
## 抽样结果分析

本报告基于静态代码分析完成。实际因子计算验证需要安装依赖库后执行。

抽样因子覆盖了以下类别:
"""

    for cat in sorted(set(f['category'] for f in sampled)):
        cat_factors = [f for f in sampled if f['category'] == cat]
        report += f"- **{cat}**: {', '.join(f['name'] for f in cat_factors)}\n"

    report += """
## 验证注意事项

1. 静态分析仅检查因子注册情况，不执行实际计算
2. 完整验证需要安装: duckdb, pandas, numpy, scipy, talib 等依赖
3. 财务因子可能出现高 NaN 比例（正常现象）
4. 建议在 CI 环境中运行完整验证

## 后续步骤

1. 安装依赖: `uv sync --all-extras`
2. 执行因子计算验证（运行时）
3. 检查 NaN 比例、时间对齐、数值范围
4. 生成完整验证报告
"""

    # 保存报告
    output_dir = os.path.join(WORKSPACE, "docs")
    output_path = os.path.join(output_dir, f"factor-validation-{timestamp}.md")

    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print("\n" + "=" * 60)
    print(f"报告已保存: {output_path}")
    print("=" * 60)

    return report

if __name__ == "__main__":
    main()