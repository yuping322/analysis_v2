"""
因子随机抽样验证脚本
从已注册的因子中随机抽样，验证其计算是否正常
"""

import random
import traceback
from datetime import datetime, timedelta
from pathlib import Path
import json

# 设置随机种子
random.seed(42)

# 添加项目路径
import sys
sys.path.insert(0, '/sessions/magical-happy-galileo/mnt/analysis_v2')

# 导入因子模块
from analysis_v2.factors import FactorRegistry

# 获取所有因子和类别
all_factors = FactorRegistry.list_factors()
all_categories = FactorRegistry.list_categories()

print(f"总因子数: {len(all_factors)}")
print(f"类别数: {len(all_categories)}")
print(f"类别列表: {all_categories}")

# 按类别分组
factors_by_category = {}
for cat in all_categories:
    factors_in_cat = FactorRegistry.list_factors(category=cat)
    if factors_in_cat:
        factors_by_category[cat] = factors_in_cat
        print(f"  {cat}: {len(factors_in_cat)} 个因子")

# 随机抽样策略：从每个类别中按比例抽样
SAMPLE_SIZE = 20
sample_factors = []

# 计算每个类别应抽样的数量
for cat, factors in factors_by_category.items():
    cat_size = len(factors)
    # 按比例分配，但最少 1 个
    num_to_sample = max(1, int(SAMPLE_SIZE * cat_size / len(all_factors)) + 1)
    num_to_sample = min(num_to_sample, len(factors))
    sampled = random.sample(factors, min(num_to_sample, len(factors)))
    sample_factors.extend([(f, cat) for f in sampled])

# 如果采样数量超过 SAMPLE_SIZE，随机移除
if len(sample_factors) > SAMPLE_SIZE:
    excess = len(sample_factors) - SAMPLE_SIZE
    remove_indices = random.sample(range(len(sample_factors)), excess)
    sample_factors = [f for i, f in enumerate(sample_factors) if i not in remove_indices]

print(f"\n抽样完成，共抽取 {len(sample_factors)} 个因子")
for f, cat in sample_factors[:5]:
    print(f"  - {f} ({cat})")
print("  ...")

# 选择测试日期（最近的 3 个交易日）
test_dates = [
    "2026-05-23",
    "2026-05-22",
    "2026-05-21"
]
test_security = "000001.XSHE"

print(f"\n测试标的: {test_security}")
print(f"测试日期: {test_dates}")

# 验证结果
validation_results = []

print("\n" + "="*80)
print("开始因子计算验证...")
print("="*80)

for factor_name, category in sample_factors:
    result = {
        'factor_name': factor_name,
        'category': category,
        'status': 'pending',
        'error': None,
        'warnings': [],
        'nan_ratio': None,
        'data_shape': None,
        'value_range': None
    }

    try:
        factor = FactorRegistry.get(factor_name)

        # 调用 compute 方法
        df = factor.compute(securities=[test_security], start_date=test_dates[-1], end_date=test_dates[0])

        result['data_shape'] = df.shape
        result['status'] = 'success'

        # 检查 NaN 比例
        if df.size > 0:
            nan_ratio = df.isna().sum().sum() / df.size
            result['nan_ratio'] = round(nan_ratio, 4)

            # 财务因子允许更高 NaN 比例
            if category in ['financial', 'fundamental']:
                if nan_ratio > 0.8:
                    result['warnings'].append(f"高 NaN 比例: {nan_ratio:.2%}")
            else:
                if nan_ratio > 0.5:
                    result['warnings'].append(f"NaN 比例较高: {nan_ratio:.2%}")

        # 检查值域合理性
        numeric_cols = df.select_dtypes(include=['number']).columns
        if len(numeric_cols) > 0:
            for col in numeric_cols:
                col_data = df[col].dropna()
                if len(col_data) > 0:
                    min_val = col_data.min()
                    max_val = col_data.max()
                    # 检查特定因子类型
                    if 'rsi' in factor_name.lower():
                        if min_val < 0 or max_val > 100:
                            result['warnings'].append(f"RSI 值域异常: [{min_val:.2f}, {max_val:.2f}]")
                    result['value_range'] = {'min': float(min_val), 'max': float(max_val)}
                    break

        # 检查索引类型
        if df.index.name == 'date' or 'date' in str(df.index.name).lower():
            result['warnings'].append("索引名称包含 'date'")

    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)
        result['traceback'] = traceback.format_exc()

    validation_results.append(result)

    status_symbol = 'V' if result['status'] == 'success' else 'X'
    nan_info = f", NaN: {result['nan_ratio']:.1%}" if result['nan_ratio'] else ""
    print(f"{status_symbol} {factor_name}: {result['status']}{nan_info}")
    if result['warnings']:
        for w in result['warnings']:
            print(f"  ! {w}")
    if result['status'] == 'error':
        print(f"  错误: {result['error'][:100]}")

# 统计结果
print("\n" + "="*80)
print("验证结果统计")
print("="*80)

success_count = sum(1 for r in validation_results if r['status'] == 'success')
error_count = sum(1 for r in validation_results if r['status'] == 'error')

print(f"总抽样数: {len(validation_results)}")
print(f"成功: {success_count} ({success_count/len(validation_results)*100:.1f}%)")
print(f"失败: {error_count} ({error_count/len(validation_results)*100:.1f}%)")

# 按类别统计
print("\n按类别统计:")
category_stats = {}
for r in validation_results:
    cat = r['category']
    if cat not in category_stats:
        category_stats[cat] = {'total': 0, 'success': 0, 'error': 0}
    category_stats[cat]['total'] += 1
    if r['status'] == 'success':
        category_stats[cat]['success'] += 1
    else:
        category_stats[cat]['error'] += 1

for cat, stats in sorted(category_stats.items()):
    print(f"  {cat}: {stats['success']}/{stats['total']} 成功")

# 问题列表
print("\n发现的问题:")
p0_issues = [r for r in validation_results if r['status'] == 'error']
p1_issues = [r for r in validation_results if r['status'] == 'success' and r['warnings']]

if p0_issues:
    print(f"\nP0 崩溃/异常 ({len(p0_issues)}):")
    for r in p0_issues:
        print(f"  - {r['factor_name']} ({r['category']}): {r['error'][:80]}")

if p1_issues:
    print(f"\nP1 警告/问题 ({len(p1_issues)}):")
    for r in p1_issues:
        print(f"  - {r['factor_name']}: {'; '.join(r['warnings'])}")

# 保存详细结果
results_path = '/sessions/magical-happy-galileo/mnt/analysis_v2/docs/factor-validation-results.json'
with open(results_path, 'w', encoding='utf-8') as f:
    # 转换 traceback 为字符串
    for r in validation_results:
        if 'traceback' in r:
            r['traceback'] = r['traceback']
    json.dump(validation_results, f, ensure_ascii=False, indent=2, default=str)

print(f"\n详细结果已保存到: {results_path}")
