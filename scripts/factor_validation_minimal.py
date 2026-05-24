"""
因子随机抽样验证脚本 - 最小依赖版本
"""
import sys
import random
import traceback
import json

# 设置随机种子
random.seed(42)

# 直接导入因子基类和注册表，不通过 __init__.py
from analysis_v2.factors.base import FactorRegistry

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

# 随机抽样策略
SAMPLE_SIZE = 20
sample_factors = []

for cat, factors in factors_by_category.items():
    cat_size = len(factors)
    num_to_sample = max(1, int(SAMPLE_SIZE * cat_size / len(all_factors)) + 1)
    num_to_sample = min(num_to_sample, len(factors))
    sampled = random.sample(factors, min(num_to_sample, len(factors)))
    sample_factors.extend([(f, cat) for f in sampled])

if len(sample_factors) > SAMPLE_SIZE:
    excess = len(sample_factors) - SAMPLE_SIZE
    remove_indices = random.sample(range(len(sample_factors)), excess)
    sample_factors = [f for i, f in enumerate(sample_factors) if i not in remove_indices]

print(f"\n抽样完成，共抽取 {len(sample_factors)} 个因子")
for f, cat in sample_factors[:10]:
    print(f"  - {f} ({cat})")

# 测试参数
test_dates = ["2026-05-23", "2026-05-22", "2026-05-21"]
test_security = "000001.XSHE"

print(f"\n测试标的: {test_security}")
print(f"测试日期: {test_dates}")

# 验证结果
validation_results = []

print("\n" + "="*70)
print("开始因子计算验证...")
print("="*70)

for factor_name, category in sample_factors:
    result = {
        'factor_name': factor_name,
        'category': category,
        'status': 'pending',
        'error': None,
        'warnings': [],
        'nan_ratio': None,
        'data_shape': None
    }

    try:
        factor = FactorRegistry.get(factor_name)
        df = factor.compute(securities=[test_security], start_date=test_dates[-1], end_date=test_dates[0])
        
        result['data_shape'] = list(df.shape)
        result['status'] = 'success'
        
        if df.size > 0:
            nan_ratio = df.isna().sum().sum() / df.size
            result['nan_ratio'] = round(nan_ratio, 4)
            if nan_ratio > 0.5:
                result['warnings'].append(f"高 NaN 比例: {nan_ratio:.2%}")

    except Exception as e:
        result['status'] = 'error'
        result['error'] = str(e)[:200]
        result['traceback'] = traceback.format_exc()

    validation_results.append(result)
    
    status_symbol = 'V' if result['status'] == 'success' else 'X'
    nan_info = f", NaN: {result['nan_ratio']:.1%}" if result['nan_ratio'] else ""
    print(f"{status_symbol} {factor_name}{nan_info}")
    if result['status'] == 'error':
        print(f"  错误: {result['error'][:80]}")

# 统计结果
print("\n" + "="*70)
print("验证结果统计")
print("="*70)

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
    print(f"  {cat}: {stats['success']}/{stats['total']}")

# 问题列表
print("\n发现的问题:")
p0_issues = [r for r in validation_results if r['status'] == 'error']

if p0_issues:
    print(f"\nP0 崩溃/异常 ({len(p0_issues)}):")
    for r in p0_issues:
        print(f"  - {r['factor_name']} ({r['category']})")
        print(f"    {r['error'][:100]}")

# 保存结果
results_path = '/sessions/magical-happy-galileo/mnt/analysis_v2/docs/factor-validation-results.json'
with open(results_path, 'w', encoding='utf-8') as f:
    json.dump(validation_results, f, ensure_ascii=False, indent=2, default=str)

print(f"\n详细结果已保存到: {results_path}")
