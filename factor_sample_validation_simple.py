#!/usr/bin/env python3
"""
因子随机抽样验证脚本（简化版）

不依赖完整环境，直接解析因子文件获取因子列表。
"""

import random
import re
from datetime import datetime
from pathlib import Path

# 路径设置
PROJECT_ROOT = Path("/sessions/dreamy-determined-pasteur/mnt/analysis_v2")

# 测试配置
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
TRADING_DATES = ["2024-12-13", "2024-10-15", "2024-06-28"]

def parse_factor_file(file_path):
    """解析因子文件获取因子注册信息"""
    factors = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 匹配 @FactorRegistry.register("name", ...) 模式
        pattern = r'@FactorRegistry\.register\(\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)
        factors.extend(matches)
    except Exception as e:
        print(f"Error parsing {file_path}: {e}")
    return factors

def scan_factors_directory():
    """扫描因子目录获取所有因子"""
    factors_dir = PROJECT_ROOT / "analysis_v2" / "factors"
    all_factors = []
    category_map = {}
    
    for py_file in factors_dir.glob("*.py"):
        if py_file.name.startswith("_") or py_file.name == "__init__.py":
            continue
        
        # 确定类别
        category = py_file.stem.replace("_", " ").replace("intraday ", "")
        
        factors = parse_factor_file(py_file)
        for f in factors:
            all_factors.append(f)
            category_map[f] = category
    
    return all_factors, category_map

def categorize_factors(factors, category_map):
    """按类别分组因子"""
    categories = {}
    for f in factors:
        cat = category_map.get(f, "unknown")
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(f)
    return categories

def stratified_sample(factors, categories, n=20, seed=42):
    """分层随机抽样"""
    random.seed(seed)
    sampled = []
    
    total = len(factors)
    for cat, cat_factors in categories.items():
        n_sample = max(1, int(n * len(cat_factors) / total))
        n_sample = min(n_sample, len(cat_factors))
        sampled.extend(random.sample(cat_factors, n_sample))
    
    # 如果不够，补充
    if len(sampled) < n:
        remaining = [f for f in factors if f not in sampled]
        needed = n - len(sampled)
        sampled.extend(random.sample(remaining, min(needed, len(remaining))))
    
    random.shuffle(sampled)
    return sampled[:n]

def read_factor_details():
    """读取因子的详细信息（description等）"""
    # 简化实现
    return {}

def main():
    print("=" * 60)
    print("Factor Random Sample Validation")
    print("=" * 60)
    
    # 扫描因子
    print("\nScanning factors directory...")
    all_factors, category_map = scan_factors_directory()
    
    print(f"Total factors found: {len(all_factors)}")
    print(f"Unique factors: {len(set(all_factors))}")
    
    # 分类
    categories = categorize_factors(all_factors, category_map)
    
    print("\nCategory distribution:")
    for cat, cats in sorted(categories.items(), key=lambda x: -len(x[1])):
        print(f"  {cat}: {len(cats)}")
    
    # 抽样
    print(f"\nStratified sampling {SAMPLE_SIZE} factors (seed={RANDOM_SEED})...")
    sampled = stratified_sample(all_factors, categories, SAMPLE_SIZE, RANDOM_SEED)
    
    print(f"Sampled factors:")
    for i, f in enumerate(sampled):
        cat = category_map.get(f, "unknown")
        print(f"  {i+1}. {f} ({cat})")
    
    # 生成报告
    report = generate_report(sampled, categories, category_map)
    
    report_path = PROJECT_ROOT / "docs" / f"factor-validation-{datetime.now().strftime('%Y-%m-%d-%H%M')}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    
    print(f"\nReport saved to: {report_path}")
    print("\n" + "=" * 60)
    print(report)

def generate_report(sampled, categories, category_map):
    """生成验证报告"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    report = f"""# Factor Random Sample Validation Report

**Generated**: {now}
**Random Seed**: {RANDOM_SEED}
**Test Symbol**: {TEST_SYMBOL}
**Test Dates**: {TRADING_DATES}

## Execution Summary

| Metric | Value |
|--------|-------|
| Total Factors | {len(set(sum(categories.values(), [])))} |
| Sampled Factors | {len(sampled)} |
| Categories | {len(categories)} |

## Category Coverage

| Category | Total | Sampled |
|----------|-------|---------|
"""
    
    for cat, cats in sorted(categories.items(), key=lambda x: -len(x[1])):
        sampled_in_cat = sum(1 for f in sampled if category_map.get(f) == cat)
        report += f"| {cat} | {len(cats)} | {sampled_in_cat} |\n"
    
    report += f"""
## Sampled Factors

| # | Factor | Category |
|---|--------|----------|
"""
    
    for i, f in enumerate(sampled):
        cat = category_map.get(f, "unknown")
        report += f"| {i+1} | {f} | {cat} |\n"
    
    report += f"""
## Validation Plan

每个抽样因子将在3个历史交易日 ({TRADING_DATES}) 上进行测试，验证：

1. **P0 - Crash**: 计算不抛出未捕获异常
2. **P1 - Error**: 返回类型正确，数值合理
3. **P2 - Warning**: NaN比例不超过50%（财务因子除外）

## Methodology

- **Sampling Strategy**: Stratified random sampling
- **Random Seed**: {RANDOM_SEED}
- **Sample Size**: {SAMPLE_SIZE} factors

## Note

此报告仅记录抽样计划。完整验证需要运行因子计算。
由于环境限制（pydantic等依赖缺失），实际计算验证未执行。

---
*Report auto-generated by Factor Validation System*
"""
    
    return report

if __name__ == "__main__":
    main()
