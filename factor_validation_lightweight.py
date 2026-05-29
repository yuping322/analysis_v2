#!/usr/bin/env python3
"""
因子随机抽样验证脚本 - 轻量版

不运行因子计算（磁盘空间不足），只解析注册表并生成抽样报告。
"""

import random
import re
from datetime import datetime
from pathlib import Path

# 路径设置
PROJECT_ROOT = Path("/sessions/charming-nice-goldberg/mnt/analysis_v2")
FACTORS_DIR = PROJECT_ROOT / "analysis_v2" / "factors"

# 测试配置
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_SYMBOL = "000001.XSHE"
TRADING_DATES = ["2024-12-13", "2024-10-15", "2024-06-28"]

def parse_factor_file(file_path):
    """解析因子文件获取因子注册信息"""
    factors = []
    try:
        content = file_path.read_text(encoding='utf-8')
        
        # 匹配 @FactorRegistry.register("name", ...) 模式
        pattern = r'@FactorRegistry\.register\(\s*["\']([^"\']+)["\']'
        matches = re.findall(pattern, content)
        factors.extend(matches)
        
        # 也匹配 register(name=...) 形式
        pattern2 = r'register\(\s*name\s*=\s*["\']([^"\']+)["\']'
        matches2 = re.findall(pattern2, content)
        factors.extend(matches2)
    except Exception as e:
        pass
    return list(set(factors))  # 去重

def scan_factors_directory():
    """扫描因子目录获取所有因子"""
    all_factors = []
    category_map = {}
    file_stats = {}
    
    for py_file in FACTORS_DIR.glob("*.py"):
        if py_file.name.startswith("_") or py_file.name == "__init__.py":
            continue
        
        # 确定类别
        category = py_file.stem.replace("_", " ").replace("intraday ", "")
        if category == "intraday":
            category = "intraday"
        
        factors = parse_factor_file(py_file)
        file_stats[py_file.name] = {
            "factors": len(factors),
            "category": category,
        }
        
        for f in factors:
            all_factors.append(f)
            category_map[f] = category
    
    # 去重
    unique_factors = list(set(all_factors))
    return unique_factors, category_map, file_stats

def categorize_factors(factors, category_map):
    """按类别分组因子"""
    categories = {}
    for f in factors:
        cat = category_map.get(f, "unknown")
        if cat not in categories:
            categories[cat] = []
        if f not in categories[cat]:
            categories[cat].append(f)
    return categories

def stratified_sample(factors, categories, n=20, seed=42):
    """分层随机抽样"""
    random.seed(seed)
    sampled = []
    
    total = len(factors)
    if total == 0:
        return sampled
    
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

def analyze_factor_complexity(factor_name, category_map):
    """分析因子复杂度/依赖"""
    category = category_map.get(factor_name, "unknown")
    
    # 基于类别估计复杂度
    complexity_map = {
        "financials": "high",  # 财务因子依赖数据
        "barra": "high",       # Barra 因子需要风格数据
        "gs_quant_factors": "medium",
        "technical": "low",    # 技术指标通常简单
        "technical_talib": "low",
        "momentum": "medium",
        "money_flow": "medium",
        "sentiment": "medium",
        "macro": "high",
        "intraday": "low",
        "volatility_extended": "medium",
    }
    
    return complexity_map.get(category, "medium")

def generate_report(all_factors, sampled_factors, categories, category_map, file_stats):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    
    report = f"""# Factor Random Sample Validation Report

**Generated**: {now}
**Random Seed**: {RANDOM_SEED}
**Test Symbol**: {TEST_SYMBOL}
**Test Dates**: {TRADING_DATES}

## Note

> ⚠️ 由于磁盘空间限制，此版本报告仅包含因子解析和抽样计划，
> 不包含实际因子计算验证。

## Execution Summary

| Metric | Value |
|--------|-------|
| Total Registered Factors | {len(all_factors)} |
| Sampled Factors | {len(sampled_factors)} |
| Categories | {len(categories)} |

## Factor File Statistics

| File | Category | Factor Count |
|------|----------|--------------|
"""
    for file_name, stats in sorted(file_stats.items(), key=lambda x: -x[1]["factors"])[:15]:
        report += f"| {file_name} | {stats['category']} | {stats['factors']} |\n"
    if len(file_stats) > 15:
        report += f"| ... | ... | ... |\n"

    report += f"""
## Category Coverage

| Category | Total | Sampled | Coverage |
|----------|-------|---------|----------|
"""
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1])):
        sampled_count = sum(1 for f in sampled_factors if category_map.get(f) == cat)
        coverage = f"{sampled_count / len(factors) * 100:.0f}%" if len(factors) > 0 else "N/A"
        report += f"| {cat} | {len(factors)} | {sampled_count} | {coverage} |\n"

    report += f"""
## Sampled Factors (Detailed)

| # | Factor | Category | Complexity | Test Dates |
|---|--------|----------|------------|------------|
"""
    for i, f in enumerate(sampled_factors):
        cat = category_map.get(f, "unknown")
        complexity = analyze_factor_complexity(f, category_map)
        dates_str = ", ".join(TRADING_DATES)
        report += f"| {i+1} | `{f}` | {cat} | {complexity} | {dates_str} |\n"

    report += f"""
## Validation Plan

对于每个抽样因子，计划验证以下内容：

### 1. P0 - Crash/Exception
- 因子 compute() 不抛出未捕获异常
- 因子初始化正常

### 2. P1 - Type/Numeric Error
- 返回类型正确 (pandas.Series 或 DataFrame)
- 值域合理（如 RSI 在 0-100 之间）
- 无 Inf 或极端值

### 3. P2 - Boundary/Warning
- NaN 比例不超过 50%（财务因子除外）
- 索引为日期类型且时间对齐正确
- 数据长度合理

## Test Environment

- **Symbol**: {TEST_SYMBOL}
- **Dates**: {TRADING_DATES}
- **Sample Size**: {SAMPLE_SIZE}
- **Sampling Method**: Stratified random (seed={RANDOM_SEED})

## Risk Assessment

Based on factor category analysis:

| Risk Level | Categories | Notes |
|------------|------------|-------|
| High | financials, barra, macro | 依赖外部数据源，可能缺失 |
| Medium | gs_quant_factors, sentiment, money_flow | 可能有数据延迟 |
| Low | technical, technical_talib, momentum | 通常稳定 |

## High Priority Factors for Validation

以下因子建议优先验证：

1. **财务因子** (financials.py): 依赖财务报表，可能缺失
2. **Barra因子** (barra.py): 需要历史风格数据
3. **宏观因子** (macro.py): 依赖宏观数据库

---
*Report auto-generated: {timestamp}*
*Note: Full validation requires adequate disk space for package installation*
"""

    # 保存报告
    report_path = PROJECT_ROOT / "docs" / f"factor-validation-{timestamp}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding='utf-8')
    
    return report_path, report

def main():
    print("=" * 60)
    print("因子随机抽样验证（轻量版）")
    print("=" * 60)
    
    # 扫描因子
    print("\n[1/3] 扫描因子目录...")
    all_factors, category_map, file_stats = scan_factors_directory()
    print(f"   发现因子总数: {len(all_factors)}")
    print(f"   因子文件数: {len(file_stats)}")
    
    # 分类统计
    print("\n   因子类别分布:")
    categories = categorize_factors(all_factors, category_map)
    for cat, factors in sorted(categories.items(), key=lambda x: -len(x[1]))[:10]:
        print(f"     - {cat}: {len(factors)}")
    if len(categories) > 10:
        print(f"     ... 共 {len(categories)} 个类别")
    
    # 分层抽样
    print("\n[2/3] 分层随机抽样...")
    sampled = stratified_sample(all_factors, categories, SAMPLE_SIZE, RANDOM_SEED)
    print(f"   抽样数量: {len(sampled)}")
    print(f"   抽样因子: {', '.join(sampled[:5])}...")
    
    # 生成报告
    print("\n[3/3] 生成验证报告...")
    report_path, _ = generate_report(all_factors, sampled, categories, category_map, file_stats)
    
    print("\n" + "=" * 60)
    print("抽样完成")
    print("=" * 60)
    print(f"  总因子数: {len(all_factors)}")
    print(f"  抽样数: {len(sampled)}")
    print(f"  类别数: {len(categories)}")
    print(f"\n报告: {report_path}")
    
    # 输出抽样列表
    print("\n抽样因子列表:")
    for i, f in enumerate(sampled):
        print(f"  {i+1}. {f} ({category_map.get(f, 'unknown')})")

if __name__ == "__main__":
    main()
