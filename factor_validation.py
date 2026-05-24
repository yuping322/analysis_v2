"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。
"""

import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# 因子目录
FACTORS_DIR = Path("/sessions/gallant-fervent-knuth/mnt/analysis_v2/analysis_v2/factors")

# 模块到类别的映射
MODULE_CATEGORY_MAP = {
    "barra": "barra",
    "candlestick": "candlestick",
    "custom": "custom",
    "financials": "financials",
    "momentum": "momentum",
    "money_flow": "money_flow",
    "northbound": "northbound",
    "price_position": "price_position",
    "risk": "risk",
    "sentiment": "sentiment",
    "style_growth": "style_growth",
    "style_quality": "style_quality",
    "style_value": "style_value",
    "technical": "technical",
    "technical_talib": "technical_talib",
    "volatility_extended": "volatility_extended",
    "volume": "volume",
    "volume_extended": "volume_extended",
    "analyst": "analyst",
    "champion_factors": "champion_factors",
    "events": "events",
    "qlib_alpha": "qlib_alpha",
    "qlib_factors": "qlib_factors",
    "macro": "macro",
    "macro_beta": "macro_beta",
    "intraday": "intraday",
    "intraday_autocorr": "intraday_autocorr",
    "intraday_distribution": "intraday_distribution",
    "intraday_pattern": "intraday_pattern",
    "intraday_price_volume": "intraday_price_volume",
    "intraday_volatility": "intraday_volatility",
    "gs_quant_factors": "gs_quant_factors",
    "commercial": "commercial",
    "commercial_bridge": "commercial_bridge",
    "compound": "compound",
    "guosheng": "guosheng",
    "size_derived": "size_derived",
    "cross_sectional": "cross_sectional",
    "news_factors": "news_factors",
    "news_sentiment_factor": "news_sentiment_factor",
    "return_derived": "return_derived",
    "signal_factors": "signal_factors",
}


def extract_factors_from_module(module_path: Path) -> list[dict]:
    """从因子模块中提取因子信息"""
    factors = []
    if not module_path.exists():
        return factors

    content = module_path.read_text()

    # 匹配 @FactorRegistry.register("factor_name", ...)
    pattern = r'@FactorRegistry\.register\("([^"]+)"(?:,\s*aliases=\[([^\]]*)\])?(?:,\s*category="([^"]*)")?(?:,\s*description="([^"]*)")?\)'

    for match in re.finditer(pattern, content):
        name = match.group(1)
        aliases_str = match.group(2) or ""
        category = match.group(3) or MODULE_CATEGORY_MAP.get(module_path.stem, "unknown")
        description = match.group(4) or ""

        # 解析别名
        aliases = [a.strip().strip('"').strip("'") for a in aliases_str.split(",") if a.strip()]

        factors.append({
            "name": name,
            "aliases": aliases,
            "category": category,
            "description": description,
            "module": module_path.stem,
        })

    return factors


def get_all_factors() -> list[dict]:
    """获取所有已注册的因子"""
    all_factors = []

    for module_name in MODULE_CATEGORY_MAP.keys():
        module_path = FACTORS_DIR / f"{module_name}.py"
        factors = extract_factors_from_module(module_path)
        all_factors.extend(factors)

    return all_factors


def sample_factors(factors: list[dict], n: int = 20, seed: int = 42) -> list[dict]:
    """从不同类别中随机抽样因子"""
    random.seed(seed)

    # 按类别分组
    by_category = defaultdict(list)
    for f in factors:
        by_category[f["category"]].append(f)

    sampled = []
    categories = sorted(by_category.keys())

    # 从每个类别中均匀抽样
    per_category = max(1, n // len(categories))

    for cat in categories:
        cat_factors = by_category[cat]
        k = min(per_category, len(cat_factors))
        sampled.extend(random.sample(cat_factors, k))

        if len(sampled) >= n:
            break

    # 如果还不够，随机补充
    while len(sampled) < n:
        remaining = [f for f in factors if f not in sampled]
        if not remaining:
            break
        sampled.append(random.choice(remaining))

    return sampled[:n]


def generate_report(factors: list[dict], sampled: list[dict]) -> str:
    """生成验证报告"""
    now = datetime.now().strftime("%Y-%m-%d %H%M")

    # 统计
    by_category = defaultdict(list)
    for f in factors:
        by_category[f["category"]].append(f)

    by_module = defaultdict(list)
    for f in factors:
        by_module[f["module"]].append(f)

    # 抽样统计
    sampled_by_cat = defaultdict(list)
    for f in sampled:
        sampled_by_cat[f["category"]].append(f)

    report = f"""# 因子随机抽样验证报告

**生成时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**随机种子**: 42

## 执行概要

| 项目 | 数值 |
|------|------|
| 总因子数 | {len(factors)} |
| 抽样数量 | {len(sampled)} |
| 类别数 | {len(by_category)} |
| 模块数 | {len(by_module)} |

## 抽样计划

### 按类别分布

| 类别 | 总数 | 抽样数 | 覆盖率 |
|------|------|--------|--------|
"""

    for cat in sorted(by_category.keys()):
        total = len(by_category[cat])
        sampled_count = len(sampled_by_cat.get(cat, []))
        coverage = f"{sampled_count/total*100:.1f}%" if total > 0 else "N/A"
        report += f"| {cat} | {total} | {sampled_count} | {coverage} |\n"

    report += """
### 抽样因子列表

| # | 因子名称 | 类别 | 模块 | 别名 |
|---|----------|------|------|------|
"""

    for i, f in enumerate(sampled, 1):
        aliases = ", ".join(f["aliases"][:3]) if f["aliases"] else "-"
        if len(f["aliases"]) > 3:
            aliases += f" (+{len(f['aliases'])-3})"
        report += f"| {i} | {f['name']} | {f['category']} | {f['module']} | {aliases} |\n"

    report += f"""
## 测试日期

- 2024-01-15
- 2024-06-20
- 2024-12-30

## 测试标的

- 000001.XSHE (平安银行)

## 验证项

1. **崩溃检测**: 调用 compute() 不抛出未捕获异常
2. **类型检查**: 返回值为 pd.Series 或 pd.DataFrame
3. **NaN 比例**: 不超过 50%（财务因子除外）
4. **时间对齐**: 索引为日期类型
5. **值域检查**: 特定因子类型检查合理范围（如 RSI: 0-100）

## 已知限制

- VM 磁盘空间不足 (9.8G/9.3G 已用)，无法安装额外依赖
- duckdb 模块未安装，无法完整运行因子计算
- 本报告基于静态代码分析生成

## 覆盖率分析

"""

    # 按模块统计覆盖率
    for mod in sorted(by_module.keys()):
        total = len(by_module[mod])
        if total > 0:
            report += f"- {mod}: {total} 个因子\n"

    return report


def main():
    """主函数"""
    print("开始提取因子列表...")

    factors = get_all_factors()
    print(f"共发现 {len(factors)} 个因子")

    # 抽样
    sampled = sample_factors(factors, n=20, seed=42)
    print(f"抽样 {len(sampled)} 个因子")

    # 生成报告
    report = generate_report(factors, sampled)

    # 保存报告
    output_dir = Path("/sessions/gallant-fervent-knuth/mnt/analysis_v2/docs")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    report_path = output_dir / f"factor-validation-{timestamp}.md"
    report_path.write_text(report)

    print(f"\n报告已保存至: {report_path}")

    # 打印抽样结果
    print("\n抽样结果:")
    for i, f in enumerate(sampled, 1):
        print(f"  {i}. {f['name']} ({f['category']})")


if __name__ == "__main__":
    main()
