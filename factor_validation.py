"""
因子随机抽样验证脚本

目标：从已注册的因子中随机抽样，验证其计算是否正常，
发现运行时的崩溃、NaN 泛滥、时间对齐等问题。
"""

import logging
import random
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


def setup_environment():
    """初始化因子注册表"""
    logger.info("初始化因子注册表...")
    from analysis_v2.factors import get_dynamic_factors

    # 触发因子加载
    _ = get_dynamic_factors()
    logger.info("因子注册表加载完成")


def get_all_factors() -> list[dict]:
    """获取所有已注册的因子信息"""
    from analysis_v2.factors.base import FactorRegistry

    FactorRegistry._ensure_loaded()
    factors = []
    with FactorRegistry._lock:
        for name, factor in FactorRegistry._FactorRegistry__factors.items():
            factors.append({
                "name": name,
                "category": getattr(factor, "category", "unknown"),
                "cross_sectional": getattr(factor, "cross_sectional", False),
            })
    return factors


def sample_factors(factors: list[dict], n: int = 20, seed: int = 42) -> list[dict]:
    """从不同类别中随机选取因子"""
    random.seed(seed)

    # 按类别分组
    by_category: dict[str, list[dict]] = {}
    for f in factors:
        cat = f["category"]
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(f)

    logger.info(f"总因子数: {len(factors)}, 类别数: {len(by_category)}")

    # 计算每个类别应抽取的数量（按比例）
    total = len(factors)
    sampled = []

    # 优先保证每个类别都有代表
    categories = list(by_category.keys())
    random.shuffle(categories)

    for cat in categories:
        cat_factors = by_category[cat]
        # 每个类别至少抽取1个（如果有的话）
        n_from_cat = max(1, int(n * len(cat_factors) / total))
        n_from_cat = min(n_from_cat, len(cat_factors))

        if len(cat_factors) <= n_from_cat:
            sampled.extend(cat_factors)
        else:
            sampled.extend(random.sample(cat_factors, n_from_cat))

        if len(sampled) >= n:
            break

    # 如果还不够，随机补充
    remaining = [f for f in factors if f not in sampled]
    while len(sampled) < n and remaining:
        f = random.choice(remaining)
        sampled.append(f)
        remaining.remove(f)

    return sampled[:n]


def get_test_dates(n: int = 3) -> list[str]:
    """选取3个历史交易日作为测试日期"""
    # 使用固定日期避免实时数据依赖
    end_date = pd.Timestamp("2024-12-31")
    dates = []
    for i in range(n):
        # 每月选一个日期
        target = end_date - timedelta(days=i * 20)
        # 找到最近的交易日（简化处理：直接使用目标日期）
        dates.append(target.strftime("%Y-%m-%d"))
    return dates


def validate_factor(
    factor_name: str,
    symbol: str = "000001.XSHE",
    test_dates: list[str] | None = None,
) -> dict:
    """验证单个因子的计算"""
    from analysis_v2.factors.base import FactorRegistry

    result = {
        "factor_name": factor_name,
        "status": "unknown",
        "errors": [],
        "warnings": [],
        "nan_ratio": None,
        "value_range": None,
        "date_aligned": True,
        "result_type": None,
    }

    if test_dates is None:
        test_dates = get_test_dates(1)

    try:
        factor = FactorRegistry.get(factor_name)
    except Exception as e:
        result["status"] = "P0_crash"
        result["errors"].append(f"FactorRegistry.get() failed: {e}")
        return result

    # 选择一个测试日期
    test_date = test_dates[0]

    try:
        output = factor.compute(symbol, end_date=test_date, count=60)

        # 验证返回类型
        if isinstance(output, pd.Series):
            result["result_type"] = "Series"
            values = output.dropna()
        elif isinstance(output, pd.DataFrame):
            result["result_type"] = "DataFrame"
            values = output.stack().dropna() if not output.empty else pd.Series()
        else:
            result["status"] = "P1_error"
            result["errors"].append(f"Unexpected return type: {type(output)}")
            return result

        # 检查是否为空
        if len(values) == 0:
            result["status"] = "P1_error"
            result["errors"].append("Result is empty (all NaN)")
            return result

        # 计算 NaN 比例
        if isinstance(output, pd.Series):
            total = len(output)
        else:
            total = output.size
        nan_count = total - len(values)
        nan_ratio = nan_count / total if total > 0 else 0
        result["nan_ratio"] = round(nan_ratio, 4)

        # 检查 NaN 比例
        category = getattr(factor, "category", "")
        is_financial = category in ("financial", "valuation", "analyst")
        max_nan_ratio = 0.5 if is_financial else 0.3

        if nan_ratio > max_nan_ratio:
            result["warnings"].append(
                f"High NaN ratio: {nan_ratio:.1%} (threshold: {max_nan_ratio:.1%})"
            )
            if result["status"] == "unknown":
                result["status"] = "P2_warning"

        # 验证值域
        if len(values) > 0:
            min_val = float(values.min())
            max_val = float(values.max())
            result["value_range"] = (round(min_val, 4), round(max_val, 4))

            # 检查特殊情况
            name_lower = factor_name.lower()
            if "rsi" in name_lower:
                if min_val < -10 or max_val > 110:
                    result["warnings"].append(
                        f"RSI value out of range [0, 100]: [{min_val}, {max_val}]"
                    )
            elif "beta" in name_lower:
                if min_val < -5 or max_val > 10:
                    result["warnings"].append(
                        f"Beta value out of reasonable range: [{min_val}, {max_val}]"
                    )

        # 验证索引类型
        if isinstance(output, pd.Series):
            index = output.index
        else:
            index = output.index

        if len(index) > 0:
            # 检查是否为日期类型
            if not isinstance(index[0], (pd.Timestamp, type(pd.Timestamp))):
                if not pd.api.types.is_datetime64_any_dtype(index):
                    result["warnings"].append(
                        f"Index not datetime: {type(index[0]).__name__}"
                    )
                    result["date_aligned"] = False

        # 验证通过
        if result["status"] == "unknown":
            result["status"] = "PASS"

    except Exception as e:
        result["status"] = "P0_crash"
        result["errors"].append(f"{type(e).__name__}: {str(e)}")
        logger.debug(f"Stack trace:\n{traceback.format_exc()}")

    return result


def categorize_issues(results: list[dict]) -> dict:
    """分类问题"""
    categories = {
        "P0_crash": [],
        "P1_error": [],
        "P2_warning": [],
        "PASS": [],
    }

    for r in results:
        status = r["status"]
        if status in categories:
            categories[status].append(r)
        else:
            categories["unknown"] = categories["unknown"] if "unknown" in categories else []
            categories["unknown"].append(r)

    return categories


def generate_report(
    results: list[dict],
    sampled_factors: list[dict],
    test_dates: list[str],
    seed: int,
    output_path: Path,
) -> str:
    """生成验证报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H%M")
    categories = categorize_issues(results)

    # 统计
    total = len(results)
    passed = len(categories["PASS"])
    p0_count = len(categories["P0_crash"])
    p1_count = len(categories["P1_error"])
    p2_count = len(categories["P2_warning"])

    report = f"""# 因子随机抽样验证报告

生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. 抽样计划与执行环境

| 项目 | 值 |
|------|-----|
| 随机种子 | {seed} |
| 抽样因子数 | {total} |
| 测试标的 | 000001.XSHE |
| 测试日期 | {", ".join(test_dates)} |
| 计算窗口 | 60 交易日 |

### 抽样因子列表

| 序号 | 因子名称 | 类别 |
|------|----------|------|
"""

    for i, f in enumerate(sampled_factors, 1):
        report += f"| {i} | `{f['name']}` | {f['category']} |\n"

    report += f"""

## 2. 验证结果统计

| 状态 | 数量 | 比例 |
|------|------|------|
| PASS | {passed} | {passed/total*100:.1f}% |
| P0_crash | {p0_count} | {p0_count/total*100:.1f}% |
| P1_error | {p1_count} | {p1_count/total*100:.1f}% |
| P2_warning | {p2_count} | {p2_count/total*100:.1f}% |

### 验证结果详情

| 因子名称 | 状态 | NaN比例 | 值域 | 问题 |
|----------|------|---------|------|------|
"""

    for r in results:
        nan_ratio = f"{r['nan_ratio']:.1%}" if r["nan_ratio"] is not None else "N/A"
        value_range = f"[{r['value_range'][0]}, {r['value_range'][1]}]" if r["value_range"] else "N/A"
        issues = "; ".join(r["errors"] + r["warnings"]) if r["errors"] or r["warnings"] else "-"
        report += f"| `{r['factor_name']}` | {r['status']} | {nan_ratio} | {value_range} | {issues} |\n"

    report += """

## 3. 发现的问题

### P0 级问题（崩溃/异常）

"""
    if categories["P0_crash"]:
        for r in categories["P0_crash"]:
            report += f"""#### `{r['factor_name']}`

- 错误: {r['errors'][0]}

"""
    else:
        report += "无\n"

    report += """
### P1 级问题（数值错误或类型错误）

"""
    if categories["P1_error"]:
        for r in categories["P1_error"]:
            report += f"""#### `{r['factor_name']}`

- 错误: {r['errors'][0]}

"""
    else:
        report += "无\n"

    report += """
### P2 级问题（边界条件问题）

"""
    if categories["P2_warning"]:
        for r in categories["P2_warning"]:
            report += f"""#### `{r['factor_name']}`

- 警告: {r['warnings'][0]}
- NaN 比例: {r['nan_ratio']:.1%}

"""
    else:
        report += "无\n"

    report += f"""
## 4. 覆盖率分析

"""

    # 按类别统计
    by_category: dict[str, dict] = {}
    for f in sampled_factors:
        cat = f["category"]
        if cat not in by_category:
            by_category[cat] = {"total": 0, "pass": 0, "p0": 0, "p1": 0, "p2": 0}
        by_category[cat]["total"] += 1

    for r in results:
        for f in sampled_factors:
            if f["name"] == r["factor_name"]:
                cat = f["category"]
                by_category[cat][r["status"].split("_")[0].lower()] += 1
                break

    report += "| 类别 | 抽样数 | 通过率 | P0 | P1 | P2 |\n"
    report += "|------|--------|--------|----|----|----|\n"
    for cat, stats in sorted(by_category.items()):
        pass_rate = (
            f"{stats['pass'] / stats['total'] * 100:.0f}%"
            if stats["total"] > 0
            else "N/A"
        )
        report += f"| {cat} | {stats['total']} | {pass_rate} | {stats['p0']} | {stats['p1']} | {stats['p2']} |\n"

    report += f"""

## 5. 结论与建议

总体通过率: **{passed / total * 100:.1f}%**

"""

    if p0_count > 0:
        report += f"""
**紧急事项**: 发现 {p0_count} 个因子存在崩溃问题，需要立即修复。

"""
    if p1_count > 0:
        report += f"""
**重要事项**: 发现 {p1_count} 个因子存在逻辑错误，需要检查。

"""
    if p2_count > 0:
        report += f"""
**优化建议**: 发现 {p2_count} 个因子存在边界条件问题，建议优化。

"""

    # 保存报告
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    return report


def main():
    """主函数"""
    logger.info("=" * 60)
    logger.info("开始因子随机抽样验证")
    logger.info("=" * 60)

    # 设置随机种子
    seed = 42

    # 初始化
    setup_environment()

    # 获取所有因子
    all_factors = get_all_factors()
    logger.info(f"已注册因子总数: {len(all_factors)}")

    if len(all_factors) == 0:
        logger.error("没有找到任何已注册的因子")
        sys.exit(1)

    # 随机抽样
    sampled = sample_factors(all_factors, n=20, seed=seed)
    logger.info(f"抽样完成，共 {len(sampled)} 个因子")

    # 获取测试日期
    test_dates = get_test_dates(3)
    logger.info(f"测试日期: {test_dates}")

    # 执行验证
    results = []
    for i, f in enumerate(sampled, 1):
        logger.info(f"[{i}/{len(sampled)}] 验证因子: {f['name']}")
        result = validate_factor(f["name"], test_dates=test_dates)
        results.append(result)

        if result["status"] != "PASS":
            logger.warning(f"  状态: {result['status']}")
            if result["errors"]:
                logger.warning(f"  错误: {result['errors'][0]}")
            if result["warnings"]:
                logger.warning(f"  警告: {result['warnings'][0]}")
        else:
            logger.info(f"  通过 (NaN比例: {result['nan_ratio']:.1%})")

    # 生成报告
    output_dir = PROJECT_ROOT / "docs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f"factor-validation-{datetime.now().strftime('%Y-%m-%d-%H%M')}.md"

    report = generate_report(results, sampled, test_dates, seed, output_path)
    logger.info(f"\n报告已生成: {output_path}")

    # 输出摘要
    categories = categorize_issues(results)
    logger.info("\n" + "=" * 60)
    logger.info("验证结果摘要")
    logger.info("=" * 60)
    logger.info(f"PASS: {len(categories['PASS'])}")
    logger.info(f"P0_crash: {len(categories['P0_crash'])}")
    logger.info(f"P1_error: {len(categories['P1_error'])}")
    logger.info(f"P2_warning: {len(categories['P2_warning'])}")
    logger.info("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
