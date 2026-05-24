#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。
"""

import logging
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def setup_environment():
    """设置环境"""
    import os

    os.environ.setdefault("ANALYSIS_LOG_LEVEL", "WARNING")

    # 尝试加载配置
    try:
        from analysis_v2.core.config import load_env_config

        load_env_config()
    except Exception:
        pass


def get_factor_info() -> dict:
    """获取因子信息"""
    setup_environment()

    from analysis_v2.factors import FactorRegistry

    FactorRegistry._ensure_loaded()

    factors = {}
    for name in FactorRegistry.list_factors():
        try:
            factor = FactorRegistry.get(name)
            factors[name] = {
                "category": factor.category or "unknown",
                "name": factor.name,
                "description": factor.description or "",
                "min_history": getattr(factor, "min_history", 0),
            }
        except Exception as e:
            logger.warning(f"Failed to get factor {name}: {e}")

    return factors


def sample_factors(factors: dict, n_samples: int = 20, seed: int = 42) -> list:
    """随机抽样因子"""
    random.seed(seed)

    # 按类别分组
    categories: dict[str, list[str]] = {}
    for name, info in factors.items():
        cat = info["category"]
        if cat not in categories:
            categories[cat] = []
        categories[cat].append(name)

    # 从每个类别中抽样
    sampled = []
    for cat, names in categories.items():
        if not names:
            continue
        # 每类至少抽1个，最多抽 n_samples // len(categories) + 2
        n = max(1, min(len(names), n_samples // len(categories) + 2))
        selected = random.sample(names, min(n, len(names)))
        for name in selected:
            sampled.append((name, cat))

    # 如果总数超过目标，随机裁剪
    if len(sampled) > n_samples:
        random.shuffle(sampled)
        sampled = sampled[:n_samples]

    return sampled


def get_test_dates(n_dates: int = 3) -> list[str]:
    """获取历史测试日期"""
    # 使用最近的几个交易日作为测试日期
    end_date = datetime.now()

    # 避开周末和最近1天
    dates = []
    current = end_date - timedelta(days=3)

    while len(dates) < n_dates:
        if current.weekday() < 5:  # 周一到周五
            dates.append(current.strftime("%Y-%m-%d"))
        current += timedelta(days=1)

    return dates


def validate_factor(factor_name: str, symbol: str, end_date: str) -> dict:
    """验证单个因子"""
    from analysis_v2.factors import FactorRegistry

    result = {
        "factor": factor_name,
        "symbol": symbol,
        "end_date": end_date,
        "status": "pending",
        "error": None,
        "nan_ratio": None,
        "index_type": None,
        "value_range": None,
        "return_type": None,
    }

    try:
        factor = FactorRegistry.get(factor_name)
        series = factor.compute(symbol, end_date=end_date)

        result["return_type"] = type(series).__name__

        if isinstance(series, pd.Series):
            if series.empty:
                result["status"] = "empty"
            else:
                # 检查 NaN 比例
                nan_count = series.isna().sum()
                total_count = len(series)
                nan_ratio = nan_count / total_count if total_count > 0 else 0
                result["nan_ratio"] = nan_ratio

                # 检查索引类型
                if isinstance(series.index, pd.DatetimeIndex):
                    result["index_type"] = "DatetimeIndex"
                else:
                    result["index_type"] = str(type(series.index).__name__)

                # 检查值域
                valid_series = series.dropna()
                if len(valid_series) > 0:
                    min_val = valid_series.min()
                    max_val = valid_series.max()
                    result["value_range"] = (float(min_val), float(max_val))

                    # 检查边界问题
                    if nan_ratio > 0.5:
                        result["status"] = "high_nan"
                    elif max_val == min_val:
                        result["status"] = "constant"
                    else:
                        result["status"] = "ok"
                else:
                    result["status"] = "all_nan"

        elif isinstance(series, pd.DataFrame):
            result["return_type"] = f"DataFrame({len(series.columns)} cols)"
            result["status"] = "ok"

        else:
            result["status"] = "unexpected_type"

    except Exception as e:
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {str(e)}"

    return result


def generate_report(
    sampled_factors: list,
    results: list[dict],
    factors_info: dict,
    test_dates: list[str],
) -> str:
    """生成验证报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 统计
    total = len(results)
    ok = sum(1 for r in results if r["status"] == "ok")
    error = sum(1 for r in results if r["status"] == "error")
    high_nan = sum(1 for r in results if r["status"] == "high_nan")
    empty = sum(1 for r in results if r["status"] == "empty")
    other = total - ok - error - high_nan - empty

    # 按类别统计
    category_stats: dict[str, dict] = {}
    for factor_name, cat in sampled_factors:
        if cat not in category_stats:
            category_stats[cat] = {"total": 0, "ok": 0, "error": 0, "high_nan": 0}
        category_stats[cat]["total"] += 1

    for r in results:
        for factor_name, cat in sampled_factors:
            if r["factor"] == factor_name:
                if cat not in category_stats:
                    category_stats[cat] = {
                        "total": 0,
                        "ok": 0,
                        "error": 0,
                        "high_nan": 0,
                    }
                status = r["status"]
                if status == "ok":
                    category_stats[cat]["ok"] += 1
                elif status == "error":
                    category_stats[cat]["error"] += 1
                elif status == "high_nan":
                    category_stats[cat]["high_nan"] += 1
                break

    # 问题列表
    issues = []
    for r in results:
        if r["status"] in ("error", "high_nan", "constant", "all_nan", "empty"):
            info = factors_info.get(r["factor"], {})
            issues.append(
                {
                    "factor": r["factor"],
                    "category": info.get("category", "unknown"),
                    "status": r["status"],
                    "error": r["error"],
                    "nan_ratio": r["nan_ratio"],
                    "value_range": r["value_range"],
                }
            )

    # 排序：P0 > P1 > P2
    def priority(issue):
        s = issue["status"]
        if s == "error":
            return 0
        elif s in ("constant", "all_nan"):
            return 1
        elif s == "high_nan":
            return 2
        else:
            return 3

    issues.sort(key=priority)

    # 生成 Markdown
    report = f"""# 因子随机抽样验证报告

**执行时间**: {timestamp}
**测试标的**: 000001.XSHE
**测试日期**: {", ".join(test_dates)}
**随机种子**: 42

## 抽样计划

| 项目 | 数值 |
|------|------|
| 总因子数 | {len(factors_info)} |
| 抽样数量 | {len(sampled_factors)} |
| 测试日期数 | {len(test_dates)} |

## 验证结果统计

| 状态 | 数量 | 占比 |
|------|------|------|
| ✅ 正常 (ok) | {ok} | {ok / total * 100:.1f}% |
| ❌ 错误 (error) | {error} | {error / total * 100:.1f}% |
| ⚠️ 高NaN (high_nan) | {high_nan} | {high_nan / total * 100:.1f}% |
| 📭 空结果 (empty) | {empty} | {empty / total * 100:.1f}% |
| 🔸 其他 (other) | {other} | {other / total * 100:.1f}% |
| **总计** | **{total}** | **100%** |

## 按类别统计

| 类别 | 总数 | 正常 | 错误 | 高NaN |
|------|------|------|------|-------|
"""

    for cat, stats in sorted(category_stats.items()):
        report += f"| {cat} | {stats['total']} | {stats['ok']} | {stats['error']} | {stats['high_nan']} |\n"

    report += f"""
## 发现的问题

### P0 - 崩溃/异常 ({sum(1 for i in issues if priority(i) == 0)} 个)
"""

    p0_issues = [i for i in issues if priority(i) == 0]
    if not p0_issues:
        report += "*无*\n"
    else:
        for issue in p0_issues:
            report += f"""
**因子**: `{issue["factor"]}`
- 类别: {issue["category"]}
- 错误: `{issue["error"]}`
"""

    report += f"""
### P1 - 数值错误 ({sum(1 for i in issues if priority(i) == 1)} 个)
"""

    p1_issues = [i for i in issues if priority(i) == 1]
    if not p1_issues:
        report += "*无*\n"
    else:
        for issue in p1_issues:
            report += f"""
**因子**: `{issue["factor"]}`
- 类别: {issue["category"]}
- 状态: {issue["status"]}
- 值域: {issue["value_range"]}
"""

    report += f"""
### P2 - 边界条件问题 ({sum(1 for i in issues if priority(i) == 2)} 个)
"""

    p2_issues = [i for i in issues if priority(i) == 2]
    if not p2_issues:
        report += "*无*\n"
    else:
        for issue in p2_issues:
            report += f"""
**因子**: `{issue["factor"]}`
- 类别: {issue["category"]}
- NaN比例: {issue["nan_ratio"]:.1%} (阈值: 50%)
"""

    report += f"""
## 抽样详情

| 因子 | 类别 | 状态 | NaN比例 | 索引类型 | 值域 |
|------|------|------|---------|----------|------|
"""

    for r in results:
        info = factors_info.get(r["factor"], {})
        cat = info.get("category", "unknown")
        nan_str = f"{r['nan_ratio']:.1%}" if r["nan_ratio"] is not None else "-"
        range_str = (
            f"[{r['value_range'][0]:.2f}, {r['value_range'][1]:.2f}]"
            if r["value_range"]
            else "-"
        )
        report += f"| {r['factor']} | {cat} | {r['status']} | {nan_str} | {r['index_type'] or '-'} | {range_str} |\n"

    report += f"""
## 环境信息

- Python: {sys.version.split()[0]}
- pandas: {pd.__version__}

## 注意事项

1. 本报告由自动化脚本生成
2. 测试标的仅为 000001.XSHE，覆盖面有限
3. 建议对发现的 P0/P1 问题进行人工复查
4. 高 NaN 比例可能由于财务因子数据不完整导致
"""

    return report


def main():
    """主函数"""
    logger.info("开始因子随机抽样验证...")

    # 1. 获取因子信息
    logger.info("步骤1: 获取因子注册表...")
    factors_info = get_factor_info()
    logger.info(f"共发现 {len(factors_info)} 个因子")

    if not factors_info:
        logger.error("无法获取因子列表，请检查环境配置")
        return 1

    # 2. 随机抽样
    logger.info("步骤2: 随机抽样 20 个因子...")
    sampled = sample_factors(factors_info, n_samples=20, seed=42)
    logger.info(f"抽样结果: {len(sampled)} 个因子")

    # 3. 获取测试日期
    test_dates = get_test_dates(3)
    logger.info(f"测试日期: {test_dates}")

    # 4. 执行验证
    logger.info("步骤3: 执行因子验证...")
    results = []
    test_symbol = "000001.XSHE"

    for factor_name, category in sampled:
        logger.info(f"  验证因子: {factor_name} ({category})")
        for end_date in test_dates:
            result = validate_factor(factor_name, test_symbol, end_date)
            results.append(result)

    logger.info(f"完成 {len(results)} 次验证")

    # 5. 生成报告
    logger.info("步骤4: 生成验证报告...")
    report = generate_report(sampled, results, factors_info, test_dates)

    # 6. 保存报告
    output_dir = PROJECT_ROOT / "docs"
    output_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    output_file = output_dir / f"factor-validation-{timestamp}.md"
    output_file.write_text(report)
    logger.info(f"报告已保存: {output_file}")

    # 打印摘要
    ok_count = sum(1 for r in results if r["status"] == "ok")
    error_count = sum(1 for r in results if r["status"] == "error")
    print(f"\n{'=' * 50}")
    print(
        f"验证完成: {ok_count}/{len(results)} 正常, {error_count}/{len(results)} 错误"
    )
    print(f"报告: {output_file}")
    print(f"{'=' * 50}")

    return 0 if error_count == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
