"""
因子随机抽样验证脚本

从已注册的因子中随机抽样 20 个，验证其计算是否正常，
发现崩溃、NaN 泛滥、时间对齐等问题。
"""

import sys
import random
import traceback
from datetime import date, timedelta
from typing import Any

# 添加项目路径
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")

try:
    from analysis_v2.factors import FactorRegistry
except Exception as e:
    print(f"Failed to import FactorRegistry: {e}")
    sys.exit(1)

# 设置随机种子
random.seed(42)


def get_all_factors() -> list[tuple[str, str]]:
    """获取所有已注册的因子名称和类别。"""
    # 强制加载因子模块
    try:
        FactorRegistry.get("pe_ratio")
        FactorRegistry.get("rsi_14")
    except Exception:
        pass

    registry = FactorRegistry._registry
    factors = []
    for name, factor_class in registry.items():
        cat = getattr(factor_class, "__category__", "unknown")
        factors.append((name, cat))
    return factors


def sample_factors(factors: list[tuple[str, str]], n: int = 20) -> list[tuple[str, str]]:
    """从因子列表中随机抽样，确保覆盖不同类别。"""
    if len(factors) <= n:
        return factors

    # 按类别分组
    categories: dict[str, list[tuple[str, str]]] = {}
    for name, cat in factors:
        if cat not in categories:
            categories[cat] = []
        categories[cat].append((name, cat))

    # 每个类别至少抽 1 个，最多 5 个
    sampled = []
    for cat, cat_factors in categories.items():
        k = min(len(cat_factors), max(1, n // len(categories)))
        sampled.extend(random.sample(cat_factors, k=min(k, len(cat_factors))))

    # 如果不够，随机补充
    remaining = [f for f in factors if f not in sampled]
    while len(sampled) < n and remaining:
        f = random.choice(remaining)
        sampled.append(f)
        remaining.remove(f)

    return sampled[:n]


def get_test_dates(n: int = 3) -> list[str]:
    """获取最近的历史交易日作为测试日期。"""
    # 使用最近 3 个工作日
    today = date.today()
    dates = []
    current = today
    while len(dates) < n:
        # 跳过周末
        if current.weekday() < 5:
            dates.append(current.strftime("%Y-%m-%d"))
        current -= timedelta(days=1)
    return dates


def validate_factor(
    factor_name: str,
    test_dates: list[str],
) -> dict[str, Any]:
    """验证单个因子的计算。"""
    result = {
        "name": factor_name,
        "status": "unknown",
        "errors": [],
        "warnings": [],
        "details": {},
    }

    try:
        # 获取因子类
        factor_cls = FactorRegistry.get(factor_name)
        result["class"] = f"{factor_cls.__module__}.{factor_cls.__name__}"
        result["category"] = getattr(factor_cls, "__category__", "unknown")

        # 尝试创建因子实例
        try:
            factor_instance = factor_cls()
        except Exception as e:
            result["status"] = "P1"
            result["errors"].append(f"Failed to instantiate: {e}")
            return result

        # 尝试调用 compute 方法
        security = "000001.XSHE"
        for test_date in test_dates:
            try:
                # 调用 compute
                value = factor_instance.compute(security, test_date)

                # 检查返回值
                if value is None:
                    result["warnings"].append(f"{test_date}: returned None")
                elif hasattr(value, "__float__"):
                    # 是数值，检查 NaN
                    if float(value) != value:  # NaN check
                        result["warnings"].append(f"{test_date}: NaN value")
                elif hasattr(value, "isnull"):
                    # 是 pandas Series/DataFrame
                    import pandas as pd

                    if isinstance(value, pd.Series):
                        nan_ratio = value.isnull().mean()
                        result["details"]["nan_ratio"] = max(
                            result["details"].get("nan_ratio", 0), nan_ratio
                        )
                        if nan_ratio > 0.5:
                            result["warnings"].append(
                                f"{test_date}: NaN ratio {nan_ratio:.1%} > 50%"
                            )
                        # 检查索引类型
                        if not isinstance(value.index, pd.DatetimeIndex):
                            result["warnings"].append(
                                f"{test_date}: index is {type(value.index).__name__}, expected DatetimeIndex"
                            )
                    elif isinstance(value, pd.DataFrame):
                        nan_ratio = value.isnull().mean().mean()
                        result["details"]["nan_ratio"] = max(
                            result["details"].get("nan_ratio", 0), nan_ratio
                        )
                        if nan_ratio > 0.5:
                            result["warnings"].append(
                                f"{test_date}: NaN ratio {nan_ratio:.1%} > 50%"
                            )

            except Exception as e:
                result["errors"].append(f"{test_date}: {type(e).__name__}: {e}")
                result["status"] = "P0"

        # 设置最终状态
        if result["status"] == "unknown":
            if result["errors"]:
                result["status"] = "P0"
            elif result["warnings"]:
                result["status"] = "P2"
            else:
                result["status"] = "PASS"

    except Exception as e:
        result["status"] = "P0"
        result["errors"].append(f"Registry lookup failed: {e}")
        result["traceback"] = traceback.format_exc()

    return result


def main():
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    # 1. 获取所有因子
    print("\n[1] 探索因子注册表...")
    factors = get_all_factors()
    print(f"    发现 {len(factors)} 个已注册因子")

    # 按类别统计
    categories: dict[str, int] = {}
    for _, cat in factors:
        categories[cat] = categories.get(cat, 0) + 1
    print("\n    因子类别分布:")
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"      - {cat}: {count}")

    # 2. 随机抽样
    print("\n[2] 随机抽样 20 个因子 (seed=42)...")
    sampled = sample_factors(factors, n=20)
    for i, (name, cat) in enumerate(sampled, 1):
        print(f"    {i:2d}. [{cat}] {name}")

    # 3. 获取测试日期
    print("\n[3] 选择测试日期...")
    test_dates = get_test_dates(3)
    for d in test_dates:
        print(f"    - {d}")
    print(f"    测试标的: 000001.XSHE")

    # 4. 执行验证
    print("\n[4] 执行因子计算验证...")
    results = []
    for i, (name, cat) in enumerate(sampled, 1):
        print(f"    [{i:2d}/20] 验证 {name}...", end=" ", flush=True)
        result = validate_factor(name, test_dates)
        results.append(result)
        status_icon = {"PASS": "✓", "P0": "✗", "P1": "⚠", "P2": "◐"}.get(
            result["status"], "?"
        )
        print(f"{status_icon} {result['status']}")

    # 5. 汇总统计
    print("\n" + "=" * 60)
    print("验证结果统计")
    print("=" * 60)

    status_counts = {"PASS": 0, "P0": 0, "P1": 0, "P2": 0}
    for r in results:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    print(f"\n总计: {len(results)} 个因子")
    print(f"  ✓ PASS  (通过): {status_counts['PASS']}")
    print(f"  ⚠ P2 (边界问题): {status_counts['P2']}")
    print(f"  ⚠ P1 (数值错误): {status_counts['P1']}")
    print(f"  ✗ P0 (崩溃/异常): {status_counts['P0']}")

    # 6. 问题列表
    issues = [r for r in results if r["status"] in ("P0", "P1", "P2")]
    if issues:
        print("\n" + "-" * 60)
        print("发现的问题 (按优先级)")
        print("-" * 60)
        for r in issues:
            print(f"\n[{r['status']}] {r['name']}")
            if r["errors"]:
                print("  错误:")
                for e in r["errors"]:
                    print(f"    - {e}")
            if r["warnings"]:
                print("  警告:")
                for w in r["warnings"]:
                    print(f"    - {w}")
            if r.get("details", {}).get("nan_ratio"):
                print(f"  NaN 比例: {r['details']['nan_ratio']:.1%}")

    # 7. 生成报告
    print("\n[7] 生成报告...")
    report = generate_report(results, test_dates, categories)
    report_path = f"/Users/fengzhi/Downloads/git2/analysis_v2/docs/factor-validation-{date.today().strftime('%Y-%m-%d-%H%M')}.md"
    with open(report_path, "w") as f:
        f.write(report)
    print(f"    报告已生成: {report_path}")

    return 0 if status_counts["P0"] == 0 else 1


def generate_report(
    results: list[dict],
    test_dates: list[str],
    categories: dict[str, int],
) -> str:
    """生成 Markdown 格式的验证报告。"""
    now = date.today().strftime("%Y-%m-%d %H:%M:%S")

    status_counts = {"PASS": 0, "P0": 0, "P1": 0, "P2": 0}
    for r in results:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1

    issues = [r for r in results if r["status"] in ("P0", "P1", "P2")]

    lines = [
        f"# 因子随机抽样验证报告",
        f"",
        f"**生成时间**: {now}",
        f"**随机种子**: 42",
        f"**测试标的**: 000001.XSHE",
        f"**测试日期**: {', '.join(test_dates)}",
        f"",
        f"## 1. 执行摘要",
        f"",
        f"| 状态 | 数量 | 说明 |",
        f"|------|------|------|",
        f"| ✓ PASS | {status_counts['PASS']} | 计算正常，无问题 |",
        f"| ◐ P2 | {status_counts['P2']} | 边界条件问题（高 NaN、时间不对齐等） |",
        f"| ⚠ P1 | {status_counts['P1']} | 数值错误或类型错误 |",
        f"| ✗ P0 | {status_counts['P0']} | 崩溃/异常 |",
        f"",
        f"**通过率**: {status_counts['PASS']}/{len(results)} ({status_counts['PASS']/len(results)*100:.0f}%)",
        f"",
        f"## 2. 抽样详情",
        f"",
        f"| # | 因子名称 | 类别 | 状态 | 问题 |",
        f"|---|----------|------|------|------|",
    ]

    for i, r in enumerate(results, 1):
        issues_str = "; ".join(r["errors"][:2] + r["warnings"][:2]) if r["status"] != "PASS" else "-"
        lines.append(f"| {i} | {r['name']} | {r.get('category', '?')} | {r['status']} | {issues_str[:50]} |")

    if issues:
        lines.extend([
            f"",
            f"## 3. 发现的问题",
            f"",
        ])
        for r in issues:
            lines.append(f"### [{r['status']}] {r['name']}")
            lines.append(f"")
            lines.append(f"**类别**: {r.get('category', 'unknown')}")
            lines.append(f"")
            if r.get("class"):
                lines.append(f"**类**: `{r['class']}`")
                lines.append(f"")
            if r["errors"]:
                lines.append(f"**错误**:")
                for e in r["errors"]:
                    lines.append(f"- {e}")
                lines.append(f"")
            if r["warnings"]:
                lines.append(f"**警告**:")
                for w in r["warnings"]:
                    lines.append(f"- {w}")
                lines.append(f"")
            if r.get("details", {}).get("nan_ratio"):
                lines.append(f"**NaN 比例**: {r['details']['nan_ratio']:.1%}")
                lines.append(f"")

    lines.extend([
        f"",
        f"## 4. 覆盖率分析",
        f"",
        f"因子类别覆盖率:",
        f"",
    ])

    sampled_cats = set(r.get("category", "unknown") for r in results)
    for cat, count in sorted(categories.items(), key=lambda x: -x[1]):
        coverage = "✓" if cat in sampled_cats else "✗"
        lines.append(f"- [{coverage}] {cat}: {count} 个因子")

    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())