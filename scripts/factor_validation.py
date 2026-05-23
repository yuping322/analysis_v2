"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。
"""

import random
import sys
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# ── 路径设置 ──────────────────────────────────────────────────────
PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(PROJECT_ROOT))

# ── 测试配置 ──────────────────────────────────────────────────────
TEST_SYMBOL = "000001.XSHE"
RANDOM_SEED = 42
SAMPLE_SIZE = 20
TEST_DATES = [
    "2024-01-15",  # 正常交易日
    "2024-06-20",  # 半年中段
    "2024-12-30",  # 年末附近
]
NAN_THRESHOLD = 0.50  # NaN 比例阈值


def setup_environment():
    """初始化环境：数据源、日志等"""
    import logging

    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from analysis_v2.core.config import load_env

    load_env()

    # 初始化数据源
    from analysis_v2.data import init_data_source

    init_data_source()


def load_factors():
    """加载所有注册的因子"""
    from analysis_v2.factors import FactorRegistry

    FactorRegistry._ensure_loaded()
    all_factors = FactorRegistry.list_factors()
    categories = FactorRegistry.list_categories()

    factor_info = {}
    for name in all_factors:
        try:
            factor = FactorRegistry.get(name)
            factor_info[name] = {
                "category": factor.category or "unknown",
                "instance": factor,
            }
        except Exception:
            continue

    return factor_info, categories


def sample_factors(factor_info: dict, n: int = SAMPLE_SIZE) -> list[dict]:
    """按类别分层随机抽样"""
    random.seed(RANDOM_SEED)

    # 按类别分组
    by_category: dict[str, list] = {}
    for name, info in factor_info.items():
        cat = info["category"]
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append({"name": name, **info})

    # 计算每类别配额（至少1个）
    n_categories = len(by_category)
    base_per_category = max(1, n // n_categories)
    samples = []

    for cat, factors in by_category.items():
        # 如果该类别因子数少于配额，按实际数量选取
        k = min(base_per_category, len(factors))
        sampled = random.sample(factors, k)
        samples.extend(sampled)

    # 如果抽样不足，补足到 n
    if len(samples) < n:
        all_names = list(factor_info.keys())
        random.shuffle(all_names)
        for name in all_names:
            if len(samples) >= n:
                break
            if not any(s["name"] == name for s in samples):
                samples.append(factor_info[name])

    # 如果抽样过多，随机裁剪
    if len(samples) > n:
        random.shuffle(samples)
        samples = samples[:n]

    return samples


def validate_factor(factor_info: dict, test_dates: list[str]) -> dict:
    """验证单个因子"""
    name = factor_info["name"]
    factor = factor_info["instance"]
    category = factor_info["category"]

    results = {
        "name": name,
        "category": category,
        "status": "PASS",
        "p0_errors": [],  # 崩溃/异常
        "p1_errors": [],  # 数值/类型错误
        "p2_warnings": [],  # 边界条件问题
        "details": {},
    }

    for date in test_dates:
        date_results = {
            "date": date,
            "success": False,
            "nan_ratio": None,
            "value_range": None,
            "index_check": None,
            "error": None,
        }

        try:
            series = factor.compute(TEST_SYMBOL, end_date=date)

            # 检查返回类型
            if not isinstance(series, (pd.Series, pd.DataFrame)):
                results["p1_errors"].append(
                    f"[{date}] 返回类型错误: {type(series).__name__}"
                )
                results["status"] = "P1"
                date_results["error"] = f"返回类型错误: {type(series).__name__}"
            elif series.empty:
                date_results["warning"] = "返回空序列"
                results["p2_warnings"].append(f"[{date}] 返回空序列")
                if results["status"] == "PASS":
                    results["status"] = "P2"
            else:
                date_results["success"] = True

                # NaN 比例检查（财务因子除外）
                if category not in ("financial", "guosheng", "valuation", "quality"):
                    nan_ratio = series.isna().sum() / len(series)
                    date_results["nan_ratio"] = nan_ratio
                    if nan_ratio > NAN_THRESHOLD:
                        results["p2_warnings"].append(
                            f"[{date}] NaN比例过高: {nan_ratio:.1%}"
                        )
                        if results["status"] == "PASS":
                            results["status"] = "P2"
                else:
                    # 财务因子允许更高 NaN 比例
                    nan_ratio = series.isna().sum() / len(series)
                    date_results["nan_ratio"] = nan_ratio

                # 索引类型检查
                if isinstance(series, pd.Series):
                    idx = series.index
                else:
                    idx = series.index

                if idx.inferred_type == "datetime64":
                    date_results["index_check"] = "OK"
                else:
                    try:
                        pd.to_datetime(idx)
                        date_results["index_check"] = "CONVERTIBLE"
                    except Exception:
                        results["p1_errors"].append(f"[{date}] 索引不是日期类型")
                        date_results["index_check"] = "FAIL"
                        results["status"] = "P1"

                # 值域合理性检查
                if isinstance(series, pd.Series):
                    valid_vals = series.dropna()
                    if len(valid_vals) > 0:
                        vmin, vmax = valid_vals.min(), valid_vals.max()

                        # RSI 应在 0-100
                        if "rsi" in name.lower():
                            if vmin < -1 or vmax > 101:
                                results["p2_warnings"].append(
                                    f"[{date}] RSI值域异常: [{vmin:.2f}, {vmax:.2f}]"
                                )

                        # 动量/收益率一般应在 [-1, 1] 范围（对于日频）
                        if "momentum" in name.lower() or "return" in name.lower():
                            if vmin < -5 or vmax > 5:
                                results["p2_warnings"].append(
                                    f"[{date}] 动量值域可能异常: [{vmin:.2f}, {vmax:.2f}]"
                                )

                        date_results["value_range"] = (float(vmin), float(vmax))
                else:
                    date_results["value_range"] = "multi-column"

        except Exception as e:
            results["p0_errors"].append(f"[{date}] {type(e).__name__}: {str(e)}")
            results["status"] = "P0"
            date_results["error"] = f"{type(e).__name__}: {str(e)}"
            date_results["traceback"] = traceback.format_exc()

        results["details"][date] = date_results

    return results


def generate_report(
    samples: list[dict],
    validation_results: list[dict],
    all_categories: list[str],
    total_factors: int,
) -> str:
    """生成验证报告"""
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    stats = {
        "total": len(samples),
        "p0": 0,
        "p1": 0,
        "p2": 0,
        "pass": 0,
    }

    for r in validation_results:
        if r["status"] == "P0":
            stats["p0"] += 1
        elif r["status"] == "P1":
            stats["p1"] += 1
        elif r["status"] == "P2":
            stats["p2"] += 1
        elif r["status"] == "PASS":
            stats["pass"] += 1

    report = f"""# 因子随机抽样验证报告

**生成时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**随机种子**: {RANDOM_SEED}
**测试标的**: {TEST_SYMBOL}
**测试日期**: {", ".join(TEST_DATES)}
**抽样数量**: {len(samples)} / {total_factors} 个因子

## 1. 执行摘要

| 指标 | 数量 |
|------|------|
| 总抽样数 | {stats['total']} |
| P0 (崩溃/异常) | {stats['p0']} |
| P1 (数值/类型错误) | {stats['p1']} |
| P2 (边界条件) | {stats['p2']} |
| PASS | {stats['pass']} |

## 2. 抽样计划

因子按类别分层抽样，每类别至少抽取 1 个。

**类别分布**:
{chr(10).join(f"- {cat}" for cat in sorted(all_categories))}

## 3. 验证结果

### 3.1 P0 - 崩溃/异常 ({stats['p0']} 个)

"""
    for r in validation_results:
        if r["status"] == "P0":
            report += f"""**{r['name']}** (类别: {r['category']})

"""
            for err in r["p0_errors"]:
                report += f"- {err}\n"
            report += "\n"

    report += f"""### 3.2 P1 - 数值/类型错误 ({stats['p1']} 个)

"""
    for r in validation_results:
        if r["status"] == "P1":
            report += f"""**{r['name']}** (类别: {r['category']})

"""
            for err in r["p1_errors"]:
                report += f"- {err}\n"
            report += "\n"

    report += f"""### 3.3 P2 - 边界条件 ({stats['p2']} 个)

"""
    for r in validation_results:
        if r["status"] == "P2":
            report += f"""**{r['name']}** (类别: {r['category']})

"""
            for warn in r["p2_warnings"]:
                report += f"- {warn}\n"
            report += "\n"

    report += f"""### 3.4 PASS - 正常 ({stats['pass']} 个)

| 因子名称 | 类别 | 验证日期 | NaN比例 | 值域 |
|----------|------|----------|---------|------|
"""
    for r in validation_results:
        if r["status"] == "PASS":
            first_date = list(r["details"].keys())[0]
            detail = r["details"][first_date]
            nan_ratio = detail.get("nan_ratio")
            nan_str = f"{nan_ratio:.1%}" if nan_ratio is not None else "N/A"
            vr = detail.get("value_range")
            if vr and vr != "multi-column":
                vr_str = f"[{vr[0]:.3f}, {vr[1]:.3f}]"
            else:
                vr_str = str(vr) if vr else "N/A"
            report += f"| {r['name']} | {r['category']} | {first_date} | {nan_str} | {vr_str} |\n"

    report += f"""

## 4. 详细验证结果

"""
    for r in validation_results:
        report += f"""### {r['name']}

- **类别**: {r['category']}
- **状态**: {r['status']}
- **问题**:
"""
        if r["p0_errors"]:
            for e in r["p0_errors"]:
                report += f"  - P0: {e}\n"
        if r["p1_errors"]:
            for e in r["p1_errors"]:
                report += f"  - P1: {e}\n"
        if r["p2_warnings"]:
            for w in r["p2_warnings"]:
                report += f"  - P2: {w}\n"
        if not r["p0_errors"] and not r["p1_errors"] and not r["p2_warnings"]:
            report += "  - 无问题\n"

        report += "- **各日期详情**:\n"
        for date, detail in r["details"].items():
            report += f"  - {date}: "
            if detail.get("error"):
                report += f"错误 - {detail['error']}\n"
            else:
                parts = []
                if detail.get("nan_ratio") is not None:
                    parts.append(f"NaN={detail['nan_ratio']:.1%}")
                if detail.get("value_range"):
                    vr = detail["value_range"]
                    if vr != "multi-column" and vr:
                        parts.append(f"范围=[{vr[0]:.3f}, {vr[1]:.3f}]")
                idx = detail.get("index_check", "")
                if idx:
                    parts.append(f"索引={idx}")
                report += ", ".join(parts) + "\n"
        report += "\n"

    report += f"""## 5. 覆盖率分析

- 抽样覆盖率: {len(samples) / total_factors * 100:.1f}%
- 各因子类别抽样情况:

| 类别 | 抽样数 |
|------|--------|
"""
    by_cat: dict[str, int] = {}
    for s in samples:
        cat = s["category"]
        by_cat[cat] = by_cat.get(cat, 0) + 1
    for cat, cnt in sorted(by_cat.items()):
        report += f"| {cat} | {cnt} |\n"

    return report, timestamp


def main():
    """主函数"""
    print("=" * 60)
    print("因子随机抽样验证")
    print("=" * 60)

    # 1. 初始化环境
    print("\n[1/5] 初始化环境...")
    setup_environment()

    # 2. 加载因子
    print("\n[2/5] 加载因子注册表...")
    factor_info, categories = load_factors()
    total_factors = len(factor_info)
    print(f"  - 总因子数: {total_factors}")
    print(f"  - 类别数: {len(categories)}")

    # 3. 随机抽样
    print(f"\n[3/5] 随机抽样 {SAMPLE_SIZE} 个因子 (seed={RANDOM_SEED})...")
    samples = sample_factors(factor_info, SAMPLE_SIZE)
    print(f"  - 抽样完成: {len(samples)} 个")
    for s in samples:
        print(f"    - {s['name']} ({s['category']})")

    # 4. 执行验证
    print("\n[4/5] 执行因子计算验证...")
    validation_results = []
    for i, sample in enumerate(samples, 1):
        print(f"  [{i}/{len(samples)}] 验证 {sample['name']}...", end=" ")
        result = validate_factor(sample, TEST_DATES)
        validation_results.append(result)
        print(result["status"])

    # 5. 生成报告
    print("\n[5/5] 生成验证报告...")
    report, timestamp = generate_report(
        samples, validation_results, categories, total_factors
    )

    # 保存报告
    docs_dir = PROJECT_ROOT / "docs"
    docs_dir.mkdir(exist_ok=True)
    report_path = docs_dir / f"factor-validation-{timestamp}.md"
    report_path.write_text(report)
    print(f"  - 报告已保存: {report_path}")

    # 打印摘要
    print("\n" + "=" * 60)
    print("验证摘要")
    print("=" * 60)
    p0 = sum(1 for r in validation_results if r["status"] == "P0")
    p1 = sum(1 for r in validation_results if r["status"] == "P1")
    p2 = sum(1 for r in validation_results if r["status"] == "P2")
    passed = sum(1 for r in validation_results if r["status"] == "PASS")
    print(f"  P0 (崩溃): {p0}")
    print(f"  P1 (错误): {p1}")
    print(f"  P2 (警告): {p2}")
    print(f"  PASS: {passed}")
    print(f"  总计: {len(validation_results)}")

    if p0 > 0:
        print("\n⚠️  发现 P0 问题，请优先处理！")
        print("问题因子:")
        for r in validation_results:
            if r["status"] == "P0":
                print(f"  - {r['name']}: {r['p0_errors'][0]}")

    return p0, p1, p2, passed


if __name__ == "__main__":
    main()