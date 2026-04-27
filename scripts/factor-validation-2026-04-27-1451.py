#!/usr/bin/env python3
"""
因子随机抽样验证脚本

从已注册的因子中随机抽样，验证其计算是否正常。

用法:
    cd /path/to/analysis_v2
    python scripts/factor-validation-2026-04-27-1451.py
"""

import sys
import os
import random
import json
import traceback
from datetime import datetime
from typing import Dict, List, Any, Optional

import pandas as pd
import numpy as np

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── 配置 ──────────────────────────────────────────────────────────

RANDOM_SEED = 42
NUM_SAMPLES = 20
NUM_TEST_DATES = 3
TEST_SYMBOL = "000001.XSHE"
NAN_THRESHOLD = 0.5  # 50% NaN 阈值（财务因子除外）

# ── 因子价值域定义 ─────────────────────────────────────────────────

FACTOR_VALUE_RANGES = {
    "rsi": (0, 100),
    "kdj_k": (0, 100),
    "kdj_d": (0, 100),
    "kdj_j": (0, 100),
    "willr": (-100, 0),
    "wr": (-100, 0),
    "cci": (-200, 200),
    "adx": (0, 100),
    "adxr": (0, 100),
    "dx": (0, 100),
    "mfi": (0, 100),
    "aroon": (0, 100),
    "aroonosc": (-100, 100),
    "roc": (-1, 2),
    "rocp": (-1, 2),
    "rocr": (0, 3),
    "rocr100": (0, 300),
    "correl": (-1, 1),
    "beta": (-2, 3),
    "book_to_price": (0, 5),
    "leverage": (0, 1),
    "growth": (-2, 5),
    "profitability": (-2, 2),
    "earnings_yield": (-1, 1),
}


def detect_value_range(factor_name: str) -> Optional[tuple]:
    """根据因子名推断合理值域"""
    name_lower = factor_name.lower()
    for key, range_val in FACTOR_VALUE_RANGES.items():
        if key in name_lower:
            return range_val
    return None


def check_value_range(series: pd.Series, factor_name: str) -> Dict[str, Any]:
    """检查因子值是否在合理范围内"""
    result = {"in_range": True, "min": None, "max": None, "out_of_range_count": 0}

    expected = detect_value_range(factor_name)
    if expected is None:
        return {"in_range": True, "reason": "no range defined"}

    clean = series.dropna()
    if clean.empty:
        return {"in_range": True, "reason": "all NaN"}

    result["min"] = float(clean.min())
    result["max"] = float(clean.max())

    lo, hi = expected
    out_of_range = clean[(clean < lo) | (clean > hi)]
    result["out_of_range_count"] = len(out_of_range)

    if len(out_of_range) > 0:
        result["in_range"] = False
        result["expected_range"] = (lo, hi)

    return result


# ── 主验证逻辑 ──────────────────────────────────────────────────────

def get_all_factors() -> Dict[str, str]:
    """获取所有已注册因子及其类别"""
    from analysis_v2.factors import FactorRegistry

    factors = {}
    for name in FactorRegistry.list_factors():
        factor = FactorRegistry.get(name)
        category = factor.category if factor else "unknown"
        factors[name] = category
    return factors


def stratified_sample(factors: Dict[str, str], n: int) -> List[str]:
    """按类别分层随机抽样"""
    random.seed(RANDOM_SEED)

    by_category = {}
    for name, cat in factors.items():
        by_category.setdefault(cat, []).append(name)

    # 计算每类应抽数量（向上取整，确保覆盖所有类别）
    num_categories = len(by_category)
    base_per_category = n // num_categories
    remainder = n % num_categories

    samples = []
    cats = sorted(by_category.keys())
    for i, cat in enumerate(cats):
        count = base_per_category + (1 if i < remainder else 0)
        count = min(count, len(by_category[cat]))
        if count > 0:
            sampled = random.sample(by_category[cat], count)
            samples.extend(sampled)

    # 如果还不够，补充随机样本
    if len(samples) < n:
        remaining = set(factors.keys()) - set(samples)
        additional = random.sample(list(remaining), min(n - len(samples), len(remaining)))
        samples.extend(additional)

    return samples[:n]


def get_test_dates() -> List[str]:
    """选取 3 个历史交易日"""
    return [
        "2025-03-15",  # 近期
        "2024-12-31",  # 年末
        "2024-06-30",  # 半年末
    ]


def validate_factor(factor_name: str, symbol: str, end_date: str) -> Dict[str, Any]:
    """验证单个因子的计算"""
    result = {
        "factor": factor_name,
        "symbol": symbol,
        "end_date": end_date,
        "status": "ok",
        "priority": None,
        "details": {},
    }

    try:
        from analysis_v2.factors import FactorRegistry

        factor = FactorRegistry.get(factor_name)
        if factor is None:
            result["status"] = "error"
            result["priority"] = "P0"
            result["details"]["error"] = "Factor not found in registry"
            return result

        # 设置容错模式以便单个因子失败不影响整体
        original_policy = factor.error_policy
        factor.error_policy = "strict"

        try:
            computed = factor.compute(symbol, end_date=end_date)
        finally:
            factor.error_policy = original_policy

        # 检查返回类型
        if not isinstance(computed, (pd.Series, pd.DataFrame)):
            result["status"] = "error"
            result["priority"] = "P1"
            result["details"]["error"] = f"Unexpected return type: {type(computed)}"
            return result

        # 检查是否为空
        if isinstance(computed, pd.DataFrame):
            if computed.empty:
                result["status"] = "warning"
                result["priority"] = "P2"
                result["details"]["error"] = "Returned empty DataFrame"
                return result

            # 检查 NaN 比例
            total_cells = computed.shape[0] * computed.shape[1]
            nan_cells = computed.isna().sum().sum()
            nan_ratio = nan_cells / total_cells if total_cells > 0 else 1.0
        else:
            if computed.empty:
                result["status"] = "warning"
                result["priority"] = "P2"
                result["details"]["error"] = "Returned empty Series"
                return result

            nan_ratio = computed.isna().sum() / len(computed) if len(computed) > 0 else 1.0

        # 财务因子允许更高 NaN
        is_financial = factor.category in ("financial", "barra")
        threshold = 0.8 if is_financial else NAN_THRESHOLD

        if nan_ratio > threshold:
            result["status"] = "warning"
            result["priority"] = "P2"
            result["details"]["error"] = f"High NaN ratio: {nan_ratio:.2%} (threshold: {threshold:.0%})"
            return result

        # 检查值域
        if isinstance(computed, pd.Series) and len(computed.dropna()) > 0:
            range_check = check_value_range(computed, factor_name)
            if not range_check["in_range"]:
                result["status"] = "warning"
                result["priority"] = "P1"
                result["details"]["value_range"] = range_check
                return result

        # 检查索引是否为日期类型
        idx = computed.index if isinstance(computed, pd.Series) else computed.index
        if not isinstance(idx, pd.DatetimeIndex):
            result["status"] = "warning"
            result["priority"] = "P2"
            result["details"]["error"] = f"Index is not DatetimeIndex: {type(idx)}"
            return result

        result["status"] = "ok"
        result["details"]["length"] = len(computed)
        result["details"]["nan_ratio"] = float(nan_ratio)
        result["details"]["category"] = factor.category

    except Exception as e:
        result["status"] = "error"

        # 分类优先级
        error_msg = str(e).lower()
        if any(kw in error_msg for kw in ["import", "module", "no module named", "cannot import"]):
            result["priority"] = "P2"  # 依赖缺失
            result["details"]["error"] = f"Missing dependency: {str(e)}"
        elif any(kw in error_msg for kw in ["type", "attribute", "key", "index"]):
            result["priority"] = "P1"  # 类型/属性错误
            result["details"]["error"] = f"Type/attribute error: {str(e)}"
        elif any(kw in error_msg for kw in ["divide", "overflow", "inf"]):
            result["priority"] = "P1"  # 数值错误
            result["details"]["error"] = f"Numerical error: {str(e)}"
        else:
            result["priority"] = "P0"  # 未知崩溃
            result["details"]["error"] = f"Unhandled exception: {str(e)}"
            result["details"]["traceback"] = traceback.format_exc()

    return result


def main():
    print("=" * 70)
    print("因子随机抽样验证")
    print(f"随机种子: {RANDOM_SEED}")
    print(f"抽样数量: {NUM_SAMPLES}")
    print(f"测试标的: {TEST_SYMBOL}")
    print(f"测试日期数: {NUM_TEST_DATES}")
    print("=" * 70)

    # 1. 获取所有因子
    print("\n[1/5] 获取所有已注册因子...")
    all_factors = get_all_factors()
    print(f"  总计: {len(all_factors)} 个因子")

    # 按类别统计
    by_cat = {}
    for name, cat in all_factors.items():
        by_cat.setdefault(cat, []).append(name)
    for cat, names in sorted(by_cat.items()):
        print(f"    {cat}: {len(names)}")

    # 2. 分层抽样
    print(f"\n[2/5] 分层随机抽样 {NUM_SAMPLES} 个因子...")
    sampled = stratified_sample(all_factors, NUM_SAMPLES)
    print(f"  抽样因子: {len(sampled)}")
    for name in sorted(sampled):
        print(f"    - {name} ({all_factors[name]})")

    # 3. 获取测试日期
    test_dates = get_test_dates()
    print(f"\n[3/5] 测试日期: {test_dates}")

    # 4. 执行验证
    print(f"\n[4/5] 执行因子计算验证...")
    results = []
    for factor_name in sampled:
        for date in test_dates:
            r = validate_factor(factor_name, TEST_SYMBOL, date)
            results.append(r)
            status_icon = {"ok": "✓", "error": "✗", "warning": "!"}.get(r["status"], "?")
            print(f"  {status_icon} {factor_name} @ {date} -> {r['status']} ({r.get('priority', '-')})")

    # 5. 汇总统计
    print(f"\n[5/5] 生成验证报告...")

    total = len(results)
    ok_count = sum(1 for r in results if r["status"] == "ok")
    error_count = sum(1 for r in results if r["status"] == "error")
    warning_count = sum(1 for r in results if r["status"] == "warning")

    p0_count = sum(1 for r in results if r.get("priority") == "P0")
    p1_count = sum(1 for r in results if r.get("priority") == "P1")
    p2_count = sum(1 for r in results if r.get("priority") == "P2")

    print(f"\n{'='*50}")
    print(f"验证结果汇总:")
    print(f"  总测试数: {total}")
    print(f"  通过: {ok_count} ({ok_count/total*100:.1f}%)")
    print(f"  警告: {warning_count} ({warning_count/total*100:.1f}%)")
    print(f"  错误: {error_count} ({error_count/total*100:.1f}%)")
    print(f"\n问题优先级:")
    print(f"  P0 (崩溃): {p0_count}")
    print(f"  P1 (数值/类型错误): {p1_count}")
    print(f"  P2 (边界条件): {p2_count}")
    print(f"{'='*50}")

    # 保存 JSON 结果
    output_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "..",
        "docs",
        f"factor-validation-{datetime.now().strftime('%Y-%m-%d-%H%M')}.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    report = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "random_seed": RANDOM_SEED,
            "num_samples": NUM_SAMPLES,
            "test_symbol": TEST_SYMBOL,
            "test_dates": test_dates,
            "total_factors": len(all_factors),
        },
        "summary": {
            "total_tests": total,
            "ok": ok_count,
            "warning": warning_count,
            "error": error_count,
            "p0": p0_count,
            "p1": p1_count,
            "p2": p2_count,
        },
        "factor_categories": {cat: len(names) for cat, names in by_cat.items()},
        "sampled_factors": sorted(sampled),
        "results": results,
        "issues": [r for r in results if r["status"] != "ok"],
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n报告已保存: {output_path}")
    return report


if __name__ == "__main__":
    main()
