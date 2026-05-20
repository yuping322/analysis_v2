"""一次性遍历所有因子，检测导入/注册/初始化错误。

策略：
1. 从 FactorRegistry 加载全部因子
2. 按 category 分组
3. 对每个因子做基本检查（能否实例化，能否获取元数据）
4. 对 "Factor" 子类因子做 batch_input_map 检查
5. 报告所有异常
"""

from __future__ import annotations

import logging
import sys
import traceback
from collections import defaultdict

logging.basicConfig(level=logging.WARNING, stream=sys.stderr)
logging.getLogger("analysis_v2").setLevel(logging.ERROR)

from analysis_v2.factors import FactorRegistry
from analysis_v2.factors.base import Factor, FactorBase


def main():
    print("=" * 70)
    print("加载所有因子...")
    print("=" * 70)

    try:
        all_names = FactorRegistry.list_factors()
    except Exception as e:
        print(f"FATAL: list_factors() 失败: {e}")
        traceback.print_exc()
        sys.exit(1)

    print(f"总计注册因子: {len(all_names)}")

    # 按 category 分组
    by_category: dict[str, list[str]] = defaultdict(list)
    errors: list[tuple[str, str]] = []
    warnings: list[tuple[str, str]] = []
    missing_cat: list[str] = []

    for name in all_names:
        try:
            factor = FactorRegistry.get(name)
        except Exception as e:
            errors.append((name, f"FactorRegistry.get() 失败: {e}"))
            continue

        cat = getattr(factor, "category", None) or "(无 category)"
        by_category[cat].append(name)

        # 检查 Factor 子类
        if isinstance(factor, Factor):
            try:
                input_map = factor.batch_input_map()
                if not input_map:
                    warnings.append((name, f"[{cat}] batch_input_map() 返回空"))
            except Exception as e:
                errors.append((name, f"[{cat}] batch_input_map() 失败: {e}"))

        # 检查基本属性
        if not getattr(factor, "name", None):
            errors.append((name, f"[{cat}] 缺少 name"))

    # ── 打印结果 ──
    print(f"\n类别数: {len(by_category)}")
    print(f"错误: {len(errors)}")
    print(f"警告: {len(warnings)}")
    print()

    # 按 category 打印统计
    print("─" * 70)
    print(f"{'Category':<25s} {'Count':>6s}")
    print("─" * 70)
    for cat in sorted(by_category.keys()):
        count = len(by_category[cat])
        print(f"{cat:<25s} {count:>6d}")
    print("─" * 70)
    print(f"{'TOTAL':<25s} {len(all_names):>6d}")

    # 打印错误
    if errors:
        print(f"\n{'=' * 70}")
        print(f"错误详情 ({len(errors)} 个):")
        print(f"{'=' * 70}")
        for name, msg in errors:
            print(f"  [{name}] {msg}")

    # 打印警告
    if warnings:
        print(f"\n{'=' * 70}")
        print(f"警告详情 ({len(warnings)} 个):")
        print(f"{'=' * 70}")
        for name, msg in warnings:
            print(f"  [{name}] {msg}")

    # 打印无 category 的因子
    if "(无 category)" in by_category:
        no_cat = by_category["(无 category)"]
        print(f"\n无 category 因子 ({len(no_cat)}):")
        for n in sorted(no_cat):
            print(f"  - {n}")

    print(f"\n{'=' * 70}")
    print("完成。")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
