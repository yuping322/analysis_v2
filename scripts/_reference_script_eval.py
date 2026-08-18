#!/usr/bin/env python3
"""
参考脚本 — 使用 analysis_v2.api 统一 API 层的标准用法。

推荐入口（Agent 只需记住这一个）:
    from analysis_v2.api import do

    avail  = do("factor_availability", start="2026-06-01")
    result = do("assess_market",       preset="4d", start="2026-06-01")
    ic     = do("eval_ic",             factors=["pb_ratio"], start="2026-06-01")

或者逐一导入具体函数，见下面演示。

演示:
  1. list_presets() / list_dimissions()  — 探索可用维度与预设
  2. factor_availability()               — 查看因子可用性（轻量级列名扫描）
  3. load_market_data()                  — 加载原生 OHLCV 数据
  4. quick_eval()                        — 快速因子 IC 评估（使用列投影，仅加载所需因子）
  5. load_factors()                      — 加载缓存因子面板（数据量大时较慢，示例仅做示意）

快速演示 (< 20s): python3 scripts/_reference_script_eval.py

这一套 API 是 framework 的标准入口，所有新脚本应优先使用。
如果有功能在 API 中不支持，请在 analysis_v2/api.py 中扩展。

用法:
  uv run python3 scripts/_reference_script_eval.py
"""

from __future__ import annotations

import logging

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)

# ── 统一 API 层 ─────────────────────────────────────
# 任何新脚本都应从 analysis_v2.api 导入
# 这保证复用 framework 的缓存、数据加载、评估设施

from analysis_v2.api import (
    factor_availability,
    list_dimensions,
    list_presets,
    load_factors,
    load_market_data,
    quick_eval,
)


def main():
    print("=" * 70)
    print("分析框架统一 API - 参考脚本 (快速演示)")
    print("=" * 70)

    # 1. 可用预设和维度（纯元数据，即时返回）
    print("\n[1] 可用预设:")
    for name, dims in list_presets().items():
        print(f"  {name}: {', '.join(dims)}")

    print(f"\n  {len(list_dimensions())} 个注册维度")

    # 2. 因子可用性检查（使用列名扫描，不加载数据，轻量级）
    print("\n[2] 因子可用性 (4D, 2026-06-01 → 2026-07-01):")
    avail = factor_availability(start="2026-06-01", end="2026-07-01")
    for dim, factors_dict in avail.items():
        avail_count = sum(1 for v in factors_dict.values() if v)
        total = len(factors_dict)
        print(f"  {dim}: {avail_count}/{total} available")
        if avail_count < total:
            missing = [k for k, v in factors_dict.items() if not v]
            print(f"    missing: {missing}")

    # 3. 加载原始 OHLCV（使用 pq.read_schema 列投影，快速）
    print("\n[3] 加载 OHLCV (2026-07-01 仅一天):")
    panels = load_market_data(start="2026-07-01", end="2026-07-01")
    for name, panel in panels.items():
        print(f"  {name}: {panel.shape}")

    # 4. 快速 IC 评估（使用列投影，仅加载需要的因子列）
    print("\n[4] 快速 IC 评估 (pe_ratio, pb_ratio, 2026-06-01 → 2026-07-01):")
    ic_result = quick_eval(
        factors=["pe_ratio", "pb_ratio"],
        start="2026-06-01",
        end="2026-07-01",
    )
    if not ic_result.empty:
        print(
            ic_result[
                ["factor", "ic_mean", "ic_ir", "total_score", "grade"]
            ].to_string()
        )
    else:
        print("  （空结果 — 可能是数据范围不足 15 个交易日）")

    # 5. 加载缓存因子面板（注：数据量大时较慢，这里只做示意）
    #    如果只想加载特定因子，推荐用 quick_eval 或直接在脚本中调用
    #    _load_specific_factors 私有函数以避免全量加载
    print("\n[5] 加载缓存因子 (2026-07-01 仅一天，示意性加载):")
    dim_factors = load_factors(
        dims=["Defense", "Alpha"],
        start="2026-07-01",
        end="2026-07-01",
    )
    for dim, panels in dim_factors.items():
        for fname in list(panels.keys())[:3]:
            panel = panels[fname]
            if panel is None or panel.empty:
                print(f"  {dim}/{fname}: empty")
                continue
            print(f"  {dim}/{fname}: {panel.shape}")
        if len(panels) > 3:
            print(f"  ... 共 {len(panels)} 个因子")

    print("\n" + "=" * 70)
    print("参考脚本完成")
    print("=" * 70)


if __name__ == "__main__":
    main()
