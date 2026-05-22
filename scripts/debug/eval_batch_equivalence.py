#!/usr/bin/env python3
"""Batch 因子等价性和性能评估。

发现所有有 compute_batch 覆写的因子，用真实数据测试：
1. compute() vs compute_batch() 数值等价性
2. 性能加速比

用法: uv run python scripts/debug/eval_batch_equivalence.py [--symbols N] [--days N]
"""

from __future__ import annotations

import logging
import time
import traceback
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.data.storage import StorageDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors import FactorRegistry, _import_factor_module

logging.basicConfig(level=logging.WARNING, format="%(levelname)s|%(message)s")
logger = logging.getLogger(__name__)

# ── 已知无需测试的因子分类 ──
# 横截面因子：serial compute() 返回空，仅 batch 有意义
CROSS_SECTIONAL_FACTORS = {
    "cs_rank_1m",
    "cs_relative_strength",
    "cs_value_residual",
    "gs_ivol_60",
    "gs_ivr_60",
    "value_residual",
    "cube_of_size",
}
# 数据量不足的因子（min_data_count > 天数）
INSUFFICIENT_DATA_FACTORS = {
    "beta",
    "liquidity",
    "liquidity_barra",
    "residual_volatility",
}
# 极慢的因子（因多次 qlib 初始化）
QLIB_FACTOR_PREFIX = "qlib_alpha158_"
# 依赖解析有问题的 champion 因子
CHAMPION_FACTOR_PREFIX = "champion_gen_"


def _should_skip_factor(name: str, count: int) -> str | None:
    """返回跳过原因，None=不跳过。"""
    if name in CROSS_SECTIONAL_FACTORS:
        return "cross_sectional"
    if name in INSUFFICIENT_DATA_FACTORS and count < 252:
        return "insufficient_data"
    if name.startswith(QLIB_FACTOR_PREFIX):
        return "qlib_slow"
    if name.startswith(CHAMPION_FACTOR_PREFIX):
        return "champion"
    return None


_SYMBOLS = [
    "000001.SZ",
    "000002.SZ",
    "000333.SZ",
    "000568.SZ",
    "000651.SZ",
    "000858.SZ",
    "002415.SZ",
    "002475.SZ",
    "002714.SZ",
    "300059.SZ",
    "300750.SZ",
    "600036.SH",
    "600276.SH",
    "600519.SH",
    "600887.SH",
    "600900.SH",
    "601012.SH",
    "601166.SH",
    "601318.SH",
    "601899.SH",
]


def setup():
    DataSourceContext.set_data_source(StorageDataSource())
    for mod in [
        "barra",
        "guosheng",
        "style_quality",
        "financials",
        "style_value",
        "events",
        "northbound",
        "news_factors",
        "style_growth",
        "analyst",
    ]:
        try:
            _import_factor_module(mod)
        except Exception:
            pass


def discover_batch_factors():
    names = FactorRegistry.list_factors()
    if callable(names):
        names = names()
    result = []
    for n in sorted(names):
        try:
            f = FactorRegistry.get(n)
            if f is None:
                continue
            m = getattr(f, "compute_batch", None)
            if m is None:
                continue
            qn = getattr(m, "__qualname__", "")
            if "FactorBase" in qn:
                continue
            result.append((n, f, "_SerialComputeBatchMixin" not in qn))
        except Exception:
            pass
    return result


def test_one(
    factor, name: str, is_vec: bool, symbols: list[str], end_date: str, count: int
) -> dict[str, Any]:
    # Serial compute()
    t0 = time.perf_counter()
    ser = {}
    for sym in symbols:
        try:
            s = factor.compute(sym, end_date=end_date, count=count)
        except Exception:
            s = pd.Series(dtype=float)
        ser[sym] = s if isinstance(s, pd.Series) else pd.Series(dtype=float)
    ser_t = time.perf_counter() - t0

    if all(s.empty for s in ser.values()):
        return {"name": name, "is_vec": is_vec, "error": "serial_all_empty"}

    # compute_batch()
    t0 = time.perf_counter()
    try:
        batch = factor.compute_batch(symbols, end_date=end_date, count=count)
    except Exception as e:
        return {
            "name": name,
            "is_vec": is_vec,
            "error": f"batch_exc:{e}",
            "ser_time": ser_t,
            "batch_time": time.perf_counter() - t0,
        }
    batch_t = time.perf_counter() - t0

    if not isinstance(batch, pd.DataFrame):
        return {
            "name": name,
            "is_vec": is_vec,
            "error": f"batch_type:{type(batch).__name__}",
            "ser_time": ser_t,
            "batch_time": batch_t,
        }
    if batch.empty:
        return {
            "name": name,
            "is_vec": is_vec,
            "error": "batch_empty",
            "ser_time": ser_t,
            "batch_time": batch_t,
        }

    # Compare
    max_ad = 0.0
    max_rd = 0.0
    nan_mm = 0
    total = 0

    for sym in symbols:
        if sym not in ser or sym not in batch.columns:
            continue
        a, b = ser[sym], batch[sym]
        idx = a.index.intersection(b.index)
        if len(idx) == 0:
            continue
        x_raw, y_raw = a.loc[idx].values, b.loc[idx].values
        try:
            x = np.asarray(x_raw, dtype=float)
            y = np.asarray(y_raw, dtype=float)
        except (ValueError, TypeError):
            continue
        total += len(idx)
        na, nb = np.isnan(x), np.isnan(y)
        nan_mm += int((na != nb).sum())
        ok = ~na & ~nb
        if ok.sum() == 0:
            continue
        ad = np.abs(x[ok] - y[ok])
        rd = ad / np.maximum(np.abs(y[ok]), 1e-10)
        max_ad = max(max_ad, float(np.max(ad)))
        max_rd = max(max_rd, float(np.max(rd)))

    return {
        "name": name,
        "is_vec": is_vec,
        "error": None,
        "max_abs_diff": max_ad,
        "max_rel_diff": max_rd,
        "nan_mismatches": nan_mm,
        "total": total,
        "ser_time": ser_t,
        "batch_time": batch_t,
        "speedup": ser_t / batch_t if batch_t > 0 else float("inf"),
    }


def fmt_time(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.0f}ms"
    return f"{s:.2f}s"


def main():
    symbols = _SYMBOLS[:5]
    end_date = "2026-05-20"
    count = 60

    print(f"Symbols: {symbols}")
    print(f"End date: {end_date}, lookback: {count}")
    print("Loading data source & discovering factors...")
    setup()
    factors = discover_batch_factors()
    print(f"Found {len(factors)} factors with compute_batch override.\n")

    results = []
    t_start = time.perf_counter()
    skipped = {
        "cross_sectional": 0,
        "insufficient_data": 0,
        "qlib_slow": 0,
        "champion": 0,
    }
    for i, (name, factor, is_vec) in enumerate(factors, 1):
        skip_reason = _should_skip_factor(name, count)
        if skip_reason:
            if skip_reason == "cross_sectional":
                skipped["cross_sectional"] += 1
            elif skip_reason == "insufficient_data":
                skipped["insufficient_data"] += 1
            elif skip_reason == "qlib_slow":
                skipped["qlib_slow"] += 1
            elif skip_reason == "champion":
                skipped["champion"] += 1
            results.append(
                {"name": name, "is_vec": is_vec, "error": f"skipped_{skip_reason}"}
            )
            print(f"  [{i:3d}/{len(factors)}] [SKIP] {name:<40s} ({skip_reason})")
            continue
        r = test_one(factor, name, is_vec, symbols, end_date, count)
        results.append(r)
        tag = "VEC" if is_vec else "MIX"
        if r["error"]:
            print(f"  [{i:3d}/{len(factors)}] [{tag}] {name:<40s} ⚠️  {r['error']}")
        elif r["max_abs_diff"] < 1e-4:
            print(
                f"  [{i:3d}/{len(factors)}] [{tag}] {name:<40s} ✅  Δ={r['max_abs_diff']:.2e}  "
                f"speedup={r['speedup']:.2f}x"
            )
        else:
            print(
                f"  [{i:3d}/{len(factors)}] [{tag}] {name:<40s} ❌  Δ={r['max_abs_diff']:.2e}  "
                f"nan_mm={r['nan_mismatches']}"
            )
    total_t = time.perf_counter() - t_start

    # ── Report ──
    passed = [r for r in results if r["error"] is None and r["max_abs_diff"] < 1e-4]
    failed = [r for r in results if r["error"] is None and r["max_abs_diff"] >= 1e-4]
    errors = [r for r in results if r["error"] is not None]

    print(f"\n{'=' * 80}")
    print(f"  Batch 因子评估报告")
    print(f"{'=' * 80}")
    print(f"  总因子数:      {len(results)}")
    print(f"  等价通过:      {len(passed)}")
    print(f"  等价失败:      {len(failed)}")
    print(f"  执行出错:      {len(errors)}")
    print(f"  向量化实现:    {sum(1 for r in results if r['is_vec'])}")
    print(f"  混和实现:      {sum(1 for r in results if not r['is_vec'])}")
    print(f"  测试耗时:      {total_t:.1f}s")
    print()

    if failed:
        print(f"  {'─' * 76}")
        print(f"  ❌ 数值不匹配 ({len(failed)}):")
        for r in sorted(failed, key=lambda x: x["max_abs_diff"], reverse=True):
            print(
                f"    {r['name']:<35s} Δ={r['max_abs_diff']:.2e}  "
                f"total={r['total']}  nan_mm={r['nan_mismatches']}"
            )
        print()

    if errors:
        print(f"  {'─' * 76}")
        print(f"  ⚠️  执行出错 ({len(errors)}):")
        for r in errors:
            print(f"    {r['name']:<35s} {r['error']}")
        print(f"\n  ⚠️  以下因子有语法错误 (name 'get_or_create_ctx' is not defined):")
        missing_import = [
            r for r in errors if "get_or_create_ctx" in r.get("error", "")
        ]
        for r in missing_import:
            print(
                f"    {r['name']:<35s} — 需要在 compute_batch 中添加 from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide"
            )
        print()

    # Performance
    vec_pass = [r for r in passed if r["is_vec"]]
    mix_pass = [r for r in passed if not r["is_vec"]]
    print(f"  {'─' * 76}")
    print(f"  性能 (等价通过的因子):")
    print(f"  {'─' * 76}")
    for label, lst in [("向量化", vec_pass), ("混和", mix_pass)]:
        if not lst:
            continue
        su = np.array([r["speedup"] for r in lst])
        print(
            f"  [{label}] n={len(lst)}  avg={np.mean(su):.2f}x  "
            f"med={np.median(su):.2f}x  min={np.min(su):.2f}x  max={np.max(su):.2f}x"
        )
        fast = sum(1 for s in su if s >= 1.2)
        slow = sum(1 for s in su if s < 0.8)
        print(f"              ≥1.2x: {fast}  <0.8x: {slow}")
        if len(lst) <= 15:
            for r in lst:
                sym = (
                    "✅" if r["speedup"] >= 1.2 else "❌" if r["speedup"] < 0.8 else "─"
                )
                print(
                    f"    {sym} {r['name']:<35s}  batch={fmt_time(r['batch_time'])}  "
                    f"serial={fmt_time(r['ser_time'])}  {r['speedup']:.2f}x"
                )
        else:
            top = sorted(lst, key=lambda x: x["speedup"], reverse=True)
            for label2, sub in [("最快10", top[:10]), ("最慢5", top[-5:])]:
                print(f"    ── {label2} ──")
                for r in sub:
                    sym = (
                        "✅"
                        if r["speedup"] >= 1.2
                        else "❌"
                        if r["speedup"] < 0.8
                        else "─"
                    )
                    print(
                        f"    {sym} {r['name']:<35s}  batch={fmt_time(r['batch_time'])}  "
                        f"serial={fmt_time(r['ser_time'])}  {r['speedup']:.2f}x"
                    )
        print()

    # Overall
    all_pass = [r for r in passed]
    if all_pass:
        tv = sum(r["ser_time"] for r in all_pass)
        bv = sum(r["batch_time"] for r in all_pass)
        print(
            f"  总体: serial={tv:.2f}s → batch={bv:.2f}s  (加速 {tv / max(bv, 0.001):.2f}x)"
        )
        if vec_pass:
            tv2 = sum(r["ser_time"] for r in vec_pass)
            bv2 = sum(r["batch_time"] for r in vec_pass)
            print(
                f"  其中向量化: serial={tv2:.2f}s → batch={bv2:.2f}s  ({tv2 / max(bv2, 0.001):.2f}x)"
            )
        if mix_pass:
            tv3 = sum(r["ser_time"] for r in mix_pass)
            bv3 = sum(r["batch_time"] for r in mix_pass)
            print(
                f"  其中混和:   serial={tv3:.2f}s → batch={bv3:.2f}s  ({tv3 / max(bv3, 0.001):.2f}x)"
            )


if __name__ == "__main__":
    main()
