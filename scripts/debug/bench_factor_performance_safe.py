#!/usr/bin/env python3
"""
因子计算性能基准测试（轻量快速版）
所有输出写入 data_cache/temp/factor_bench/，不污染线上因子

目标：5分钟内完成，给出关键性能数据
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

# ── 0. 安全设置 ──────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMP_BENCH_DIR = PROJECT_ROOT / "data_cache" / "temp" / "factor_bench"
TEMP_BENCH_DIR.mkdir(parents=True, exist_ok=True)

# 先 patch config
import analysis_v2.core.config as _config

_config.FACTOR_CACHE_DIR = TEMP_BENCH_DIR

# 清理缓存确保 patch 生效
for mod_name in list(sys.modules.keys()):
    if any(k in mod_name for k in ("factor_compute", "factors", "data", "core.cache")):
        del sys.modules[mod_name]

# ── 1. 导入 ──────────────────────────────────────────────────────
import duckdb
import numpy as np

from analysis_v2.core.config import CACHE_DIR, FACTOR_CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factor_compute.computer import (
    _BATCH_COMPUTABLE_FACTORS,
    FactorComputer,
)
from analysis_v2.factor_compute.config import get_dynamic_factors

assert str(FACTOR_CACHE_DIR) == str(TEMP_BENCH_DIR)
print(f"✅ 安全模式: {FACTOR_CACHE_DIR}")

TEST_DATE = "2026-05-13"
DATA_DIR = str(CACHE_DIR / "market_data")
RESULTS_FILE = TEMP_BENCH_DIR / "results.json"

# ── 2. 获取样本股票 ──────────────────────────────────────────────
def get_symbols(n: int) -> list[str]:
    base = str(Path(DATA_DIR) / "daily" / "stock_daily")
    con = duckdb.connect()
    try:
        df = con.execute(f"""
            SELECT DISTINCT symbol FROM '{base}/**/*.parquet'
            WHERE date = '{TEST_DATE}' ORDER BY symbol
        """).fetchdf()
    finally:
        con.close()
    symbols = df["symbol"].unique().tolist()
    if n >= len(symbols):
        return symbols
    indices = np.linspace(0, len(symbols) - 1, n, dtype=int)
    return [symbols[i] for i in indices]


# ── 3. 核心测试 ──────────────────────────────────────────────────
def run_single(symbols: list[str]) -> dict:
    """跑一次完整计算，返回各阶段耗时"""
    gc.collect()
    t0_total = time.perf_counter()

    # 初始化
    t0 = time.perf_counter()
    base_ds = StorageDataSource(DATA_DIR)
    t_storage = time.perf_counter() - t0

    # Session 预加载（性能核心）
    t0 = time.perf_counter()
    session = SessionDataSource(base_ds, symbols, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)
    t_session = time.perf_counter() - t0

    # 计算
    t0 = time.perf_counter()
    computer = FactorComputer()
    result = computer.compute(TEST_DATE, symbols)
    t_compute = time.perf_counter() - t0

    total = time.perf_counter() - t0_total

    # 恢复
    DataSourceContext.set_data_source(base_ds)

    return {
        "symbols": len(symbols),
        "total_sec": round(total, 2),
        "storage_init_sec": round(t_storage, 2),
        "session_init_sec": round(t_session, 2),
        "compute_sec": round(t_compute, 2),
        "factors": len([c for c in result.df.columns if c not in ("date", "symbol")]),
        "rows": len(result.df),
    }


# ── 4. Batch vs FR 拆解 ──────────────────────────────────────────
def test_path_breakdown(symbols: list[str]) -> dict:
    all_factors = get_dynamic_factors()
    batch_factors = [f for f in all_factors if f in _BATCH_COMPUTABLE_FACTORS]
    fr_factors = [f for f in all_factors if f not in _BATCH_COMPUTABLE_FACTORS]

    gc.collect()

    # Batch 路径
    t0 = time.perf_counter()
    comp = FactorComputer(factor_names=batch_factors)
    comp.compute(TEST_DATE, symbols)
    t_batch = time.perf_counter() - t0

    # FR 路径（只测30个最慢的样本）
    fr_sample = fr_factors[:30]
    t0 = time.perf_counter()
    comp2 = FactorComputer(factor_names=fr_sample)
    comp2.compute(TEST_DATE, symbols)
    t_fr = time.perf_counter() - t0

    return {
        "batch_count": len(batch_factors),
        "batch_sec": round(t_batch, 2),
        "batch_ms_per_factor": round(t_batch / len(batch_factors) * 1000, 2),
        "fr_count": len(fr_sample),
        "fr_sec": round(t_fr, 2),
        "fr_ms_per_factor": round(t_fr / len(fr_sample) * 1000, 2),
        "speedup": round(t_fr / t_batch, 1) if t_batch else 0,
    }


# ── 5. 主程序 ────────────────────────────────────────────────────
def main():
    print(f"\n{'='*70}")
    print(f"因子计算性能测试 | 日期: {TEST_DATE}")
    print(f"{'='*70}")

    # 5.1 Batch size 测试
    sizes = [5, 10, 25, 50, 100]
    print(f"\n[1/2] Batch Size 测试: {sizes}")
    print(f"{'Stocks':>8} {'Total(s)':>10} {'Storage':>10} {'Session':>10} {'Compute':>10} {'Factors':>8} {'Rows':>8}")
    print("-" * 70)

    batch_results = []
    for n in sizes:
        syms = get_symbols(n)
        try:
            r = run_single(syms)
            batch_results.append(r)
            print(f"{r['symbols']:>8} {r['total_sec']:>10.2f} {r['storage_init_sec']:>10.2f} "
                  f"{r['session_init_sec']:>10.2f} {r['compute_sec']:>10.2f} "
                  f"{r['factors']:>8} {r['rows']:>8}")
        except Exception as e:
            print(f"{n:>8} ERROR: {e}")
            batch_results.append({"symbols": n, "error": str(e)})

    # 5.2 缩放分析
    print(f"\n{'='*70}")
    print("缩放效率")
    print(f"{'='*70}")
    valid = [r for r in batch_results if "total_sec" in r]
    if len(valid) >= 2:
        base_n, base_t = valid[0]["symbols"], valid[0]["total_sec"]
        print(f"{'Stocks':>8} {'Total(s)':>10} {'PerStock(ms)':>14} {'Efficiency':>12}")
        print("-" * 50)
        for r in valid:
            n, t = r["symbols"], r["total_sec"]
            ideal = n / base_n
            actual = t / base_t
            eff = ideal / actual * 100
            print(f"{n:>8} {t:>10.2f} {t/n*1000:>14.1f} {eff:>11.1f}%")

    # 5.3 路径拆解
    print(f"\n{'='*70}")
    print("[2/2] Batch vs FR 路径拆解 (50只股票)")
    print(f"{'='*70}")
    syms_50 = get_symbols(50)
    pb = test_path_breakdown(syms_50)
    print(f"  Batch: {pb['batch_count']} 因子 × {pb['batch_sec']}s "
          f"({pb['batch_ms_per_factor']}ms/因子)")
    print(f"  FR:    {pb['fr_count']} 因子 × {pb['fr_sec']}s "
          f"({pb['fr_ms_per_factor']}ms/因子)")
    print(f"  Batch 加速比: {pb['speedup']}x")

    # 保存
    final = {
        "date": TEST_DATE,
        "output_dir": str(FACTOR_CACHE_DIR),
        "batch_results": batch_results,
        "path_breakdown": pb,
    }
    with open(RESULTS_FILE, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n✅ 结果已保存: {RESULTS_FILE}")


if __name__ == "__main__":
    main()
