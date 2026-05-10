"""因子计算性能基准测试

测试目标:
1. Batch向量化因子 (297个) 的计算时间
2. FactorRegistry注册因子 (747个) 的计算时间
3. 数据加载时间
4. 各环节占比分析
"""
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
import numpy as np
from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.data.session_cache import SessionDataSource
from analysis_v2.data.storage import StorageDataSource
from analysis_v2.factors.base import FactorRegistry
from analysis_v2.factor_compute.computer import (
    _BATCH_COMPUTABLE_FACTORS,
    _BatchCollector,
)
from analysis_v2.factors.batch_compute import (
    compute_ma, compute_ema, compute_rsi, compute_macd,
    compute_kdj, compute_boll, compute_atr, compute_roc,
)


def get_symbols(n=50):
    """获取前n个股票代码"""
    sym_file = Path(__file__).parent / "analysis_v2/core/all_symbols.txt"
    with open(sym_file) as f:
        return [line.strip() for line in f if line.strip()][:n]


def benchmark():
    DATA_DIR = str(CACHE_DIR / "market_data")
    TEST_DATE = "2026-05-08"

    print("=" * 60)
    print("因子计算性能基准测试")
    print("=" * 60)

    symbols = get_symbols(50)
    print(f"\n测试参数:")
    print(f"  日期: {TEST_DATE}")
    print(f"  股票数: {len(symbols)}")
    print(f"  Batch因子数: {len(_BATCH_COMPUTABLE_FACTORS)}")
    print(f"  FactorRegistry因子数: {len(FactorRegistry.list_factors())}")

    # 初始化数据源
    t0 = time.time()
    base_ds = StorageDataSource(DATA_DIR)
    session = SessionDataSource(base_ds, symbols, end_date=TEST_DATE)
    DataSourceContext.set_data_source(session)
    init_time = time.time() - t0
    print(f"\n数据源初始化: {init_time:.2f}s")

    # ====== 1. 数据加载时间 ======
    t_data = time.time()
    ds = DataSourceContext.get_data_source()
    raw = ds.get_stock_daily(symbols, start_date="2025-05-01", end_date=TEST_DATE)
    data_load_time = time.time() - t_data

    if isinstance(raw, pd.DataFrame):
        daily = raw
    else:
        dfs = [v for v in raw.values() if isinstance(v, pd.DataFrame) and not v.empty]
        daily = pd.concat(dfs) if dfs else pd.DataFrame()

    daily_rows = len(daily)
    daily_cols = len(daily.columns)
    print(f"\n[1] 数据加载: {data_load_time:.2f}s")
    print(f"    数据量: {daily_rows} 行 x {daily_cols} 列")

    # ====== 2. Batch核心因子计算测试 ======
    print(f"\n[2] Batch向量化核心因子计算测试...")

    t_batch_core = time.time()
    # MA
    ma_df = compute_ma(daily, windows=[5, 10, 20, 60, 120])
    # EMA
    ema_df = compute_ema(daily, span=5)
    ema12_df = compute_ema(daily, span=12)
    ema26_df = compute_ema(daily, span=26)
    # RSI
    rsi_df = compute_rsi(daily, windows=[6, 14])
    # MACD
    macd_df = compute_macd(daily)
    # KDJ
    kdj_df = compute_kdj(daily)
    # Bollinger
    boll_df = compute_boll(daily)
    # ATR
    atr_df = compute_atr(daily, window=14)
    # ROC
    roc6_df = compute_roc(daily, window=6)
    roc12_df = compute_roc(daily, window=12)
    roc20_df = compute_roc(daily, window=20)

    batch_core_time = time.time() - t_batch_core
    core_factor_count = (
        5 + 3 + 2 + 3 + 3 + 4 + 1 + 3
    )  # ma5个 + ema3个 + rsi2个 + macd3个 + kdj3个 + boll4个 + atr1个 + roc3个 = 24个

    print(f"    核心Batch因子: {core_factor_count} 个")
    print(f"    计算时间: {batch_core_time:.2f}s")

    # ====== 3. Batch因子计算 (使用BatchCollector) ======
    print(f"\n[3] Batch因子计算 (使用BatchCollector)...")

    t_batch = time.time()
    result = _BatchCollector(daily[["date", "symbol"]].copy())

    ma_df = compute_ma(daily, windows=[5, 10, 20, 60, 120])
    for w in [5, 10, 20, 60, 120]:
        if f"ma_{w}" in ma_df.columns:
            result[f"ma_{w}"] = ma_df[f"ma_{w}"]

    ema5_df = compute_ema(daily, span=5)
    if "ema_5" in ema5_df.columns:
        result["ema_5"] = ema5_df["ema_5"]

    rsi_df = compute_rsi(daily, windows=[6, 14])
    for w in [6, 14]:
        if f"rsi_{w}" in rsi_df.columns:
            result[f"rsi_{w}"] = rsi_df[f"rsi_{w}"]

    macd_df = compute_macd(daily)
    for col in ["macd_dif", "macd_dea", "macd_hist"]:
        if col in macd_df.columns:
            result[col] = macd_df[col]

    kdj_df = compute_kdj(daily)
    for col in ["kdj_k", "kdj_d", "kdj_j"]:
        if col in kdj_df.columns:
            result[col] = kdj_df[col]

    boll_df = compute_boll(daily)
    for col in ["boll_up", "boll", "boll_down", "boll_width"]:
        if col in boll_df.columns:
            result[col] = boll_df[col]

    atr_df = compute_atr(daily, window=14)
    if "atr_14" in atr_df.columns:
        result["atr_14"] = atr_df["atr_14"]

    batch_time = time.time() - t_batch

    print(f"    测试Batch因子: 20 个")
    print(f"    计算时间: {batch_time:.2f}s")

    # ====== 4. FactorRegistry因子计算 (样本) ======
    print(f"\n[4] FactorRegistry注册因子计算 (样本50个)...")

    all_fr_factors = FactorRegistry.list_factors()
    # 过滤掉batch已覆盖的类别
    batch_cats = {"technical", "volume", "momentum", "volatility", "return_derived"}
    fr_only = [f for f in all_fr_factors
               if FactorRegistry.get(f).category not in batch_cats][:50]

    t_fr = time.time()
    fr_result = FactorRegistry.compute_factors_batch(
        names=fr_only,
        symbols=symbols,
        end_date=TEST_DATE,
        count=250,
        _serial=True,
    )
    fr_time = time.time() - t_fr

    fr_rows = 0
    fr_cols = 0
    for name, df in fr_result.items():
        if isinstance(df, pd.DataFrame) and not df.empty:
            fr_rows = max(fr_rows, len(df))
            fr_cols += len([c for c in df.columns if c not in ("date", "symbol")])

    print(f"    FactorRegistry因子: {len(fr_only)} 个")
    print(f"    计算时间: {fr_time:.2f}s")
    print(f"    输出: {fr_rows} 行 x {fr_cols} 列")

    # ====== 5. 时间占比分析 ======
    print("\n" + "=" * 60)
    print("时间占比分析")
    print("=" * 60)

    total_batch = data_load_time + batch_core_time
    if total_batch > 0:
        print(f"\nBatch核心因子 ({core_factor_count}个):")
        print(f"  数据加载: {data_load_time:.2f}s ({data_load_time/total_batch*100:.1f}%)")
        print(f"  计算: {batch_core_time:.2f}s ({batch_core_time/total_batch*100:.1f}%)")

    # 外推全部297个Batch因子
    batch_297_est = (batch_core_time / core_factor_count) * len(_BATCH_COMPUTABLE_FACTORS)
    print(f"\n  预估全部 {len(_BATCH_COMPUTABLE_FACTORS)} 个Batch因子: {batch_297_est:.1f}s")

    print("\n" + "=" * 60)
    print("FactorRegistry因子外推 (基于50个样本)")
    print("=" * 60)

    fr_total_est = (fr_time / 50) * len(all_fr_factors)
    print(f"  50个因子耗时: {fr_time:.2f}s")
    print(f"  预估全部 {len(all_fr_factors)} 个因子: {fr_total_est:.1f}s ({fr_total_est/60:.1f}min)")

    # ====== 6. 单因子平均时间 ======
    print("\n" + "=" * 60)
    print("单因子平均计算时间")
    print("=" * 60)

    print(f"  Batch核心因子平均: {batch_core_time/core_factor_count*1000:.2f}ms/个")
    print(f"  FR因子平均: {fr_time/len(fr_only)*1000:.2f}ms/个")

    print("\n" + "=" * 60)
    print("结论")
    print("=" * 60)

    ratio = fr_total_est / batch_297_est if batch_297_est > 0 else 0
    print(f"  Batch因子 ({len(_BATCH_COMPUTABLE_FACTORS)}个) 预估: {batch_297_est:.1f}s")
    print(f"  FR因子 ({len(all_fr_factors)}个) 预估: {fr_total_est:.1f}s ({fr_total_est/60:.1f}min)")
    print(f"  FR/Batch 耗时比: {ratio:.1f}x")

    if ratio > 5:
        print("\n  ⚠ FactorRegistry因子计算是主要瓶颈")
    elif ratio > 2:
        print("\n  ⚠ FactorRegistry因子计算时间较长")
    else:
        print("\n  ✓ 两者耗时相对均衡")

    return {
        "data_load_time": data_load_time,
        "batch_core_time": batch_core_time,
        "batch_297_est": batch_297_est,
        "fr_time": fr_time,
        "fr_count": len(fr_only),
        "fr_total_est": fr_total_est,
        "daily_rows": daily_rows,
    }


if __name__ == "__main__":
    benchmark()