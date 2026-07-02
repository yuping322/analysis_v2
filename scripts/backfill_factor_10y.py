#!/usr/bin/env python3
"""
Phase 3 — 10年因子数据回填

方法:
  1. 跳过已有完整因子的年份 (2024-2026)
  2. 对缺失年份 (2016-2023), 运行 factor_batch pipeline
  3. 计算完后, 导出 CSV 到 data_cache/ml_data/factors_all/
  4. 运行 alpha 分析

用法:
  python3 scripts/backfill_factor_10y.py [--year 2023] [--pool HS300]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd


def check_factor_status() -> dict:
    """检查各年份的因子状态"""
    status = {}
    for y in range(2016, 2027):
        year_dir = Path(f"data_cache/factors/{y}")
        has_data = False
        has_full = False
        n_dates = 0

        if year_dir.exists():
            dates = sorted(year_dir.iterdir())
            n_dates = len(dates)
            has_data = n_dates > 0

            if has_data:
                first_date = dates[0]
                fp = first_date / "factors.parquet" if isinstance(first_date, Path) else Path()
                if fp.exists():
                    try:
                        df = pd.read_parquet(fp)
                        if len(df.columns) > 100:
                            has_full = True
                    except Exception:
                        pass

        status[y] = {
            "has_data": has_data,
            "has_full": has_full,
            "n_dates": n_dates,
            "market_ok": Path(f"data_cache/market_data/daily/stock_daily/date={y}-01-03").exists(),
        }
    return status


def backfill_year(year: int, pool: str = "HS300") -> bool:
    """为指定年份运行 factor_batch"""
    print(f"\n{'='*60}")
    print(f"  正在回填 {year} 年因子...")
    print(f"  股票池: {pool}")
    print(f"{'='*60}")

    # 确定起止日期
    start = f"{year}-01-03"
    end = f"{year}-12-29"

    # 检查市场数据
    test_date = Path(f"data_cache/market_data/daily/stock_daily/date={year}-01-03")
    if not test_date.exists():
        print(f"  ⚠️ {year} 年无市场数据, 跳过")
        return False

    cmd = [
        sys.executable, "-m", "analysis_v2.factor_batch",
        "--start-date", start,
        "--end-date", end,
        "--pool", pool,
        "--categories", "style,momentum,quality,volatility,value,liquidity,growth,analyst,accounting,cashflow,efficiency",
        "--chunk-days", "30",
        "--workers", "4",
    ]

    print(f"  命令: {' '.join(cmd)}")
    print(f"  启动时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  预计耗时: 30-120 分钟")
    print()

    try:
        t0 = time.time()
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=7200, cwd="."
        )
        elapsed = time.time() - t0

        print(f"  耗时: {elapsed:.0f}s")
        print(f"  退出码: {result.returncode}")

        if result.returncode == 0:
            print(f"  ✅ {year} 年因子计算成功!")
            _export_year_csv(year)
            return True
        else:
            print(f"  ❌ 计算失败")
            if result.stderr:
                print(f"  stderr (最后500字): {result.stderr[-500:]}")
            return False

    except subprocess.TimeoutExpired:
        print(f"  ❌ 超时 (7200s)")
        return False
    except Exception as e:
        print(f"  ❌ 异常: {e}")
        return False


def backfill_with_proxy_approach(year: int) -> bool:
    """备选方案: 直接计算代理列 (快速但结果有限)"""
    print(f"\n{'='*60}")
    print(f"  方案B: 快速计算 {year} 年代理因子")
    print(f"{'='*60}")

    # 从 market_data 读取 OHLCV + volume + 估值数据
    # 计算技术类代理列 + 读取已有财务数据
    # ...
    print("  此方案待实现。")
    print("  建议先使用 factor_batch 方案。")
    return False


def _export_year_csv(year: int):
    """将 parquet 格式的因子导出为 CSV (兼容 historical_dim_alpha.py)"""
    print(f"  导出 CSV...")
    year_dir = Path(f"data_cache/factors/{year}")
    if not year_dir.exists():
        return

    dates = sorted(year_dir.iterdir())
    if not dates:
        return

    out_dir = Path(f"data_cache/ml_data/factors_all/{year}")
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    for i, date_dir in enumerate(dates):
        if i % 30 == 0:
            print(f"    [{i}/{len(dates)}] 导出中...")
        fp = date_dir / "factors.parquet"
        if fp.exists():
            try:
                df = pd.read_parquet(fp)
                dfs.append(df)
            except Exception:
                pass

    if dfs:
        full = pd.concat(dfs, ignore_index=True)
        csv_path = out_dir / f"factors_{year}_full.csv"
        full.to_csv(csv_path, index=False)
        print(f"    ✅ 已导出: {csv_path} ({len(full):,} 行, {len(full.columns)} 列)")
    else:
        print(f"    ⚠️ 无数据可导出")


def main():
    parser = argparse.ArgumentParser(description="10年因子数据回填")
    parser.add_argument("--year", type=int, default=None, help="指定回填年份, 默认所有缺失年份")
    parser.add_argument("--pool", default="HS300", help="股票池 (默认 HS300)")
    parser.add_argument("--fast", action="store_true", help="快速模式: 使用代理方案")
    args = parser.parse_args()

    status = check_factor_status()

    print("\n因子数据状态:")
    print(f"  {'年份':<6s} {'有数据':>6s} {'完整因子':>8s} {'交易日':>6s} {'市场数据':>8s}")
    print("  " + "-" * 40)
    for y, s in sorted(status.items()):
        print(f"  {y:<6d} {'✅' if s['has_data'] else '❌':>6s} "
              f"{'✅' if s['has_full'] else '❌':>8s} "
              f"{s['n_dates']:>6d} {'✅' if s['market_ok'] else '❌':>8s}")

    if args.year:
        years_to_run = [args.year]
    else:
        years_to_run = [y for y in sorted(status) if not status[y]["has_full"] and status[y]["market_ok"]]
        years_to_run = [y for y in years_to_run if y < 2024]  # Skip 2024+

    if not years_to_run:
        print("\n✅ 所有年份已有完整因子数据!")
        return

    print(f"\n需要回填: {years_to_run}")

    for year in years_to_run:
        if args.fast:
            backfill_with_proxy_approach(year)
        else:
            success = backfill_year(year, args.pool)
            if not success and not args.fast:
                print(f"  切换到方案B...")
                backfill_with_proxy_approach(year)

    print("\n✅ 回填完成")


if __name__ == "__main__":
    main()
