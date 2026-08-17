"""S0: Data scaffold for conditional IC explorer.

验证所有数据可加载，不修改核心代码。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 确保 analysis_v2 可 import
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd

from analysis_v2.core import FactorCache
from analysis_v2.core.config import FACTOR_CACHE_DIR


def check_factor_cache_layout():
    """列出可用因子缓存目录，验证 factor 数量级合理。"""
    if not FACTOR_CACHE_DIR.exists():
        print(f"[ERR] FACTOR_CACHE_DIR 不存在: {FACTOR_CACHE_DIR}")
        return
    n_dirs = sum(1 for p in FACTOR_CACHE_DIR.iterdir() if p.is_dir())
    print(f"[OK] FACTOR_CACHE_DIR    : {FACTOR_CACHE_DIR}")
    print(f"     factor subdirs     : {n_dirs}")


def check_meta_panels(start: str, end: str) -> None:
    cache = FactorCache()
    print("\n=== Meta panels ===")
    for table in ("stock_valuation", "stock_daily", "industry"):
        try:
            panel = cache.load_meta_panel(table, start=start, end=end)
            if panel is None:
                print(f"[--] {table:<20} : None")
                continue
            if isinstance(panel, dict):
                keys = list(panel.keys())[:3]
                sample = panel[keys[0]] if keys else None
                shape = sample.shape if sample is not None else None
                print(f"[OK] {table:<20} : dict[{len(panel)}]  sample shape={shape}")
            elif isinstance(panel, pd.DataFrame):
                print(f"[OK] {table:<20} : DataFrame shape={panel.shape}")
                print(f"     columns: {list(panel.columns)[:10]}")
            else:
                print(f"[??] {table:<20} : {type(panel)}")
        except Exception as e:
            print(f"[ERR] {table:<20} : {type(e).__name__}: {e}")


def check_market_panel(start: str, end: str) -> None:
    cache = FactorCache()
    try:
        panel = cache.load_market_panel(start=start, end=end)
        if panel is None:
            print("[--] market_panel None")
            return
        if isinstance(panel, dict):
            print(f"[OK] market_panel       : dict keys={list(panel.keys())[:6]}")
            for k, v in list(panel.items())[:3]:
                if isinstance(v, pd.DataFrame):
                    print(f"     {k:<10} shape={v.shape}  cols={list(v.columns)[:5]}")
        else:
            print(f"[OK] market_panel       : {type(panel)}")
    except Exception as e:
        print(f"[ERR] market_panel       : {type(e).__name__}: {e}")


def check_factor_load(factor_name: str, start: str, end: str) -> None:
    cache = FactorCache()
    try:
        df = cache.get(factor_name, start=start, end=end)
        if df is None or df.empty:
            print(f"[--] factor {factor_name:<25} : empty")
            return
        print(f"[OK] factor {factor_name:<25} : shape={df.shape}")
    except Exception as e:
        print(f"[ERR] factor {factor_name:<25} : {type(e).__name__}: {e}")


def main():
    start, end = "2024-01-01", "2026-07-31"

    print("=" * 70)
    print("S0: Conditional IC Explorer - Data Scaffold")
    print("=" * 70)
    print(f"window: {start} ~ {end}\n")

    check_factor_cache_layout()
    check_meta_panels(start, end)
    check_market_panel(start, end)

    print("\n=== Sample factor load ===")
    for f in ("cr_20", "bear_power", "emac_60", "mom20", "talib_rsi_14"):
        check_factor_load(f, start, end)

    print("\n=== with_returns ===")
    cache = FactorCache()
    try:
        factors, returns = cache.with_returns(
            ["cr_20", "bear_power"], start=start, end=end
        )
        if isinstance(factors, dict):
            print(f"[OK] factors dict keys: {list(factors.keys())}")
            for k, v in factors.items():
                print(
                    f"     {k:<20} shape={v.shape if hasattr(v, 'shape') else type(v)}"
                )
        if returns is not None:
            print(
                f"[OK] returns shape={returns.shape if hasattr(returns, 'shape') else type(returns)}"
            )
    except Exception as e:
        print(f"[ERR] with_returns: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
