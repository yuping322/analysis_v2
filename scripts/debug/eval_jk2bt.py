"""
JK2BT 因子评测脚本 — 实时计算 + evaluate_factors
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from analysis_v2.api import evaluate_factors
from analysis_v2.core.config import TEMP_EVALUATION_DIR
from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.factors import FactorRegistry

FACTOR_NAMES = [
    "team_coin_cond_mom",
    "cpv_pv_corr",
    "cgo_capital_gain_overhang",
    "jk2bt_alpha191_006",
    "jk2bt_alpha191_015",
    "jk2bt_alpha191_026",
]

COMPARISON_FACTORS = [
    "pv_corr_10d",
    "prod_pv_neg_corr_10d",
    "capital_gain_overhang",
    "momentum_decomposition",
    "prod_amt_std",
    "prod_volume_amplitude",
]

START = "2024-01-01"
END = "2026-07-03"


def _list_symbols() -> list[str]:
    """Get a list of stock symbols from market data panel."""
    cache = FactorCache()
    market = cache.load_market_panel(start=START, end=END)
    close = market.get("close")
    if close is not None and not close.empty:
        all_syms = list(close.columns)
        all_syms.sort()
        return all_syms[:500]
    return []


def compute_factor_panels(
    symbols: list[str],
    count: int = 520,
) -> dict[str, pd.DataFrame]:
    panels: dict[str, pd.DataFrame] = {}
    for name in FACTOR_NAMES:
        t0 = time.time()
        print(f"  Computing {name} ...", end=" ", flush=True)
        factor = FactorRegistry.get(name)
        try:
            df = factor.compute_batch(
                symbols,
                end_date=END,
                start_date=START,
                count=count,
                serial=True,
            )
            if df.empty:
                print("EMPTY")
                continue
            panels[name] = df
            print(f"{df.shape}")
        except Exception as e:
            print(f"ERROR: {e}")
        print(f"    ({time.time() - t0:.1f}s)")
    return panels


def load_comparison_panels() -> dict[str, pd.DataFrame]:
    panels: dict[str, pd.DataFrame] = {}
    cache = FactorCache()
    for name in COMPARISON_FACTORS:
        print(f"  Loading {name} ...", end=" ", flush=True)
        try:
            df = cache.get(name, start=START, end=END)
            if df is None or df.empty:
                print("EMPTY")
                continue
            panels[name] = df
            print(f"{df.shape}")
        except Exception as e:
            print(f"ERROR: {e}")
    return panels


def main():
    t0 = time.time()
    print("=" * 60)
    print("JK2BT 因子评测")
    print(f"时间范围: {START} ~ {END}")
    print("=" * 60)

    print("\n[Phase 0] 列出可用股票...")
    symbols = _list_symbols()
    print(f"  股票数量: {len(symbols)}")

    print(f"\n[Phase 1] 计算 JK2BT 因子面板 ({len(FACTOR_NAMES)} factors)...")
    jk2bt_panels = compute_factor_panels(symbols)
    if not jk2bt_panels:
        print("  ❌ 所有因子计算为空，尝试调试...")
        factor = FactorRegistry.get("team_coin_cond_mom")
        sml = symbols[:5]
        df = factor.compute_batch(sml, end_date=END, start_date=START, count=520, serial=True)
        print(f"  5 symbols result: {df.shape if not df.empty else 'EMPTY'}")

    print(f"\n[Phase 2] 加载对比因子面板...")
    comparison_panels = load_comparison_panels()

    print("\n[Phase 3] 加载行情数据...")
    cache = FactorCache()
    try:
        market = cache.load_market_panel(START, END)
        close_panel = market.get("close", pd.DataFrame())
        print(f"  close panel: {close_panel.shape}")
    except Exception as e:
        print(f"  ERROR: {e}")
        close_panel = pd.DataFrame()

    all_panels = {**jk2bt_panels, **comparison_panels}
    if not all_panels:
        print("\n❌ 没有可评估的因子面板")
        return

    print(f"\n[Phase 4] 全面因子评估 ({len(all_panels)} factors)...")
    result = evaluate_factors(
        all_panels, close_panel=close_panel, min_dates=10, top_n=20, skip_deep=False,
    )

    em = result.get("enhanced_metrics", pd.DataFrame())
    if not em.empty:
        jk2bt_in_em = [n for n in FACTOR_NAMES if n in em["factor"].values]
        print(f"\n=== IC 评估结果 (JK2BT: {len(jk2bt_in_em)}/{len(FACTOR_NAMES)}) ===")
        ic_cols = [
            c for c in em.columns
            if c in ("factor", "n_dates", "ic_mean", "ic_std", "ic_ir", "ic_pos_ratio")
        ]
        display = em[ic_cols].copy()
        for col in display.select_dtypes(include="float").columns:
            display[col] = display[col].round(4)
        print(display.to_string(index=False))
        print()

    if "correlation" in result:
        corr = result["correlation"]
        if isinstance(corr, pd.DataFrame) and not corr.empty:
            jk2bt_ok = [n for n in FACTOR_NAMES if n in corr.columns]
            cmp_ok = [n for n in COMPARISON_FACTORS if n in corr.columns]
            subset = jk2bt_ok + [c for c in cmp_ok[:6] if c in corr.columns]
            if subset:
                print("\n=== 因子相关性矩阵 (JK2BT vs 对比因子) ===")
                sub_corr = corr.loc[subset, subset]
                print(sub_corr.round(4).to_string())

    output_dir = TEMP_EVALUATION_DIR / "jk2bt_factors"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "jk2bt_eval_result.json", "w") as f:
        dump_result = {}
        if not em.empty:
            dump_result["enhanced_metrics"] = em.round(6).to_dict(orient="records")
        if "correlation" in result and isinstance(result["correlation"], pd.DataFrame):
            dump_result["correlation"] = result["correlation"].round(6).to_dict()
        json.dump(dump_result, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n结果已保存到: {output_dir}")

    elapsed = time.time() - t0
    print(f"\n总耗时: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
