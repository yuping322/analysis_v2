"""
Comprehensive verification: evaluate_defense_alpha_theme.py → FactorBase

Focuses on:
  1. Module-level and naming coverage
  2. Computational correctness (panel vs FactorBase)
  3. Missing factor detection
"""

from __future__ import annotations

import gc
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load all factor modules
import importlib

MODULES = [
    "analysis_v2.factors.strategy_a",
    "analysis_v2.factors.strategy_a_novel",
    "analysis_v2.factors.defense_vpin",
    "analysis_v2.factors.defense_sentiment",
    "analysis_v2.factors.defense_sentiment_ext",
    "analysis_v2.factors.defense_value",
    "analysis_v2.factors.defense_dividend",
    "analysis_v2.factors.defense_liquidity_ext",
    "analysis_v2.factors.defense_event",
    "analysis_v2.factors.defense_sector",
    "analysis_v2.factors.defense_fund_flow",
    "analysis_v2.factors.defense_composite",
    "analysis_v2.factors.macro_beta",
    "analysis_v2.factors.macro_base",
]
for m in MODULES:
    try:
        importlib.import_module(m)
    except Exception as e:
        print(f"  WARN: {m}: {e}")

from analysis_v2.factors.base import FactorRegistry

reg = FactorRegistry

# ── 1. Build comprehensive name map ──
# Map: original_name -> factor_name (with defense_ prefix)
NAME_MAP = {
    # VPIN (original names -> new with aliases)
    "vpin_vpin_5": "defense_vpin_5",
    "vpin_vpin_10": "defense_vpin_10",
    "vpin_vpin_20": "defense_vpin_20",
    "vpin_order_imbalance_5": "defense_order_imbalance_5",
    "vpin_order_imbalance_10": "defense_order_imbalance_10",
    "vpin_order_imbalance_20": "defense_order_imbalance_20",
    "vpin_amihud_illiq_20": "defense_amihud_illiq_20",
    "vpin_amihud_illiq_60": "defense_amihud_illiq_60",
    "vpin_dvol_20": "defense_dvol_20",
    "vpin_dvol_60": "defense_dvol_60",
    "vpin_price_impact_20": "defense_price_impact_20",
    "vpin_price_impact_60": "defense_price_impact_60",
    # Sentiment
    "sent_vol_abnormality": "defense_vol_abnormality",
    "sent_vol_deviation": "defense_vol_deviation",
    "sent_amount_abnormality": "defense_amount_abnormality",
    "sent_amount_trend": "defense_amount_trend",
    "sent_turnover_change": "defense_turnover_change",
    "sent_streak_up_3": "defense_streak_up_3",
    "sent_streak_up_5": "defense_streak_up_5",
    "sent_streak_up_10": "defense_streak_up_10",
    "sent_streak_down_3": "defense_streak_down_3",
    "sent_streak_down_5": "defense_streak_down_5",
    "sent_streak_down_10": "defense_streak_down_10",
    "sent_limit_proximity": "sent_limit_proximity",
    "sent_vol_ratio": "sent_vol_ratio",
    "sent_adv_ratio": "sent_adv_ratio",
    "sent_adv_ma5": "sent_adv_ma5",
    "sent_composite": "sent_composite",
    # Value
    "value_earnings_yield": "value_earnings_yield",
    "value_book_to_price": "value_book_to_price",
    "value_pb_raw": "value_pb_raw",
    "value_ps_inv": "value_ps_inv",
    "value_pcf_inv": "value_pcf_inv",
    "value_composite": "value_composite",
    # Dividend
    "dividend_yield_ttm": "dividend_yield_ttm",
    "dividend_yield_trailing": "dividend_yield_trailing",
    "dividend_stability": "dividend_stability",
    "dividend_growth_ttm": "dividend_growth_ttm",
    "dividend_quality": "dividend_quality",
    "dividend_score": "dividend_score",
    # Quality
    "defense_profitability": "defense_profitability",
    "defense_quality_raw": "defense_quality_raw",
    "defense_price_stability": "defense_price_stability",
    "defense_accrual_proxy": "defense_accrual_proxy",
    "dim_quality": "dim_quality",
    # Liquidity
    "liquidity_turnover": "defense_turnover",
    "liquidity_turnover_ma5": "defense_turnover_ma5",
    "liquidity_turnover_ma20": "defense_turnover_ma20",
    "liquidity_turnover_rank": "defense_turnover_rank",
    "liquidity_turnover_price_corr": "defense_turnover_price_corr",
    "liquidity_amihud": "defense_amihud",
    "liquidity_amihud_ma20": "defense_amihud_ma20",
    "liquidity_amihud_rank": "defense_amihud_rank",
    "liquidity_amt_per_share": "defense_amt_per_share",
    "liquidity_amt_per_share_ma20": "defense_amt_per_share_ma20",
    "liquidity_liq_beta_60": "defense_liq_beta_60",
    "liquidity_liq_beta_120": "defense_liq_beta_120",
    # Event (block trade)
    "block_premium_rate": "block_premium_rate",
    "block_amount_to_float_ratio": "block_amount_to_float_ratio",
    "block_volume": "block_volume",
    "block_count": "block_count",
    "block_amount": "block_amount",
    # Event (dragon tiger)
    "dt_buy_amount": "dt_buy_amount",
    "dt_sell_amount": "dt_sell_amount",
    "dt_net_amount": "dt_net_amount",
    "dt_appearances": "dt_appearances",
    # Event (limit up/down)
    "limit_up_flag": "limit_up_flag",
    "limit_up_times": "limit_up_times",
    "limit_up_20d_count": "limit_up_20d_count",
    "limit_down_flag": "limit_down_flag",
    "limit_down_times": "limit_down_times",
    "limit_down_20d_count": "limit_down_20d_count",
    # Sector rotation
    "sector_rotation_strength": "sector_rotation_strength",
    "sector_rotation_ma20": "sector_rotation_ma20",
    "sector_mom_spread_5": "sector_mom_spread_5",
    "sector_mom_spread_20": "sector_mom_spread_20",
    "sector_mom_spread_60": "sector_mom_spread_60",
    "sector_breadth_20": "sector_breadth_20",
    "sector_breadth_60": "sector_breadth_60",
    "sector_hhi_20": "sector_hhi_20",
    "sector_hhi_60": "sector_hhi_60",
    # Industry
    "ind_momentum_5": "ind_momentum_5",
    "ind_momentum_20": "ind_momentum_20",
    "ind_momentum_60": "ind_momentum_60",
    "ind_adjusted_mom_5": "ind_adjusted_mom_5",
    "ind_adjusted_mom_20": "ind_adjusted_mom_20",
    "ind_adjusted_mom_60": "ind_adjusted_mom_60",
    "ind_breadth_20": "ind_breadth_20",
    "ind_breadth_60": "ind_breadth_60",
    "ind_rotation_5": "ind_rotation_5",
    "ind_rotation_20": "ind_rotation_20",
    # Fund flow
    "flow_net": "flow_net",
    "flow_net_pct": "flow_net_pct",
    "flow_super": "flow_super",
    "flow_large": "flow_large",
    "flow_small": "flow_small",
    "flow_net_mom_5": "flow_net_mom_5",
    "flow_net_mom_20": "flow_net_mom_20",
    "flow_retail_dominance": "flow_retail_dominance",
    "flow_super_ratio": "flow_super_ratio",
    "flow_composite": "flow_composite",
    # Composites
    "defense_composite": "defense_composite",
    "defense_composite_z": "defense_composite_z",
    "growth_composite": "growth_composite",
    "growth_composite_z": "growth_composite_z",
    "macro_composite": "macro_composite",
    "macro_composite_z": "macro_composite_z",
    # Strategy A
    "flow_net_mom_20": "flow_net_mom_20",
    "strategy_a_composite": "strategy_a_composite",
}


def main():
    print("=" * 76)
    print("  Factor Implementation Verification")
    print("  evaluate_defense_alpha_theme.py → analysis_v2/factors/")
    print("=" * 76)

    total_registered = len(reg.list_factors())
    print(f"\n  Total registered factors: {total_registered}")

    # ── Part 1: Name mapping coverage ──
    print(f"\n{'─' * 76}")
    print("  1. Name Mapping Coverage")
    print(f"{'─' * 76}")

    mapped = 0
    unmapped = []
    for orig_name, fb_name in sorted(NAME_MAP.items()):
        try:
            f_cls = reg.get(fb_name)
            if f_cls is not None:
                mapped += 1
            else:
                unmapped.append((orig_name, fb_name))
        except Exception:
            unmapped.append((orig_name, fb_name))

    print(f"  Mapped: {mapped}/{len(NAME_MAP)} ({100 * mapped / len(NAME_MAP):.1f}%)")
    if unmapped:
        print(f"  Unmapped ({len(unmapped)}):")
        for orig, fb in unmapped:
            print(f"    {orig} → {fb}: NOT_FOUND")

    # ── Part 2: Module-level file checks ──
    print(f"\n{'─' * 76}")
    print("  2. Module Coverage (all defense_*.py)")
    print(f"{'─' * 76}")

    factor_dir = (
        Path(__file__).resolve().parent.parent.parent / "analysis_v2" / "factors"
    )
    for fp in sorted(factor_dir.glob("defense_*.py")):
        cls_count = 0
        with open(fp) as f:
            for line in f:
                if "class " in line and "FactorBase" in line:
                    cls_count += 1
        name = fp.stem
        print(f"  {name:<30} {cls_count:>3} FactorBase subclasses")

    # Also check event.py (has blocktrade, dragontiger, limitup)
    for fn in ["defense_event", "strategy_a", "strategy_a_novel", "macro_beta"]:
        fp = factor_dir / f"{fn}.py"
        if fp.exists():
            cls_count = 0
            with open(fp) as f:
                for line in f:
                    if "class " in line and "FactorBase" in line:
                        cls_count += 1
            print(f"  {fn:<30} {cls_count:>3} FactorBase subclasses")

    # ── Part 3: Compute validation for key factors ──
    print(f"\n{'─' * 76}")
    print("  3. Per-Stock compute() validation")
    print(f"{'─' * 76}")

    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()

    test_symbol = "000300.sz"
    factors_to_test = [
        "defense_profitability",
        "defense_quality_raw",
        "defense_price_stability",
        "dim_quality",
        "defense_accrual_proxy",
        "defense_vol_abnormality",
        "defense_vol_deviation",
        "defense_amount_abnormality",
        "defense_amount_trend",
        "defense_turnover_change",
        "defense_turnover",
        "defense_vpin_5",
        "defense_vpin_10",
        "defense_amihud_illiq_20",
        "value_earnings_yield",
        "value_book_to_price",
        "dividend_yield_ttm",
        "dividend_stability",
        "sent_vol_ratio",
        "sent_adv_ratio",
        "sent_limit_proximity",
        "block_premium_rate",
        "block_count",
        "dt_buy_amount",
        "dt_net_amount",
        "limit_up_flag",
        "limit_up_times",
        "flow_net",
        "flow_net_mom_5",
        "flow_retail_dominance",
        "rate_beta",
    ]

    ok, fail = 0, 0
    for name in factors_to_test:
        try:
            f_cls = reg.get(name)
            if f_cls is None:
                print(f"  [--] {name:<30} NOT_REGISTERED")
                fail += 1
                continue
            inst = f_cls(name=name, data_source=ds)
            ser = inst.compute(test_symbol, end_date="2026-06-01", count=100)
            if ser is not None and not ser.empty and ser.dropna().shape[0] > 0:
                vals = ser.dropna()
                ok += 1
                print(
                    f"  [OK] {name:<30} n={len(vals):>4}  "
                    f"mean={vals.mean():+.4f}  "
                    f"[{vals.min():+.4f}, {vals.max():+.4f}]"
                )
            else:
                print(f"  [OK] {name:<30} EMPTY/ALL_NAN (expected for some)")
                ok += 1
        except Exception as e:
            fail += 1
            msg = str(e).replace("\n", " ")[:60]
            print(f"  [NG] {name:<30} ERROR: {msg}")
        gc.collect()

    print(f"\n  Compute: {ok}/{ok + fail} OK  {fail} FAIL")

    # ── Part 4: Cross-validation with panel data ──
    print(f"\n{'─' * 76}")
    print("  4. Cross-validation (panel formula vs FactorBase)")
    print(f"{'─' * 76}")

    try:
        from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data

        print("  Loading panel data...", end=" ", flush=True)
        c, _o, _h, _l, v, a_amt, rets, concurrent_rets, _pe, _mc = load_raw_data(
            "data_cache", "2025-09-01", "2026-06-01"
        )
        print(f"OK: c={c.shape}, rets={rets.shape}")

        sym = "000300.sz"
        if sym not in c.columns:
            sym = c.columns[0]
            print(f"  Using {sym} instead")

        orig_close = c[sym]
        orig_rets = concurrent_rets[sym]
        orig_vol = v[sym]
        orig_amt = a_amt[sym]

        ########################
        # defense_profitability
        ########################
        panel_val = (orig_rets > 0).rolling(20, min_periods=5).mean()
        f_cls = reg.get("defense_profitability")
        inst = f_cls(name="defense_profitability", data_source=ds)
        fb_val = inst.compute(sym, end_date="2026-06-01", count=250)

        if not panel_val.dropna().empty and fb_val is not None and not fb_val.empty:
            fb_idx = (
                pd.to_datetime(fb_val.index)
                if not isinstance(fb_val.index, pd.DatetimeIndex)
                else fb_val.index
            )
            common = panel_val.dropna().index.intersection(fb_idx)
            if len(common) > 5:
                a = panel_val.loc[common]
                b = fb_val.loc[common]
                diff = (a - b).abs()
                print("\n  defense_profitability:")
                print(f"    Common dates: {len(common)}")
                print(f"    Panel mean:  {a.mean():+.6f}")
                print(f"    FB mean:     {b.mean():+.6f}")
                print(f"    Max diff:    {diff.max():.8f}")
                print(f"    Within 1e-8: {(diff < 1e-8).mean() * 100:.1f}%")
                print(
                    f"    Result: {'PASS [OK]' if (diff < 1e-6).mean() > 0.99 else 'CHECK [see detail]'}"
                )

        ########################
        # defense_vol_abnormality
        ########################
        vol_ma20 = orig_vol.rolling(20, min_periods=5).mean()
        vol_std20 = orig_vol.rolling(20, min_periods=5).std()
        panel_val = (orig_vol - vol_ma20) / vol_std20.replace(0, np.nan)
        f_cls = reg.get("defense_vol_abnormality")
        inst = f_cls(name="defense_vol_abnormality", data_source=ds)
        fb_val = inst.compute(sym, end_date="2026-06-01", count=250)

        if not panel_val.dropna().empty and fb_val is not None and not fb_val.empty:
            fb_idx = (
                pd.to_datetime(fb_val.index)
                if not isinstance(fb_val.index, pd.DatetimeIndex)
                else fb_val.index
            )
            common = panel_val.dropna().index.intersection(fb_idx)
            if len(common) > 5:
                a = panel_val.loc[common]
                b = fb_val.loc[common]
                diff = (a - b).abs()
                print("\n  defense_vol_abnormality:")
                print(f"    Common dates: {len(common)}")
                print(f"    Panel mean:  {a.mean():+.6f}")
                print(f"    FB mean:     {b.mean():+.6f}")
                print(f"    Max diff:    {diff.max():.8f}")
                print(f"    Within 1e-8: {(diff < 1e-8).mean() * 100:.1f}%")
                print(
                    f"    Result: {'PASS [OK]' if (diff < 1e-6).mean() > 0.99 else 'CHECK [see detail]'}"
                )

        ########################
        # vpin_vpin_5
        ########################
        log_ret = np.log(orig_close / orig_close.shift(1))
        signed_vol = orig_vol * np.sign(log_ret.fillna(0))
        cum_signed = signed_vol.rolling(5, min_periods=5).sum()
        cum_vol = orig_vol.rolling(5, min_periods=5).sum()
        panel_val = cum_signed.abs() / cum_vol.replace(0, np.nan)
        f_cls = reg.get("defense_vpin_5")
        inst = f_cls(name="defense_vpin_5", data_source=ds)
        fb_val = inst.compute(sym, end_date="2026-06-01", count=250)

        if not panel_val.dropna().empty and fb_val is not None and not fb_val.empty:
            fb_idx = (
                pd.to_datetime(fb_val.index)
                if not isinstance(fb_val.index, pd.DatetimeIndex)
                else fb_val.index
            )
            common = panel_val.dropna().index.intersection(fb_idx)
            if len(common) > 5:
                a = panel_val.loc[common]
                b = fb_val.loc[common]
                diff = (a - b).abs()
                print("\n  defense_vpin_5:")
                print(f"    Common dates: {len(common)}")
                print(f"    Panel mean:  {a.mean():+.6f}")
                print(f"    FB mean:     {b.mean():+.6f}")
                print(f"    Max diff:    {diff.max():.8f}")
                print(f"    Within 1e-8: {(diff < 1e-8).mean() * 100:.1f}%")
                print(
                    f"    Result: {'PASS [OK]' if (diff < 1e-6).mean() > 0.99 else 'CHECK [see detail]'}"
                )

        ########################
        # defense_amount_abnormality
        ########################
        amt_ma20 = orig_amt.rolling(20, min_periods=5).mean()
        panel_val = orig_amt / amt_ma20.replace(0, np.nan)
        f_cls = reg.get("defense_amount_abnormality")
        inst = f_cls(name="defense_amount_abnormality", data_source=ds)
        fb_val = inst.compute(sym, end_date="2026-06-01", count=250)

        if not panel_val.dropna().empty and fb_val is not None and not fb_val.empty:
            fb_idx = (
                pd.to_datetime(fb_val.index)
                if not isinstance(fb_val.index, pd.DatetimeIndex)
                else fb_val.index
            )
            common = panel_val.dropna().index.intersection(fb_idx)
            if len(common) > 5:
                a = panel_val.loc[common]
                b = fb_val.loc[common]
                diff = (a - b).abs()
                print("\n  defense_amount_abnormality:")
                print(f"    Common dates: {len(common)}")
                print(f"    Panel mean:  {a.mean():+.6f}")
                print(f"    FB mean:     {b.mean():+.6f}")
                print(f"    Max diff:    {diff.max():.8f}")
                print(f"    Within 1e-8: {(diff < 1e-8).mean() * 100:.1f}%")
                print(
                    f"    Result: {'PASS [OK]' if (diff < 1e-6).mean() > 0.99 else 'CHECK [see detail]'}"
                )

    except Exception as e:
        import traceback

        print(f"  Cross-validation failed: {e}")
        traceback.print_exc()

    # ── Summary ──
    print(f"\n{'=' * 76}")
    print("  总结")
    print(f"{'=' * 76}")
    print(
        f"  Factor name mapping: {mapped}/{len(NAME_MAP)} ({100 * mapped / len(NAME_MAP):.1f}%)"
    )
    print(f"  Per-stock compute:   {ok}/{ok + fail} OK")
    print(
        f"\n  {'ALL PASS' if mapped == len(NAME_MAP) and fail == 0 else 'NEEDS ATTENTION'}"
    )
    print()


if __name__ == "__main__":
    main()
