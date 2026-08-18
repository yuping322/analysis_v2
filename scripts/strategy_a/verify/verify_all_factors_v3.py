"""
Factor Implementation Verification (offline mode)
Focus: naming coverage + formula correctness via panel data
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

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
]
for m in MODULES:
    try:
        importlib.import_module(m)
    except Exception:
        pass

from analysis_v2.factors.base import FactorRegistry

reg = FactorRegistry
FACTOR_DIR = PROJECT_ROOT / "analysis_v2" / "factors"


# ── 1. Module structural analysis ──
def count_factors_in_file(fpath):
    """Count FactorBase subclasses and registered factors in a file."""
    classes = []
    with open(fpath) as f:
        for line in f:
            if "class " in line and "FactorBase" in line:
                name = line.split("class")[1].split("(")[0].strip()
                classes.append(name)
    return classes


print("=" * 72)
print("  1. Module Structure — FactorBase subclasses per file")
print("=" * 72)

files_to_check = [
    "strategy_a.py",
    "strategy_a_novel.py",
    "defense_vpin.py",
    "defense_sentiment.py",
    "defense_sentiment_ext.py",
    "defense_value.py",
    "defense_dividend.py",
    "defense_liquidity_ext.py",
    "defense_event.py",
    "defense_sector.py",
    "defense_fund_flow.py",
    "defense_composite.py",
    "macro_beta.py",
]

all_classes = {}
for fn in files_to_check:
    fp = FACTOR_DIR / fn
    if fp.exists():
        classes = count_factors_in_file(fp)
        all_classes[fn] = classes
        print(f"  {fn:<25} {len(classes):>3} classes")
    else:
        print(f"  {fn:<25} NOT_FOUND")

total_factor_classes = sum(len(v) for v in all_classes.values())
print(f"\n  Total FactorBase subclasses: {total_factor_classes}")
print(f"  Total registered factors:    {len(reg.list_factors())}")

# ── 2. Original → FactorBase Name Mapping ──
print(f"\n{'=' * 72}")
print("  2. Name Mapping: original → FactorBase")
print("=" * 72)

NAME_MAP = {
    "defense_profitability": "defense_profitability",
    "defense_quality_raw": "defense_quality_raw",
    "defense_price_stability": "defense_price_stability",
    "defense_accrual_proxy": "defense_accrual_proxy",
    "dim_quality": "dim_quality",
    "value_earnings_yield": "value_earnings_yield",
    "value_book_to_price": "value_book_to_price",
    "value_pb_raw": "value_pb_raw",
    "value_ps_inv": "value_ps_inv",
    "value_pcf_inv": "value_pcf_inv",
    "value_composite": "value_composite",
    "dividend_yield_ttm": "dividend_yield_ttm",
    "dividend_yield_trailing": "dividend_yield_trailing",
    "dividend_stability": "dividend_stability",
    "dividend_growth_ttm": "dividend_growth_ttm",
    "dividend_quality": "dividend_quality",
    "dividend_score": "dividend_score",
    "defense_composite": "defense_composite",
    "defense_composite_z": "defense_composite_z",
    "growth_composite": "growth_composite",
    "growth_composite_z": "growth_composite_z",
    "macro_composite": "macro_composite",
    "macro_composite_z": "macro_composite_z",
    "flow_net_mom_20": "flow_net_mom_20",
    "strategy_a_composite": "strategy_a_composite",
    # VPIN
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
    # Liquidity
    "liquidity_turnover": "defense_turnover",
    "liquidity_turnover_ma5": "defense_turnover_ma5",
    "liquidity_turnover_ma20": "defense_turnover_ma20",
    "liquidity_turnover_rank": "liquidity_turnover_rank",
    "liquidity_turnover_price_corr": "defense_turnover_price_corr",
    "liquidity_amihud": "defense_amihud",
    "liquidity_amihud_ma20": "defense_amihud_ma20",
    "liquidity_amihud_rank": "liquidity_amihud_rank",
    "liquidity_amt_per_share": "liquidity_amt_per_share",
    "liquidity_amt_per_share_ma20": "liquidity_amt_per_share_ma20",
    "liquidity_liq_beta_60": "liquidity_liq_beta_60",
    "liquidity_liq_beta_120": "liquidity_liq_beta_120",
    # Event
    "block_premium_rate": "block_premium_rate",
    "block_amount": "block_amount",
    "block_volume": "block_volume",
    "block_count": "block_count",
    "dt_buy_amount": "dt_buy_amount",
    "dt_sell_amount": "dt_sell_amount",
    "dt_net_amount": "dt_net_amount",
    "dt_appearances": "dt_appearances",
    "limit_up_flag": "limit_up_flag",
    "limit_up_times": "limit_up_times",
    "limit_up_20d_count": "limit_up_20d_count",
    "limit_down_flag": "limit_down_flag",
    "limit_down_times": "limit_down_times",
    "limit_down_20d_count": "limit_down_20d_count",
    # Sector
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
    "flow_retail_dominance": "flow_retail_dominance",
    "flow_super_ratio": "flow_super_ratio",
    "flow_composite": "flow_composite",
}

mapped_ok = 0
mapped_fail = []
for orig_name, fb_name in sorted(NAME_MAP.items()):
    try:
        f_cls = reg.get(fb_name)
        if f_cls is not None:
            mapped_ok += 1
        else:
            mapped_fail.append((orig_name, fb_name))
    except Exception:
        mapped_fail.append((orig_name, fb_name))

print(
    f"  Coverage: {mapped_ok}/{len(NAME_MAP)} ({100 * mapped_ok / len(NAME_MAP):.1f}%)"
)
if mapped_fail:
    print(f"\n  Unmapped ({len(mapped_fail)}):")
    for orig, fb in mapped_fail:
        print(f"    {orig} → {fb}")

# Check which ones are UNREGISTERED (not just differently named)
print("\n  Truly missing (not even registered under any name):")
for orig_name, fb_name in mapped_fail:
    try:
        f = reg.get(orig_name)
        if f is None:
            print(f"    {orig_name} (tried as {fb_name})")
    except:
        print(f"    {orig_name} (tried as {fb_name})")

# ── 3. Cross-validation using panel data ──
print(f"\n{'=' * 72}")
print("  3. Cross-validation (panel formula vs FactorBase)")
print("=" * 72)

try:
    from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data

    print("  Loading panel data...", flush=True)
    c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
        "data_cache", "2025-09-01", "2026-06-01"
    )

    size_mb = c.memory_usage(deep=True).sum() / 1024 / 1024
    print(f"  OK: c={c.shape} ({size_mb:.0f}MB), rets={rets.shape}")

    # Pick sample stock
    target_sym = "000300.sz"
    if target_sym not in c.columns or target_sym not in v.columns:
        # Find a symbol present in both
        common_syms = list(set(c.columns) & set(v.columns))
        target_sym = common_syms[0] if common_syms else c.columns[0]
    print(f"  Sample: {target_sym}")

    orig_close = c[target_sym]
    orig_rets = concurrent_rets[target_sym]
    orig_vol = v[target_sym]
    orig_amt = a_amt[target_sym]

    checks = []

    # defense_profitability
    panel_val = (orig_rets > 0).rolling(20, min_periods=5).mean()
    f_cls = reg.get("defense_profitability")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(
                        ("defense_profitability", match, len(common), diff.max())
                    )
                    print(
                        f"  defense_profitability: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_profitability", 0, 0, 0))
            print(f"  defense_profitability: ERROR {e}")

    # defense_vol_abnormality
    vol_ma20 = orig_vol.rolling(20, min_periods=5).mean()
    vol_std20 = orig_vol.rolling(20, min_periods=5).std()
    panel_val = (orig_vol - vol_ma20) / vol_std20.replace(0, np.nan)
    f_cls = reg.get("defense_vol_abnormality")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(
                        ("defense_vol_abnormality", match, len(common), diff.max())
                    )
                    print(
                        f"  defense_vol_abnormality: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_vol_abnormality", 0, 0, 0))
            print(f"  defense_vol_abnormality: ERROR {e}")

    # defense_amount_abnormality
    amt_ma20 = orig_amt.rolling(20, min_periods=5).mean()
    panel_val = orig_amt / amt_ma20.replace(0, np.nan)
    f_cls = reg.get("defense_amount_abnormality")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(
                        ("defense_amount_abnormality", match, len(common), diff.max())
                    )
                    print(
                        f"  defense_amount_abnormality: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_amount_abnormality", 0, 0, 0))
            print(f"  defense_amount_abnormality: ERROR {e}")

    # defense_amount_trend
    ma5 = orig_amt.rolling(5, min_periods=2).mean()
    ma20 = orig_amt.rolling(20, min_periods=5).mean()
    panel_val = ma5 / ma20.replace(0, np.nan)
    f_cls = reg.get("defense_amount_trend")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(
                        ("defense_amount_trend", match, len(common), diff.max())
                    )
                    print(
                        f"  defense_amount_trend: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_amount_trend", 0, 0, 0))
            print(f"  defense_amount_trend: ERROR {e}")

    # defense_vol_deviation
    ma20 = orig_vol.rolling(20, min_periods=5).mean()
    panel_val = (orig_vol - ma20) / ma20.replace(0, np.nan)
    f_cls = reg.get("defense_vol_deviation")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(
                        ("defense_vol_deviation", match, len(common), diff.max())
                    )
                    print(
                        f"  defense_vol_deviation: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_vol_deviation", 0, 0, 0))
            print(f"  defense_vol_deviation: ERROR {e}")

    # vpin_vpin_5
    log_ret = np.log(orig_close / orig_close.shift(1))
    signed_vol = orig_vol * np.sign(log_ret.fillna(0))
    cum_signed = signed_vol.rolling(5, min_periods=5).sum()
    cum_vol = orig_vol.rolling(5, min_periods=5).sum()
    panel_val = cum_signed.abs() / cum_vol.replace(0, np.nan)
    f_cls = reg.get("defense_vpin_5")
    if f_cls and hasattr(f_cls, "compute"):
        try:
            fb_val = inst.compute(target_sym, end_date="2026-06-01", count=250)
            if fb_val is not None and not fb_val.empty:
                fb_idx = pd.to_datetime(fb_val.index)
                common = panel_val.dropna().index.intersection(fb_idx)
                if len(common) > 5:
                    a, b = panel_val.loc[common], fb_val.loc[common]
                    diff = (a - b).abs()
                    match = (diff < 1e-10).mean()
                    checks.append(("defense_vpin_5", match, len(common), diff.max()))
                    print(
                        f"  defense_vpin_5: match={match * 100:.1f}% n={len(common)} max_diff={diff.max():.2e}"
                    )
        except Exception as e:
            checks.append(("defense_vpin_5", 0, 0, 0))
            print(f"  defense_vpin_5: ERROR {e}")

    # Summary
    print("\n  Cross-validation summary:")
    all_ok = True
    for name, match, n, mx in checks:
        status = "OK" if match > 0.99 else "MISMATCH"
        all_ok = all_ok and (match > 0.99)
        print(
            f"    {name:<30} {match * 100:>5.1f}% ({n:>4}d) max_diff={mx:.2e}  {status}"
        )
    print(f"\n  Overall: {'ALL PASS [OK]' if all_ok else 'SOME FAILURES [NEED FIX]'}")

except Exception as e:
    import traceback

    print(f"  Cross-validation FAILED: {e}")
    traceback.print_exc()

print(f"\n{'=' * 72}")
print("  Verification complete")
print("=" * 72)
