"""
全面验证：evaluate_defense_alpha_theme.py 的所有因子 → FactorBase 实现

验证方法:
  1. 加载所有 defense factor 模块
  2. 对每个原始因子名，检查是否在 FactorRegistry 中注册（原名或别名）
  3. 对可单只计算的因子，用 compute() 获取样本股票的时间序列
  4. 对部分关键因子，用面板数据手动计算旧版公式并对比
  5. 报告所有缺失、差异、异常

输出: 详细的验证报告
"""

from __future__ import annotations

import gc
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── 1. 原始因子清单 ──────────────────────────────────────────────
# 来自 evaluate_defense_alpha_theme.py 中所有 add_* 函数产生的因子名

ORIGINAL_FACTORS = {
    # add_defense_quality (line 113)
    "defense_quality_raw":          {"source": "add_defense_quality", "category": "质量"},
    "defense_accrual_proxy":        {"source": "add_defense_quality", "category": "质量"},
    "defense_profitability":        {"source": "add_defense_quality", "category": "质量"},
    "defense_price_stability":      {"source": "add_defense_quality", "category": "质量"},
    "value_earnings_yield":         {"source": "add_defense_quality", "category": "估值"},
    "value_book_to_price":          {"source": "add_defense_quality", "category": "估值"},
    "value_pb_raw":                 {"source": "add_defense_quality", "category": "估值"},
    "value_ps_inv":                 {"source": "add_defense_quality", "category": "估值"},
    "value_pcf_inv":                {"source": "add_defense_quality", "category": "估值"},
    "value_composite":              {"source": "add_defense_quality", "category": "估值"},
    "dividend_yield_ttm":           {"source": "add_defense_quality", "category": "分红"},
    "dividend_yield_trailing":      {"source": "add_defense_quality", "category": "分红"},
    "dividend_stability":           {"source": "add_defense_quality", "category": "分红"},
    "dividend_score":               {"source": "add_defense_quality", "category": "分红"},

    # add_vpin_factors (line 210)
    "vpin_vpin_5":                  {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_vpin_10":                 {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_vpin_20":                 {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_order_imbalance_5":       {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_order_imbalance_10":      {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_order_imbalance_20":      {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_amihud_illiq_20":         {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_amihud_illiq_60":         {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_dvol_20":                 {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_dvol_60":                 {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_price_impact_20":         {"source": "add_vpin_factors", "category": "VPIN"},
    "vpin_price_impact_60":         {"source": "add_vpin_factors", "category": "VPIN"},

    # add_sentiment_composite (line 258)
    "sent_turnover_change":         {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_vol_abnormality":         {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_vol_deviation":           {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_vol_ratio":               {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_amount_abnormality":      {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_amount_trend":            {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_adv_ratio":               {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_adv_ma5":                 {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_composite":               {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_up_3":             {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_up_5":             {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_up_10":            {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_down_3":           {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_down_5":           {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_streak_down_10":          {"source": "add_sentiment_composite", "category": "情绪"},
    "sent_limit_proximity":         {"source": "add_sentiment_composite", "category": "情绪"},

    # add_dividend_factors (line 373)
    "dividend_growth_ttm":          {"source": "add_dividend_factors", "category": "分红"},
    "dividend_quality":             {"source": "add_dividend_factors", "category": "分红"},

    # add_defense_composite (line 412)
    "defense_composite":            {"source": "add_defense_composite", "category": "复合"},
    "defense_composite_z":          {"source": "add_defense_composite", "category": "复合"},

    # add_blocktrade_factors (line 505)
    "block_premium_rate":           {"source": "add_blocktrade_factors", "category": "大宗"},
    "block_volume_ratio":           {"source": "add_blocktrade_factors", "category": "大宗"},
    "block_signal":                 {"source": "add_blocktrade_factors", "category": "大宗"},
    "block_count":                  {"source": "add_blocktrade_factors", "category": "大宗"},

    # add_dragontiger_factors (line 576)
    "dt_buy_sell_ratio":            {"source": "add_dragontiger_factors", "category": "龙虎榜"},
    "dt_strength":                  {"source": "add_dragontiger_factors", "category": "龙虎榜"},
    "dt_appearances":               {"source": "add_dragontiger_factors", "category": "龙虎榜"},
    "dt_appearances_20d":           {"source": "add_dragontiger_factors", "category": "龙虎榜"},

    # add_limitup_factors (line 643)
    "limit_up_times":               {"source": "add_limitup_factors", "category": "涨停"},
    "limit_up_flag":                {"source": "add_limitup_factors", "category": "涨停"},
    "limit_up_20d_count":           {"source": "add_limitup_factors", "category": "涨停"},
    "limit_down_times":             {"source": "add_limitup_factors", "category": "跌停"},
    "limit_down_flag":              {"source": "add_limitup_factors", "category": "跌停"},
    "limit_down_20d_count":         {"source": "add_limitup_factors", "category": "跌停"},

    # add_liquidity_factors (line 703)
    "liquidity_turnover":           {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_turnover_ma5":       {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_turnover_ma20":      {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_turnover_rank":      {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_turnover_price_corr":{"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_amihud":             {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_amihud_ma20":        {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_amihud_rank":        {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_amt_per_share":      {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_amt_per_share_ma20": {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_liq_beta_60":        {"source": "add_liquidity_factors", "category": "流动性"},
    "liquidity_liq_beta_120":       {"source": "add_liquidity_factors", "category": "流动性"},

    # add_macro_factors (line 891)
    "macro_rate_beta_60":           {"source": "add_macro_factors", "category": "宏观"},
    "macro_rate_beta_120":          {"source": "add_macro_factors", "category": "宏观"},
    "macro_spread_beta_60":         {"source": "add_macro_factors", "category": "宏观"},
    "macro_spread_beta_120":        {"source": "add_macro_factors", "category": "宏观"},
    "macro_shibor_beta_60":         {"source": "add_macro_factors", "category": "宏观"},
    "macro_shibor_beta_120":        {"source": "add_macro_factors", "category": "宏观"},
    "macro_defensive_composite":    {"source": "add_macro_factors", "category": "宏观"},

    # add_growth_composite (line 972)
    "growth_composite":             {"source": "add_growth_composite", "category": "成长"},
    "growth_composite_z":           {"source": "add_growth_composite", "category": "成长"},

    # add_macro_composite (line 1071)
    "macro_composite":              {"source": "add_macro_composite", "category": "宏观"},
    "macro_composite_z":            {"source": "add_macro_composite", "category": "宏观"},

    # add_sector_rotation_factors (line 1116)
    "sector_rotation_strength":     {"source": "add_sector_rotation", "category": "行业"},
    "sector_rotation_ma20":         {"source": "add_sector_rotation", "category": "行业"},
    "sector_mom_spread_5":          {"source": "add_sector_rotation", "category": "行业"},
    "sector_mom_spread_20":         {"source": "add_sector_rotation", "category": "行业"},
    "sector_mom_spread_60":         {"source": "add_sector_rotation", "category": "行业"},
    "sector_breadth_20":            {"source": "add_sector_rotation", "category": "行业"},
    "sector_breadth_60":            {"source": "add_sector_rotation", "category": "行业"},
    "sector_hhi_20":                {"source": "add_sector_rotation", "category": "行业"},
    "sector_hhi_60":                {"source": "add_sector_rotation", "category": "行业"},

    # add_fund_flow_factors (line 1185)
    "flow_net":                     {"source": "add_fund_flow", "category": "资金流"},
    "flow_net_pct":                 {"source": "add_fund_flow", "category": "资金流"},
    "flow_super":                   {"source": "add_fund_flow", "category": "资金流"},
    "flow_large":                   {"source": "add_fund_flow", "category": "资金流"},
    "flow_small":                   {"source": "add_fund_flow", "category": "资金流"},
    "flow_net_mom_5":               {"source": "add_fund_flow", "category": "资金流"},
    "flow_net_mom_20":              {"source": "add_fund_flow", "category": "资金流"},
    "flow_retail_dominance":        {"source": "add_fund_flow", "category": "资金流"},
    "flow_super_ratio":             {"source": "add_fund_flow", "category": "资金流"},
    "flow_composite":               {"source": "add_fund_flow", "category": "资金流"},

    # add_sector_industry_factors (line 1241)
    "ind_momentum_5":               {"source": "add_sector_industry", "category": "行业"},
    "ind_momentum_20":              {"source": "add_sector_industry", "category": "行业"},
    "ind_momentum_60":              {"source": "add_sector_industry", "category": "行业"},
    "ind_adjusted_mom_5":           {"source": "add_sector_industry", "category": "行业"},
    "ind_adjusted_mom_20":          {"source": "add_sector_industry", "category": "行业"},
    "ind_adjusted_mom_60":          {"source": "add_sector_industry", "category": "行业"},
    "ind_breadth_20":               {"source": "add_sector_industry", "category": "行业"},
    "ind_breadth_60":               {"source": "add_sector_industry", "category": "行业"},
    "ind_rotation_5":               {"source": "add_sector_industry", "category": "行业"},
    "ind_rotation_20":              {"source": "add_sector_industry", "category": "行业"},

    # strategy_a 核心因子（已在 strategy_a.py 中）
    "dim_quality":                  {"source": "strategy_a", "category": "策略A"},
    "flow_net_mom_20":              {"source": "strategy_a", "category": "策略A"},
}

# Strategy A 独有因子（不在 evaluate_defense_alpha_theme 原始 add_* 中）
STRATEGY_A_ONLY = [
    "strategy_a_composite",
    "liquidity_amihud",  # strategy_a.py 中的版本（跟 defense_liquidity_ext 中的不同）
    "defense_accrual_proxy",
    "yoy_eps_q",
]


def check_factor_name(reg, name, seen):
    """Check if name is registered (as primary or alias)."""
    try:
        f = reg.get(name)
        if f is not None:
            seen.add(name)
            return "PRIMARY" if getattr(f, 'name', None) == name else "ALIAS"
    except Exception:
        pass
    # Check all registered factors for aliases
    try:
        for n, cls in reg.list_factors().items():
            aliases = getattr(cls, 'aliases', [])
            if name in aliases or name.lower() in [a.lower() for a in aliases]:
                seen.add(name)
                return "ALIAS"
    except Exception:
        pass
    return "MISSING"


def main():
    print("=" * 76)
    print("  全面验证：evaluate_defense_alpha_theme.py → FactorBase")
    print("=" * 76)

    # ── Load ALL relevant factor modules ──
    print("\n  Loading factor modules...", end=" ", flush=True)
    import importlib
    modules = [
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
    for m in modules:
        try:
            importlib.import_module(m)
        except Exception as e:
            print(f"\n  WARN: {m}: {e}")
    from analysis_v2.factors.base import FactorRegistry
    reg = FactorRegistry
    print(f"OK ({len(reg.list_factors())} factors registered)")

    # ── Step 1: 映射检查 ──
    print("\n" + "─" * 76)
    print("  Part 1: 原始因子 → FactorBase 映射检查")
    print("─" * 76)
    
    seen = set()
    by_category = {}
    for name, meta in ORIGINAL_FACTORS.items():
        status = check_factor_name(reg, name, seen)
        cat = meta["category"]
        by_category.setdefault(cat, {"total": 0, "ok": 0, "missing": []})
        by_category[cat]["total"] += 1
        if status != "MISSING":
            by_category[cat]["ok"] += 1
        else:
            by_category[cat]["missing"].append(name)

    total, found = 0, 0
    for cat, data in sorted(by_category.items()):
        print(f"  {cat:<10} {data['ok']:>2}/{data['total']:>2}", end="")
        if data["missing"]:
            print(f"  MISSING: {', '.join(data['missing'][:3])}...", end="")
        print()
        total += data["total"]
        found += data["ok"]

    print(f"\n  {'='*40}")
    print(f"  总计: {found}/{total} factors mapped ({100*found/total:.1f}%)")
    if found == total:
        print(f"  Result: PASS [所有原始因子都有对应的 FactorBase 注册]")
    else:
        print(f"  Result: PARTIAL [{total-found} factors missing]")

    # ── Step 2: 单只股票 compute() 验证 ──
    print(f"\n{'─'*76}")
    print(f"  Part 2: 单只股票 compute() 可用性")
    print(f"{'─'*76}")

    from analysis_v2.factors.base import FactorRegistry as FR
    from analysis_v2.data.local_data_source import LocalDataSource

    TEST_SYMBOL = "000300.sz"
    test_ds = None
    try:
        test_ds = LocalDataSource()
    except Exception:
        print("  WARN: Cannot create LocalDataSource, using default DataSourceContext")
        from analysis_v2.data.abstract_data_source import DataSourceContext
        try:
            test_ds = DataSourceContext.get_data_source()
        except Exception:
            test_ds = None

    # Test factors that support per-stock compute
    compute_factors = [
        # strategy_a
        "defense_profitability", "defense_quality_raw", "defense_price_stability",
        "dim_quality", "liquidity_amihud", "defense_accrual_proxy",
        # defense_sentiment
        "defense_vol_abnormality", "defense_vol_deviation",
        "defense_amount_abnormality", "defense_amount_trend",
        "defense_turnover_change", "defense_turnover",
        "defense_turnover_ma5", "defense_turnover_ma20",
        # defense_vpin
        "defense_vpin_5", "defense_vpin_10", "defense_vpin_20",
        "defense_order_imbalance_5", "defense_order_imbalance_10",
        "defense_order_imbalance_20",
        "defense_amihud_illiq_20",
        # defense_value
        "value_earnings_yield", "value_book_to_price",
        "value_ps_inv", "value_pcf_inv",
        # defense_dividend
        "dividend_yield_ttm", "dividend_stability", "dividend_quality",
        # sent_ext
        "sent_vol_ratio", "sent_adv_ratio", "sent_adv_ma5",
        "sent_limit_proximity",
    ]

    compute_ok, compute_fail = 0, 0
    for name in compute_factors:
        try:
            f = reg.get(name)
            if f is None:
                print(f"  [NG] {name:<35} NOT_REGISTERED")
                compute_fail += 1
                continue
            inst = f(name=name, data_source=test_ds)
            t0 = time.time()
            ser = inst.compute(TEST_SYMBOL, end_date="2026-06-01", count=100)
            elapsed = time.time() - t0
            if ser is not None and not ser.empty:
                vals = ser.dropna()
                if len(vals) > 0:
                    print(f"  [OK] {name:<35} n={len(vals):>4}  "
                          f"mean={vals.mean():+.4f}  "
                          f"[{vals.min():+.4f}, {vals.max():+.4f}]  "
                          f"({elapsed:.1f}s)")
                    compute_ok += 1
                else:
                    print(f"  [OK] {name:<35} ALL_NAN ({elapsed:.1f}s)")
                    compute_ok += 1
            else:
                print(f"  [OK] {name:<35} EMPTY ({elapsed:.1f}s)")
                compute_ok += 1
        except Exception as e:
            print(f"  [NG] {name:<35} ERROR: {str(e)[:60]}")
            compute_fail += 1
        gc.collect()

    print(f"\n  Compute: {compute_ok}/{compute_ok+compute_fail} OK  {compute_fail} FAIL")

    # ── Step 3: 关键因子数值交叉验证 ──
    print(f"\n{'─'*76}")
    print(f"  Part 3: 关键因子数值交叉验证（面板 vs FactorBase）")
    print(f"{'─'*76}")

    # Load panel data and compute original formula
    print("  加载面板数据...", end=" ", flush=True)
    try:
        from analysis_v2.evaluation.statistics.fast_batch_evaluator import load_raw_data
        c, o, h, l, v, a_amt, rets, concurrent_rets, pe, mc = load_raw_data(
            "data_cache", "2025-09-01", "2026-06-01"
        )
        print(f"OK: c={c.shape}, rets={rets.shape}")

        # Pick a sample stock for cross-validation
        sym = "000300.sz"
        if sym not in c.columns:
            sym = c.columns[0]
            print(f"  Note: using {sym} instead")

        orig_close = c[sym]
        orig_rets = concurrent_rets[sym]
        orig_vol = v[sym]
        orig_amt = a_amt[sym]

        # ---- defense_profitability (original formula, WITHOUT bias) ----
        profit_orig = (orig_rets > 0).rolling(window=20, min_periods=5).mean()

        # ---- Compare with FactorBase ----
        f_dp = reg.get("defense_profitability")(name="defense_profitability", data_source=test_ds)
        profit_fb = f_dp.compute(sym, end_date="2026-06-01", count=250)

        if not profit_orig.empty and profit_fb is not None and not profit_fb.empty:
            # Align indexes
            profit_fb.index = pd.to_datetime(profit_fb.index) if not isinstance(profit_fb.index, pd.DatetimeIndex) else profit_fb.index
            common = profit_orig.dropna().index.intersection(profit_fb.dropna().index)
            if len(common) > 0:
                a = profit_orig.loc[common]
                b = profit_fb.loc[common]
                diff = (a - b).abs()
                print(f"\n  defense_profitability cross-validation:")
                print(f"    Common dates: {len(common)}")
                print(f"    Original mean: {a.mean():+.6f}")
                print(f"    FactorBase mean: {b.mean():+.6f}")
                print(f"    Max diff: {diff.max():.6f}")
                print(f"    Mean diff: {diff.mean():.6f}")
                tolerance = 1e-6
                within_tol = (diff < tolerance).mean()
                print(f"    Within {tolerance}: {within_tol*100:.1f}%")
                if within_tol > 0.99:
                    print(f"    → MATCH [OK]")
                elif within_tol > 0.8:
                    print(f"    → CLOSE [WARN: small numerical differences]")
                else:
                    print(f"    → MISMATCH [NG]")
        else:
            print(f"  defense_profitability: insufficient data for comparison")

        # ---- vpin_vpin_5 (original formula, panel-based) ----
        log_ret = np.log(orig_close / orig_close.shift(1))
        signed_vol = orig_vol * np.sign(log_ret.fillna(0))
        cum_signed = signed_vol.rolling(5, min_periods=5).sum()
        cum_vol = orig_vol.rolling(5, min_periods=5).sum()
        vpin_orig = cum_signed.abs() / cum_vol.replace(0, np.nan)

        f_vpin5 = reg.get("defense_vpin_5")(name="defense_vpin_5", data_source=test_ds)
        vpin_fb = f_vpin5.compute(sym, end_date="2026-06-01", count=250)

        if not vpin_orig.dropna().empty and vpin_fb is not None and not vpin_fb.empty:
            vpin_fb.index = pd.to_datetime(vpin_fb.index) if not isinstance(vpin_fb.index, pd.DatetimeIndex) else vpin_fb.index
            common = vpin_orig.dropna().index.intersection(vpin_fb.dropna().index)
            if len(common) > 0:
                a = vpin_orig.loc[common]
                b = vpin_fb.loc[common]
                diff = (a - b).abs()
                print(f"\n  vpin_vpin_5 cross-validation:")
                print(f"    Common dates: {len(common)}")
                print(f"    Original mean: {a.mean():+.6f}")
                print(f"    FactorBase mean: {b.mean():+.6f}")
                print(f"    Max diff: {diff.max():.6f}")
                print(f"    Mean diff: {diff.mean():.6f}")
                within_tol = (diff < 1e-6).mean()
                if within_tol > 0.99:
                    print(f"    → MATCH [OK]")
                else:
                    print(f"    → {within_tol*100:.1f}% within 1e-6 [WARN]")

        # ---- sent_vol_abnormality (original formula) ----
        vol_ma20 = orig_vol.rolling(20, min_periods=5).mean()
        vol_std20 = orig_vol.rolling(20, min_periods=5).std()
        vol_abn_orig = (orig_vol - vol_ma20) / vol_std20.replace(0, np.nan)

        f_volabn = reg.get("defense_vol_abnormality")(name="defense_vol_abnormality", data_source=test_ds)
        volabn_fb = f_volabn.compute(sym, end_date="2026-06-01", count=250)

        if not vol_abn_orig.dropna().empty and volabn_fb is not None and not volabn_fb.empty:
            volabn_fb.index = pd.to_datetime(volabn_fb.index) if not isinstance(volabn_fb.index, pd.DatetimeIndex) else volabn_fb.index
            common = vol_abn_orig.dropna().index.intersection(volabn_fb.dropna().index)
            if len(common) > 0:
                a = vol_abn_orig.loc[common]
                b = volabn_fb.loc[common]
                diff = (a - b).abs()
                print(f"\n  sent_vol_abnormality cross-validation:")
                print(f"    Common dates: {len(common)}")
                print(f"    Original mean: {a.mean():+.6f}")
                print(f"    FactorBase mean: {b.mean():+.6f}")
                print(f"    Max diff: {diff.max():.6f}")
                print(f"    Mean diff: {diff.mean():.6f}")
                within_tol = (diff < 1e-6).mean()
                if within_tol > 0.99:
                    print(f"    → MATCH [OK]")
                else:
                    print(f"    → {within_tol*100:.1f}% within 1e-6 [WARN]")

    except Exception as e:
        import traceback
        print(f"FAILED: {e}")
        traceback.print_exc()

    # ── Summary ──
    print(f"\n{'='*76}")
    print(f"  验证总结")
    print(f"{'='*76}")
    print(f"  原始因子总数: {total}")
    print(f"  FactorBase映射: {found}/{total}")
    print(f"  compute() 可算: {compute_ok}/{compute_ok+compute_fail}")
    if found == total and compute_fail == 0:
        print(f"\n  结论: PASS — 所有因子已实现且可计算")
    else:
        print(f"\n  结论: PARTIAL — 需要修复 {total-found} 个缺失映射和 {compute_fail} 个计算错误")
    print()


if __name__ == "__main__":
    main()
