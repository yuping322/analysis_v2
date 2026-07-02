#!/usr/bin/env python3
"""Verify factor IC/Sharpe claims by running UnifiedEvaluator on all expressions.

Translates missing functions:
  negate(x) → -x   (defined as function)
  div(a,b)   → a/b (native Python)
  add(a,b)   → a+b (native Python)
  Med(x,n)   → ts_mean(x,n) (rolling mean proxy)
"""

import json, sys, time, warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Inject missing functions into the expression registry ──
from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS

def negate(x):
    return -x

def _div(a, b):
    return a / b

def _add(a, b):
    return a + b

def Med(series, n):
    n = int(n) if hasattr(n, '__int__') else n
    return series.rolling(window=n, min_periods=1).median()

EXPRESSION_FUNCS["negate"] = negate
EXPRESSION_FUNCS["NEGATE"] = negate
EXPRESSION_FUNCS["div"] = _div
EXPRESSION_FUNCS["DIV"] = _div
EXPRESSION_FUNCS["add"] = _add
EXPRESSION_FUNCS["ADD"] = _add
EXPRESSION_FUNCS["Med"] = Med
EXPRESSION_FUNCS["MED"] = Med

# Also register OBV lowercase alias
from analysis_v2.indicators import obv as _obv_func
EXPRESSION_FUNCS["obv"] = _obv_func

# ── All factors from the user's table ──
# (version, pool, name, claimed_ic, claimed_sharpe, expression)
FACTORS = [
    # V1: LHB 龙虎榜族
    (5, "csi1000", "lhb_forecast_mf", 0.3300, 6.591,
     "rank(zscore(lhb_stat_appear_times) + zscore(forecast_positive_ratio) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (3, "csi500", "lhb_inst_buy_mf", 0.3290, 7.879,
     "rank(zscore(lhb_inst_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (5, "csi500", "lhb_appear_buy_mf", 0.3060, 3.285,
     "rank(zscore(lhb_stat_appear_times) + zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (3, "csi500", "lhb_stat_total_amount_mf", 0.3028, 4.456,
     "rank(zscore(lhb_stat_total_amount) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (5, "csi500", "lhb_total_buy_mf", 0.2979, 4.456,
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (5, "csi500", "lhb_esg_gdhs_mf", 0.2900, 4.323,
     "rank(zscore(lhb_stat_appear_times) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # V2-V10: RZYE 融资余额族
    (5, "csi1000", "lhb_1m_rzye_mf", 0.2588, 6.093,
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (5, "csi1000", "lhb_buy_rzye_mf", 0.2376, 7.623,
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (7, "csi1000", "crossflow_rzye_delta_hsgt_accel", 0.2102, 7.290,
     "rank(zscore(negate(ts_delta(rzye, 5))) + zscore(ts_delta(hsgt_daily_add_amount, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (6, "csi500", "rzye_trend_20_gdhs", 0.1904, 8.153,
     "rank(zscore(negate(ts_av_diff(rzye, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # V2-V10: 量价合成族
    (8, "csi1000", "cov_vr_5_vwap_gdhs", 0.2441, 4.301,
     "rank(zscore(negate(ts_cov(volume, returns, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (6, "csi1000", "trisig_vwap_covamt_obv", 0.2376, 7.579,
     "rank(zscore(div(vwap, close)) + zscore(negate(ts_cov(returns, amount, 5))) + zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (6, "csi1000", "ensemble_vwap_covamt_gdhs", 0.2333, 5.619,
     "rank(zscore(add(zscore(div(vwap, close)), zscore(negate(ts_cov(returns, amount, 5))))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (8, "csi1000", "corr_rv_5_vwap_gdhs", 0.2328, 6.556,
     "rank(zscore(negate(ts_corr(returns, volume, 5))) + zscore(div(vwap, close)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (6, "csi1000", "obv_avdiff_10_vwap", 0.2267, 5.376,
     "rank(zscore(div(vwap, close)) + zscore(negate(ts_av_diff(obv(close, volume), 10))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # V11-V15: MSCI 基本面族
    (11, "csi1000", "trisig_msci_rsi_med", 0.3253, 9.276,
     "rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi1000", "msci_min20", 0.2595, 5.495,
     "rank(zscore(esg_msci_governance) + zscore(negate(div(close, ts_min(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi1000", "msci_rsi", 0.2500, 5.468,
     "rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi500", "msci_med20", 0.2238, 5.609,
     "rank(zscore(esg_msci_governance) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # V11-V15: ESG+hs300 复合族
    (14, "hs300", "lhb_inst_net_esg", 0.3095, 5.208,
     "rank(zscore(lhb_inst_net) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (15, "hs300", "portfolio_top5", 0.2335, 7.146,
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (15, "hs300", "q7_6sig", 0.2201, 3.443,
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(esg_msci_governance) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (14, "hs300", "ts20_q4_esg_repurchase_env", 0.2107, 7.444,
     "rank(ts_mean(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment), 20) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),

    # V16-V20: 基本面估值
    (16, "csi1000", "pb_pure", 0.0519, 1.161,
     "rank(negate(zscore(pb)))"),
]


def evaluate_factor(version, pool, name, claimed_ic, claimed_sharpe, expression):
    """Evaluate a single factor using UnifiedEvaluator.quick_scan."""
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator
    from analysis_v2.evaluation.unified_types import UnifiedConfig

    config = UnifiedConfig(
        do_adversarial=False,
        do_anti_overfit=False,
        do_backtest=False,
        export_json=False,
        export_html=False,
    )

    evaluator = UnifiedEvaluator(config=config)
    try:
        t0 = time.time()
        result = evaluator.quick_scan(expression, universe=pool, name=name)
        elapsed = time.time() - t0
        actual_ic = result.get("ic_mean", None)
        actual_ir = result.get("ic_ir", None)
        # Annualized IC Sharpe ≈ IR * sqrt(252)
        actual_sharpe = actual_ir * np.sqrt(252) if actual_ir is not None and np.isfinite(actual_ir) else None
        actual_score = result.get("score", None)
        actual_grade = result.get("grade", None)
        status = "OK"
    except Exception as e:
        elapsed = 0
        actual_ic = None
        actual_ir = None
        actual_sharpe = None
        actual_score = None
        actual_grade = None
        status = f"ERROR: {e}"

    return {
        "version": version,
        "pool": pool,
        "name": name,
        "claimed_ic": claimed_ic,
        "claimed_sharpe": claimed_sharpe,
        "actual_ic": actual_ic,
        "actual_ir": actual_ir,
        "actual_sharpe": actual_sharpe,
        "actual_score": actual_score,
        "actual_grade": actual_grade,
        "status": status,
        "elapsed_s": round(elapsed, 1),
        "expression": expression[:80],
    }


def main():
    print("═" * 100)
    print("  因子验证报告 — UnifiedEvaluator 批量评估")
    print(f"  共 {len(FACTORS)} 个因子  |  并行 10 个 worker")
    print("═" * 100)

    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        fut_map = {}
        for args in FACTORS:
            fut = pool.submit(evaluate_factor, *args)
            fut_map[fut] = args[2]  # name

        done = 0
        for fut in as_completed(fut_map):
            name = fut_map[fut]
            r = fut.result()
            results.append(r)
            done += 1
            print(f"  [{done:2d}/{len(FACTORS)}] {name:40s} "
                  f"IC={r['actual_ic'] or 'ERR':>8}  "
                  f"({r['elapsed_s']:5.1f}s)  {r['status'][:30]}")

    # Sort as original
    name_order = {f[2]: i for i, f in enumerate(FACTORS)}
    results.sort(key=lambda r: name_order.get(r["name"], 999))

    # ── Summary table ──
    print("\n" + "═" * 100)
    print("  对比汇总: 声称值 vs 实际值")
    print("═" * 100)

    header = f"{'#':>3} {'因子名称':32s} {'池':8s} {'声称IC':>8s} {'实际IC':>8s} {'声称SR':>7s} {'实际IR':>7s} {'实际SR':>7s} {'Score':>5s} {'等级':>4s}"
    print(header)
    print("-" * 105)

    matches = 0
    total = 0
    for i, r in enumerate(results):
        total += 1
        ci = r["claimed_ic"]
        ai = r["actual_ic"]
        cs = r["claimed_sharpe"]
        a_ir = r["actual_ir"]
        a_sr = r["actual_sharpe"]
        if ai is not None and abs(ai) > 0:
            ic_match = abs(ai - ci) / max(abs(ci), 0.001) < 0.3
            if ic_match:
                matches += 1
            match_mark = "✓" if ic_match else "✗"
        else:
            match_mark = "?"

        asi = f"{ai:.4f}" if ai else "  ERR"
        irs = f"{a_ir:.3f}" if a_ir else "  ERR"
        srs = f"{a_sr:.2f}" if a_sr else ""
        scs = f"{r['actual_score']:.0f}" if r["actual_score"] else ""
        grd = r["actual_grade"] or ""

        print(f"{i+1:>3} {r['name']:32s} {r['pool']:8s} "
              f"{ci:>8.4f} {asi:>8s} "
              f"{cs:>7.3f} {irs:>7s} {srs:>7s} "
              f"{scs:>5s} {grd:>4s}   {match_mark}")

    print("-" * 100)
    print(f"\n匹配率: {matches}/{total} ({matches/total*100:.1f}%)" if total > 0 else "")
    print(f"成功评估: {sum(1 for r in results if r['actual_ic'] is not None)}/{total}")

    # Save detailed results
    out_path = Path("scripts/debug/verify_results.json")
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
    print(f"\n详细结果已保存: {out_path}")


if __name__ == "__main__":
    main()
