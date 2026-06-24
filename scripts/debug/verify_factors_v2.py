#!/usr/bin/env python3
"""Optimized factor verification - load data once per universe."""

import json, time, warnings, sys, os, glob
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")

# Register missing functions globally
from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
from analysis_v2.indicators import obv as _obv_func
def negate(x): return -x
def _div(a,b): return a/b
def _add(a,b): return a+b
def Med(s,n):
    n = int(n) if hasattr(n, '__int__') else n
    return s.rolling(window=n, min_periods=1).median()
EXPRESSION_FUNCS.update({'negate':negate,'NEGATE':negate,'div':_div,'DIV':_div,
                         'add':_add,'ADD':_add,'Med':Med,'MED':Med,'obv':_obv_func,'rsi':EXPRESSION_FUNCS['RSI']})

from analysis_v2.factors.expression.evaluator import evaluate_expression
from quantgpt.data.provider import DataProvider

# ── All factors ──
FACTORS = [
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
    (5, "csi1000", "lhb_1m_rzye_mf", 0.2588, 6.093,
     "rank(zscore(lhb_stat_1m_pct) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (5, "csi1000", "lhb_buy_rzye_mf", 0.2376, 7.623,
     "rank(zscore(lhb_stat_total_buy) + zscore(negate(rzye)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (7, "csi1000", "crossflow_rzye_delta_hsgt_accel", 0.2102, 7.290,
     "rank(zscore(negate(ts_delta(rzye, 5))) + zscore(ts_delta(hsgt_daily_add_amount, 5)) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (6, "csi500", "rzye_trend_20_gdhs", 0.1904, 8.153,
     "rank(zscore(negate(ts_av_diff(rzye, 20))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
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
    (11, "csi1000", "trisig_msci_rsi_med", 0.3253, 9.276,
     "rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi1000", "msci_min20", 0.2595, 5.495,
     "rank(zscore(esg_msci_governance) + zscore(negate(div(close, ts_min(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi1000", "msci_rsi", 0.2500, 5.468,
     "rank(zscore(esg_msci_governance) + zscore(negate(rsi(close, 14))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (11, "csi500", "msci_med20", 0.2238, 5.609,
     "rank(zscore(esg_msci_governance) + zscore(negate(div(close, Med(close, 20)))) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (14, "hs300", "lhb_inst_net_esg", 0.3095, 5.208,
     "rank(zscore(lhb_inst_net) + zscore(esg_hz_score) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (15, "hs300", "portfolio_top5", 0.2335, 7.146,
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (15, "hs300", "q7_6sig", 0.2201, 3.443,
     "rank(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment) + zscore(yjbb_cfps) + zscore(hsgt_hold_pct) + zscore(esg_msci_governance) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (14, "hs300", "ts20_q4_esg_repurchase_env", 0.2107, 7.444,
     "rank(ts_mean(zscore(esg_hz_score) + zscore(repurchase_amount) + zscore(esg_msci_environment), 20) + zscore(negate(gdhs_change_pct)) + zscore(negate(trade_count)) + zscore(negate(market_cap)))"),
    (16, "csi1000", "pb_pure", 0.0519, 1.161,
     "rank(negate(zscore(pb)))"),
]


def load_valuation_cache():
    """Load market_cap from stock_valuation cache (all dates)."""
    base = "data_cache/market_data/daily/stock_valuation"
    all_parts = []
    for d in sorted(os.listdir(base)):
        fp = f"{base}/{d}/data.parquet"
        try:
            df = pd.read_parquet(fp, columns=["date", "symbol", "market_cap"])
            df["stock_code"] = df["symbol"].apply(lambda x: ".".join(reversed(x.split("."))) if "." in x else x)
            df["trade_date"] = pd.to_datetime(df["date"])
            all_parts.append(df[["stock_code", "trade_date", "market_cap"]])
        except Exception:
            pass
    result = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()
    result = result.drop_duplicates(subset=["stock_code", "trade_date"])
    print(f"  Valuation cache loaded: {len(result)} rows, {result['market_cap'].isna().mean()*100:.1f}% NaN")
    return result


def load_universe(provider, universe, val_df=None):
    """Load enhanced data for a universe once."""
    df = provider.load_price_data(universe, "2026-01-01", "2026-06-22")
    df = provider.load_fundamental_data(df)
    # Resolve merge conflicts: prefer factor-cache version (_y)
    for col in ["margin_balance", "margin_buy_amount", "margin_repay_amount"]:
        ycol = col + "_y"
        if ycol in df.columns:
            df[col] = df[ycol]
            df.drop(columns=[ycol, col + "_x"], errors="ignore", inplace=True)
    # Aliases
    if "rzye" not in df.columns and "margin_balance" in df.columns:
        df["rzye"] = df["margin_balance"]
    # Merge market_cap from valuation cache
    if val_df is not None and len(val_df) > 0:
        df = df.merge(val_df, on=["stock_code", "trade_date"], how="left")
    return df


def evaluate_expression_to_panel(expression, df):
    """Evaluate expression with cross-sectional rank (per date)."""
    from analysis_v2.factors.expression.evaluator import evaluate_expression
    
    # Strip outermost rank(...) — we'll apply it cross-sectionally after
    inner = expression.strip()
    if inner.startswith("rank(") and inner.endswith(")"):
        inner = inner[5:-1]
    elif inner.startswith("RANK(") and inner.endswith(")"):
        inner = inner[5:-1]
    
    # Evaluate the inner expression (TS ops work per-stock, zscore is global — close enough)
    result = evaluate_expression(inner, df)
    
    # Build date×symbol panel
    if isinstance(result, pd.Series) and "trade_date" in df.columns and "stock_code" in df.columns:
        result = result.copy()
        result.index = pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]], names=["date", "symbol"]
        )
        result = result.unstack("symbol")
        # Apply cross-sectional rank per date (rank across symbols)
        result = result.rank(axis=1, pct=True)
    return result


def compute_ic_for_panel(factor_panel, close_wide, horizon=1):
    """Compute cross-sectional Spearman IC for a factor panel."""
    from scipy.stats import spearmanr

    # Forward returns
    rets = close_wide.pct_change(horizon).shift(-horizon)

    # Align dates
    common_dates = factor_panel.index.intersection(rets.index)
    fp = factor_panel.loc[common_dates]
    rp = rets.loc[common_dates]

    ics = []
    for date in common_dates:
        f = fp.loc[date].dropna()
        r = rp.loc[date].dropna()
        common = f.index.intersection(r.index)
        if len(common) < 30:
            continue
        ic, _ = spearmanr(f[common], r[common])
        if not np.isnan(ic):
            ics.append(ic)

    if len(ics) < 5:
        return {"ic_mean": None, "ic_ir": None, "n_days": 0}
    ic_arr = np.array(ics)
    ic_mean = float(np.nanmean(ic_arr))
    ic_std = float(np.nanstd(ic_arr, ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 0 else 0.0
    return {"ic_mean": ic_mean, "ic_ir": ic_ir, "n_days": len(ic_arr)}


def main():
    print("=" * 110)
    print("  OPTIMIZED FACTOR VERIFICATION — load data once per universe")
    print("=" * 110)

    dp = DataProvider()
    # Pre-load valuation cache (market_cap for all stocks/dates)
    val_df = load_valuation_cache()
    # Group factors by universe
    by_universe = defaultdict(list)
    for f in FACTORS:
        by_universe[f[1]].append(f)

    results = []
    for universe in ["csi500", "csi1000", "hs300"]:
        factors_in = by_universe.get(universe, [])
        if not factors_in:
            continue
        print(f"\n--- Loading {universe} ({len(factors_in)} factors) ---")
        t0 = time.time()
        df = load_universe(dp, universe, val_df)
        print(f"  Data loaded: {len(df)} rows, {len(df.columns)} cols ({time.time()-t0:.0f}s)")

        # Close wide table for return computation
        close_wide = df.pivot_table(
            index="trade_date", columns="stock_code", values="close", aggfunc="first"
        )
        close_wide.index = pd.DatetimeIndex(close_wide.index)

        for ver, pool, name, ic_claim, sr_claim, expr in factors_in:
            t1 = time.time()
            try:
                panel = evaluate_expression_to_panel(expr, df)
                ic_result = compute_ic_for_panel(panel, close_wide)
                actual_ic = ic_result["ic_mean"]
                actual_ir = ic_result["ic_ir"]
                ndays = ic_result["n_days"]
                actual_sr = actual_ir * (252**0.5) if actual_ir else None
                status = f"OK ({ndays}d)"
            except Exception as e:
                actual_ic = actual_ir = actual_sr = None
                status = str(e)[:60]
            elapsed = time.time() - t1
            results.append({
                "ver": ver, "pool": pool, "name": name,
                "ic_claim": ic_claim, "sr_claim": sr_claim,
                "ic": actual_ic, "ir": actual_ir, "sr": actual_sr,
                "status": status, "elapsed_s": round(elapsed, 1),
            })
            ic_str = f"{actual_ic:.4f}" if actual_ic is not None else "  ERR"
            ir_str = f"{actual_ir:.3f}" if actual_ir is not None else "  ERR"
            print(f"  {name:35s} IC={ic_str} IR={ir_str} ({elapsed:.0f}s) {status[:30]}")

    # Summary table
    print("\n" + "=" * 110)
    print(f"  {'#':>3} {'因子':30s} {'池':8s} {'声称IC':>8s} {'实际IC':>8s} {'声称SR':>7s} {'实际IR':>7s} {'实际SR':>7s}")

    match_ok = 0
    for i, r in enumerate(results):
        asi = f"{r['ic']:.4f}" if r['ic'] is not None else "  ERR"
        irs = f"{r['ir']:.3f}" if r['ir'] is not None else "  ERR"
        srs = f"{r['sr']:.2f}" if r['sr'] is not None else ""
        if r['ic'] is not None:
            if abs(r['ic'] - r['ic_claim']) / max(abs(r['ic_claim']), 0.001) < 0.3:
                match_ok += 1
                mm = "✓"
            else:
                mm = "✗"
        else:
            mm = "?"
        print(f"  {i+1:>3} {r['name']:30s} {r['pool']:8s} {r['ic_claim']:>8.4f} {asi:>8s} {r['sr_claim']:>7.3f} {irs:>7s} {srs:>7s} {mm}")

    n_ok = sum(1 for r in results if r['ic'] is not None)
    print(f"\n  匹配: {match_ok}/{len(results)}  |  成功评估: {n_ok}/{len(results)}")
    out = Path("scripts/debug/verify_results.json")
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"  结果已保存: {out}")


if __name__ == "__main__":
    main()
