#!/usr/bin/env python3
"""Verify factor IC for 2026 using analysis_v2 data_cache directly."""

import json, time, warnings, sys, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/QuantGPT")

from analysis_v2.factors.expression.functions import EXPRESSION_FUNCS
from analysis_v2.indicators import obv as _obv_func

def negate(x): return -x
def _div(a,b): return a/b
def _add(a,b): return a+b
def Med(s,n):
    n = int(n) if hasattr(n, '__int__') else n
    return s.rolling(window=n, min_periods=1).median()

EXPRESSION_FUNCS.update({'negate':negate,'NEGATE':negate,'div':_div,'DIV':_div,
                         'add':_add,'ADD':_add,'Med':Med,'MED':Med,
                         'obv':_obv_func,'rsi':EXPRESSION_FUNCS['RSI']})
from analysis_v2.factors.expression.evaluator import evaluate_expression
from scipy.stats import spearmanr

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


# ── Column status tracking ──
MISSING_COLUMNS = {}  # col -> reason

def load_universe_members(universe, date="2026-01-01"):
    """Load universe members from analysis_v2 index_weights or hardcoded list."""
    try:
        iw = pd.read_parquet(
            "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/index_weight/"
            f"date={date}/data.parquet"
        )
        idx_map = {
            "csi500": "000905.SH", "csi1000": "000852.SH", "hs300": "000300.SH"
        }
        idx = idx_map.get(universe)
        if idx is None:
            return []
        members = iw[iw["index_code"] == idx]["symbol"].dropna().str.lower().str.replace(".", "").unique().tolist()
        if not len(members):
            return []
        return [m.replace("sh", "").replace("sz", "").replace("bj", "") for m in members]
    except Exception:
        pass
    return []


def load_data_for_universe(universe, start="2026-01-01", end="2026-06-22"):
    """Load daily + valuation + margin data for a universe."""
    from analysis_v2.data.storage import StorageDataSource
    ds = StorageDataSource()

    # Get universe symbols
    symbols = load_universe_members(universe, end)
    if not symbols:
        print(f"  [warn] Cannot load {universe} members, using all available")
        symbols = None

    # Load stock daily
    df = ds.get_stock_daily_bulk(
        symbols=symbols, start_date=start, end_date=end, adjust="none"
    )
    if df is None or len(df) == 0:
        # Fallback: read parquet directly
        return _load_parquet_direct(universe, start, end)

    df = df.rename(columns={"date": "trade_date", "change_pct": "pct_change"})
    df["vwap"] = df["amount"] / df["volume"] / 100  # yuan per share
    df["returns"] = df["pct_change"] / 100
    for col in ["volume", "amount"]:
        df[col] = df[col].astype(float)
    return df


def _load_parquet_direct(universe, start="2026-01-01", end="2026-06-22"):
    """Direct parquet loading fallback."""
    import glob as _glob
    daily_dir = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_daily"
    parts = []
    for d in sorted(os.listdir(daily_dir)):
        if d < f"date={start[:10]}" or d > f"date={end[:10]}":
            continue
        f = os.path.join(daily_dir, d, "data.parquet")
        if os.path.exists(f):
            df = pd.read_parquet(f)
            df["trade_date"] = pd.to_datetime(df["date"])
            parts.append(df)
    if not parts:
        return pd.DataFrame()
    all_df = pd.concat(parts, ignore_index=True)
    all_df = all_df.drop_duplicates(subset=["symbol", "trade_date"])
    # Derive fields
    all_df["stock_code"] = all_df["symbol"].str.lower().str.strip()
    # Extract bare code (e.g., "000001.sz" -> "000001")
    all_df["_bare_code"] = all_df["stock_code"].str.replace(r'\.(sz|sh|bj)$', '', regex=True)
    all_df["vwap"] = all_df["amount"] / all_df["volume"].replace(0, np.nan) / 100
    # Compute returns from close (change_pct is empty in 2026 data)
    all_df = all_df.sort_values(["stock_code", "trade_date"])
    all_df["returns"] = all_df.groupby("stock_code")["close"].transform(lambda x: x.pct_change())
    # Merge valuation
    val_parts = []
    val_dir = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_valuation"
    for d in sorted(os.listdir(val_dir)):
        if d < f"date={start[:10]}" or d > f"date={end[:10]}":
            continue
        f = os.path.join(val_dir, d, "data.parquet")
        if os.path.exists(f):
            dfv = pd.read_parquet(f, columns=["symbol", "date", "market_cap", "pe_ratio", "pb_ratio"])
            dfv["trade_date"] = pd.to_datetime(dfv["date"])
            val_parts.append(dfv)
    if val_parts:
        val_df = pd.concat(val_parts, ignore_index=True)
        val_df = val_df.drop_duplicates(subset=["symbol", "trade_date"])
        val_df["stock_code"] = val_df["symbol"].str.lower().str.strip()
        val_df["_bare_code"] = val_df["stock_code"].str.replace(r'\.(sz|sh|bj)$', '', regex=True)
        val_df["pb"] = val_df["pb_ratio"]
        # Merge by bare_code to handle format mismatch with stock_daily
        all_df = all_df.merge(
            val_df[["_bare_code", "trade_date", "market_cap", "pb"]],
            on=["_bare_code", "trade_date"], how="left"
        )

    # Merge margin data (rzye proxy: margin_balance)
    mg_parts = []
    mg_dir = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/margin_trading"
    for d in sorted(os.listdir(mg_dir)):
        if d < f"date={start[:10]}" or d > f"date={end[:10]}":
            continue
        f = os.path.join(mg_dir, d, "data.parquet")
        if os.path.exists(f):
            dfm = pd.read_parquet(f)
            dfm["trade_date"] = pd.to_datetime(dfm["date"]) if "date" in dfm.columns else pd.to_datetime(d.split("=")[1])
            mg_parts.append(dfm)
    if mg_parts:
        mg_df = pd.concat(mg_parts, ignore_index=True)
        mg_df["_bare_code"] = mg_df["symbol"].astype(str).str.strip()
        mg_df = mg_df.drop_duplicates(subset=["_bare_code", "trade_date"])
        # Print debug
        print(f"  Margin data: {len(mg_df)} rows, {mg_df['_bare_code'].nunique()} stocks")
        all_df = all_df.merge(
            mg_df[["_bare_code", "trade_date", "margin_balance"]],
            on=["_bare_code", "trade_date"], how="left"
        )
        # Also ffill margin_balance per stock
        all_df["margin_balance"] = all_df.groupby("stock_code")["margin_balance"].transform(lambda x: x.ffill())
        # Aliases
    if "rzye" not in all_df.columns and "margin_balance" in all_df.columns:
        all_df["rzye"] = all_df["margin_balance"]

    return all_df


def safe_zscore(series):
    """zscore that handles all-NaN / constant inputs."""
    s = series.dropna()
    if len(s) < 3 or s.std() == 0:
        return pd.Series(0.0, index=series.index)
    mu, sig = s.mean(), s.std()
    return (series - mu) / sig


def _extract_columns_from_expr(expr):
    """Extract column names referenced in an expression."""
    import re
    # Remove function calls (zscore, negate, div, add, etc.)
    cleaned = re.sub(r'\b[a-zA-Z_][a-zA-Z0-9_]*\s*\(', '', expr)
    cleaned = re.sub(r'[()+\-*/,]', ' ', cleaned)
    # Also extract from inner of rank()
    inner = expr.strip()
    if inner.startswith("rank(") and inner.endswith(")"):
        inner = inner[5:-1]
    cleaned_inner = re.sub(r'\b[a-zA-Z_][a-zA-Z0-9_]*\s*\(', '', inner)
    cleaned_inner = re.sub(r'[()+\-*/,]', ' ', cleaned_inner)
    tokens = set(cleaned.split()) | set(cleaned_inner.split())
    # Filter to likely column names (lowercase, no all-caps keywords)
    keywords = {'rank', 'zscore', 'negate', 'div', 'add', 'rsi', 'obv', 'ts_cov',
                'ts_corr', 'ts_delta', 'ts_av_diff', 'ts_min', 'ts_mean', 'Med'}
    columns = {t for t in tokens if t.isidentifier() and t not in keywords and not t.isupper()}
    return columns


SAFE_ZSCORE_BACKUP = None

def evaluate_expression_v2(expr, df):
    """Evaluate expression with safe zscore and missing column handling."""
    global SAFE_ZSCORE_BACKUP
    # Extract referenced columns
    ref_cols = _extract_columns_from_expr(expr)
    missing = ref_cols - set(df.columns)
    for col in missing:
        MISSING_COLUMNS[col] = f"missing in {len(df)} rows"
        df[col] = np.nan

    for col in df.columns:
        if col not in ('stock_code', 'trade_date', 'symbol', 'date') and df[col].isna().all():
            MISSING_COLUMNS.setdefault(col, f"all NaN in {len(df)} rows")

    inner = expr.strip()
    if inner.startswith("rank(") and inner.endswith(")"):
        inner = inner[5:-1]
    elif inner.startswith("RANK(") and inner.endswith(")"):
        inner = inner[5:-1]

    # Patch zscore in EXPRESSION_FUNCS (used by evaluator)
    if SAFE_ZSCORE_BACKUP is None:
        SAFE_ZSCORE_BACKUP = EXPRESSION_FUNCS.get("zscore")
    EXPRESSION_FUNCS["zscore"] = safe_zscore

    try:
        result = evaluate_expression(inner, df)
    finally:
        if SAFE_ZSCORE_BACKUP is not None:
            EXPRESSION_FUNCS["zscore"] = SAFE_ZSCORE_BACKUP

    if isinstance(result, pd.Series) and "trade_date" in df.columns and "stock_code" in df.columns:
        panel = result.copy()
        panel.index = pd.MultiIndex.from_arrays(
            [df["trade_date"], df["stock_code"]], names=["date", "symbol"]
        )
        panel = panel.unstack("symbol")
        panel = panel.rank(axis=1, pct=True)
        return panel
    return result


def compute_ic(factor_panel, close_wide, horizon=1):
    rets = close_wide.pct_change(horizon).shift(-horizon)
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
    return {
        "ic_mean": float(np.nanmean(ic_arr)),
        "ic_ir": float(np.nanmean(ic_arr) / max(np.nanstd(ic_arr, ddof=1), 1e-10)),
        "n_days": len(ic_arr),
    }


def main():
    print("=" * 110)
    print("  FACTOR VERIFICATION v3 — analysis_v2 data_cache (2026)")
    print("=" * 110)

    results = []
    by_universe = defaultdict(list)
    for f in FACTORS:
        by_universe[f[1]].append(f)

    for universe in ["csi500", "csi1000", "hs300"]:
        factors_in = by_universe.get(universe, [])
        if not factors_in:
            continue
        print(f"\n--- Loading {universe} ({len(factors_in)} factors) ---")
        t0 = time.time()
        df = _load_parquet_direct(universe, "2026-01-01", "2026-06-22")
        if len(df) == 0:
            print(f"  [skip] No data loaded for {universe}")
            for f in factors_in:
                results.append({"ver": f[0], "pool": f[1], "name": f[2],
                                "ic_claim": f[3], "sr_claim": f[4],
                                "ic": None, "ir": None, "sr": None,
                                "status": "NO_DATA", "elapsed_s": 0})
            continue

        # Forward-fill per stock for sparse columns
        ffill_cols = [c for c in df.columns if c not in ("stock_code", "trade_date", "symbol")]
        df = df.sort_values(["stock_code", "trade_date"])
        for col in ffill_cols:
            df[col] = df.groupby("stock_code")[col].transform(lambda x: x.ffill())

        print(f"  Data loaded: {len(df)} rows, {len(df.columns)} cols ({time.time()-t0:.0f}s)")
        print(f"  Unique stocks: {df['stock_code'].nunique()}")
        print(f"  Date range: {df['trade_date'].min()} to {df['trade_date'].max()}")

        # Report NaN ratios
        for col in ["margin_balance", "market_cap", "pb_ratio"]:
            if col in df.columns:
                nn = df[col].notna().mean() * 100
                print(f"  {col}: {nn:.0f}% non-null")

        # Pivot close for returns
        close_wide = df.pivot_table(
            index="trade_date", columns="stock_code", values="close", aggfunc="first"
        )
        close_wide.index = pd.DatetimeIndex(close_wide.index)

        for ver, pool, name, ic_claim, sr_claim, expr in factors_in:
            t1 = time.time()
            try:
                panel = evaluate_expression_v2(expr, df)
                if panel is None or not isinstance(panel, pd.DataFrame):
                    status = f"EVAL_ERR ({type(panel).__name__})"
                    actual_ic = actual_ir = actual_sr = None
                else:
                    ic_result = compute_ic(panel, close_wide)
                    actual_ic = ic_result["ic_mean"]
                    actual_ir = ic_result["ic_ir"]
                    ndays = ic_result["n_days"]
                    actual_sr = actual_ir * (252 ** 0.5) if actual_ir else None
                    status = f"OK ({ndays}d)"
            except Exception as e:
                actual_ic = actual_ir = actual_sr = None
                status = str(e)[:80]

            elapsed = time.time() - t1
            results.append({
                "ver": ver, "pool": pool, "name": name,
                "ic_claim": ic_claim, "sr_claim": sr_claim,
                "ic": actual_ic, "ir": actual_ir, "sr": actual_sr,
                "status": status, "elapsed_s": round(elapsed, 1),
            })
            ic_str = f"{actual_ic:.4f}" if actual_ic is not None else "  ERR"
            ir_str = f"{actual_ir:.3f}" if actual_ir is not None else "  ERR"
            print(f"  {name:35s} IC={ic_str} IR={ir_str} ({elapsed:.0f}s) {status[:40]}")

    # Summary
    print("\n" + "=" * 110)
    print(f"  {'#':>3} {'因子':30s} {'池':8s} {'声称IC':>8s} {'实际IC':>8s} {'声称SR':>7s} {'实际IR':>7s} {'实际SR':>7s}")
    match_ok = 0
    for i, r in enumerate(results):
        asi = f"{r['ic']:.4f}" if r['ic'] is not None else "  ERR"
        irs = f"{r['ir']:.3f}" if r['ir'] is not None else "  ERR"
        srs = f"{r['sr']:.2f}" if r['sr'] is not None else ""
        if r['ic'] is not None:
            mm = "✓" if abs(r['ic'] - r['ic_claim']) / max(abs(r['ic_claim']), 0.001) < 0.3 else "✗"
            if mm == "✓": match_ok += 1
        else:
            mm = "?"
        print(f"  {i+1:>3} {r['name']:30s} {r['pool']:8s} {r['ic_claim']:>8.4f} {asi:>8s} {r['sr_claim']:>7.3f} {irs:>7s} {srs:>7s} {mm}")

    n_ok = sum(1 for r in results if r['ic'] is not None)
    print(f"\n  匹配: {match_ok}/{len(results)}  |  成功评估: {n_ok}/{len(results)}")
    print(f"  缺失列: {MISSING_COLUMNS}")
    out = Path("scripts/debug/verify_v3_results.json")
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"  结果已保存: {out}")


if __name__ == "__main__":
    main()
