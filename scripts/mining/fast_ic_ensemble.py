#!/usr/bin/env python3
"""IC stability: 14 cache + ~45 OHLCV factors × 6 transforms = ~350 candidates. 3 years."""
from __future__ import annotations

import json, logging, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

output_dir = Path("output/ic_ensemble_v2")
output_dir.mkdir(parents=True, exist_ok=True)

CACHE = [
    "pe_ratio","pb_ratio","ps_ratio","pcf_ratio",
    "market_cap","circulating_market_cap","natural_log_of_market_cap","cube_of_size",
    "ema_5","ema_12","ema_26",
    "macd_dif","macd_dea","macd_hist",
]

TRANSFORMS = [(None,"raw"),("abs","abs"),("log","log"),("sqrt","sqrt"),("rank","rank"),("zscore","zscore")]


def load_ohlcv(start: str, end: str, symbols: set[str]) -> pd.DataFrame:
    import duckdb
    md_base = Path("data_cache/market_data/daily/stock_daily")
    paths = []
    for d in sorted(md_base.iterdir()):
        ds = d.name.replace("date=", "")
        if start <= ds <= end:
            for pf in d.iterdir():
                if pf.suffix == ".parquet": paths.append(str(pf))
    conn = duckdb.connect()
    pl = ", ".join(f"'{p}'" for p in paths)
    df = conn.execute(
        "SELECT symbol,date,open,high,low,close,volume,amount,turnover_rate "
        "FROM read_parquet([%s],union_by_name=true) WHERE close IS NOT NULL ORDER BY symbol,date" % pl
    ).fetchdf()
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    return df[df["symbol"].isin(symbols)]


def rolling(arr, w):
    out = np.full(len(arr), np.nan)
    for i in range(w-1, len(arr)):
        out[i] = np.nanmean(arr[i-w+1:i+1])
    return out

def rolling_max(arr, w):
    out = np.full(len(arr), np.nan)
    for i in range(w-1, len(arr)):
        out[i] = np.nanmax(arr[i-w+1:i+1])
    return out

def rolling_min(arr, w):
    out = np.full(len(arr), np.nan)
    for i in range(w-1, len(arr)):
        out[i] = np.nanmin(arr[i-w+1:i+1])
    return out

def rolling_std(arr, w):
    out = np.full(len(arr), np.nan)
    for i in range(w-1, len(arr)):
        out[i] = np.nanstd(arr[i-w+1:i+1])
    return out

def rolling_ewm(arr, span):
    """Simple EMA with span."""
    alpha = 2 / (span + 1)
    out = np.full(len(arr), np.nan)
    for i in range(len(arr)):
        if i == 0:
            out[i] = arr[i]
        else:
            out[i] = alpha * arr[i] + (1-alpha) * (out[i-1] if not np.isnan(out[i-1]) else arr[i])
    return out


def compute_all_factors(ohlcv: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Compute 40+ technical factors from OHLCV."""
    print(f"  Computing factors for {len(symbols)} symbols...", flush=True)
    t0 = time.time()
    rows = []
    o = ohlcv.set_index(["symbol","date"]).sort_index()

    for si, sym in enumerate(symbols):
        if (si+1) % 100 == 0:
            print(f"    {si+1}/{len(symbols)} [{time.time()-t0:.0f}s]", flush=True)
        sd = ohlcv[ohlcv["symbol"]==sym].sort_values("date")
        if len(sd) < 60:
            continue
        c = sd["close"].values.astype(float)
        h = sd["high"].values.astype(float)
        l = sd["low"].values.astype(float)
        op = sd["open"].values.astype(float)
        v = sd["volume"].values.astype(float)
        amt = sd["amount"].values.astype(float)
        dates = sd["date"].values
        n = len(c)

        # ── Moving averages ──
        ma5 = rolling(c, 5); ma10 = rolling(c, 10); ma20 = rolling(c, 20)
        ma60 = rolling(c, 60); ma120 = rolling(c, 120)

        # ── EMA alternatives (from cache: ema_5,12,26) ──
        ema20 = rolling_ewm(c, 20)

        # ── Bias (deviation from MA) ──
        bias5 = (c / ma5 - 1) * 100; bias10 = (c / ma10 - 1) * 100
        bias20 = (c / ma20 - 1) * 100

        # ── RSI 6 & 14 ──
        def rsi(arr, w):
            d = np.diff(arr, prepend=arr[0])
            g = np.where(d>0,d,0); l_ = np.where(d<0,-d,0)
            ag = rolling(g, w); al = rolling(l_, w)
            rs = ag / np.maximum(al,1e-10)
            return 100 - 100 / (1 + rs)
        rsi6 = rsi(c, 6); rsi14 = rsi(c, 14)

        # ── KDJ ──
        low9 = rolling_min(l, 9); high9 = rolling_max(h, 9)
        rsv = (c - low9) / np.maximum(high9-low9, 1e-10) * 100
        k = np.full(n, np.nan); d_ = np.full(n, np.nan)
        for i in range(n):
            if i==0: k[i]=50; d_[i]=50
            else:
                k[i]=2/3*(k[i-1])+1/3*(rsv[i] if not np.isnan(rsv[i]) else 50)
                d_[i]=2/3*(d_[i-1])+1/3*k[i]

        # ── ROC (Rate of Change) ──
        def roc(arr, w):
            out = np.full(len(arr), np.nan)
            for i in range(w, len(arr)):
                out[i] = (arr[i] / max(arr[i-w], 1e-10) - 1) * 100
            return out
        roc6 = roc(c, 6); roc12 = roc(c, 12); roc20 = roc(c, 20)

        # ── ATR (Average True Range) ──
        tr = np.maximum(h-l, np.maximum(abs(h-np.roll(c,1)), abs(l-np.roll(c,1))))
        tr[0] = h[0]-l[0]
        atr14 = rolling(tr, 14)
        atr_norm = atr14 / np.maximum(c, 1e-10)

        # ── CCI (Commodity Channel Index) ──
        tp = (h + l + c) / 3
        tp_ma = rolling(tp, 20)
        tp_mad = rolling(abs(tp - tp_ma), 20)
        cci20 = (tp - tp_ma) / np.maximum(tp_mad * 0.015, 1e-10)

        # ── Bollinger Band Width ──
        bb_mid = ma20
        bb_std = rolling_std(c, 20)
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std
        boll_width = (bb_upper - bb_lower) / np.maximum(bb_mid, 1e-10)

        # ── Candlestick ──
        body = abs(c - op)
        body_ratio = body / np.maximum(h - l, 1e-10)
        upper_shadow = (h - np.maximum(c, op)) / np.maximum(h - l, 1e-10)
        lower_shadow = (np.minimum(c, op) - l) / np.maximum(h - l, 1e-10)
        clv = ((c - l) - (h - c)) / np.maximum(h - l, 1e-10)  # Close Location Value

        # ── Volume ──
        vol_ma5 = rolling(v, 5); vol_ma10 = rolling(v, 10); vol_ma20 = rolling(v, 20)
        amount_ma5 = rolling(amt, 5); amount_ma10 = rolling(amt, 10)

        # Volume ROC
        vroc6 = roc(v, 6); vroc12 = roc(v, 12)

        # Volume ratio (current / avg)
        vol_ratio = v / np.maximum(vol_ma5, 1e-10)
        amount_ratio = amt / np.maximum(amount_ma5, 1e-10)

        # ── Price changes / returns ──
        def pct_chg(arr, w):
            out = np.full(len(arr), np.nan)
            for i in range(w, len(arr)):
                out[i] = arr[i] / max(arr[i-w], 1e-10) - 1
            return out
        price_chg1 = pct_chg(c, 1); price_chg5 = pct_chg(c, 5)
        log_ret1 = np.full(n, np.nan)
        log_ret1[1:] = np.log(c[1:] / np.maximum(c[:-1], 1e-10))

        # Reversal 10: (close - close 10 days ago) / ATR
        reversal10 = np.full(n, np.nan)
        for i in range(10, n):
            reversal10[i] = (c[i] - c[i-10]) / max(atr14[i], 1e-10)

        # ── VWAP ──
        cum_vp = np.cumsum(c * v)
        cum_v = np.cumsum(v)
        vwap = cum_vp / np.maximum(cum_v, 1e-10)

        # ── Force Index ──
        force_idx = np.full(n, np.nan)
        force_idx[1:] = (c[1:] - c[:-1]) * v[1:]
        force_idx_ma = rolling(force_idx, 13)

        # ── OBV (simplified) ──
        obv = np.full(n, np.nan)
        obv[0] = v[0]
        for i in range(1, n):
            if c[i] > c[i-1]:
                obv[i] = obv[i-1] + v[i]
            elif c[i] < c[i-1]:
                obv[i] = obv[i-1] - v[i]
            else:
                obv[i] = obv[i-1]
        obv_slope = (obv - rolling(obv, 20)) / 20

        # ── VWMA (Volume Weighted MA) ──
        vwma20 = np.full(n, np.nan)
        for i in range(19, n):
            vwma20[i] = np.sum(c[i-19:i+1] * v[i-19:i+1]) / max(np.sum(v[i-19:i+1]), 1e-10)
        price_vwma = c / np.maximum(vwma20, 1e-10) - 1

        # ── Momentum ──
        mom10 = np.full(n, np.nan)
        for i in range(10, n):
            mom10[i] = c[i] - c[i-10]

        # ── Turnover ──
        tr_rate = sd["turnover_rate"].values.astype(float) if "turnover_rate" in sd.columns else np.full(n, np.nan)
        turnover_ma20 = rolling(tr_rate, 20)

        # ── Assemble row ──
        for i in range(n):
            rows.append({
                "symbol": sym, "date": dates[i],
                "ma_5": ma5[i], "ma_10": ma10[i], "ma_20": ma20[i], "ma_60": ma60[i], "ma_120": ma120[i],
                "ema_20": ema20[i],
                "bias_5": bias5[i], "bias_10": bias10[i], "bias_20": bias20[i],
                "rsi_6": rsi6[i], "rsi_14": rsi14[i],
                "kdj_k": k[i], "kdj_d": d_[i],
                "roc_6": roc6[i], "roc_12": roc12[i], "roc_20": roc20[i],
                "atr_14": atr14[i], "atr_norm": atr_norm[i],
                "cci_20": cci20[i],
                "boll_width": boll_width[i],
                "body_ratio": body_ratio[i], "upper_shadow": upper_shadow[i],
                "lower_shadow": lower_shadow[i], "clv": clv[i],
                "vol_ma_5": vol_ma5[i], "vol_ma_10": vol_ma10[i], "vol_ma_20": vol_ma20[i],
                "amount_ma_5": amount_ma5[i], "amount_ma_10": amount_ma10[i],
                "vroc_6": vroc6[i], "vroc_12": vroc12[i],
                "vol_ratio": vol_ratio[i], "amount_ratio": amount_ratio[i],
                "price_chg_1": price_chg1[i], "price_chg_5": price_chg5[i],
                "log_ret_1": log_ret1[i],
                "reversal_10": reversal10[i],
                "vwap": vwap[i],
                "force_idx": force_idx[i], "force_idx_ma": force_idx_ma[i],
                "obv_slope": obv_slope[i],
                "vwma_20": vwma20[i], "price_vwma": price_vwma[i],
                "mom_10": mom10[i],
                "turnover_ma_20": turnover_ma20[i],
            })

    result = pd.DataFrame(rows)
    print(f"  Done [{time.time()-t0:.0f}s]: {result.shape}", flush=True)
    return result


def main():
    t0 = time.time()
    period = ("2023-01-01", "2025-12-31")
    n_sym = 500

    print("=" * 70)
    print("  IC STABILITY v2 — 14 cache + ~45 computed factors × 6 transforms")
    print("=" * 70)
    print(f"  Period: {period[0]} → {period[1]}")
    print(f"  Symbols: {n_sym}")

    # ── 1. Build panel ──────────────────────────────────────────────
    print(f"\n{'─'*70}\n  [1/3] Building panel...\n{'─'*70}")
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp
    panel_cache = bfp(period[0], period[1], max_symbols=n_sym,
                       return_horizon=1, winsorize=True, standardize=True)
    symbols = set(panel_cache.index.get_level_values("symbol").unique())
    print(f"  Cached: {panel_cache.shape}")

    ohlcv = load_ohlcv(period[0], period[1], symbols)
    print(f"  OHLCV:  {ohlcv.shape}")

    tech = compute_all_factors(ohlcv, sorted(symbols))
    tech["date"] = pd.to_datetime(tech["date"])
    tech.set_index(["date","symbol"], inplace=True)
    tech_cols = [c for c in tech.columns if c not in ("date","symbol","returns")]

    common = panel_cache.index.intersection(tech.index)
    panel = panel_cache.loc[common].copy()
    fac_list = [c for c in CACHE if c in panel.columns] + tech_cols
    for c in tech_cols:
        if c in tech.columns:
            panel[c] = tech.loc[common, c]

    from analysis_v2.mining.factor_panel import _winsorize_panel, _standardize_panel
    _winsorize_panel(panel, tech_cols)
    _standardize_panel(panel, tech_cols)
    panel = panel.dropna(subset=fac_list, how="all")
    print(f"  Final: {panel.shape[0]} rows × {panel.shape[1]} cols, "
          f"{panel.index.get_level_values('symbol').nunique()} symbols, "
          f"{panel.index.get_level_values('date').nunique()} dates, "
          f"[{time.time()-t0:.0f}s]")

    # ── 2. IC computation ───────────────────────────────────────────
    print(f"\n{'─'*70}\n  [2/3] Computing IC for {len(fac_list)}×{len(TRANSFORMS)} candidates...\n{'─'*70}")
    from scipy.stats import spearmanr
    results = []; ic_map = {}

    for fi, factor in enumerate(fac_list):
        raw = panel[factor]
        for tf, tf_name in TRANSFORMS:
            name = f"{tf_name}({factor})" if tf_name != "raw" else factor
            if tf is None: tv = raw
            elif tf_name == "sq": tv = raw**2
            else:
                safe = {c: panel[c] for c in panel.columns}
                safe.update({"np":np,"pd":pd,"log":lambda x: np.log(x.abs().clip(lower=1e-12)),
                    "sqrt":lambda x: np.sqrt(x.clip(lower=0)),"abs":np.abs,
                    "rank":lambda x: x.rank(pct=True),
                    "zscore":lambda x: (x-x.mean())/(x.std()+1e-12)})
                try:
                    tv = eval(f"{tf}({factor})",{"__builtins__":{}},safe)
                    tv = tv.replace([np.inf,-np.inf],np.nan)
                except: continue
            df_ic = tv.to_frame("f")
            df_ic["r"] = panel["returns"]
            df_ic = df_ic.dropna()
            ics = {}
            for date, grp in df_ic.groupby(level="date"):
                fv, rv = grp["f"].values, grp["r"].values
                if len(fv)<30 or np.all(fv==fv[0]) or np.all(rv==rv[0]): continue
                try:
                    ic,_ = spearmanr(fv,rv)
                    if not np.isnan(ic): ics[date]=ic
                except: continue
            if len(ics) < 30: continue
            ic_series = pd.Series(ics).sort_index()
            ic_series.index = pd.DatetimeIndex(ic_series.index)
            ic_map[name] = ic_series
            roll = ic_series.rolling(60,min_periods=30).apply(
                lambda x: x.mean()/(x.std()+1e-10)*np.sqrt(60), raw=True).dropna()
            results.append({
                "name":name,"factor":factor,"transform":tf_name,
                "ic_mean":round(float(ic_series.mean()),5),
                "roll_icir_mean":round(float(roll.mean()),3),
                "roll_icir_std":round(float(roll.std()),3),
                "pos_pct":round(float((roll>0).mean())*100,1),
                "n_dates":len(ic_series),
            })

    df_res = pd.DataFrame(results)
    df_res["stability"] = df_res.apply(
        lambda r: abs(r["roll_icir_mean"])*abs(r["ic_mean"])/max(r["roll_icir_std"],0.01), axis=1)
    df_res.sort_values("stability",ascending=False,inplace=True)
    df_res.reset_index(drop=True,inplace=True)
    print(f"  Completed: {len(df_res)} valid [{time.time()-t0:.0f}s]")

    # ── 3. Print + Ensemble ─────────────────────────────────────────
    print(f"\n{'─'*70}\n  [3/3] TOP 30 by Stability\n{'─'*70}")
    print(f"  {'Rank':<5} {'Name':<35} {'IC_mean':<9} {'Roll_ICIR':<9} {'Pos%':<7} {'Stab':<8}")
    print(f"  {'─'*5} {'─'*35} {'─'*9} {'─'*9} {'─'*7} {'─'*8}")
    for i, r in df_res.head(30).iterrows():
        print(f"  {i+1:<5} {r['name']:<35} {r['ic_mean']:<9.5f} {r['roll_icir_mean']:<9.3f} {r['pos_pct']:<7.1f} {r['stability']:<8.4f}")

    # Ensemble
    print(f"\n{'─'*70}\n  Ensemble selection\n{'─'*70}")
    top_fn = df_res.head(40)["name"].tolist()
    ic_df = pd.DataFrame({n:ic_map[n] for n in top_fn if n in ic_map})
    corr = ic_df.corr(method="spearman")
    selected = []; ranked = df_res.head(40)["name"].tolist(); remaining = set(ranked)
    for cand in ranked:
        if cand not in remaining: continue
        selected.append(cand); remaining.discard(cand)
        if cand in corr.columns:
            for hc in corr.columns[corr[cand].abs()>0.5]:
                remaining.discard(hc)

    print(f"  {len(selected)} members selected:")
    for name in selected:
        r = df_res[df_res["name"]==name].iloc[0]
        print(f"    {name:<35} roll_ICIR={r['roll_icir_mean']:<8.3f} IC={r['ic_mean']:<8.5f} Pos={r['pos_pct']:<6.1f}%")

    avg_corr=0
    if len(selected)>=2:
        ec=ic_df[selected].corr(method="spearman")
        avg_corr=(ec.sum().sum()-len(ec))/(len(ec)*(len(ec)-1))
    print(f"  Avg pairwise IC correlation: {avg_corr:.3f}")

    df_res.to_csv(output_dir/"ic_stability.csv",index=False)
    json.dump({"selected":selected,"avg_corr":round(avg_corr,3)}, open(output_dir/"ensemble.json","w"),indent=2)
    json.dump(results, open(output_dir/"ic_details.json","w"), indent=2, default=str)
    print(f"\n  Saved to {output_dir}/")
    print(f"  Total: {time.time()-t0:.0f}s ({(time.time()-t0)/60:.1f} min)")


if __name__=="__main__":
    main()
