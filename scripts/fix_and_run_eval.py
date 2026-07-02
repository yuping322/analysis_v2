"""
修复 eval_missing_factors.py 的两个bug并运行
Bug1: pivot 函数使用 df.pivot() 遇到重复索引会报错
Bug2: 估值数据从2026-05-11起只有1只股票
"""
import pandas as pd, numpy as np, os, warnings, sys, json
from pathlib import Path
from datetime import datetime
from analysis_v2.core.ic_core import cross_sectional_ic
warnings.filterwarnings("ignore")

CACHE = "data_cache/market_data/daily"

# ═══════ 1. 稳健数据加载（修复了 pivot + 估值回填）═══════
def load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500):
    """加载股票日线 + 估值数据"""
    
    # ── 日线数据 ──
    stock_dir = os.path.join(CACHE, "stock_daily")
    dates = sorted([d.split("=")[1] for d in os.listdir(stock_dir)
                    if d.startswith("date=") and start <= d.split("=")[1] <= end])
    
    ohlcv_all = []
    for d in dates:
        dpath = os.path.join(stock_dir, f"date={d}")
        files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
        if not files:
            continue
        try:
            cols = ["symbol", "open", "high", "low", "close", "volume", "amount"]
            df = pd.read_parquet(os.path.join(dpath, files[0]), columns=cols)
        except:
            continue
        if "adjust" in df.columns:
            df = df[df["adjust"] == "hfq"]
        # FIX: deduplicate immediately!
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(d)
        ohlcv_all.append(df)
    
    ohlcv = pd.concat(ohlcv_all, ignore_index=True) if ohlcv_all else pd.DataFrame()
    ohlcv["symbol"] = ohlcv["symbol"].str.upper()
    
    # FIX: use pivot_table to handle any remaining duplicates
    def pivot(df, col):
        return df.pivot_table(index="date", columns="symbol", values=col, 
                             aggfunc="first").sort_index().astype(float)
    
    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")
    
    # Returns
    rets = c.pct_change()
    
    # ── 估值数据 ──
    val_dir = os.path.join(CACHE, "stock_valuation")
    vdates = sorted([d.split("=")[1] for d in os.listdir(val_dir)
                     if d.startswith("date=") and start <= d.split("=")[1] <= end])
    
    val_all = []
    for d in vdates:
        dpath = os.path.join(val_dir, f"date={d}")
        files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
        if not files:
            continue
        try:
            df = pd.read_parquet(os.path.join(dpath, files[0]))
        except:
            continue
        if len(df) < 100:  # FIX: skip single-stock days
            continue
        df["date"] = pd.to_datetime(d)
        val_all.append(df)
    
    val = pd.concat(val_all, ignore_index=True) if val_all else pd.DataFrame()
    if not val.empty:
        val["symbol"] = val["symbol"].str.upper()
    
    # Pivot valuation columns
    pe = pb = ps = pcf = dv_ttm = dv_ratio = mc = None
    if not val.empty:
        pe = pivot(val, "pe_ratio")
        if "pb_ratio" in val.columns: pb = pivot(val, "pb_ratio")
        if "ps_ratio" in val.columns: ps = pivot(val, "ps_ratio")
        if "pcf_ratio" in val.columns: pcf = pivot(val, "pcf_ratio")
        if "dv_ttm" in val.columns: dv_ttm = pivot(val, "dv_ttm")
        if "dv_ratio" in val.columns: dv_ratio = pivot(val, "dv_ratio")
        if "market_cap" in val.columns: mc = pivot(val, "market_cap")
        
        # FIX: forward-fill valuation data for dates after last available
        # This is standard practice - valuation data is usually 1-2 months stale
        if pe is not None and not pe.empty:
            last_val_date = pe.index[-1]
            print(f"  估值数据最后日期: {last_val_date.date()}")
            # Forward-fill to latest market date
            missing_dates = c.index[c.index > last_val_date]
            if len(missing_dates) > 0:
                print(f"  前向填充 {len(missing_dates)} 个缺失估值日期")
                ffill_dates = pd.date_range(last_val_date, c.index[-1], freq="D")[1:]
                for vpanel in [pe, pb, ps, pcf, dv_ttm, dv_ratio, mc]:
                    if vpanel is not None and not vpanel.empty:
                        vpanel.index = pd.to_datetime(vpanel.index)
                        last_row = vpanel.iloc[-1:]
                        for fd in ffill_dates:
                            fd_row = last_row.copy()
                            fd_row.index = [fd]
                            vpanel = pd.concat([vpanel, fd_row])
                        vpanel = vpanel.sort_index()
    
    # ── 对齐到共同日期和股票 ──
    common_dates = c.index.intersection(rets.index)
    c = c.loc[common_dates]; o = o.loc[common_dates]; h = h.loc[common_dates]
    l = l.loc[common_dates]; v = v.loc[common_dates]; a = a.loc[common_dates]
    rets = rets.loc[common_dates]
    
    # 找成交量最高的 top_n 股票
    recent_vol = v.tail(60).mean().sort_values(ascending=False)
    top = recent_vol.head(top_n).dropna().index
    
    valid_stocks = [s for s in top if s in c.columns]
    if len(valid_stocks) > top_n:
        valid_stocks = valid_stocks[:top_n]
    
    c = c[valid_stocks]; o = o[valid_stocks]; h = h[valid_stocks]
    l = l[valid_stocks]; v = v[valid_stocks]; a = a[valid_stocks]
    rets = rets[valid_stocks]
    
    # 估值数据对齐
    pe = pe[pe.columns.intersection(valid_stocks)] if pe is not None else None
    pb = pb[pb.columns.intersection(valid_stocks)] if pb is not None else None
    ps = ps[ps.columns.intersection(valid_stocks)] if ps is not None else None
    pcf = pcf[pcf.columns.intersection(valid_stocks)] if pcf is not None else None
    dv_ttm = dv_ttm[dv_ttm.columns.intersection(valid_stocks)] if dv_ttm is not None else None
    dv_ratio = dv_ratio[dv_ratio.columns.intersection(valid_stocks)] if dv_ratio is not None else None
    mc = mc[mc.columns.intersection(valid_stocks)] if mc is not None else None

    return {"c": c, "o": o, "h": h, "l": l, "v": v, "a": a,
            "rets": rets, "pe": pe, "pb": pb, "ps": ps, "pcf": pcf,
            "dv_ttm": dv_ttm, "dv_ratio": dv_ratio, "mc": mc}


# ═══════ 2. 因子计算（原样）═══════
def compute_defense_quality_factors(d):
    c, rets, pe, pb, ps, pcf = d["c"], d["rets"], d["pe"], d["pb"], d["ps"], d["pcf"]
    dv_ttm, dv_ratio = d["dv_ttm"], d["dv_ratio"]
    
    panels = {}
    log_ret = np.log(c / c.shift(1))
    
    vol_60 = rets.rolling(60, min_periods=20).std()
    panels["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / vol_60.replace(0, np.nan)
    panels["quality_profitability"] = rets.rolling(20).apply(
        lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True) - 0.5
    panels["quality_price_stability"] = -vol_60 / c.rolling(60).mean().replace(0, np.nan)
    
    if pe is not None:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace([np.inf, -np.inf, 0], np.nan)
    if pb is not None:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
    if ps is not None:
        panels["value_sales_to_price"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None:
        panels["value_cashflow_to_price"] = 1.0 / pcf.replace(0, np.nan)
    
    if dv_ttm is not None:
        panels["dividend_yield_ttm"] = dv_ttm
    if dv_ratio is not None:
        panels["dividend_yield_trailing"] = dv_ratio
        dv_mean = dv_ttm.rolling(60, min_periods=10).mean()
        dv_std = dv_ttm.rolling(60, min_periods=10).std()
        panels["dividend_stability"] = -dv_std / dv_mean.replace(0, np.nan)
        panels["dividend_growth_ttm"] = dv_ttm / dv_ttm.shift(252).replace(0, np.nan) - 1
    
    return panels

def compute_vpin_factors(d):
    c, rets, v, a = d["c"], d["rets"], d["v"], d["a"]
    panels = {}
    log_ret = np.log(c / c.shift(1))
    signed_vol = v * np.sign(log_ret.fillna(0))
    
    for w in [5, 10, 20]:
        panels[f"vpin_{w}"] = signed_vol.rolling(w).sum().abs() / v.rolling(w).sum().replace(0, np.nan)
        panels[f"order_imbalance_{w}"] = signed_vol.rolling(w).sum() / v.rolling(w).sum().replace(0, np.nan)
    
    ret_pct = c.pct_change()
    for w in [20, 60]:
        illiq = (ret_pct.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
        panels[f"amihud_illiq_{w}"] = -illiq
        panels[f"dollar_volume_{w}"] = a.rolling(w, min_periods=10).mean()
    
    impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
    panels[f"price_impact_20"] = -impact.rolling(20, min_periods=10).mean()
    
    return panels

def compute_sentiment_factors(d):
    c, rets, v, a = d["c"], d["rets"], d["v"], d["a"]
    panels = {}
    
    vol_ma20 = v.rolling(20, min_periods=10).mean()
    panels["sentiment_vol_abnormality"] = (v / vol_ma20).rank(axis=1, pct=True)
    panels["sentiment_amount_abnormality"] = (a / a.rolling(20, min_periods=10).mean()).rank(axis=1, pct=True)
    
    vol_20 = rets.rolling(20, min_periods=10).std()
    mkt_vol = vol_20.mean(axis=1)
    panels["sentiment_vol_deviation"] = vol_20.sub(mkt_vol, axis=0)
    
    adv_ratio = rets.apply(lambda x: (x > 0).mean(), axis=1)
    for w in [1, 5, 10]:
        adv = adv_ratio.rolling(w).mean()
        # Broadcast to all stocks
        adv_df = pd.DataFrame(
            np.broadcast_to(adv.values[:, None], (len(adv), len(rets.columns))),
            index=adv.index, columns=rets.columns
        ).astype(float)
        panels[f"sentiment_adv_{w}d"] = adv_df
    
    panels["sentiment_vol_trend"] = (vol_ma20 / v.rolling(60, min_periods=20).mean().replace(0, np.nan))
    
    for w in [3, 5]:
        streak_up = rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan, raw=True)
        panels[f"sentiment_streak_up_{w}"] = streak_up
        streak_down = rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan, raw=True)
        panels[f"sentiment_streak_down_{w}"] = -streak_down
    
    return panels


# ═══════ 3. 评估 ═══════
def rank_ic_eval(panel, rets, min_dates=15, min_stocks=30):
    common_d = panel.index.intersection(rets.index)
    common_s = panel.columns.intersection(rets.columns)
    if len(common_d) < min_dates or len(common_s) < min_stocks:
        return None
    
    f = panel.loc[common_d, common_s]
    r = rets.loc[common_d, common_s]
    
    rank_ic = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(rank_ic) < min_dates:
        return None
    
    ic_mean = float(rank_ic.mean())
    ic_std = float(rank_ic.std(ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic > 0).mean())
    
    # Quintile returns
    q1_ret = None
    q5_ret = None
    spread_val = 0.0
    cum_ret = (1 + r.tail(5)).prod() - 1
    q = f.tail(5).rank(axis=1, pct=True)
    q_avg = q.mean().dropna()
    
    if len(q_avg) >= 10:
        try:
            q_bins = pd.qcut(q_avg.rank(method="first"), 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
            if len(q_bins.unique()) >= 3:
                q_ret = cum_ret.reindex(q_avg.index).groupby(q_bins).mean()
                if len(q_ret) >= 5:
                    q1_ret = round(float(q_ret.iloc[0])*100, 2)
                    q5_ret = round(float(q_ret.iloc[-1])*100, 2)
                    spread_val = round(float(q_ret.iloc[-1] - q_ret.iloc[0])*100, 2)
        except ValueError:
            pass
    
    return {
        "ic_mean": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "ic_ir": round(ic_ir, 4),
        "ic_pos_ratio": round(ic_pos, 3),
        "n_dates": len(rank_ic),
        "n_stocks": f.shape[1],
        "q1_ret": q1_ret,
        "q5_ret": q5_ret,
        "spread_5d": spread_val,
    }

def evaluate_all(panels, rets, min_dates=15, min_stocks=30):
    results = []
    for name, panel in panels.items():
        result = rank_ic_eval(panel, rets, min_dates, min_stocks)
        if result is not None:
            result["factor"] = name
            results.append(result)
    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values("ic_ir", ascending=False).reset_index(drop=True)
    return df


# ═══════ 4. 主流程 ═══════
if __name__ == "__main__":
    print("=" * 65)
    print("  防御基本面 + PIN/VPIN + 题材情绪 因子补充评估")
    print("=" * 65)
    
    print("\n[1/4] 加载数据...", end=" ")
    sys.stdout.flush()
    data = load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500)
    print(f"OK — {len(data['rets'])} 天 × {data['rets'].shape[1]} 只股票")
    
    print("[2/4] 计算三组补充因子...")
    
    panels = {}
    
    print("  → 防御基本面 (质量+价值+分红)...", end=" ")
    dp = compute_defense_quality_factors(data)
    for k, v in dp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(dp)} panels ({sum(1 for v in dp.values() if v is not None and not v.empty)} OK)")
    
    # Show what defense factors were computed
    for k, v in dp.items():
        if v is not None and not v.empty:
            nz = (~v.isna().all(axis=1)).sum()
            print(f"    {k}: {v.shape} (全NaN的行={v.isna().all(axis=1).sum()})")
    
    print("  → PIN/VPIN (知情交易)...", end=" ")
    vp = compute_vpin_factors(data)
    for k, v in vp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(vp)} panels")
    
    print("  → Baker-Wurgler 情绪组合...", end=" ")
    sp = compute_sentiment_factors(data)
    for k, v in sp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(sp)} panels")
    
    print(f"\n  总因子面板数: {len(panels)}")
    
    print("\n[3/4] 评估 rank IC 和五分位收益...")
    results = evaluate_all(panels, data["rets"])
    
    print(f"\n[4/4] 报告\n")
    
    categories = {
        "defense": [k for k in panels if k.startswith(("quality_", "value_", "dividend_"))],
        "vpin": [k for k in panels if k.startswith(("vpin_", "order_imbalance", "amihud_", "dollar_volume", "price_impact"))],
        "sentiment": [k for k in panels if k.startswith("sentiment_")],
    }
    
    for cat_name, cat_keys in categories.items():
        cat_results = results[results["factor"].isin(cat_keys)]
        if len(cat_results) == 0:
            continue
        
        print(f"  ▸ {cat_name.upper()} ({len(cat_results)} factors)")
        print(f"    {'Factor':<28} {'IC':>7} {'IR':>7} {'Q1':>7} {'Q5':>7} {'Sprd':>7}")
        print(f"    {'-'*28} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
        for _, r in cat_results.iterrows():
            print(f"    {r['factor']:<28} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} "
                  f"{r['q1_ret'] if r['q1_ret'] else 'N/A':>7} {r['q5_ret'] if r['q5_ret'] else 'N/A':>7} "
                  f"{r['spread_5d']:>7.2f}%")
    
    # Save
    out_dir = os.path.join("output", "temp", "evaluation", "defense_alpha_theme")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "missing_factors_eval.csv")
    results.to_csv(out_path, index=False)
    print(f"\n  结果已保存至: {out_path}")
    print(f"\n  评估结束: {len(results)} 个因子")
