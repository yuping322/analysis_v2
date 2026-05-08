"""2025 all-dates batch factor compute: load once, compute all dates."""
import logging, time, os, json, duckdb, glob
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.WARNING)
from analysis_v2.core.config import FACTOR_CACHE_DIR, CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.batch_compute import (
    compute_ma, compute_ema, compute_rsi, compute_macd, compute_volatility,
    compute_momentum, compute_roc, compute_bias, compute_kdj,
    compute_boll, compute_atr, compute_cmf, compute_force_index,
    compute_force_index_ma, compute_obv_slope, compute_sortino_ratio,
    compute_atr_norm, compute_vwap, compute_log_return, compute_price_change,
    compute_reversal, compute_momentum_acceleration, compute_price_momentum_strength,
    compute_percentile, compute_breakout_strength, compute_max_drawdown,
    compute_volatility_ext, compute_rolling_beta, compute_zscore,
    compute_volume_zscore, compute_volume_ma_ratio,
    compute_candlestick, compute_efficiency_ratio, compute_kama,
    compute_kama_ratio, compute_ma_multi_align,
    compute_distance_to_high, compute_distance_to_low,
    compute_parkinson_volatility, compute_garman_klass_volatility,
    compute_rogers_satchell_volatility, compute_downside_risk, compute_var_95,
)

STORE = FactorStore(FACTOR_CACHE_DIR)
FACTOR_COLS = []

def compute_all_batch_factors(all_data: pd.DataFrame) -> pd.DataFrame:
    """Compute ALL batch factors for ALL dates/symbols at once."""
    daily = all_data.sort_values(["symbol", "date"]).reset_index(drop=True)
    result = daily[["date", "symbol"]].copy()
    sg = daily["symbol"]
    
    # MA
    ma_df = compute_ma(daily, windows=[5,10,20,60,120])
    for w in [5,10,20,60,120]:
        c = f"ma_{w}"
        if c in ma_df.columns: result[c] = ma_df[c].values

    # EMA
    for span in [5,12,26]:
        edf = compute_ema(daily, span=span)
        c = f"ema_{span}"
        if c in edf.columns: result[c] = edf[c].values

    # RSI
    rsi_df = compute_rsi(daily, windows=[6,14])
    for w in [6,14]:
        c = f"rsi_{w}"
        if c in rsi_df.columns: result[c] = rsi_df[c].values

    # MACD
    macd_df = compute_macd(daily)
    for col in ["macd_dif","macd_dea","macd_hist"]:
        if col in macd_df.columns: result[col] = macd_df[col].values

    # KDJ
    kdj_df = compute_kdj(daily)
    for col in ["kdj_k","kdj_d","kdj_j"]:
        if col in kdj_df.columns: result[col] = kdj_df[col].values

    # Bollinger
    boll_df = compute_boll(daily)
    for col in ["boll_up","boll","boll_down","boll_width"]:
        if col in boll_df.columns: result[col] = boll_df[col].values

    # ATR
    for w,n in [(14,"atr_14"),(6,"atr_6")]:
        atdf = compute_atr(daily, window=w)
        if n in atdf.columns: result[n] = atdf[n].values

    # Volatility
    for w in [20,60]:
        vdf = compute_volatility(daily, window=w)
        c = f"volatility_{w}"
        if c in vdf.columns: result[c] = vdf[c].values

    # ROC
    for w in [6,12,20,60,120]:
        rdf = compute_roc(daily, window=w)
        c = f"roc_{w}"
        if c in rdf.columns: result[c] = rdf[c].values

    # BIAS
    for w in [5,10,20,60]:
        bdf = compute_bias(daily, window=w)
        c = f"bias_{w}"
        if c in bdf.columns: result[c] = bdf[c].values

    # Momentum
    for w in [10,20]:
        mdf = compute_momentum(daily, window=w)
        c = f"momentum_{w}"
        if c in mdf.columns: result[c] = mdf[c].values

    # Volume MA/Amount MA
    for w in [5,10,20,60,120,240]:
        result[f"vol_{w}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()).values
    for w in [5,10,20]:
        result[f"vol_ma_{w}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()).values
        result[f"amount_ma_{w}"] = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()).values

    # Volume additional
    for w in [5,10,20]:
        col = f"davol_{w}"
        result[col] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: (x/x.rolling(ww,1).mean()).values).values
    for w in [10,20]:
        result[f"vstd_{w}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: x.rolling(ww,2).std()).values
    for w in [6,12]:
        sft = daily.groupby("symbol")["volume"].transform(lambda x, ww=w: x.shift(ww)).replace(0,np.nan)
        result[f"vroc_{w}"] = ((daily["volume"]-sft)/sft*100).values
    for span in [5,10,12,26]:
        result[f"vema_{span}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=span: x.ewm(span=ww, adjust=False).mean()).values
    v12 = result["vema_12"].copy().replace(0,np.nan)
    v26 = result["vema_26"].copy().replace(0,np.nan)
    result["vosc"] = ((v12-v26)/v26*100).values
    for w in [6,20]:
        result[f"tvma_{w}"] = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww,1).mean()).values
        result[f"tvstd_{w}"] = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww,2).std()).values
    result["money_flow_20"] = daily.groupby("symbol")["amount"].transform(
        lambda x: x.rolling(20,1).sum()).values
    for w in [6,12]:
        sft = daily.groupby("symbol")["amount"].transform(lambda x, ww=w: x.shift(ww)).replace(0,np.nan)
        result[f"vroc_{w}_amount"] = ((daily["amount"]-sft)/sft*100).values
    
    # Volatility / Risk
    pk_df = compute_parkinson_volatility(daily, window=20)
    if "parkinson_vol_20" in pk_df.columns: result["parkinson_vol_20"] = pk_df["parkinson_vol_20"].values
    gk_df = compute_garman_klass_volatility(daily, window=20)
    if "garman_klass_vol_20" in gk_df.columns: result["garman_klass_vol_20"] = gk_df["garman_klass_vol_20"].values
    rs_df = compute_rogers_satchell_volatility(daily, window=20)
    if "rogers_satchell_vol" in rs_df.columns: result["rogers_satchell_vol"] = rs_df["rogers_satchell_vol"].values
    dr_df = compute_downside_risk(daily, window=20)
    if "downside_risk" in dr_df.columns: result["downside_risk"] = dr_df["downside_risk"].values
    var_df = compute_var_95(daily, window=20)
    if "var_95_20" in var_df.columns: result["var_95_20"] = var_df["var_95_20"].values
    for w in [120,250]:
        ve_df = compute_volatility_ext(daily, window=w)
        c = f"volatility_{w}"
        if c in ve_df.columns: result[c] = ve_df[c].values

    # ATR raw
    def _atr_raw(group, window):
        h,l,c = group["high"],group["low"],group["close"]
        pc = c.shift(1)
        tr = pd.concat([(h-l).abs(),(h-pc).abs(),(l-pc).abs()],axis=1).max(axis=1)
        return tr.ewm(span=window,adjust=False,min_periods=window).mean()
    for w,n in [(14,"ATR14_raw"),(6,"ATR6_raw")]:
        ser = daily.groupby("symbol",group_keys=False).apply(lambda g,ww=w:_atr_raw(g,ww),include_groups=False)
        if len(ser) == len(result):
            ser.index = result.index
            result[n] = ser.values

    # ATR norm
    atr_n_df = compute_atr_norm(daily)
    if "atr_norm" in atr_n_df.columns: result["atr_norm"] = atr_n_df["atr_norm"].values

    # CCI
    for w in [10,15,20,88]:
        tp = (daily["high"]+daily["low"]+daily["close"])/3
        sma = tp.groupby(sg).transform(lambda x,ww=w: x.rolling(ww,1).mean())
        mad = tp.groupby(sg).transform(lambda x,ww=w: x.rolling(ww,1).apply(lambda y: np.abs(y-y.mean()).mean(),raw=True))
        result[f"cci_{w}"] = ((tp-sma)/(mad*0.015+1e-10)).values

    # Aroon
    for w in [25]:
        hi = daily.groupby("symbol")["high"].transform(
            lambda x,ww=w: x.rolling(ww).apply(lambda y: y.argmax()/ww*100 if len(y)==ww else 50,raw=True)).values
        li = daily.groupby("symbol")["low"].transform(
            lambda x,ww=w: x.rolling(ww).apply(lambda y: y.argmin()/ww*100 if len(y)==ww else 50,raw=True)).values
        result[f"aroon_up_{w}"] = hi
        result[f"aroon_down_{w}"] = li
    if "aroon_down_25" in result.columns:
        result["aroon_down"] = result["aroon_down_25"].values

    # MAC ratio
    for w in [5,10,20,60,120]:
        c_ma = f"ma_{w}"
        if c_ma in result.columns:
            result[f"MAC{w}"] = (result[c_ma]/daily["close"]).replace([np.inf,-np.inf],np.nan).values

    # EMAC
    for span in [5,10,12,20,26,60,120]:
        edf = compute_ema(daily, span=span)
        c_ema = f"ema_{span}"
        if c_ema in edf.columns:
            result[f"emac_{span}"] = (edf[c_ema]/daily["close"]).values
    result["macdc"] = result.get("macd_hist", np.nan).values

    # Sharpe / Variance / Skewness / Kurtosis
    for w in [20,60,120]:
        ret = daily.groupby("symbol")["close"].transform(lambda x,ww=w: x.pct_change(max(1,ww//20))).values
        r_grp = daily.groupby("symbol")
        r20 = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(w,10).mean()).values
        rstd = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(w,10).std()).values
        result[f"sharpe_ratio_{w}"] = r20/(rstd+1e-10)
        result[f"variance_{w}"] = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(w,2).var()).values
        result[f"skewness_{w}"] = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(w,5).skew()).values
        result[f"kurtosis_{w}"] = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(w,5).kurt()).values
        sr_df = compute_sortino_ratio(daily, window=w)
        c_sr = f"sortino_ratio_{w}"
        if c_sr in sr_df.columns: result[c_sr] = sr_df[c_sr].values

    # Momentum / Returns
    shifted126 = daily.groupby("symbol")["close"].transform(lambda x: x.shift(126))
    result["momentum"] = ((daily["close"]-shifted126)/shifted126.replace(0,np.nan)).values
    h20 = daily.groupby("symbol")["high"].transform(lambda x: x.rolling(20).max())
    l20 = daily.groupby("symbol")["low"].transform(lambda x: x.rolling(20).min())
    m20 = daily.groupby("symbol")["close"].transform(lambda x: x.rolling(20).mean()).replace(0,np.nan)
    result["cumulative_range"] = ((h20-l20)/m20).values
    def _hist_sigma(x):
        return x.rolling(60).std()/x.rolling(60).mean()
    result["historical_sigma"] = daily.groupby("symbol")["close"].transform(_hist_sigma).values

    # Zscore / Beta
    beta_df = compute_rolling_beta(daily, window=20)
    if "zscore" in beta_df.columns: result["zscore"] = beta_df["zscore"].values
    zscore_df = compute_zscore(daily, window=240)
    if "zscore_slope" in zscore_df.columns: result["zscore_slope"] = zscore_df["zscore_slope"].values

    # Candlestick
    cs_df = compute_candlestick(daily)
    for col in ["body_ratio","upper_shadow_ratio","lower_shadow_ratio",
                "close_location_value","high_low_ratio","close_open_ratio"]:
        if col in cs_df.columns: result[col] = cs_df[col].values

    # Percentile / Distance / Breakout
    for w in [20,60]:
        pct_df = compute_percentile(daily, window=w)
        c = f"percentile_{w}"
        if c in pct_df.columns: result[c] = pct_df[c].values
    dth_df = compute_distance_to_high(daily, window=20)
    if "distance_to_high_20" in dth_df.columns: result["distance_to_high_20"] = dth_df["distance_to_high_20"].values
    dtl_df = compute_distance_to_low(daily, window=20)
    if "distance_to_low_20" in dtl_df.columns: result["distance_to_low_20"] = dtl_df["distance_to_low_20"].values
    brk_df = compute_breakout_strength(daily, window=20)
    if "breakout_strength_20" in brk_df.columns: result["breakout_strength_20"] = brk_df["breakout_strength_20"].values
    mdd_df = compute_max_drawdown(daily, window=20)
    if "max_drawdown_20" in mdd_df.columns: result["max_drawdown_20"] = mdd_df["max_drawdown_20"].values

    # Volume / Money Flow
    vz_df = compute_volume_zscore(daily, window=20)
    if "volume_zscore_20" in vz_df.columns: result["volume_zscore_20"] = vz_df["volume_zscore_20"].values
    vmr_df = compute_volume_ma_ratio(daily, window=20)
    if "volume_ma_ratio" in vmr_df.columns: result["volume_ma_ratio"] = vmr_df["volume_ma_ratio"].values
    cmf_df = compute_cmf(daily, window=20)
    if "cmf_20" in cmf_df.columns: result["cmf_20"] = cmf_df["cmf_20"].values
    fi_df = compute_force_index(daily, window=13)
    if "force_index" in fi_df.columns: result["force_index"] = fi_df["force_index"].values
    fi_ma_df = compute_force_index_ma(daily, window=13, ma_window=5)
    if "force_index_ma" in fi_ma_df.columns: result["force_index_ma"] = fi_ma_df["force_index_ma"].values
    vwap_df = compute_vwap(daily, window=20)
    if "vwap" in vwap_df.columns:
        result["vwap"] = vwap_df["vwap"].values
        result["vwma_20"] = vwap_df["vwap"].values
        result["price_vwma_ratio"] = (daily["close"]/vwap_df["vwap"].replace(0,np.nan)).values
    obv_slope_df = compute_obv_slope(daily, window=14)
    if "obv_slope" in obv_slope_df.columns: result["obv_slope"] = obv_slope_df["obv_slope"].values

    # Log returns / Price changes
    for w in [1,5]:
        lr_df = compute_log_return(daily, window=w)
        c = f"log_return_{w}"
        if c in lr_df.columns: result[c] = lr_df[c].values
        pc_df = compute_price_change(daily, window=w)
        c2 = f"price_change_{w}"
        if c2 in pc_df.columns: result[c2] = pc_df[c2].values

    # Momentum-type
    rev_df = compute_reversal(daily, window=10)
    if "reversal_10" in rev_df.columns: result["reversal_10"] = rev_df["reversal_10"].values
    ma_df2 = compute_momentum_acceleration(daily, window=10)
    if "momentum_acceleration" in ma_df2.columns: result["momentum_acceleration"] = ma_df2["momentum_acceleration"].values
    pms_df = compute_price_momentum_strength(daily, window=10)
    if "price_momentum_strength" in pms_df.columns: result["price_momentum_strength"] = pms_df["price_momentum_strength"].values
    er_df = compute_efficiency_ratio(daily, window=20)
    if "efficiency_ratio_20" in er_df.columns: result["efficiency_ratio_20"] = er_df["efficiency_ratio_20"].values
    kr_df = compute_kama_ratio(daily, window=20)
    if "kama_ratio_20" in kr_df.columns: result["kama_ratio_20"] = kr_df["kama_ratio_20"].values
    mma_df = compute_ma_multi_align(daily)
    if "ma_multi_align" in mma_df.columns: result["ma_multi_align"] = mma_df["ma_multi_align"].values
    if "atr_norm" in result.columns: pass

    # Additional extended factors
    # AR/BR
    def _arbr(g):
        ho = (g["high"]-g["open"]).rolling(26,1).sum()
        ol = (g["open"]-g["low"]).rolling(26,1).sum().replace(0,np.nan)
        ar = ho/ol*100
        hc = (g["high"]-g["close"].shift(1)).clip(lower=0)
        lc = (g["close"].shift(1)-g["low"]).clip(lower=0)
        br = hc.rolling(26,1).sum()/lc.rolling(26,1).sum().replace(0,np.nan)*100
        return pd.DataFrame({"_ar":ar,"_br":br,"_arbr":ar-br})
    ab = daily.groupby("symbol",group_keys=False).apply(_arbr, include_groups=False)
    for old,new in [("_ar","ar"),("_br","br"),("_arbr","arbr")]:
        if old in ab.columns: result[new] = ab[old].values

    # WVAD
    def _wvad(g):
        cr = (g["close"]-g["open"])/(g["high"]-g["low"]).replace(0,np.nan)
        w = (cr*g["volume"]).rolling(6,1).sum()
        return pd.DataFrame({"_wvad":w,"_mawvad":w.rolling(6,1).mean()})
    wv = daily.groupby("symbol",group_keys=False).apply(_wvad, include_groups=False)
    for old,new in [("_wvad","wvad"),("_mawvad","mawvad")]:
        if old in wv.columns: result[new] = wv[old].values

    # VDIFF/VDEA/VMACD
    ve12 = result["vema_12"].copy()
    ve26 = result["vema_26"].copy().replace(0,np.nan)
    vd = ve12 - ve26
    result["vdiff"] = vd.values
    result["vdea"] = vd.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean()).values
    result["vmacd"] = (vd - result["vdea"].copy()).values
    if "macd_hist" in result.columns:
        result["macdc"] = ((result["macd_dif"]-result["macd_dea"].copy())*2/daily["close"].replace(0,np.nan)).values
    
    # BBIC
    result["bbic"] = result.get("boll_up", np.nan) if "boll_up" in result.columns else np.nan

    # MASS
    hl = daily["high"]-daily["low"]
    e1 = hl.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean())
    e2 = e1.groupby(sg).transform(lambda x: x.ewm(span=9,adjust=False).mean()).replace(0,np.nan)
    result["mass"] = (e1/e2).groupby(sg).transform(lambda x: x.rolling(25,1).sum()).values

    # PSY
    def _psy(g):
        up = g["close"].diff().gt(0).astype(float).rolling(12,1).sum()
        return up/12*100
    result["psy"] = daily.groupby("symbol",group_keys=False).apply(_psy, include_groups=False).values

    # VR
    def _vr(g):
        close = g["close"]
        vol = g["volume"]
        up = vol.where(close>close.shift(1), 0).rolling(26,1).sum()
        dn = vol.where(close<close.shift(1), 0).rolling(26,1).sum()
        return (up/(dn+1)*100).values
    result["vr"] = daily.groupby("symbol",group_keys=False).apply(_vr, include_groups=False).values

    # Price 1M/3M/1Y
    for offset,name in [(21,"price_1m"),(63,"price_3m"),(252,"price_1y")]:
        sft = daily.groupby("symbol")["close"].transform(lambda x, o=offset: x.shift(o)).replace(0,np.nan)
        result[name] = ((daily["close"]-sft)/sft).values

    # Rank 1M
    ret21 = daily.groupby("symbol")["close"].transform(lambda x: x/x.shift(21)-1)
    result["rank_1m"] = (1.0-ret21.groupby(sg).transform(lambda x: x.rank(pct=True,na_option="bottom"))).values

    # Volume 1M
    vol21 = daily.groupby("symbol")["volume"].transform(lambda x: x/x.shift(21)).replace(0,np.nan)
    result["volume_1m"] = vol21.values

    # Single day VPT
    def _vpt(g):
        pct = g["close"].pct_change().fillna(0)
        vpt = (pct*g["volume"]).values
        return pd.DataFrame({"single_day_vpt": vpt})
    vpt_df = daily.groupby("symbol",group_keys=False).apply(_vpt, include_groups=False)
    if "single_day_vpt" in vpt_df.columns:
        result["single_day_vpt"] = vpt_df["single_day_vpt"].values
        for w in [6,12]:
            result[f"single_day_vpt_{w}"] = result["single_day_vpt"].groupby(sg).transform(
                lambda x,ww=w: x.rolling(ww,1).mean()).values

    # Average turnover
    for w in [20,60,120]:
        result[f"average_turnover_{w}d"] = daily.groupby("symbol")["close"].transform(
            lambda x,ww=w: x.rolling(ww,1).mean().pct_change()).values

    # Commercial aliases
    alias_map = {
        "VOL5":"vol_5","VOL10":"vol_10","VOL20":"vol_20","VOL60":"vol_60",
        "VOL120":"vol_120","VOL240":"vol_240",
        "VROC6":"vroc_6","VROC12":"vroc_12",
        "VSTD10":"vstd_10","VSTD20":"vstd_20",
        "VEMA5":"vema_5","VEMA10":"vema_10","VEMA12":"vema_12","VEMA26":"vema_26",
        "VOSC":"vosc","TVMA6":"tvma_6","TVMA20":"tvma_20",
        "TVSTD6":"tvstd_6","TVSTD20":"tvstd_20",
        "MASS":"mass","PSY":"psy","VR":"vr",
        "Rank1M":"rank_1m","Price1M":"price_1m","Price3M":"price_3m","Price1Y":"price_1y",
        "BIAS5":"bias_5","BIAS10":"bias_10","BIAS20":"bias_20","BIAS60":"bias_60",
        "ROC6":"roc_6","ROC12":"roc_12","ROC20":"roc_20","ROC60":"roc_60","ROC120":"roc_120",
        "CCI10":"cci_10","CCI15":"cci_15","CCI20":"cci_20","CCI88":"cci_88",
        "ATR14":"atr_14","ATR6":"atr_6","EMA5":"ema_5","BBIC":"bbic","MACDC":"macdc",
        "EMAC10":"emac_10","EMAC12":"emac_12","EMAC20":"emac_20",
        "EMAC26":"emac_26","EMAC60":"emac_60","EMAC120":"emac_120",
        "single_day_VPT":"single_day_vpt","single_day_VPT_6":"single_day_vpt_6",
        "single_day_VPT_12":"single_day_vpt_12","Volume1M":"volume_1m",
        "Variance20":"variance_20","Variance60":"variance_60","Variance120":"variance_120",
        "Skewness20":"skewness_20","Skewness60":"skewness_60","Skewness120":"skewness_120",
        "Kurtosis20":"kurtosis_20","Kurtosis60":"kurtosis_60","Kurtosis120":"kurtosis_120",
        "arron_up_25":"aroon_up_25","arron_down_25":"aroon_down_25",
        "DAVOL5":"davol_5","DAVOL10":"davol_10","DAVOL20":"davol_20",
        "TRIX5":"trix_5","TRIX10":"trix_10",
    }
    for alias,src in alias_map.items():
        if src in result.columns:
            result[alias] = result[src].values

    global FACTOR_COLS
    FACTOR_COLS = [c for c in result.columns if c not in ("date","symbol")]
    return result


if __name__ == "__main__":
    t_start = time.time()
    
    # Load ALL stock_daily for 2025 once
    con = duckdb.connect()
    print("Loading stock_daily data...", flush=True)
    sql = """SELECT symbol, date, open, high, low, close, volume, amount, turnover_rate
             FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',
                union_by_name=true, hive_partitioning=true)
             WHERE date >= '2024-07-01' AND date <= '2025-12-31'
             ORDER BY symbol, date"""
    all_data = con.execute(sql).fetchdf()
    con.close()
    all_data = all_data.drop_duplicates(["symbol","date"]).reset_index(drop=True)
    
    dates_2025 = sorted(all_data[all_data["date"] >= "2025-01-01"]["date"].unique())
    print(f"Loaded {len(all_data):,} rows, {len(dates_2025)} dates in {time.time()-t_start:.0f}s", flush=True)
    
    # Compute ALL batch factors
    print("Computing batch factors for all dates...", flush=True)
    t0 = time.time()
    result = compute_all_batch_factors(all_data)
    print(f"Factors computed: {result.shape} in {time.time()-t0:.0f}s", flush=True)
    
    # Write per date
    symbols = result[result["date"] == dates_2025[0]]["symbol"].unique()[:500]
    symbol_set = set(symbols)
    print(f"Writing {len(dates_2025)} date files for {len(symbols)} symbols...", flush=True)
    
    success = 0
    for i, d in enumerate(dates_2025):
        t0 = time.time()
        try:
            day_df = result[result["date"] == d].copy()
            day_df = day_df[day_df["symbol"].isin(symbol_set)]
            
            if day_df.empty:
                print(f"[{i+1}/{len(dates_2025)}] {d} EMPTY", flush=True)
                continue
            
            n_factors = len(FACTOR_COLS)
            meta = {"symbol_count": int(day_df["symbol"].nunique()), "factor_count": n_factors}
            STORE.merge_and_write(d, day_df, meta=meta, force=True, on=["date", "symbol"])
            print(f"[{i+1}/{len(dates_2025)}] {d} OK F={n_factors} S={meta['symbol_count']} {time.time()-t0:.0f}s", flush=True)
            success += 1
        except Exception as e:
            print(f"[{i+1}/{len(dates_2025)}] {d} ERR {e}", flush=True)
    
    print(f"Done: {success}/{len(dates_2025)} in {time.time()-t_start:.0f}s", flush=True)
