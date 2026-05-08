"""Fast augmentation of factor parquet files with missing commercial columns.

This script:
1. Reads existing parquet files for each date
2. Loads OHLCV history
3. Directly computes missing commercial factor columns (batch-computable technicals)
4. Merges into the existing parquet

Usage:
    python3 analysis_factors/scripts/fast_augment.py
"""
import sys, glob, logging, time
from pathlib import Path
_proj = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_proj))
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('augment')
logger.setLevel(logging.INFO)

import numpy as np
import pandas as pd

# ─── Config ─────────────────────────────────────────────────
TARGET_DATES = sorted([
    d.name for d in Path("data_cache/factors/2026").iterdir()
    if d.is_dir() and d.name.startswith("2026-04")
])

# ─── Load all OHLCV data once ──────────────────────────────
print(f"Loading OHLCV data for {len(TARGET_DATES)} dates...")
base = "data_cache/market_data/daily/stock_daily"
all_parts = sorted(glob.glob(f"{base}/date=*"))
min_date = (pd.Timestamp(TARGET_DATES[0]) - pd.Timedelta(days=600)).strftime("%Y-%m-%d")
max_date = TARGET_DATES[-1]

t0 = time.time()
frames = []
for p in all_parts:
    dt = p.split("date=")[1]
    if min_date <= dt <= max_date:
        seg = pd.read_parquet(f"{p}/data.parquet")
        seg = seg[seg["adjust"] == "qfq"] if "adjust" in seg.columns else seg
        if not seg.empty:
            frames.append(seg)

daily = pd.concat(frames, ignore_index=True)
daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")
daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
    if col not in daily.columns:
        daily[col] = np.nan
print(f"  {len(daily)} rows, {daily['date'].nunique()} days [{time.time()-t0:.0f}s]")

# All commercial symbols
comm_samples = sorted(glob.glob("data_cache/ml_data/factors/2026/factors_*.csv"))
ref_comm = pd.read_csv(comm_samples[0])
all_syms = set(ref_comm['instrument'].str.replace('.XSHE','.SZ').str.replace('.XSHG','.SH'))
print(f"  {len(all_syms)} commercial symbols")

def compute_missing_columns(daily: pd.DataFrame, date_str: str) -> pd.DataFrame:
    """Compute only the commercial batch factor columns for one date.
    
    Returns a DataFrame with (date, symbol, col1, col2, ...) for the target date.
    """
    target = daily[daily["date"] == date_str].copy()
    if target.empty:
        return pd.DataFrame()
    
    symbols = target["symbol"].values
    result = pd.DataFrame({"date": date_str, "symbol": symbols})
    grp = daily.groupby("symbol")
    
    # ── VOL series (use turnover_rate to match commercial) ──
    _vol_base = daily["turnover_rate"] if "turnover_rate" in daily.columns else daily["volume"]
    _grp_v = _vol_base.groupby(daily["symbol"])
    for w in [5, 10, 20, 60, 120, 240]:
        ma_series = _grp_v.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
        result[f"VOL{w}"] = ma_series[target.index].values

    # ── DAVOL ──
    vol120 = _grp_v.transform(lambda x: x.rolling(120, min_periods=1).mean()).replace(0, np.nan)
    for w in [5, 10, 20]:
        vw = _grp_v.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
        result[f"DAVOL{w}"] = (vw / vol120)[target.index].values

    # ── VROC ──
    for w in [6, 12]:
        shifted = _grp_v.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
        result[f"VROC{w}"] = ((_vol_base - shifted) / shifted * 100)[target.index].values

    # ── VSTD ──
    _grp_vraw = daily.groupby("symbol")["volume"]
    for w in [10, 20]:
        std_series = _grp_vraw.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std())
        result[f"VSTD{w}"] = std_series[target.index].values

    # ── VEMA ──
    for w in [5, 10, 12, 26]:
        ema = _grp_v.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
        result[f"VEMA{w}"] = ema[target.index].values

    # ── VOSC ──
    v12 = _grp_v.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    v26 = _grp_v.transform(lambda x: x.ewm(span=26, adjust=False).mean()).replace(0, np.nan)
    result["VOSC"] = ((v12 - v26) / v26 * 100)[target.index].values

    # ── TVMA / TVSTD ──
    _grp_amt = daily.groupby("symbol")["amount"]
    for w in [6, 20]:
        tvm = _grp_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
        result[f"TVMA{w}"] = tvm[target.index].values
        tvs = _grp_amt.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std())
        result[f"TVSTD{w}"] = tvs[target.index].values

    # ── BIAS ──
    _grp_c = daily.groupby("symbol")["close"]
    for w in [5, 10, 20, 60]:
        sma = _grp_c.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()).replace(0, np.nan)
        result[f"BIAS{w}"] = ((target["close"].values - sma[target.index].values) / sma[target.index].values * 100)

    # ── ROC ──
    for w in [6, 12, 20, 60, 120]:
        shifted = _grp_c.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
        result[f"ROC{w}"] = ((target["close"].values - shifted[target.index].values) / shifted[target.index].values * 100)

    # ── CCI ──
    tp = (daily["high"] + daily["low"] + daily["close"]) / 3
    _grp_tp = tp.groupby(daily["symbol"])
    for w in [10, 15, 20, 88]:
        sma_tp = _grp_tp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
        mad_tp = _grp_tp.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).apply(lambda y: np.abs(y - y.mean()).mean(), raw=False))
        mad_tp = mad_tp.replace(0, np.nan)
        result[f"CCI{w}"] = ((tp - sma_tp) / (0.015 * mad_tp))[target.index].values

    # ── Price series ──
    for d, name in [(21, "Price1M"), (63, "Price3M")]:
        sma = _grp_c.transform(lambda x, dd=d: x.rolling(dd, min_periods=dd).mean())
        result[name] = (target["close"].values / sma[target.index].values - 1)

    shifted252 = _grp_c.transform(lambda x: x.shift(252))
    result["Price1Y"] = ((target["close"].values - shifted252[target.index].values) / shifted252[target.index].values * 100)

    # ── Rank1M ── 1 - pct_rank(ret_21)
    ret_21 = _grp_c.transform(lambda x: x / x.shift(21) - 1)
    rank_1m = 1.0 - ret_21.groupby(daily["date"]).transform(lambda x: x.rank(pct=True, na_option='bottom'))
    result["Rank1M"] = rank_1m[target.index].values

    # ── MAC ratio ──
    for w in [5, 10, 20, 60, 120]:
        ma_val = _grp_c.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
        result[f"MAC{w}"] = (ma_val / daily["close"])[target.index].values

    # ── ATR raw (EMA-based) ──
    def _atr_ema(group, window):
        h, l, c = group["high"], group["low"], group["close"]
        prev_c = c.shift(1)
        tr = pd.concat([(h-l).abs(), (h-prev_c).abs(), (l-prev_c).abs()], axis=1).max(axis=1)
        return tr.ewm(alpha=1/window, adjust=False, min_periods=window).mean()
    for w, name in [(6, "ATR6"), (14, "ATR14")]:
        col = daily.groupby("symbol", group_keys=False).apply(lambda g, ww=w: _atr_ema(g, ww), include_groups=False).squeeze()
        result[name] = col[target.index].values
    for w, name in [(6, "ATR6_raw"), (14, "ATR14_raw")]:
        col = daily.groupby("symbol", group_keys=False).apply(lambda g, ww=w: _atr_ema(g, ww), include_groups=False).squeeze()
        result[name] = col[target.index].values

    # ── Volume 1M ──
    result["Volume1M"] = _grp_v.transform(lambda x: x.rolling(21, min_periods=1).sum())[target.index].values

    # ── Single day VPT ──
    _pc = _grp_c.transform(lambda x: x.pct_change().fillna(0))
    _vpt = _pc * daily["volume"]
    result["single_day_VPT"] = _vpt[target.index].values
    result["single_day_VPT_6"] = _vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(6, min_periods=1).mean())[target.index].values
    result["single_day_VPT_12"] = _vpt.groupby(daily["symbol"]).transform(lambda x: x.rolling(12, min_periods=1).mean())[target.index].values

    # ── AR / BR / ARBR ──
    def _arb(g):
        ho = (g["high"] - g["open"]).rolling(26, min_periods=1).sum()
        ol = (g["open"] - g["low"]).rolling(26, min_periods=1).sum().replace(0, np.nan)
        ar = ho / ol * 100
        hc = (g["high"] - g["close"].shift(1)).clip(lower=0)
        lc = (g["close"].shift(1) - g["low"]).clip(lower=0)
        br = hc.rolling(26, min_periods=1).sum() / lc.rolling(26, min_periods=1).sum().replace(0, np.nan) * 100
        return pd.DataFrame({"ar": ar, "br": br, "arbr": ar - br}, index=g.index)
    arb = daily.groupby("symbol", group_keys=False).apply(_arb, include_groups=False)
    result["AR"] = arb["ar"][target.index].values
    result["BR"] = arb["br"][target.index].values
    result["ARBR"] = arb["arbr"][target.index].values

    # ── PSY ──
    psy = _grp_c.transform(lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100)
    result["PSY"] = psy[target.index].values

    # ── MASS ──
    hl = daily["high"] - daily["low"]
    hl_grp = hl.groupby(daily["symbol"])
    ema1 = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
    ema2 = ema1.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean()).replace(0, np.nan)
    mass_idx = (ema1 / ema2).groupby(daily["symbol"]).transform(lambda x: x.rolling(25, min_periods=1).sum())
    result["MASS"] = mass_idx[target.index].values

    # ── VR ──
    vup = daily["volume"].where(daily["close"].diff() > 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum())
    vdn = daily["volume"].where(daily["close"].diff() < 0, 0).groupby(daily["symbol"]).transform(lambda x: x.rolling(26, min_periods=1).sum()).replace(0, np.nan)
    result["VR"] = (vup / vdn * 100)[target.index].values

    # ── WVAD / MAWVAD ──
    def _wvad(g):
        cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
        wvad = (cr * g["volume"]).rolling(6, min_periods=1).sum()
        return pd.DataFrame({"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()}, index=g.index)
    wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
    result["WVAD"] = wv["wvad"][target.index].values
    result["MAWVAD"] = wv["mawvad"][target.index].values

    # ── VDIFF / VDEA / VMACD ──
    vema12 = _grp_v.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    vema26 = _grp_v.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    vdiff = vema12 - vema26
    result["VDIFF"] = vdiff[target.index].values
    vdea = vdiff.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    result["VDEA"] = vdea[target.index].values
    result["VMACD"] = (vdiff - vdea)[target.index].values

    # ── Bear/Bull Power ──
    ema13 = _grp_c.transform(lambda x: x.ewm(span=13, adjust=False).mean())
    result["bear_power"] = ((daily["low"] - ema13) / daily["close"])[target.index].values
    result["bull_power"] = ((daily["high"] - ema13) / daily["close"])[target.index].values

    # ── Bollinger ──
    sma20 = _grp_c.transform(lambda x: x.rolling(20, min_periods=1).mean())
    std20 = _grp_c.transform(lambda x: x.rolling(20, min_periods=2).std())
    result["boll_up"] = (sma20 + 2 * std20)[target.index].values
    result["boll_down"] = (sma20 - 2 * std20)[target.index].values
    bbic_close = (daily["close"] - sma20) / (std20 * 2).replace(0, np.nan)
    result["BBIC"] = bbic_close[target.index].values

    # ── CR20 ──
    prev_mid = (daily.groupby("symbol")["high"].transform(lambda x: x.shift(1)) + daily.groupby("symbol")["low"].transform(lambda x: x.shift(1))) / 2
    rise = (daily["high"] - prev_mid).clip(lower=0)
    fall = (prev_mid - daily["low"]).clip(lower=0)
    cr = rise.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()) / fall.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum()).replace(0, np.nan) * 100
    result["CR20"] = cr[target.index].values

    # ── MACDC ──
    ema12 = _grp_c.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26 = _grp_c.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    dif = ema12 - ema26
    dea = dif.groupby(daily["symbol"]).transform(lambda x: x.ewm(span=9, adjust=False).mean())
    result["MACDC"] = ((dif - dea) * 2 / daily["close"].replace(0, np.nan))[target.index].values

    # ── EMAC120 ──
    for w in [120]:
        ema = _grp_c.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
        result[f"EMAC{w}"] = (ema / daily["close"])[target.index].values

    # ── Statistics (Variance, Skewness, Kurtosis) ──
    _ret = _grp_c.transform(lambda x: x.pct_change())
    for w in [20, 60, 120]:
        rw = _ret.groupby(daily["symbol"])
        result[f"Variance{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).var() * 252)[target.index].values
        result[f"Skewness{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).skew())[target.index].values
        result[f"Kurtosis{w}"] = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).kurt())[target.index].values

    # ── sharpe_ratio ──
    rf = 0.03 / 252
    for w in [20, 60, 120]:
        rw = _ret.groupby(daily["symbol"])
        mn = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).mean())
        sd = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=ww).std()).replace(0, np.nan)
        result[f"sharpe_ratio_{w}"] = ((mn - rf) / sd * np.sqrt(252))[target.index].values

    # ── Momentum ──
    shifted126 = _grp_c.transform(lambda x: x.shift(126))
    result["momentum"] = ((daily["close"] - shifted126) / shifted126)[target.index].values

    # ── Cumulative Range ──
    prev_close = _grp_c.transform(lambda x: x.shift(1)).replace(0, np.nan)
    dr = (daily["high"] - daily["low"]) / prev_close
    result["cumulative_range"] = dr.groupby(daily["symbol"]).transform(lambda x: x.rolling(20, min_periods=1).mean())[target.index].values

    # ── Historical Sigma ──
    def _hist_sig(x):
        return x.pct_change().rolling(126, min_periods=2).std() * np.sqrt(252)
    result["historical_sigma"] = _grp_c.transform(_hist_sig)[target.index].values

    # ── Fifty-two week close rank ──
    _min = _grp_c.transform(lambda x: x.rolling(252, min_periods=1).min())
    _max = _grp_c.transform(lambda x: x.rolling(252, min_periods=1).max())
    result["fifty_two_week_close_rank"] = ((daily["close"] - _min) / (_max - _min).replace(0, np.nan))[target.index].values

    # ── Money Flow 20 ──
    result["money_flow_20"] = daily.groupby("symbol")["amount"].transform(lambda x: x.rolling(20, min_periods=1).sum())[target.index].values

    # ── Turnover ──
    _tr = daily["turnover_rate"] if "turnover_rate" in daily.columns else daily["volume"]
    _grp_tr = _tr.groupby(daily["symbol"])
    for w, name in [(20, "average_turnover_20d"), (60, "average_turnover_60d"), (120, "average_turnover_120d")]:
        result[name] = _grp_tr.transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())[target.index].values
    result["turnover_volatility"] = _grp_tr.transform(lambda x: x.rolling(20, min_periods=2).std())[target.index].values
    result["average_share_turnover_annual"] = _grp_tr.transform(lambda x: x.rolling(252, min_periods=1).mean())[target.index].values
    result["share_turnover_monthly"] = _grp_tr.transform(lambda x: x.rolling(21, min_periods=1).mean())[target.index].values

    # ── OHLCV raw ──
    for col in ["close", "open", "high", "low", "volume", "amount"]:
        result[col] = target[col].values

    # ── PLRC ──
    for w in [6, 12, 24]:
        def _plrc(col, ww=w):
            def _apply(x):
                xc = x.dropna()
                if len(xc) < ww:
                    return np.nan
                try:
                    slope = np.polyfit(np.arange(ww), xc.iloc[:ww], 1)[0]
                    return slope / xc.iloc[-1] * 100 if xc.iloc[-1] != 0 else np.nan
                except Exception:
                    return np.nan
            return col.rolling(ww, min_periods=ww).apply(_apply, raw=False)
        plrc = _grp_c.transform(_plrc)
        result[f"PLRC{w}"] = plrc[target.index].values

    # ── Aroon ──
    def _aroon(g, ww=25):
        hh = g["high"].rolling(ww, min_periods=ww).apply(lambda x: ww - 1 - x.values.argmax() if len(x) == ww else np.nan, raw=False)
        ll = g["low"].rolling(ww, min_periods=ww).apply(lambda x: ww - 1 - x.values.argmin() if len(x) == ww else np.nan, raw=False)
        return pd.DataFrame({"aroon_up_25": (ww - hh) / ww * 100, "aroon_down_25": (ww - ll) / ww * 100}, index=g.index)
    aroon = daily.groupby("symbol", group_keys=False).apply(lambda g: _aroon(g, 25), include_groups=False)
    result["arron_up_25"] = aroon["aroon_up_25"][target.index].values
    result["arron_down_25"] = aroon["aroon_down_25"][target.index].values

    return result

# ─── Process each date ──────────────────────────────────────
for date_str in TARGET_DATES:
    t1 = time.time()
    parquet_path = Path(f"data_cache/factors/2026/{date_str}/factors.parquet")
    
    # Check what's missing
    comm_path = Path(f"data_cache/ml_data/factors/2026/factors_{date_str.replace('-','')}.csv")
    if not comm_path.exists() or not parquet_path.exists():
        continue
    
    # Load current parquet
    df = pd.read_parquet(parquet_path)
    our_cols = set(df.columns) - {"date", "symbol"}
    
    # Load commercial to find missing
    cdf = pd.read_csv(comm_path)
    cdf["symbol"] = cdf["instrument"].str.replace(".XSHE",".SZ").str.replace(".XSHG",".SH")
    comm_cols = set(cdf.columns) - {"instrument","trade_date","symbol","is_suspended","is_st","risk_flag","future_return_1d","label"}
    missing_batch = comm_cols - our_cols
    
    if not missing_batch:
        print(f"  {date_str}: nothing missing, skipping")
        continue
    
    # Compute missing columns
    new_cols_df = compute_missing_columns(daily, date_str)
    if new_cols_df.empty:
        continue
    
    # Add only columns that are missing
    added = 0
    for col in new_cols_df.columns:
        if col not in ("date", "symbol") and col in missing_batch and col not in df.columns:
            merge_map = new_cols_df.set_index("symbol")[col].to_dict()
            df[col] = df["symbol"].map(merge_map)
            added += 1
    
    if added > 0:
        df.to_parquet(parquet_path, index=False)
    
    # Also add financial aliases
    alias_map = {
        "book_to_price_ratio": "book_to_price",
        "earnings_to_price_ratio": "earnings_yield",
        "profit_margin_ttm": "net_profit_margin_pct",
        "net_operate_cash_flow_to_operate_income": "ocf_to_op_profit",
        "liquidity": "liquidity_barra",
        "book_leverage": "leverage",
        "debt_to_assets": "debt_to_asset_ratio",
        "daily_standard_deviation": "historical_sigma",
        "equity_to_asset_ratio": "equity_ratio",
        "market_leverage": "MLEV",
        "operating_revenue_growth_rate": "revenue_growth",
        "net_profit_growth_rate": "earnings_growth",
        "sales_growth": "revenue_growth",
        "np_parent_company_owners_growth_rate": "np_parent_growth",
    }
    alias_added = 0
    for our_name, comm_name in alias_map.items():
        if our_name in df.columns and comm_name not in df.columns:
            df[comm_name] = df[our_name]
            alias_added += 1
    
    if alias_added > 0:
        df.to_parquet(parquet_path, index=False)
    
    # Report
    after_cols = set(df.columns) - {"date", "symbol"}
    still_missing = len(comm_cols - after_cols)
    print(f"  {date_str}: +{added} batch, +{alias_added} alias, {still_missing} still missing [{time.time()-t1:.0f}s]")

print(f"\n✅ Done!")
