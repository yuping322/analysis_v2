"""商业数据对比 & 多日期因子批算流水线

模块职责：
1. 从 DuckDB parquet 加载全市场日线数据
2. 分批并发计算因子
3. 与商业 CSV 对比报告
4. 跨日期回测验证
"""

from __future__ import annotations

import concurrent.futures
import glob
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.factors.batch_compute import (
    compute_atr,
    compute_atr_norm,
    compute_bias,
    compute_boll,
    compute_breakout_strength,
    compute_candlestick,
    compute_cci,
    compute_cmf,
    compute_distance_to_high,
    compute_distance_to_low,
    compute_downside_risk,
    compute_efficiency_ratio,
    compute_ema,
    compute_force_index,
    compute_force_index_ma,
    compute_garman_klass_volatility,
    compute_kama_ratio,
    compute_kdj,
    compute_log_return,
    compute_ma,
    compute_ma_multi_align,
    compute_macd,
    compute_max_drawdown,
    compute_momentum,
    compute_momentum_acceleration,
    compute_obv_slope,
    compute_parkinson_volatility,
    compute_percentile,
    compute_price_change,
    compute_price_momentum_strength,
    compute_reversal,
    compute_roc,
    compute_rogers_satchell_volatility,
    compute_rolling_beta,
    compute_rsi,
    compute_sortino_ratio,
    compute_var_95,
    compute_volatility,
    compute_volatility_ext,
    compute_volume_ma_ratio,
    compute_volume_zscore,
    compute_vwap,
    compute_zscore,
)

_proj_root = Path(__file__).resolve().parents[2]
STOCK_DAILY_DIR = Path(
    os.environ.get(
        "ANALYSIS_STOCK_DAILY_DIR",
        str(_proj_root / "data_cache" / "market_data" / "daily" / "stock_daily"),
    )
)


def get_parquet_files(lookback_start: str, date: str) -> list[str]:
    """Get all parquet files in date range [lookback_start, date]."""
    all_dates = sorted(os.listdir(STOCK_DAILY_DIR))
    target_dates = [
        d for d in all_dates if d >= f"date={lookback_start}" and d <= f"date={date}"
    ]
    files = []
    for d in target_dates:
        files.extend(glob.glob(f"{STOCK_DAILY_DIR}/{d}/*.parquet"))
    return files


def get_all_symbols(all_files: list[str], date: str) -> list[str]:
    if not all_files:
        return []
    conn = duckdb.connect()
    file_list = ", ".join(
        f"'{f.replace(chr(39), chr(39) + chr(39))}'" for f in all_files
    )
    date_escaped = date.replace(chr(39), chr(39) + chr(39))
    syms = conn.execute(f"""
        SELECT DISTINCT symbol FROM read_parquet([{file_list}])
        WHERE date = '{date_escaped}'::DATE
        ORDER BY symbol
    """).fetchall()
    conn.close()
    return [s[0] for s in syms]


def _compute_batch_factors_impl(batch_symbols, batch_id, all_files, date):
    """Internal implementation of factor computation for one batch."""
    if not all_files:
        return pd.DataFrame()
    t0 = time.time()

    conn = duckdb.connect()
    file_list = ", ".join(
        f"'{f.replace(chr(39), chr(39) + chr(39))}'" for f in all_files
    )
    sym_str = ", ".join(
        f"'{s.replace(chr(39), chr(39) + chr(39))}'" for s in batch_symbols
    )
    daily = conn.execute(f"""
        SELECT * FROM read_parquet([{file_list}])
        WHERE symbol IN ({sym_str})
        ORDER BY symbol, date
    """).fetchdf()
    conn.close()

    t1 = time.time()
    n_syms = daily.symbol.nunique()
    n_rows = len(daily)
    print(f"  [Batch {batch_id}] Read {n_syms} symbols, {n_rows} rows ({t1 - t0:.2f}s)")

    if daily.empty:
        return pd.DataFrame()

    # Priority: hfq > qfq > none > null (commercial uses HFQ prices)
    if "adjust" in daily.columns:
        priority = {"hfq": 0, "qfq": 1, "none": 2}
        daily["_adj_priority"] = (
            daily["adjust"].fillna("").str.lower().map(priority).fillna(3)
        )
        daily = daily.sort_values(["symbol", "date", "_adj_priority"])
        daily = daily.drop_duplicates(subset=["symbol", "date"], keep="first")
        daily = daily.drop(columns=["_adj_priority"])
    else:
        daily = daily.drop_duplicates(subset=["symbol", "date"], keep="first")

    if "date" in daily.columns and daily.index.name == "date":
        daily = daily.reset_index(drop=True)
    elif "date" not in daily.columns:
        daily = daily.reset_index()
    for col in ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]:
        if col not in daily.columns:
            daily[col] = np.nan

    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    cols = {"date": daily["date"], "symbol": daily["symbol"]}

    # MA
    ma_windows = [5, 10, 20, 60, 120]
    ma_df = compute_ma(daily, windows=ma_windows)
    for w in ma_windows:
        if f"ma_{w}" in ma_df.columns:
            cols[f"ma_{w}"] = ma_df[f"ma_{w}"]

    # EMA
    for w in [5, 12, 26]:
        ema_df = compute_ema(daily, span=w)
        if f"ema_{w}" in ema_df.columns:
            cols[f"ema_{w}"] = ema_df[f"ema_{w}"]

    # RSI
    rsi_df = compute_rsi(daily, windows=[6, 14])
    for w in [6, 14]:
        if f"rsi_{w}" in rsi_df.columns:
            cols[f"rsi_{w}"] = rsi_df[f"rsi_{w}"]

    # MACD
    macd_df = compute_macd(daily)
    for col in ["macd_dif", "macd_dea", "macd_hist"]:
        if col in macd_df.columns:
            cols[col] = macd_df[col]

    # KDJ
    kdj_df = compute_kdj(daily)
    for col in ["kdj_k", "kdj_d", "kdj_j"]:
        if col in kdj_df.columns:
            cols[col] = kdj_df[col]

    # Bollinger
    boll_df = compute_boll(daily)
    for col in ["boll_up", "boll", "boll_down", "boll_width"]:
        if col in boll_df.columns:
            cols[col] = boll_df[col]

    # ATR
    atr_df = compute_atr(daily, window=14)
    if "atr_14" in atr_df.columns:
        cols["atr_14"] = atr_df["atr_14"]
    atr6_df = compute_atr(daily, window=6)
    if "atr_6" in atr6_df.columns:
        cols["atr_6"] = atr6_df["atr_6"]

    # ATR norm
    atr_norm_df = compute_atr_norm(daily)
    if "atr_norm" in atr_norm_df.columns:
        cols["atr_norm"] = atr_norm_df["atr_norm"]

    # Volatility
    for w in [20, 60]:
        vol_df = compute_volatility(daily, window=w)
        if f"volatility_{w}" in vol_df.columns:
            cols[f"volatility_{w}"] = vol_df[f"volatility_{w}"]

    # ROC
    for w in [6, 12, 20]:
        roc_df = compute_roc(daily, window=w)
        if f"roc_{w}" in roc_df.columns:
            cols[f"roc_{w}"] = roc_df[f"roc_{w}"]

    # BIAS
    for w in [5, 10, 20]:
        bias_df = compute_bias(daily, window=w)
        if f"bias_{w}" in bias_df.columns:
            cols[f"bias_{w}"] = bias_df[f"bias_{w}"]

    # Momentum
    for w in [10, 20]:
        mom_df = compute_momentum(daily, window=w)
        if f"momentum_{w}" in mom_df.columns:
            cols[f"momentum_{w}"] = mom_df[f"momentum_{w}"]

    # 20-day return for Rank1M (cross-sectional percentile rank)
    cols["_ret_20"] = daily.groupby("symbol")["close"].transform(
        lambda x: x / x.shift(20) - 1
    )

    # Volume MA
    for w in [5, 10, 20]:
        vol_ma = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
        )
        cols[f"vol_ma_{w}"] = vol_ma
        amt_ma = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
        )
        cols[f"amount_ma_{w}"] = amt_ma

    # Parkinson / Garman-Klass
    pk_df = compute_parkinson_volatility(daily, window=20)
    if "parkinson_vol_20" in pk_df.columns:
        cols["parkinson_vol_20"] = pk_df["parkinson_vol_20"]
    gk_df = compute_garman_klass_volatility(daily, window=20)
    if "garman_klass_vol_20" in gk_df.columns:
        cols["garman_klass_vol_20"] = gk_df["garman_klass_vol_20"]

    # Extended ROC / BIAS
    for w in [60, 120]:
        rdf = compute_roc(daily, window=w)
        if f"roc_{w}" in rdf.columns:
            cols[f"roc_{w}"] = rdf[f"roc_{w}"]
    for w in [60]:
        bdf = compute_bias(daily, window=w)
        if f"bias_{w}" in bdf.columns:
            cols[f"bias_{w}"] = bdf[f"bias_{w}"]

    # Volume: turnover rate rolling mean
    # _tr chain: turnover_rate(%) → turnover(decimal→%) → volume/outstanding_share(%) → volume(股)
    if "turnover_rate" in daily.columns and daily["turnover_rate"].notna().any():
        daily["_tr"] = daily["turnover_rate"]
    elif "turnover" in daily.columns:
        daily["_tr"] = daily["turnover"] * 100
    elif "outstanding_share" in daily.columns:
        os_safe = daily["outstanding_share"].replace(0, np.nan)
        daily["_tr"] = daily["volume"] / os_safe * 100
    else:
        daily["_tr"] = daily["volume"]
    for w in [5, 10, 20, 60, 120, 240]:
        cols[f"vol_{w}"] = daily.groupby("symbol")["_tr"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
        )

    # DAVOL
    tr_ma_120 = (
        daily.groupby("symbol")["_tr"]
        .transform(lambda x: x.rolling(120, min_periods=1).mean())
        .replace(0, np.nan)
    )
    for w in [5, 10, 20]:
        cols[f"davol_{w}"] = cols[f"vol_{w}"] / tr_ma_120

    # VSTD
    for w in [10, 20]:
        cols[f"vstd_{w}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=2).std()
        )

    # VROC
    for w in [6, 12]:
        shifted = daily.groupby("symbol")["_tr"].transform(
            lambda x, ww=w: x.shift(ww - 1)
        )
        shifted = shifted.replace(0, np.nan)
        cols[f"vroc_{w}"] = (daily["_tr"] - shifted) / shifted * 100

    # VEMA
    def _vol_ema(group, span):
        return group.ewm(span=span, adjust=False).mean()

    for w in [5, 10, 12, 26]:
        cols[f"vema_{w}"] = daily.groupby("symbol")["volume"].transform(
            lambda x, ww=w: _vol_ema(x, ww)
        )

    # VOSC
    v12_tr = daily.groupby("symbol")["_tr"].transform(
        lambda x: x.ewm(span=12, adjust=False).mean()
    )
    v26_tr = (
        daily.groupby("symbol")["_tr"]
        .transform(lambda x: x.ewm(span=26, adjust=False).mean())
        .replace(0, np.nan)
    )
    cols["vosc"] = (v12_tr - v26_tr) / v26_tr * 100

    # TVMA / TVSTD
    for w in [6, 20]:
        cols[f"tvma_{w}"] = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
        )
        cols[f"tvstd_{w}"] = daily.groupby("symbol")["amount"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=2).std()
        )

    # Money Flow
    cols["money_flow_20"] = daily.groupby("symbol")["amount"].transform(
        lambda x: x.rolling(20, min_periods=1).sum()
    )

    # CCI
    tp_daily = (daily["high"] + daily["low"] + daily["close"]) / 3
    daily["_tp"] = tp_daily
    for w in [10, 15, 20, 88]:
        cci_df = compute_cci(daily, window=w)
        if cci_df is not None and not cci_df.empty:
            target_col = f"cci_{w}"
            if target_col in cci_df.columns:
                cols[target_col] = cci_df[target_col]
            else:
                cols[target_col] = cci_df.iloc[:, 0]

    # AR / BR / ARBR
    def _ar_br(g):
        ho = (g["high"] - g["open"]).rolling(26, min_periods=1).sum()
        ol = (g["open"] - g["low"]).rolling(26, min_periods=1).sum().replace(0, np.nan)
        ar = ho / ol * 100
        hc = g["high"] - g["close"].shift(1)
        lc = g["close"].shift(1) - g["low"]
        br_num = hc.rolling(26, min_periods=1).sum()
        br_den = lc.rolling(26, min_periods=1).sum().replace(0, np.nan)
        br = br_num / br_den * 100
        return pd.DataFrame({"ar": ar, "br": br, "arbr": ar - br})

    arb = daily.groupby("symbol", group_keys=False).apply(_ar_br, include_groups=False)
    cols["ar"] = arb["ar"]
    cols["br"] = arb["br"]
    cols["arbr"] = arb["arbr"]

    # PSY
    cols["psy"] = daily.groupby("symbol")["close"].transform(
        lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100
    )

    # VR
    daily["_vr_up"] = daily["volume"].where(daily["close"].diff() > 0, 0)
    daily["_vr_down"] = daily["volume"].where(daily["close"].diff() < 0, 0)
    vup = daily.groupby("symbol")["_vr_up"].transform(
        lambda x: x.rolling(26, min_periods=1).sum()
    )
    vdn = daily.groupby("symbol")["_vr_down"].transform(
        lambda x: x.rolling(26, min_periods=1).sum()
    )
    cols["vr"] = vup / vdn.replace(0, np.nan) * 100
    del daily["_vr_up"], daily["_vr_down"]

    # WVAD / MAWVAD
    def _wvad(g):
        cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
        wvad = (cr * g["volume"]).rolling(6, min_periods=1).sum()
        return pd.DataFrame(
            {"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()}
        )

    wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
    cols["wvad"] = wv["wvad"]
    cols["mawvad"] = wv["mawvad"]

    # VDIFF / VDEA / VMACD
    vema12 = (
        cols["vema_12"].copy()
        if "vema_12" in cols
        else pd.Series(np.nan, index=daily.index)
    )
    vema26 = (
        cols["vema_26"].copy()
        if "vema_26" in cols
        else pd.Series(np.nan, index=daily.index)
    )
    vdiff = vema12 - vema26
    cols["vdiff"] = vdiff
    cols["vdea"] = vdiff.groupby(daily["symbol"]).transform(
        lambda x: x.ewm(span=9, adjust=False).mean()
    )
    cols["vmacd"] = vdiff - cols["vdea"]

    # Amount Ratio / Volume Ratio
    cols["amount_ratio"] = daily["amount"] / daily.groupby("symbol")[
        "amount"
    ].transform(lambda x: x.rolling(5, min_periods=1).mean()).replace(0, np.nan)
    cols["vol_ratio"] = daily["volume"] / daily.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(5, min_periods=1).mean()
    ).replace(0, np.nan)

    # Bear/Bull Power (normalized by close)
    ema13 = daily.groupby("symbol")["close"].transform(
        lambda x: x.ewm(span=13, adjust=False).mean()
    )
    cols["bull_power"] = (daily["high"] - ema13) / daily["close"].replace(0, np.nan)
    cols["bear_power"] = (daily["low"] - ema13) / daily["close"].replace(0, np.nan)

    # CR20 (standard CR formula with midpoint)
    prev_mid = (
        daily.groupby("symbol")["high"].transform(lambda x: x.shift(1))
        + daily.groupby("symbol")["low"].transform(lambda x: x.shift(1))
    ) / 2
    rise = (daily["high"] - prev_mid).clip(lower=0)
    fall = (prev_mid - daily["low"]).clip(lower=0)
    rise_sum = rise.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum())
    fall_sum = fall.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum())
    cols["cr_20"] = rise_sum / fall_sum.replace(0, np.nan) * 100

    # PLRC (skipped: too slow)
    # for w in [6, 12, 24]: ...

    # TRIX
    for w in [5, 10]:

        def _trix_transform(col, ww=w):
            e1 = col.ewm(span=ww, adjust=False).mean()
            e2 = e1.ewm(span=ww, adjust=False).mean()
            e3 = e2.ewm(span=ww, adjust=False).mean()
            return (e3 - e3.shift(1)) / e3.shift(1) * 100

        cols[f"trix_{w}"] = daily.groupby("symbol")["close"].transform(_trix_transform)

    # Price 1M / 3M / 1Y (C/SMA-1, matching commercial)
    for d, name in [(21, "price_1m"), (63, "price_3m")]:
        sma = daily.groupby("symbol")["close"].transform(
            lambda x, dd=d: x.rolling(dd, min_periods=dd).mean()
        )
        cols[name] = daily["close"] / sma - 1
    sma_250 = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(250, min_periods=250).mean()
    )
    cols["price_1y"] = daily["close"] / sma_250 - 1

    # Single Day VPT
    grp_vpt = daily.groupby("symbol")
    _pc = grp_vpt["close"].transform(lambda x: x.pct_change().fillna(0))
    _vpt_single = _pc * daily["volume"]
    cols["single_day_vpt"] = _vpt_single
    cols["single_day_vpt_6"] = _vpt_single.groupby(daily["symbol"]).transform(
        lambda x: x.rolling(6, min_periods=1).mean()
    )
    cols["single_day_vpt_12"] = _vpt_single.groupby(daily["symbol"]).transform(
        lambda x: x.rolling(12, min_periods=1).mean()
    )

    # EMAC
    for w in [5, 10, 12, 20, 26, 60, 120]:
        ema_val = daily.groupby("symbol")["close"].transform(
            lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()
        )
        cols[f"emac_{w}"] = ema_val / daily["close"]

    # MACDC and Mass
    try:
        ema12 = daily.groupby("symbol")["close"].transform(
            lambda x: x.ewm(span=12, adjust=False).mean()
        )
        ema26 = daily.groupby("symbol")["close"].transform(
            lambda x: x.ewm(span=26, adjust=False).mean()
        )
        dif = ema12 - ema26
        dea = dif.groupby(daily["symbol"]).transform(
            lambda x: x.ewm(span=9, adjust=False).mean()
        )
        cols["macdc"] = (dif - dea) * 2 / daily["close"]
        hl = daily["high"] - daily["low"]
        hl_grp = hl.groupby(daily["symbol"])
        ema1 = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
        ema2 = (
            ema1.groupby(daily["symbol"])
            .transform(lambda x: x.ewm(span=9, adjust=False).mean())
            .replace(0, np.nan)
        )
        cols["mass"] = (
            (ema1 / ema2)
            .groupby(daily["symbol"])
            .transform(lambda x: x.rolling(25, min_periods=1).sum())
        )
    except Exception as e:
        print(f"  [Batch {batch_id}] MACD/Mass section failed: {e}")

    # Statistics (Sharpe, Variance, Skewness, Kurtosis)
    _ret = daily.groupby("symbol")["close"].transform(lambda x: x.pct_change())
    for w in [20, 60, 120]:
        grp_w = _ret.groupby(daily["symbol"])
        cols[f"sharpe_ratio_{w}"] = grp_w.transform(
            lambda x, ww=w: (
                x.rolling(ww, min_periods=2).mean() - 0.03 / 252
            )
            / x.rolling(ww, min_periods=2).std().replace(0, np.nan)
            * np.sqrt(252)
        )
        cols[f"variance_{w}"] = grp_w.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=2).var()
        )
        cols[f"skewness_{w}"] = grp_w.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=5).skew()
        )
        cols[f"kurtosis_{w}"] = grp_w.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=5).kurt()
        )

    # Momentum (Barra: lag=21, halflife=126)
    _log_ret = daily.groupby("symbol")["close"].transform(
        lambda x: np.log(x / x.shift(1))
    )
    _lagged_ret = _log_ret.groupby(daily["symbol"]).transform(lambda x: x.shift(21))
    cols["momentum"] = _lagged_ret.groupby(daily["symbol"]).transform(
        lambda x: x.ewm(halflife=126).mean()
    )

    # Cumulative Range = mean((H-L)/prev_close, 120)
    prev_close = (
        daily.groupby("symbol")["close"]
        .transform(lambda x: x.shift(1))
        .replace(0, np.nan)
    )
    daily_range = (daily["high"] - daily["low"]) / prev_close
    cols["cumulative_range"] = daily_range.groupby(daily["symbol"]).transform(
        lambda x: x.rolling(120, min_periods=1).mean()
    )

    # Historical Sigma
    cols["historical_sigma"] = daily.groupby("symbol")["close"].transform(
        lambda x: x.pct_change().rolling(252, min_periods=2).std() * np.sqrt(252)
    )

    # Fifty-two week close rank (percentile rank, inverted)
    cols["fifty_two_week_close_rank"] = 1 - daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(252, min_periods=1).rank(pct=True)
    )
    cols["volume_1m"] = daily["close"].pct_change().groupby(daily["symbol"]).transform(
        lambda x: x.rolling(20, min_periods=1).mean()
    ) * daily["volume"].groupby(daily["symbol"]).transform(
        lambda x: x / x.rolling(20, min_periods=1).mean()
    )

    # Aroon
    try:
        from analysis_v2.factors.batch_compute import compute_aroon

        aroon_df = compute_aroon(daily, window=25)
        if aroon_df is not None and not aroon_df.empty:
            for col in aroon_df.columns:
                if col not in cols:
                    cols[col] = aroon_df[col]
            if "aroon_down_25" in cols and "aroon_down" not in cols:
                cols["aroon_down"] = cols["aroon_down_25"]
    except ImportError:
        pass

    # RSRS Z-Score / Slope
    try:
        beta_df = compute_rolling_beta(daily, window=18)
        if "zscore_slope" in beta_df.columns:
            cols["zscore_slope"] = beta_df["zscore_slope"]
    except Exception:
        pass
    try:
        zscore_df = compute_zscore(daily, window=18)
        if "zscore" in zscore_df.columns:
            cols["zscore"] = zscore_df["zscore"]
    except Exception:
        pass

    # Rogers-Satchell, Downside Risk, VaR
    rs_df = compute_rogers_satchell_volatility(daily, window=20)
    if "rogers_satchell_vol" in rs_df.columns:
        cols["rogers_satchell_vol"] = rs_df["rogers_satchell_vol"]
    dr_df = compute_downside_risk(daily, window=20)
    if "downside_risk" in dr_df.columns:
        cols["downside_risk"] = dr_df["downside_risk"]
    var_df = compute_var_95(daily, window=20)
    if "var_95_20" in var_df.columns:
        cols["var_95_20"] = var_df["var_95_20"]

    # Extended Volatility
    for w in [120, 250]:
        vol_ext_df = compute_volatility_ext(daily, window=w)
        if f"volatility_{w}" in vol_ext_df.columns:
            cols[f"volatility_{w}"] = vol_ext_df[f"volatility_{w}"]

    # Candlestick
    cs_df = compute_candlestick(daily)
    for col in [
        "body_ratio",
        "upper_shadow_ratio",
        "lower_shadow_ratio",
        "close_location_value",
        "high_low_ratio",
        "close_open_ratio",
    ]:
        if col in cs_df.columns:
            cols[col] = cs_df[col]

    # Price Position
    for w in [20, 60]:
        pctl_df = compute_percentile(daily, window=w)
        if f"percentile_{w}" in pctl_df.columns:
            cols[f"percentile_{w}"] = pctl_df[f"percentile_{w}"]
    for func, name in [
        (compute_distance_to_high, "distance_to_high_20"),
        (compute_distance_to_low, "distance_to_low_20"),
        (compute_breakout_strength, "breakout_strength_20"),
        (compute_max_drawdown, "max_drawdown_20"),
    ]:
        df_out = func(daily, window=20)
        if name in df_out.columns:
            cols[name] = df_out[name]

    # Volume Z-Score / Volume MA Ratio
    vz_df = compute_volume_zscore(daily, window=20)
    if "volume_zscore_20" in vz_df.columns:
        cols["volume_zscore_20"] = vz_df["volume_zscore_20"]
    vmr_df = compute_volume_ma_ratio(daily, window=20)
    if "volume_ma_ratio" in vmr_df.columns:
        cols["volume_ma_ratio"] = vmr_df["volume_ma_ratio"]

    # CMF / Force Index
    cmf_df = compute_cmf(daily, window=20)
    if "cmf_20" in cmf_df.columns:
        cols["cmf_20"] = cmf_df["cmf_20"]
    fi_df = compute_force_index(daily)
    if "force_index" in fi_df.columns:
        cols["force_index"] = fi_df["force_index"]
    fi_ma_df = compute_force_index_ma(daily)
    if "force_index_ma" in fi_ma_df.columns:
        cols["force_index_ma"] = fi_ma_df["force_index_ma"]

    # VWAP / OBV Slope
    vwap_df = compute_vwap(daily, window=20)
    if "vwap_20" in vwap_df.columns:
        cols["vwap"] = vwap_df["vwap_20"]
        cols["vwma_20"] = vwap_df["vwap_20"]
        cols["price_vwma_ratio"] = daily["close"] / vwap_df["vwap_20"].replace(
            0, np.nan
        )
    obv_df = compute_obv_slope(daily)
    if "obv_slope" in obv_df.columns:
        cols["obv_slope"] = obv_df["obv_slope"]

    # Log Returns / Price Change
    for w in [1, 5]:
        lr_df = compute_log_return(daily, window=w)
        if f"log_return_{w}" in lr_df.columns:
            cols[f"log_return_{w}"] = lr_df[f"log_return_{w}"]
        pc_df = compute_price_change(daily, window=w)
        if f"price_change_{w}" in pc_df.columns:
            cols[f"price_change_{w}"] = pc_df[f"price_change_{w}"]

    # Reversal / Momentum Acceleration / Price Momentum Strength
    rev_df = compute_reversal(daily, window=10)
    if "reversal_10" in rev_df.columns:
        cols["reversal_10"] = rev_df["reversal_10"]
    ma_df = compute_momentum_acceleration(daily)
    if "momentum_acceleration" in ma_df.columns:
        cols["momentum_acceleration"] = ma_df["momentum_acceleration"]
    pms_df = compute_price_momentum_strength(daily, window=20)
    if "price_momentum_strength" in pms_df.columns:
        cols["price_momentum_strength"] = pms_df["price_momentum_strength"]

    # Efficiency / KAMA / MA Multi-Align / Sortino
    er_df = compute_efficiency_ratio(daily, window=20)
    if "efficiency_ratio_20" in er_df.columns:
        cols["efficiency_ratio_20"] = er_df["efficiency_ratio_20"]
    kr_df = compute_kama_ratio(daily, window=20)
    if "kama_ratio_20" in kr_df.columns:
        cols["kama_ratio_20"] = kr_df["kama_ratio_20"]
    mma_df = compute_ma_multi_align(daily)
    if "ma_multi_align" in mma_df.columns:
        cols["ma_multi_align"] = mma_df["ma_multi_align"]
    for w in [20, 60, 120]:
        sr_df = compute_sortino_ratio(daily, window=w)
        if f"sortino_ratio_{w}" in sr_df.columns:
            cols[f"sortino_ratio_{w}"] = sr_df[f"sortino_ratio_{w}"]

    # Extended Volume / Turnover
    cols["vstd_6"] = daily.groupby("symbol")["volume"].transform(
        lambda x: x.rolling(6, min_periods=2).std()
    )
    roc10_df = compute_roc(daily, window=10)
    if "roc_10" in roc10_df.columns:
        cols["roc_10"] = roc10_df["roc_10"]
    for w in [6, 12, 24]:
        bias_df = compute_bias(daily, window=w)
        if f"bias_{w}" in bias_df.columns:
            cols[f"bias_{w}"] = bias_df[f"bias_{w}"]

    # Turnover-based averages
    for w, name in [
        (20, "average_turnover_20d"),
        (60, "average_turnover_60d"),
        (120, "average_turnover_120d"),
    ]:
        cols[name] = daily.groupby("symbol")["_tr"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=1).mean()
        )
    cols["turnover_volatility"] = daily.groupby("symbol")["_tr"].transform(
        lambda x: x.rolling(20, min_periods=2).std()
    )
    cols["average_share_turnover_annual"] = daily.groupby("symbol")["_tr"].transform(
        lambda x: x.rolling(252, min_periods=1).mean()
    )
    cols["share_turnover_monthly"] = daily.groupby("symbol")["_tr"].transform(
        lambda x: x.rolling(21, min_periods=1).mean()
    )

    # MAC ratio: MA/close
    for w in [5, 10, 20, 60, 120]:
        ma_val = daily.groupby("symbol")["close"].transform(
            lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
        )
        cols[f"MAC{w}"] = ma_val / daily["close"]

    # BBIC = BBI/close = (MA3+MA6+MA12+MA24)/4/close (commercial standard)
    ma3 = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(3, min_periods=3).mean()
    )
    ma6 = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(6, min_periods=6).mean()
    )
    ma12 = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(12, min_periods=12).mean()
    )
    ma24 = daily.groupby("symbol")["close"].transform(
        lambda x: x.rolling(24, min_periods=24).mean()
    )
    bbi = (ma3 + ma6 + ma12 + ma24) / 4
    cols["BBIC"] = bbi / daily["close"]

    # ATR raw
    atr14_raw = compute_atr(daily, window=14)
    if "atr_14" in atr14_raw.columns:
        cols["ATR14_raw"] = atr14_raw["atr_14"]
    atr6_raw = compute_atr(daily, window=6)
    if "atr_6" in atr6_raw.columns:
        cols["ATR6_raw"] = atr6_raw["atr_6"]

    # ATR (raw value, matching commercial data source)
    if "ATR14_raw" in cols:
        cols["ATR14"] = cols["ATR14_raw"]
    if "ATR6_raw" in cols:
        cols["ATR6"] = cols["ATR6_raw"]

    # ── Alias mapping ──
    _ALIAS_MAP = {
        "vol_5": "VOL5",
        "vol_10": "VOL10",
        "vol_20": "VOL20",
        "vol_60": "VOL60",
        "vol_120": "VOL120",
        "vol_240": "VOL240",
        "davol_5": "DAVOL5",
        "davol_10": "DAVOL10",
        "davol_20": "DAVOL20",
        "vroc_6": "VROC6",
        "vroc_12": "VROC12",
        "vstd_10": "VSTD10",
        "vstd_20": "VSTD20",
        "vema_5": "VEMA5",
        "vema_10": "VEMA10",
        "vema_12": "VEMA12",
        "vema_26": "VEMA26",
        "vosc": "VOSC",
        "tvma_6": "TVMA6",
        "tvma_20": "TVMA20",
        "tvstd_6": "TVSTD6",
        "tvstd_20": "TVSTD20",
        "trix_5": "TRIX5",
        "trix_10": "TRIX10",
        "mass": "MASS",
        "psy": "PSY",
        "vr": "VR",
        "price_1m": "Price1M",
        "price_3m": "Price3M",
        "price_1y": "Price1Y",
        "variance_20": "Variance20",
        "variance_60": "Variance60",
        "variance_120": "Variance120",
        "skewness_20": "Skewness20",
        "skewness_60": "Skewness60",
        "skewness_120": "Skewness120",
        "kurtosis_20": "Kurtosis20",
        "kurtosis_60": "Kurtosis60",
        "kurtosis_120": "Kurtosis120",
        "emac_5": "EMA5",
        "emac_10": "EMAC10",
        "emac_12": "EMAC12",
        "emac_20": "EMAC20",
        "emac_26": "EMAC26",
        "emac_60": "EMAC60",
        "emac_120": "EMAC120",
        "single_day_vpt": "single_day_VPT",
        "single_day_vpt_6": "single_day_VPT_6",
        "single_day_vpt_12": "single_day_VPT_12",
        "volume_1m": "Volume1M",
        "bias_5": "BIAS5",
        "bias_10": "BIAS10",
        "bias_20": "BIAS20",
        "bias_60": "BIAS60",
        "roc_6": "ROC6",
        "roc_12": "ROC12",
        "roc_20": "ROC20",
        "roc_60": "ROC60",
        "roc_120": "ROC120",
        "cci_10": "CCI10",
        "cci_15": "CCI15",
        "cci_20": "CCI20",
        "cci_88": "CCI88",
        "aroon_up_25": "aroon_up_25",
        "aroon_down_25": "aroon_down_25",
        "macdc": "MACDC",
        "roc_10": "ROC10",
        "bias_6": "BIAS6",
        "bias_12": "BIAS12",
        "bias_24": "BIAS24",
        "ar": "AR",
        "br": "BR",
        "arbr": "ARBR",
        "wvad": "WVAD",
        "mawvad": "MAWVAD",
        "vmacd": "VMACD",
        "vdea": "VDEA",
        "vdiff": "VDIFF",
        "cr_20": "CR20",
    }

    for our_name, comm_name in _ALIAS_MAP.items():
        if our_name in cols and comm_name not in cols:
            cols[comm_name] = cols[our_name]

    # boll_up / boll_down are already ratio-to-close from batch_compute.py (compute_boll).
    # Do NOT divide again by close (which would produce ~(ratio^2), totally wrong).
    # boll_up_ratio and boll_down_ratio are simply boll_up and boll_down.
    boll_up_val = cols.get("boll_up")
    boll_down_val = cols.get("boll_down")
    if boll_up_val is not None:
        cols["boll_up_ratio"] = boll_up_val
    if boll_down_val is not None:
        cols["boll_down_ratio"] = boll_down_val

    result = pd.DataFrame(cols)
    result["date"] = pd.to_datetime(result["date"]).dt.strftime("%Y-%m-%d")
    result = result[result["date"] == date].reset_index(drop=True)

    t2 = time.time()
    n_cols = len([c for c in cols if c not in ("date", "symbol")])
    print(
        f"  [Batch {batch_id}] Computed {n_cols} factors for {len(result)} symbols ({t2 - t1:.2f}s compute, {t2 - t0:.2f}s total)"
    )

    return result


def compute_batch_factors(batch_symbols, batch_id, all_files, date):
    """Compute ALL factors for a batch of symbols (stdout suppressed in worker)."""
    import contextlib
    import io

    with contextlib.redirect_stdout(io.StringIO()):
        return _compute_batch_factors_impl(batch_symbols, batch_id, all_files, date)


def run_compute_and_compare(
    date: str,
    lookback_start: str = "2025-06-01",
    symbols_per_batch: int = 400,
    n_workers: int = 6,
    project_root: str = "",
    save: bool = True,
    compare: bool = True,
) -> dict:
    """Run factor computation and compare with commercial data for a single date.

    Returns dict with keys: result_df, comparison_df, metrics
    """
    if not project_root:
        project_root = Path(__file__).resolve().parents[2]
    else:
        project_root = Path(project_root)
    all_files = get_parquet_files(lookback_start, date)

    print(f"\n=== Computing factors for {date} ===")
    print(f"Lookback: {lookback_start} → {date}")
    print(f"Parquet files: {len(all_files)}")

    all_symbols = get_all_symbols(all_files, date)
    print(f"Symbols: {len(all_symbols)}")

    batches = [
        all_symbols[i : i + symbols_per_batch]
        for i in range(0, len(all_symbols), symbols_per_batch)
    ]
    n_batches = len(batches)
    print(f"Batches: {n_batches} × ~{symbols_per_batch} symbols, {n_workers} workers")

    t_start = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        future_to_batch = {
            executor.submit(compute_batch_factors, batch, i, all_files, date): i
            for i, batch in enumerate(batches)
        }
        batch_results = {}
        for future in concurrent.futures.as_completed(future_to_batch):
            batch_id = future_to_batch[future]
            try:
                batch_results[batch_id] = future.result()
            except Exception as e:
                print(f"  [Batch {batch_id}] FAILED: {e}")
                import traceback

                traceback.print_exc()

    all_dfs = [
        batch_results[i]
        for i in sorted(batch_results.keys())
        if i in batch_results and not batch_results[i].empty
    ]
    if not all_dfs:
        print("ERROR: No batch results!")
        return {
            "result_df": pd.DataFrame(),
            "comparison_df": pd.DataFrame(),
            "metrics": {},
        }

    full_result = pd.concat(all_dfs, ignore_index=True)

    # Post-merge cross-sectional ranks
    if "_ret_20" in full_result.columns:
        full_result["Rank1M"] = 1 - full_result["_ret_20"].rank(pct=True)

    if save:
        output_dir = project_root / "data_cache" / "temp" / "commercial_compare" / date[:4]
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"factors_{date.replace('-', '')}.parquet"
        full_result.to_parquet(output_path, index=False)
        print(
            f"Saved {len(full_result)} rows × {len(full_result.columns)} cols → {output_path}"
        )

    comparison_df = pd.DataFrame()
    if compare:
        commercial_csv = (
            project_root
            / "data_cache"
            / "ml_data"
            / "factors"
            / date[:4]
            / f"factors_{date.replace('-', '')}.csv"
        )
        if commercial_csv.exists():
            comparison_df = compare_with_commercial(full_result, str(commercial_csv))

    elapsed = time.time() - t_start
    print(f"Total: {elapsed:.1f}s ({elapsed / 60:.1f} min)")

    metrics = {
        "date": date,
        "symbols": len(all_symbols),
        "batches": n_batches,
        "elapsed_s": round(elapsed, 1),
        "result_rows": len(full_result),
        "result_cols": len(full_result.columns),
    }
    return {
        "result_df": full_result,
        "comparison_df": comparison_df,
        "metrics": metrics,
    }


def compare_with_commercial(our_df: pd.DataFrame, commercial_csv: str) -> pd.DataFrame:
    """Compare self-calculated factors with commercial platform data."""
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)

    comm = pd.read_csv(commercial_csv)
    comm["symbol"] = (
        comm["instrument"].str.replace(".XSHE", ".SZ").str.replace(".XSHG", ".SH")
    )

    # ── Clean BigQuant commercial data ──
    bad_mask = pd.Series(False, index=comm.index)
    for c in comm.columns:
        if c in ("symbol", "instrument", "trade_date", "date"):
            continue
        comm[c] = pd.to_numeric(comm[c], errors="coerce")
    if "operating_cost_ttm" in comm.columns and "operating_revenue_ttm" in comm.columns:
        bad_mask |= (
            (comm["operating_cost_ttm"] == 0)
            & comm["operating_revenue_ttm"].notna()
            & (comm["operating_revenue_ttm"] > 0)
        )
    if "net_profit_ttm" in comm.columns and "operating_revenue_ttm" in comm.columns:
        bad_mask |= (
            comm["net_profit_ttm"].notna()
            & comm["operating_revenue_ttm"].notna()
            & (comm["net_profit_ttm"] > comm["operating_revenue_ttm"] * 2)
        )
    for gr_col in [c for c in comm.columns if "growth_rate" in c.lower()]:
        bad_mask |= pd.to_numeric(comm[gr_col], errors="coerce").abs() > 100
    if "gross_profit_ttm" in comm.columns and "operating_revenue_ttm" in comm.columns:
        bad_mask |= (
            (comm["gross_profit_ttm"] == 0)
            & comm["operating_revenue_ttm"].notna()
            & (comm["operating_revenue_ttm"] > 0)
        )

    n_bad = bad_mask.sum()
    if n_bad > 0:
        comm = comm[~bad_mask]

    our = (
        our_df.drop_duplicates(subset=["symbol"], keep="first")
        .set_index("symbol")
        .sort_index()
    )
    comm = (
        comm.drop_duplicates(subset=["symbol"], keep="first")
        .set_index("symbol")
        .sort_index()
    )
    common = our.index.intersection(comm.index)
    our = our.loc[common]
    comm = comm.loc[common]

    common_cols = sorted(
        set(our.columns)
        & set(comm.columns) - {"date", "symbol", "instrument", "trade_date"}
    )

    results = []
    for col in common_cols:
        o = pd.to_numeric(our[col], errors="coerce")
        c = pd.to_numeric(comm[col], errors="coerce")
        mask = o.notna() & c.notna()
        n = mask.sum()
        if n < 5:
            results.append(
                {
                    "factor": col,
                    "n": n,
                    "corr": None,
                    "spearman": None,
                    "mean_diff": None,
                    "status": "N/A",
                }
            )
            continue
        corr = o[mask].corr(c[mask])
        spearman = o[mask].rank().corr(c[mask].rank())
        mean_diff = (o[mask] - c[mask]).abs().mean()
        status = "OK" if corr > 0.99 else "DIFF" if corr > 0.9 else "BAD"
        results.append(
            {
                "factor": col,
                "n": n,
                "corr": round(corr, 6),
                "spearman": round(spearman, 6),
                "mean_diff": round(mean_diff, 6),
                "status": status,
            }
        )

    results_df = pd.DataFrame(results).sort_values(
        "corr", ascending=False, na_position="last"
    )

    oks = (results_df["status"] == "OK").sum()
    diffs = (results_df["status"] == "DIFF").sum()
    bads = (results_df["status"] == "BAD").sum()
    nas = (results_df["status"] == "N/A").sum()

    print(f"\n{'=' * 90}")
    print(f"Comparison: {len(common)} symbols, {len(common_cols)} factors")
    print(f"{'=' * 90}")
    for _, r in results_df.iterrows():
        emoji = (
            "✅"
            if r["status"] == "OK"
            else "⚠️"
            if r["status"] == "DIFF"
            else "❌"
            if r["status"] == "BAD"
            else "❓"
        )
        corr_str = f"{r['corr']:>10.6f}" if r["corr"] is not None else "      N/A"
        diff_str = (
            f"{r['mean_diff']:>12.6f}" if r["mean_diff"] is not None else "         N/A"
        )
        print(
            f"  {emoji} {r['factor']:35s} n={r['n']:>5d}  corr={corr_str}  mean_diff={diff_str}"
        )
    print(f"\nSummary: OK={oks}, DIFF={diffs}, BAD={bads}, N/A={nas}")
    return results_df
