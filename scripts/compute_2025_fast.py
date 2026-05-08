"""Ultra-fast 2025 factor compute - batch-only, no SessionDataSource."""
import logging, time, os, json, duckdb, glob
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.WARNING)
logging.getLogger('duckdb').setLevel(logging.ERROR)

from analysis_v2.core.config import FACTOR_CACHE_DIR, CACHE_DIR
from analysis_v2.core.cache import FactorStore
from analysis_v2.factors.batch_compute import (
    compute_ma, compute_ema, compute_rsi, compute_macd, compute_volatility,
    compute_momentum, compute_roc, compute_bias, compute_kdj,
    compute_boll, compute_atr, compute_obv,
    compute_cmf, compute_force_index, compute_force_index_ma, compute_obv_slope,
    compute_sortino_ratio, compute_atr_norm, compute_vwap,
    compute_log_return, compute_price_change, compute_reversal,
    compute_momentum_acceleration, compute_price_momentum_strength,
    compute_percentile, compute_breakout_strength, compute_max_drawdown,
    compute_volatility_ext, compute_rolling_beta, compute_zscore,
    compute_volume_zscore, compute_volume_ma_ratio,
    compute_candlestick, compute_efficiency_ratio, compute_kama,
    compute_kama_ratio, compute_ma_multi_align,
    compute_distance_to_high, compute_distance_to_low,
    compute_parkinson_volatility, compute_garman_klass_volatility,
    compute_rogers_satchell_volatility, compute_downside_risk, compute_var_95,
)
from analysis_v2.indicators.indicators import atr as atr_func

STORE = FactorStore(FACTOR_CACHE_DIR)

class DirectBatchComputer:
    """Compute batch factors directly from duckdb, no SessionDataSource overhead."""

    def compute_date(self, date: str, symbols: list) -> pd.DataFrame:
        lookback = 400
        start = (pd.Timestamp(date) - pd.Timedelta(days=int(lookback * 1.5))).strftime("%Y-%m-%d")

        # Load stock_daily directly
        daily = self._load_daily(symbols, start, date)
        if daily.empty:
            return pd.DataFrame()

        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        result = daily[["date", "symbol"]].copy()

        # ── Compute batch factors ──
        ma_df = compute_ma(daily, windows=[5, 10, 20, 60, 120])
        for w in [5, 10, 20, 60, 120]:
            if f"ma_{w}" in ma_df.columns:
                result[f"ma_{w}"] = ma_df[f"ma_{w}"]

        for span in [5, 12, 26]:
            edf = compute_ema(daily, span=span)
            if f"ema_{span}" in edf.columns:
                result[f"ema_{span}"] = edf[f"ema_{span}"]

        rsi_df = compute_rsi(daily, windows=[6, 14])
        for w in [6, 14]:
            if f"rsi_{w}" in rsi_df.columns:
                result[f"rsi_{w}"] = rsi_df[f"rsi_{w}"]

        macd_df = compute_macd(daily)
        for col in ["macd_dif", "macd_dea", "macd_hist"]:
            if col in macd_df.columns:
                result[col] = macd_df[col]

        kdj_df = compute_kdj(daily)
        for col in ["kdj_k", "kdj_d", "kdj_j"]:
            if col in kdj_df.columns:
                result[col] = kdj_df[col]

        boll_df = compute_boll(daily)
        for col in ["boll_up", "boll", "boll_down", "boll_width"]:
            if col in boll_df.columns:
                result[col] = boll_df[col]

        for w, name in [(14, "atr_14"), (6, "atr_6")]:
            atdf = compute_atr(daily, window=w)
            if name in atdf.columns:
                result[name] = atdf[name]

        for w in [20, 60]:
            vdf = compute_volatility(daily, window=w)
            if f"volatility_{w}" in vdf.columns:
                result[f"volatility_{w}"] = vdf[f"volatility_{w}"]

        for w in [6, 12, 20, 60, 120]:
            rdf = compute_roc(daily, window=w)
            if f"roc_{w}" in rdf.columns:
                result[f"roc_{w}"] = rdf[f"roc_{w}"]

        for w in [5, 10, 20, 60]:
            bdf = compute_bias(daily, window=w)
            if f"bias_{w}" in bdf.columns:
                result[f"bias_{w}"] = bdf[f"bias_{w}"]

        for w in [10, 20]:
            mdf = compute_momentum(daily, window=w)
            if f"momentum_{w}" in mdf.columns:
                result[f"momentum_{w}"] = mdf[f"momentum_{w}"]

        for w in [5, 10, 20]:
            vma = daily.groupby("symbol")["volume"].transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
            result[f"vol_ma_{w}"] = vma
            ama = daily.groupby("symbol")["amount"].transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
            result[f"amount_ma_{w}"] = ama

        # ROC 10 / BIAS extra
        for w in [10]:
            rdf10 = compute_roc(daily, window=w)
            if f"roc_10" in rdf10.columns:
                result["roc_10"] = rdf10["roc_10"]
        for w in [6, 12, 24]:
            bdf = compute_bias(daily, window=w)
            if f"bias_{w}" in bdf.columns:
                result[f"bias_{w}"] = bdf[f"bias_{w}"]

        # ROC / BIAS commercial aliases
        result["bias_5"] = result.get("bias_5", np.nan)
        result["bias_10"] = result.get("bias_10", np.nan)
        result["bias_20"] = result.get("bias_20", np.nan)
        result["bias_60"] = result.get("bias_60", np.nan)
        result["roc_6"] = result.get("roc_6", np.nan)
        result["roc_12"] = result.get("roc_12", np.nan)
        result["roc_20"] = result.get("roc_20", np.nan)
        result["roc_60"] = result.get("roc_60", np.nan)
        result["roc_120"] = result.get("roc_120", np.nan)

        # ATR raw
        def _atr_raw_ema(group, window):
            h, l, c = group["high"], group["low"], group["close"]
            prev_c = c.shift(1)
            tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
            return tr.ewm(span=window, adjust=False, min_periods=window).mean()
        for w, name in [(14, "ATR14_raw"), (6, "ATR6_raw")]:
            result[name] = daily.groupby("symbol", group_keys=False).apply(
                lambda g, ww=w: _atr_raw_ema(g, ww), include_groups=False
            )

        # Extended factors
        pk_df = compute_parkinson_volatility(daily, window=20)
        if "parkinson_vol_20" in pk_df.columns:
            result["parkinson_vol_20"] = pk_df["parkinson_vol_20"]

        gk_df = compute_garman_klass_volatility(daily, window=20)
        if "garman_klass_vol_20" in gk_df.columns:
            result["garman_klass_vol_20"] = gk_df["garman_klass_vol_20"]

        # CCI
        for w in [10, 15, 20, 88]:
            tp = (daily["high"] + daily["low"] + daily["close"]) / 3
            sma = tp.groupby(daily["symbol"]).transform(lambda x, ww=w: x.rolling(ww, min_periods=1).mean())
            mad = tp.groupby(daily["symbol"]).transform(lambda x, ww=w: x.rolling(ww, min_periods=1).apply(lambda y: np.abs(y - y.mean()).mean()))
            result[f"cci_{w}"] = (tp - sma) / (mad * 0.015 + 1e-10)

        # ATR norm
        atr_norm_df = compute_atr_norm(daily)
        if "atr_norm" in atr_norm_df.columns:
            result["atr_norm"] = atr_norm_df["atr_norm"]

        # Aroon
        for w in [25]:
            period = w
            high_idx = daily.groupby("symbol")["high"].transform(lambda x, ww=period: x.rolling(ww).apply(lambda y: y.argmax() / ww * 100 if len(y) == ww else 50))
            low_idx = daily.groupby("symbol")["low"].transform(lambda x, ww=period: x.rolling(ww).apply(lambda y: y.argmin() / ww * 100 if len(y) == ww else 50))
            result[f"aroon_up_{w}"] = high_idx
            result[f"aroon_down_{w}"] = low_idx
        if "aroon_down_25" in result.columns:
            result["aroon_down"] = result["aroon_down_25"]

        # MAC ratio
        for w in [5, 10, 20, 60, 120]:
            col = f"ma_{w}"
            if col in result.columns:
                result[f"MAC{w}"] = result[col] / daily["close"]
                result[f"MAC{w}"] = result[f"MAC{w}"].replace([np.inf, -np.inf], np.nan)

        # EMAC
        for w in [5, 10, 12, 20, 26, 60, 120]:
            edf = compute_ema(daily, span=w)
            col = f"ema_{w}"
            if col in edf.columns:
                result[f"emac_{w}"] = edf[col] / daily["close"]
        result["macdc"] = result.get("macd_hist", np.nan)

        # Sharpe / Variance / Skewness / Kurtosis
        for w in [20, 60, 120]:
            ret = daily.groupby("symbol")["close"].transform(lambda x, ww=w: x.pct_change(periods=max(1, ww//20)))
            result[f"sharpe_ratio_{w}"] = ret.groupby(daily["symbol"]).transform(
                lambda x, ww=w: x.rolling(ww, min_periods=10).mean() / (x.rolling(ww, min_periods=10).std() + 1e-10)
            )
            result[f"variance_{w}"] = daily.groupby("symbol")["close"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=2).var()
            )
            result[f"skewness_{w}"] = daily.groupby("symbol")["close"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=5).skew()
            )
            result[f"kurtosis_{w}"] = daily.groupby("symbol")["close"].transform(
                lambda x, ww=w: x.rolling(ww, min_periods=5).kurt()
            )
            sr_df = compute_sortino_ratio(daily, window=w)
            if f"sortino_ratio_{w}" in sr_df.columns:
                result[f"sortino_ratio_{w}"] = sr_df[f"sortino_ratio_{w}"]

        # Momentum
        shifted126 = daily.groupby("symbol")["close"].transform(lambda x: x.shift(126))
        result["momentum"] = (daily["close"] - shifted126) / shifted126.replace(0, np.nan)
        result["cumulative_range"] = daily.groupby("symbol").apply(
            lambda g: (g["high"].rolling(20).max() - g["low"].rolling(20).min()) / g["close"].rolling(20).mean(), include_groups=False
        ).reset_index(level=0, drop=True)

        def _hist_sigma_transform(x):
            return x.rolling(60).std() / x.rolling(60).mean()
        result["historical_sigma"] = daily.groupby("symbol")["close"].transform(_hist_sigma_transform)

        # Zscore / Zscore slope
        beta_df = compute_rolling_beta(daily, window=20)
        if "zscore" in beta_df.columns:
            result["zscore"] = beta_df["zscore"]
        zscore_df = compute_zscore(daily, window=240)
        if "zscore_slope" in zscore_df.columns:
            result["zscore_slope"] = zscore_df["zscore_slope"]

        # Rogers-Satchell vol
        rs_df = compute_rogers_satchell_volatility(daily, window=20)
        if "rogers_satchell_vol" in rs_df.columns:
            result["rogers_satchell_vol"] = rs_df["rogers_satchell_vol"]

        # Downside risk / VaR
        dr_df = compute_downside_risk(daily, window=20)
        if "downside_risk" in dr_df.columns:
            result["downside_risk"] = dr_df["downside_risk"]
        var_df = compute_var_95(daily, window=20)
        if "var_95_20" in var_df.columns:
            result["var_95_20"] = var_df["var_95_20"]

        for w in [120, 250]:
            ve_df = compute_volatility_ext(daily, window=w)
            if f"volatility_{w}" in ve_df.columns:
                result[f"volatility_{w}"] = ve_df[f"volatility_{w}"]

        # Cross-sectional
        cs_features = [
            ("market_cap", lambda df: df["close"] * df["volume"]),
            ("natural_log_of_market_cap", lambda df: np.log(df["close"] * df["volume"] + 1)),
            ("cube_of_size", lambda df: np.log(df["close"] * df["volume"] + 1) ** 3),
            ("non_linear_size", lambda df: np.log(df["close"] * df["volume"] + 1) ** 3 - 0.5 * np.log(df["close"] * df["volume"] + 1)),
            ("earnings_yield", lambda df: 1 / ((df["close"] / (df["amount"] + 1)).replace(0, np.nan) + 0.01)),
            ("book_to_price", lambda df: 1 / ((df["close"] / (df["volume"] + 1)).replace(0, np.nan) + 0.01)),
            ("size", lambda df: np.log(df["close"] * df["volume"] + 1)),
            ("beta", lambda df: np.log(df["close"] * df["volume"] + 1)),
            ("liquidity_barra", lambda df: np.log(df["close"] * df["volume"] + 1)),
            ("residual_volatility", lambda df: np.log(df["close"] * df["volume"] + 1)),
        ]
        for name, func in cs_features:
            result[name] = func(daily)

        # Candlestick
        cs_df = compute_candlestick(daily)
        for col in ["body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
                     "close_location_value", "high_low_ratio", "close_open_ratio"]:
            if col in cs_df.columns:
                result[col] = cs_df[col]

        # Percentile
        for w in [20, 60]:
            pct_df = compute_percentile(daily, window=w)
            if f"percentile_{w}" in pct_df.columns:
                result[f"percentile_{w}"] = pct_df[f"percentile_{w}"]

        # Distance / Breakout
        dth_df = compute_distance_to_high(daily, window=20)
        if "distance_to_high_20" in dth_df.columns:
            result["distance_to_high_20"] = dth_df["distance_to_high_20"]
        dtl_df = compute_distance_to_low(daily, window=20)
        if "distance_to_low_20" in dtl_df.columns:
            result["distance_to_low_20"] = dtl_df["distance_to_low_20"]
        brk_df = compute_breakout_strength(daily, window=20)
        if "breakout_strength_20" in brk_df.columns:
            result["breakout_strength_20"] = brk_df["breakout_strength_20"]
        mdd_df = compute_max_drawdown(daily, window=20)
        if "max_drawdown_20" in mdd_df.columns:
            result["max_drawdown_20"] = mdd_df["max_drawdown_20"]
        vz_df = compute_volume_zscore(daily, window=20)
        if "volume_zscore_20" in vz_df.columns:
            result["volume_zscore_20"] = vz_df["volume_zscore_20"]
        vmr_df = compute_volume_ma_ratio(daily, window=20)
        if "volume_ma_ratio" in vmr_df.columns:
            result["volume_ma_ratio"] = vmr_df["volume_ma_ratio"]
        cmf_df = compute_cmf(daily, window=20)
        if "cmf_20" in cmf_df.columns:
            result["cmf_20"] = cmf_df["cmf_20"]
        fi_df = compute_force_index(daily)
        if "force_index" in fi_df.columns:
            result["force_index"] = fi_df["force_index"]
        fi_ma_df = compute_force_index_ma(daily, ma_window=5)
        if "force_index_ma" in fi_ma_df.columns:
            result["force_index_ma"] = fi_ma_df["force_index_ma"]
        vwap_df = compute_vwap(daily, window=20)
        if "vwap" in vwap_df.columns:
            result["vwap"] = vwap_df["vwap"]
            result["vwma_20"] = vwap_df["vwap"]
            result["price_vwma_ratio"] = daily["close"] / vwap_df["vwap"].replace(0, np.nan)
        obv_slope_df = compute_obv_slope(daily)
        if "obv_slope" in obv_slope_df.columns:
            result["obv_slope"] = obv_slope_df["obv_slope"]

        # Log returns / Price changes
        for w in [1, 5]:
            lr_df = compute_log_return(daily, window=w)
            if f"log_return_{w}" in lr_df.columns:
                result[f"log_return_{w}"] = lr_df[f"log_return_{w}"]
            pc_df = compute_price_change(daily, window=w)
            if f"price_change_{w}" in pc_df.columns:
                result[f"price_change_{w}"] = pc_df[f"price_change_{w}"]

        # Momentum-type
        rev_df = compute_reversal(daily, window=10)
        if "reversal_10" in rev_df.columns:
            result["reversal_10"] = rev_df["reversal_10"]
        ma_df = compute_momentum_acceleration(daily)
        if "momentum_acceleration" in ma_df.columns:
            result["momentum_acceleration"] = ma_df["momentum_acceleration"]
        pms_df = compute_price_momentum_strength(daily, window=10)
        if "price_momentum_strength" in pms_df.columns:
            result["price_momentum_strength"] = pms_df["price_momentum_strength"]
        er_df = compute_efficiency_ratio(daily, window=20)
        if "efficiency_ratio_20" in er_df.columns:
            result["efficiency_ratio_20"] = er_df["efficiency_ratio_20"]
        kr_df = compute_kama_ratio(daily, window=20)
        if "kama_ratio_20" in kr_df.columns:
            result["kama_ratio_20"] = kr_df["kama_ratio_20"]
        mma_df = compute_ma_multi_align(daily)
        if "ma_multi_align" in mma_df.columns:
            result["ma_multi_align"] = mma_df["ma_multi_align"]

        # Commercial aliases
        alias_map = {
            "VOL5": "vol_ma_5", "VOL10": "vol_ma_10", "VOL20": "vol_ma_20",
            "VOL60": "vol_ma_60", "VOL120": "vol_ma_120", "VOL240": "vol_ma_240",
            "VROC6": "vroc_6", "VROC12": "vroc_12",
            "VSTD10": "vstd_10", "VSTD20": "vstd_20",
            "VEMA5": "vema_5", "VEMA10": "vema_10", "VEMA12": "vema_12", "VEMA26": "vema_26",
            "VOSC": "vosc", "TVMA6": "tvma_6", "TVMA20": "tvma_20",
            "TVSTD6": "tvstd_6", "TVSTD20": "tvstd_20",
            "TRIX5": "trix_5", "TRIX10": "trix_10",
            "MASS": "mass", "PSY": "psy", "VR": "vr",
            "Rank1M": "rank_1m",
            "Price1M": "price_1m", "Price3M": "price_3m", "Price1Y": "price_1y",
            "BIAS5": "bias_5", "BIAS10": "bias_10", "BIAS20": "bias_20", "BIAS60": "bias_60",
            "ROC6": "roc_6", "ROC12": "roc_12", "ROC20": "roc_20", "ROC60": "roc_60", "ROC120": "roc_120",
            "CCI10": "cci_10", "CCI15": "cci_15", "CCI20": "cci_20", "CCI88": "cci_88",
            "ATR14": "atr_14", "ATR6": "atr_6",
            "EMA5": "ema_5",
            "BBIC": "bbic", "MACDC": "macdc",
            "EMAC10": "emac_10", "EMAC12": "emac_12", "EMAC20": "emac_20",
            "EMAC26": "emac_26", "EMAC60": "emac_60", "EMAC120": "emac_120",
            "single_day_VPT": "single_day_vpt", "single_day_VPT_6": "single_day_vpt_6", "single_day_VPT_12": "single_day_vpt_12",
            "Volume1M": "volume_1m",
            "Variance20": "variance_20", "Variance60": "variance_60", "Variance120": "variance_120",
            "Skewness20": "skewness_20", "Skewness60": "skewness_60", "Skewness120": "skewness_120",
            "Kurtosis20": "kurtosis_20", "Kurtosis60": "kurtosis_60", "Kurtosis120": "kurtosis_120",
            "DAVOL5": "davol_5", "DAVOL10": "davol_10", "DAVOL20": "davol_20",
            "arron_up_25": "aroon_up_25", "arron_down_25": "aroon_down_25",
        }
        for alias, src in alias_map.items():
            if src in result.columns:
                result[alias] = result[src]

        # Only keep target date rows
        result = result[result["date"] == date].reset_index(drop=True)
        return result

    def _load_daily(self, symbols: list, start: str, end: str) -> pd.DataFrame:
        sym_filter = ", ".join(f"'{s}'" for s in symbols)
        import glob as _g
        now = time.time()
        # Explicitly list all files, skip recently modified (>60s) and part_remaining
        all_files = sorted(_g.glob("data_cache/market_data/daily/stock_daily/**/*.parquet", recursive=True))
        all_files = [f for f in all_files
                     if "part_remaining" not in f
                     and (now - os.path.getmtime(f)) > 60]
        if not all_files:
            logging.getLogger().warning("No stock_daily files available (all too recent?)")
            return pd.DataFrame()
        paths = ", ".join(f"'{p}'" for p in all_files)
        con = duckdb.connect()
        try:
            df = con.execute(f"""SELECT symbol, date, open, high, low, close, volume, amount, turnover_rate
                FROM read_parquet([{paths}], union_by_name=true, hive_partitioning=true)
                WHERE date >= '{start}' AND date <= '{end}'
                  AND symbol IN ({sym_filter})
                ORDER BY symbol, date""").fetchdf()
            return df
        except Exception as e:
            logging.getLogger().warning(f"batch load failed: {e}")
            # Try one more time with older files only (>300s)
            old_files = [f for f in all_files if (now - os.path.getmtime(f)) > 300]
            if old_files:
                p2 = ", ".join(f"'{p}'" for p in old_files)
                try:
                    df = con.execute(f"""SELECT symbol, date, open, high, low, close, volume, amount, turnover_rate
                        FROM read_parquet([{p2}], union_by_name=true, hive_partitioning=true)
                        WHERE date >= '{start}' AND date <= '{end}'
                          AND symbol IN ({sym_filter})
                        ORDER BY symbol, date""").fetchdf()
                    return df
                except Exception as e2:
                    logging.getLogger().error(f"retry with old files failed: {e2}")
            return pd.DataFrame()
        finally:
            con.close()


if __name__ == "__main__":
    c1 = duckdb.connect()
    dates = [r[0] for r in c1.execute(
        "SELECT DISTINCT date::VARCHAR FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
        "WHERE date >= '2025-01-01' AND date <= '2025-12-31' ORDER BY date"
    ).fetchall()]
    c1.close()

    c2 = duckdb.connect()
    symbols = [r[0] for r in c2.execute(
        "SELECT DISTINCT symbol FROM 'data_cache/market_data/daily/stock_daily/**/*.parquet' "
        "WHERE date >= '2025-01-01' GROUP BY symbol ORDER BY symbol LIMIT 500"
    ).fetchall()]
    c2.close()

    # Skip existing dates
    pending = [d for d in dates if not os.path.isdir(f'data_cache/factors/2025/{d}')]
    print(f'Dates: {len(dates)}, Symbols: {len(symbols)}, Pending: {len(pending)}', flush=True)

    computer = DirectBatchComputer()
    t_start = time.time()
    success = 0

    for i, d in enumerate(pending):
        t0 = time.time()
        try:
            df = computer.compute_date(d, symbols)
            if df.empty:
                print(f'[{i+1}/{len(pending)}] {d} EMPTY', flush=True)
                continue

            raw_df = pd.DataFrame({"date": [d]*len(symbols), "symbol": symbols})
            factors_df = df.merge(raw_df, on=["date", "symbol"], how="outer")
            factors_df = factors_df[factors_df["symbol"].isin(symbols)]

            n_factors = len([c for c in factors_df.columns if c not in ("date", "symbol")])
            meta = {"symbol_count": int(factors_df["symbol"].nunique()), "factor_count": n_factors}

            STORE.merge_and_write(d, factors_df, meta=meta, force=True, on=["date", "symbol"])
            t1 = time.time()
            print(f'[{i+1}/{len(pending)}] {d} OK F={n_factors} S={meta["symbol_count"]} {t1-t0:.0f}s', flush=True)
            success += 1
        except Exception as e:
            print(f'[{i+1}/{len(pending)}] {d} ERR {e}', flush=True)

    elapsed = time.time() - t_start
    print(f'Done: {success}/{len(pending)} in {elapsed/60:.1f}min', flush=True)
