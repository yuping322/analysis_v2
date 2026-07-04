from __future__ import annotations
from analysis_v2.core.store.normalize import normalize_for_storage
"""商业数据对比 & 多日期因子批算流水线

模块职责：
1. 从 DuckDB parquet 加载全市场日线数据
2. 分批并发计算因子
3. 与商业 CSV 对比报告
4. 跨日期回测验证
"""


import concurrent.futures
import glob
import os
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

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

    import warnings
    warnings.warn(
        "commercial_compare.py uses deprecated batch_compute functions. Migrate to FactorCache + FactorEval instead.",
        DeprecationWarning, stacklevel=2,
    )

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
    syms = conn.execute(
        "SELECT DISTINCT symbol FROM read_parquet(?) WHERE date = ?::DATE ORDER BY symbol",
        [all_files, date],
    ).fetchall()
    conn.close()
    return [s[0] for s in syms]


def _compute_batch_factors_impl(batch_symbols, batch_id, all_files, date):
    """Internal implementation of factor computation for one batch."""
    if not all_files:
        return pd.DataFrame()
    t0 = time.time()

    conn = duckdb.connect()
    placeholders = ", ".join("?" for _ in batch_symbols)
    # ruff: noqa: S608 — placeholders are only ? characters, no injection risk
    daily = conn.execute(
        f"SELECT * FROM read_parquet(?) WHERE symbol IN ({placeholders}) ORDER BY symbol, date",
        [all_files, *batch_symbols],
    ).fetchdf()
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
    atrn_df = compute_atr_norm(daily, window=14)
    if "atr_norm_14" in atrn_df.columns:
        cols["atr_norm_14"] = atrn_df["atr_norm_14"]

    # VROC
    for w in [6, 12]:
        vroc_col = f"vroc_{w}"
        v = daily["volume"]
        vroc = (v - v.shift(w)) / v.shift(w).replace(0, np.nan) * 100
        cols[vroc_col] = vroc

    # VSTD
    for w in [10, 20]:
        vstd_col = f"vstd_{w}"
        cols[vstd_col] = daily["volume"].rolling(w).std()

    # VWR / VOSC / VEMAV
    for w in [6, 12]:
        vema = daily["volume"].ewm(span=w, adjust=False).mean()
        cols[f"vema_{w}"] = vema
        vwr = (daily["volume"] / daily["volume"].rolling(w).mean() - 1) * 100
        cols[f"vwr_{w}"] = vwr
        if w == 12:
            short_ema = daily["volume"].ewm(span=6, adjust=False).mean()
            long_ema = daily["volume"].ewm(span=w, adjust=False).mean()
            cols["vosc"] = (short_ema - long_ema) / long_ema * 100
            cols["vema_diff"] = short_ema - long_ema

    # VMACD
    vema12 = daily["volume"].ewm(span=12, adjust=False).mean()
    vema26 = daily["volume"].ewm(span=26, adjust=False).mean()
    cols["vmacd_dif"] = vema12 - vema26
    cols["vmacd_dea"] = cols["vmacd_dif"].ewm(span=9, adjust=False).mean()
    cols["vmacd_hist"] = 2 * (cols["vmacd_dif"] - cols["vmacd_dea"])

    # CCI
    cci_df = compute_cci(daily, windows=[10, 15, 20, 88])
    for w in [10, 15, 20, 88]:
        if f"cci_{w}" in cci_df.columns:
            cols[f"cci_{w}"] = cci_df[f"cci_{w}"]

    # Momentum
    for w in [3, 5, 10, 20, 60]:
        cols[f"mom_{w}"] = compute_momentum(daily, window=w)
    for w in [6, 12]:
        cols[f"roc_{w}"] = compute_roc(daily, window=w)

    # Volatility
    for w in [5, 10, 20, 60]:
        cols[f"volatility_{w}"] = compute_volatility(daily, window=w)

    # Force Index
    fi_df = compute_force_index(daily, window=13)
    if "force_index_13" in fi_df.columns:
        cols["force_index_13"] = fi_df["force_index_13"]
    fi_ma_df = compute_force_index_ma(daily, window=13, ma_window=5)
    if "force_index_ma_13_5" in fi_ma_df.columns:
        cols["force_index_ma_13_5"] = fi_ma_df["force_index_ma_13_5"]

    # Volume MA ratio
    vmr_df = compute_volume_ma_ratio(daily, window=5)
    if "volume_ma_ratio_5" in vmr_df.columns:
        cols["volume_ma_ratio_5"] = vmr_df["volume_ma_ratio_5"]

    # Reversal
    rev_df = compute_reversal(daily, windows=[5, 10, 20])
    for w in [5, 10, 20]:
        if f"reversal_{w}" in rev_df.columns:
            cols[f"reversal_{w}"] = rev_df[f"reversal_{w}"]

    # Volume Z-score
    vz_df = compute_volume_zscore(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"volume_zscore_{w}" in vz_df.columns:
            cols[f"volume_zscore_{w}"] = vz_df[f"volume_zscore_{w}"]

    # Z-score
    zs_df = compute_zscore(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"zscore_{w}" in zs_df.columns:
            cols[f"zscore_{w}"] = zs_df[f"zscore_{w}"]

    # Percentile
    pt_df = compute_percentile(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"percentile_{w}" in pt_df.columns:
            cols[f"percentile_{w}"] = pt_df[f"percentile_{w}"]

    # MA multi-align
    ma_align_df = compute_ma_multi_align(daily, windows=[5, 10, 20])
    if "ma_multi_align" in ma_align_df.columns:
        cols["ma_multi_align"] = ma_align_df["ma_multi_align"]

    # CMF
    cmf_df = compute_cmf(daily, window=20)
    if "cmf_20" in cmf_df.columns:
        cols["cmf_20"] = cmf_df["cmf_20"]

    # OBV slope
    obv_df = compute_obv_slope(daily, window=14)
    if "obv_slope_14" in obv_df.columns:
        cols["obv_slope_14"] = obv_df["obv_slope_14"]

    # KAMA ratio
    kama_df = compute_kama_ratio(daily, window=10)
    if "kama_ratio_10" in kama_df.columns:
        cols["kama_ratio_10"] = kama_df["kama_ratio_10"]

    # Candlestick
    cs_df = compute_candlestick(daily)
    for cs_col in ["candlestick_doji", "candlestick_hammer", "candlestick_engulfing"]:
        if cs_col in cs_df.columns:
            cols[cs_col] = cs_df[cs_col]

    # Efficiency ratio
    er_df = compute_efficiency_ratio(daily, windows=[5, 10])
    for w in [5, 10]:
        if f"efficiency_ratio_{w}" in er_df.columns:
            cols[f"efficiency_ratio_{w}"] = er_df[f"efficiency_ratio_{w}"]

    # Bias
    bias_df = compute_bias(daily, windows=[5, 10, 20, 60])
    for w in [5, 10, 20, 60]:
        if f"bias_{w}" in bias_df.columns:
            cols[f"bias_{w}"] = bias_df[f"bias_{w}"]

    # Breakout strength
    bs_df = compute_breakout_strength(daily, window=20)
    if "breakout_strength_20" in bs_df.columns:
        cols["breakout_strength_20"] = bs_df["breakout_strength_20"]

    # Distance to high/low
    d2h_df = compute_distance_to_high(daily, window=20)
    d2l_df = compute_distance_to_low(daily, window=20)
    if "distance_to_high_20" in d2h_df.columns:
        cols["distance_to_high_20"] = d2h_df["distance_to_high_20"]
    if "distance_to_low_20" in d2l_df.columns:
        cols["distance_to_low_20"] = d2l_df["distance_to_low_20"]

    # Price change
    pc_df = compute_price_change(daily, windows=[1, 5, 20])
    for w in [1, 5, 20]:
        if f"price_change_{w}" in pc_df.columns:
            cols[f"price_change_{w}"] = pc_df[f"price_change_{w}"]

    # Log return
    lr_df = compute_log_return(daily, windows=[1, 5, 20])
    for w in [1, 5, 20]:
        if f"log_return_{w}" in lr_df.columns:
            cols[f"log_return_{w}"] = lr_df[f"log_return_{w}"]

    # Price momentum strength
    pms_df = compute_price_momentum_strength(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"price_momentum_strength_{w}" in pms_df.columns:
            cols[f"price_momentum_strength_{w}"] = pms_df[
                f"price_momentum_strength_{w}"
            ]

    # Volatility ext
    ve_df = compute_volatility_ext(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"volatility_ext_{w}" in ve_df.columns:
            cols[f"volatility_ext_{w}"] = ve_df[f"volatility_ext_{w}"]

    # Parkinson volatility
    pv_df = compute_parkinson_volatility(daily, window=20)
    if "parkinson_volatility_20" in pv_df.columns:
        cols["parkinson_volatility_20"] = pv_df["parkinson_volatility_20"]

    # Garman-Klass volatility
    gk_df = compute_garman_klass_volatility(daily, window=20)
    if "garman_klass_volatility_20" in gk_df.columns:
        cols["garman_klass_volatility_20"] = gk_df["garman_klass_volatility_20"]

    # Rogers-Satchell volatility
    rs_df = compute_rogers_satchell_volatility(daily, window=20)
    if "rogers_satchell_volatility_20" in rs_df.columns:
        cols["rogers_satchell_volatility_20"] = rs_df["rogers_satchell_volatility_20"]

    # Downside risk
    dr_df = compute_downside_risk(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"downside_risk_{w}" in dr_df.columns:
            cols[f"downside_risk_{w}"] = dr_df[f"downside_risk_{w}"]

    # Sortino ratio
    sr_df = compute_sortino_ratio(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"sortino_ratio_{w}" in sr_df.columns:
            cols[f"sortino_ratio_{w}"] = sr_df[f"sortino_ratio_{w}"]

    # Max drawdown
    mdd_df = compute_max_drawdown(daily, windows=[20, 60])
    for w in [20, 60]:
        if f"max_drawdown_{w}" in mdd_df.columns:
            cols[f"max_drawdown_{w}"] = mdd_df[f"max_drawdown_{w}"]

    # VaR 95
    var_df = compute_var_95(daily, windows=[20, 60])
    for w in [20, 60]:
        if f"var_95_{w}" in var_df.columns:
            cols[f"var_95_{w}"] = var_df[f"var_95_{w}"]

    # Rolling beta
    rb_df = compute_rolling_beta(daily, window=252)
    if "rolling_beta_252" in rb_df.columns:
        cols["rolling_beta_252"] = rb_df["rolling_beta_252"]

    # ATR norm
    for w in [14]:
        atrn_df = compute_atr_norm(daily, window=w)
        if f"atr_norm_{w}" in atrn_df.columns:
            cols[f"atr_norm_{w}"] = atrn_df[f"atr_norm_{w}"]

    # VWAP
    vwap_df = compute_vwap(daily)
    if "vwap" in vwap_df.columns:
        cols["vwap"] = vwap_df["vwap"]

    # Momentum acceleration
    ma_df = compute_momentum_acceleration(daily, windows=[5, 20])
    for w in [5, 20]:
        if f"momentum_acceleration_{w}" in ma_df.columns:
            cols[f"momentum_acceleration_{w}"] = ma_df[f"momentum_acceleration_{w}"]

    t2 = time.time()
    print(f"  [Batch {batch_id}] Computed {len(cols) - 2} factors ({t2 - t1:.2f}s)")
    result = pd.DataFrame(cols)
    return result


def compute_batch_factors(
    all_files: list[str],
    date: str,
    symbols_per_batch: int = 400,
    n_workers: int = 6,
) -> dict:
    """
    Compute batch factors for all symbols on a given date.

    Returns dict with keys: 'factors' (DataFrame), 'symbols' (int), 'elapsed_s' (float).
    """
    all_symbols = get_all_symbols(all_files, date)
    if not all_symbols:
        print(f"  No symbols found for {date}")
        return {"factors": pd.DataFrame(), "symbols": 0, "elapsed_s": 0}

    t0 = time.time()
    symbol_batches = [
        all_symbols[i : i + symbols_per_batch]
        for i in range(0, len(all_symbols), symbols_per_batch)
    ]
    print(
        f"  {len(all_symbols)} symbols, {len(symbol_batches)} batches "
        f"({symbols_per_batch}/batch, {n_workers} workers)"
    )

    results: list[pd.DataFrame] = []
    if n_workers > 1 and len(symbol_batches) > 1:
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
            futures = {}
            for i, batch in enumerate(symbol_batches):
                fut = pool.submit(
                    _compute_batch_factors_impl, batch, i, all_files, date
                )
                futures[fut] = i
            for fut in concurrent.futures.as_completed(futures):
                batch_id = futures[fut]
                try:
                    df = fut.result()
                    results.append((batch_id, df))
                except Exception as e:
                    print(f"  [Batch {batch_id}] FAILED: {e}")
            results.sort(key=lambda x: x[0])
            results = [r[1] for r in results]
    else:
        for i, batch in enumerate(symbol_batches):
            df = _compute_batch_factors_impl(batch, i, all_files, date)
            results.append(df)

    if not results:
        return {"factors": pd.DataFrame(), "symbols": 0, "elapsed_s": time.time() - t0}

    combined = pd.concat(results, ignore_index=True)
    cols_to_check = [c for c in combined.columns if c not in ("date", "symbol")]
    for col in cols_to_check:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")

    elapsed = time.time() - t0
    print(
        f"  Combined: {combined['symbol'].nunique()} symbols × "
        f"{len(combined)} rows, {combined.shape[1]} cols ({elapsed:.1f}s)"
    )
    return {
        "factors": combined,
        "symbols": len(all_symbols),
        "elapsed_s": elapsed,
    }


def _load_commercial_csv(comm_dir: str, date: str) -> pd.DataFrame:
    """
    Load commercial CSV file for a given date.
    Returns DataFrame with columns: symbol, <factor_cols>...
    """
    csv_path = os.path.join(comm_dir, f"{date}.csv")
    if not os.path.exists(csv_path):
        print(f"  Commercial CSV not found: {csv_path}")
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if "symbol" not in df.columns:
        if "code" in df.columns:
            df = df.rename(columns={"code": "symbol"})
        elif "stock" in df.columns:
            df = df.rename(columns={"stock": "symbol"})
        else:
            print(f"  Warning: no symbol column in {csv_path}, columns={df.columns}")
    df["symbol"] = df["symbol"].astype(str)
    target_cols = [
        c
        for c in ["symbol"] + [c for c in df.columns if c != "symbol"]
        if c in df.columns
    ]
    df = df[target_cols]
    for col in df.columns:
        if col == "symbol":
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
    print(f"  Commercial CSV: {len(df)} symbols, {df.shape[1] - 1} factors")
    return df


def compare_factors(
    computed: pd.DataFrame,
    commercial: pd.DataFrame,
    tolerance: float = 0.01,
    threshold: float = 0.001,
    output_dir: str | None = None,
    date: str | None = None,
) -> dict:
    """
    Compare computed factors against commercial CSV.

    Args:
        computed: Our computed factors DataFrame
        commercial: Commercial CSV DataFrame
        tolerance: Relative tolerance for numeric comparison
        threshold: Minimum absolute value to compare
        output_dir: Optional output directory for CSV results
        date: Optional date string for output filename

    Returns:
        dict with keys: 'total', 'match', 'diff', 'our_only', 'comm_only', 'no_data', 'metrics'
    """
    if computed.empty and commercial.empty:
        return {
            "total": 0,
            "match": 0,
            "diff": 0,
            "our_only": 0,
            "comm_only": 0,
            "no_data": 0,
            "metrics": {},
        }

    t0 = time.time()
    result_rows = []

    common_symbols = set(computed["symbol"].unique()) & set(
        commercial["symbol"].unique()
    )
    our_symbols = set(computed["symbol"].unique())
    comm_symbols = set(commercial["symbol"].unique())

    our_only_symbols = our_symbols - common_symbols
    comm_only_symbols = comm_symbols - common_symbols

    comm_factor_cols = [c for c in commercial.columns if c != "symbol"]
    our_factor_cols = [c for c in computed.columns if c not in ("date", "symbol")]

    comm_factors_short = [c.replace("comm_", "") for c in comm_factor_cols]
    our_factors_short = [c.replace("comm_", "") for c in our_factor_cols]

    # Alias mapping
    ALIAS = {
        "roc_6": "vroc_6",
        "roc_12": "vroc_12",
    }

    # Merge computed with commercial
    merged = computed.merge(
        commercial, on="symbol", how="outer", suffixes=("_our", "_comm")
    )

    total = 0
    match = 0
    diff = 0
    our_only = 0
    comm_only = 0
    no_data = 0

    for _, row in merged.iterrows():
        sym = row.get("symbol", "unknown")
        for cf, cf_short in zip(comm_factor_cols, comm_factors_short):
            total += 1
            our_col_sym = None

            # Try to match column names
            for of, of_short in zip(our_factor_cols, our_factors_short):
                if of_short == cf_short:
                    our_col_sym = of
                    break

            if not our_col_sym:
                for our_key, alias_target in ALIAS.items():
                    if alias_target == cf_short:
                        our_col_sym = our_key
                        break

            if our_col_sym:
                our_val = row.get(our_col_sym)
                comm_val = row.get(cf)

                if our_val is None or pd.isna(our_val):
                    no_data += 1
                elif comm_val is None or pd.isna(comm_val):
                    comm_only += 1
                elif abs(our_val) < threshold and abs(comm_val) < threshold:
                    match += 1
                elif abs(our_val - comm_val) <= tolerance * max(
                    abs(our_val), abs(comm_val)
                ):
                    match += 1
                else:
                    diff += 1
                    result_rows.append(
                        {
                            "symbol": sym,
                            "factor": cf_short,
                            "our_val": round(our_val, 6),
                            "comm_val": round(comm_val, 6),
                            "diff": round(our_val - comm_val, 6),
                            "rel_diff": (
                                round(
                                    abs(our_val - comm_val) / max(abs(comm_val), 1e-10),
                                    4,
                                )
                                if abs(comm_val) > 1e-10
                                else float("inf")
                            ),
                        }
                    )
            else:
                # Our system doesn't have this factor
                comm_only += 1

    match_rate = match / total * 100 if total > 0 else 0
    diff_rate = diff / total * 100 if total > 0 else 0
    print(f"\n  Comparison results ({tolerance * 100:.1f}% tolerance):")
    print(f"    Total comparisons: {total}")
    print(f"    Match: {match} ({match_rate:.1f}%)")
    print(f"    Diff:  {diff} ({diff_rate:.1f}%)")
    print(f"    No data (our side): {no_data}")
    print(f"    Our-only symbols: {len(our_only_symbols)}")
    print(f"    Comm-only symbols: {len(comm_only_symbols)}")
    print(f"    Elapsed: {time.time() - t0:.1f}s")

    if result_rows:
        result_df = pd.DataFrame(result_rows)
        result_df = result_df.sort_values(
            "rel_diff", ascending=False, na_position="last"
        )
        print("\n  Top differences:")
        print(
            result_df.head(20).to_string(
                index=False,
                formatters={
                    "our_val": "{:.6f}".format,
                    "comm_val": "{:.6f}".format,
                    "diff": "{:.6f}".format,
                    "rel_diff": "{:.4f}".format,
                },
            )
        )

        if output_dir and date:
            os.makedirs(output_dir, exist_ok=True)
            out_path = os.path.join(output_dir, f"compare_diff_{date}.csv")
            result_df.to_csv(out_path, index=False)
            print(f"\n  Diffs saved: {out_path}")

    metrics = {
        "total": total,
        "match": match,
        "diff": diff,
        "our_only": our_only,
        "comm_only": comm_only,
        "no_data": no_data,
        "match_rate": match_rate,
        "diff_rate": diff_rate,
    }

    return {
        "total": total,
        "match": match,
        "diff": diff,
        "our_only": our_only,
        "comm_only": comm_only,
        "no_data": no_data,
        "metrics": metrics,
    }


def run_compute_and_compare(
    date: str = "2026-04-29",
    lookback_start: str = "2025-06-01",
    symbols_per_batch: int = 400,
    n_workers: int = 6,
    comm_dir: str | None = None,
    save: bool = False,
    compare: bool = True,
    output_dir: str | None = None,
) -> dict:
    """
    Run full compute-and-compare pipeline for a single date.

    Returns dict with:
        'factors': computed factors DataFrame (only if save=True)
        'metrics': dict of comparison metrics
        'result_rows': number of factor rows
        'result_cols': number of factor columns
        'symbols': number of symbols processed
        'elapsed_s': elapsed seconds
        'date': date string
    """
    project_root = Path(__file__).resolve().parents[2]
    if comm_dir is None:
        default_comm = project_root / "data_cache" / "commercial" / "factors"
        if not default_comm.exists():
            # Fallback: check sibling directories relative to project root
            for p in sorted(project_root.parent.glob("data*commercial*/**/factors")):
                if p.exists():
                    default_comm = p
                    break
        comm_dir = str(default_comm)
    if output_dir is None:
        output_dir = str(
            project_root / "data_cache" / "temp" / "commercial_compare" / date[:4]
        )

    print(f"\n{'=' * 90}")
    print(f"Compute & Compare for {date}")
    print(f"  Lookback: {lookback_start}")
    print(f"  CSV dir:  {comm_dir}")
    print(f"{'=' * 90}")

    t_start = time.time()

    print("\n[1/3] Loading parquet files ...")
    all_files = get_parquet_files(lookback_start, date)
    print(f"  Found {len(all_files)} parquet files")

    print("\n[2/3] Computing factors ...")
    result = compute_batch_factors(
        all_files,
        date,
        symbols_per_batch,
        n_workers,
    )
    factors = result["factors"]
    n_syms = result["symbols"]
    elapsed_compute = result["elapsed_s"]
    print(f"  Computed {len(factors)} rows for {n_syms} symbols")

    if save:
        save_dir = Path(output_dir) / "factors" / date[:4]
        save_dir.mkdir(parents=True, exist_ok=True)
        save_path = save_dir / f"factors_{date}.parquet"
        normalize_for_storage(factors, preserve_extra=True).to_parquet(str(save_path), index=False)
        print(f"  Factors saved: {save_path}")

    if compare:
        print("\n[3/3] Loading commercial CSV and comparing ...")
        commercial = _load_commercial_csv(comm_dir, date)
        if commercial.empty:
            print(f"  Warning: No commercial CSV for {date}")
            metrics = {}
        else:
            comp_result = compare_factors(
                factors,
                commercial,
                output_dir=output_dir,
                date=date,
            )
            metrics = comp_result["metrics"]
    else:
        print("\n[3/3] Skipping comparison (--no-compare)")
        metrics = {
            "date": date,
            "symbols": n_syms,
            "elapsed_s": time.time() - t_start,
            "result_rows": len(factors),
            "result_cols": len(factors.columns) if not factors.empty else 0,
        }

    total_elapsed = time.time() - t_start
    print(f"\n  Total: {total_elapsed:.1f}s")

    return {
        "factors": factors if save else None,
        "metrics": {
            "date": date,
            "symbols": n_syms,
            "elapsed_s": total_elapsed,
            "result_rows": len(factors),
            "result_cols": len(factors.columns) if not factors.empty else 0,
            **(metrics or {}),
        },
    }
