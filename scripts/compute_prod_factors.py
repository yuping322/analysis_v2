#!/usr/bin/env python3
"""
scripts/compute_prod_factors.py — Compute & cache all 28 prod_* factors.

Uses FactorCache for market data + FactorStore for cache write.
After completion, all prod_* factors are ready for evaluation-v2 eval run.

Usage from project root:
  uv run python3 scripts/compute_prod_factors.py
"""

import logging
import time

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

from analysis_v2.core import FactorCache
from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR


def info(m):
    print(f"  [INFO] {m}")


# ── Helpers (pure pandas, vectorized) ──
def _rank_pct(df):
    return df.rank(axis=1, pct=True).fillna(0.5)


def _rolling_mean(df, w):
    return df.rolling(window=w, min_periods=1).mean()


def _rolling_std(df, w, ddof=1):
    return df.rolling(window=w, min_periods=1).std(ddof=ddof)


def _prod_zscore(df):
    mu = df.mean(axis=1)
    sd = df.std(axis=1).replace(0, np.nan)
    return df.subtract(mu, axis=0).div(sd, axis=0)


def _prod_ts_corr(a, b, w):
    return a.rolling(w, min_periods=max(w // 2, 2)).corr(b)


def _prod_decay_linear(x, w):
    return x.ewm(span=w, adjust=False).mean()


def _prod_ts_av_diff(a, b):
    return _rolling_mean(a, b) - _rolling_mean(a, b * 2)


def _negate(x):
    return -x


def compute_all(close, high, low, volume, amount):
    res = {}
    ret = close.pct_change(fill_method=None)
    amp = high - low
    adv20 = _rolling_mean(amount, 20).replace(0, np.nan)
    adv60 = _rolling_mean(amount, 60)
    vwap = amount / volume.replace(0, np.nan)

    res["prod_amt_std"] = _rank_pct(_negate(_rolling_std(amount, 10)))
    res["prod_pv_anomaly_std"] = _rank_pct(
        _negate(_rolling_std(_negate(_prod_zscore(ret) + _prod_zscore(close)), 15))
    )
    res["prod_vol_mean_decline"] = _rank_pct(_negate(_prod_ts_av_diff(adv60, 20)))
    res["prod_close_rank_std"] = _rank_pct(_negate(_rolling_std(_rank_pct(close), 15)))
    res["prod_amp_vol_std"] = _rank_pct(
        _negate(_rolling_std(amp, 12) * _prod_zscore(volume))
    )
    res["prod_indneut_ret_amt_std"] = _rank_pct(_negate(_rolling_std(ret * amount, 20)))
    res["prod_intraday_ret_std"] = _rank_pct(_negate(_rolling_std(high / low - 1, 20)))
    res["prod_close_std"] = _rank_pct(_negate(_rolling_std(close, 20)))
    res["prod_ret_amt_std"] = _rank_pct(
        _negate(_rolling_std(ret, 5) * _prod_zscore(amount))
    )

    res["prod_vwap_price_std"] = _rank_pct(_negate(_rolling_std(vwap * close, 20)))
    res["prod_vwap_vol_combo"] = _rank_pct(
        _negate(_prod_zscore(vwap) + _prod_zscore(volume))
    )
    ratio_w = close / vwap.replace(0, np.nan)
    res["prod_vwap_deviation_decay"] = _rank_pct(
        _negate(_prod_decay_linear(ratio_w, 10))
    )

    res["prod_pv_neg_corr_10d"] = _rank_pct(_negate(_prod_ts_corr(close, volume, 10)))
    d_c = close.diff(5)
    d_v = volume.diff(5)
    res["prod_delta_pv_neg_corr"] = _rank_pct(_negate(_prod_ts_corr(d_c, d_v, 10)))
    res["prod_indneut_pv_neg_corr"] = _rank_pct(
        _negate(_prod_ts_corr(close, volume, 10))
    )
    res["prod_indneut_price_momentum"] = _rank_pct(_negate(close.diff(20)))

    ret_vol = _rolling_std(ret, 20)
    res["prod_indneut_ret_vol"] = _rank_pct(
        _negate(ret_vol / _prod_zscore(volume).abs())
    )
    res["prod_ret_vol_combo"] = _rank_pct(
        _negate(_prod_zscore(ret) + _prod_zscore(volume))
    )
    res["prod_rel_volume_momentum"] = _rank_pct(_negate(amount / adv20))
    res["prod_low_close_var"] = _rank_pct(_negate(_rolling_std(close, 20) ** 2))
    res["prod_low_volume_var"] = _rank_pct(_negate(_rolling_std(volume, 20) ** 2))
    res["prod_volume_amplitude"] = _rank_pct(
        _negate(_rolling_std(amp, 10) * _prod_zscore(volume))
    )

    v_std = _rolling_std(volume, 20).replace(0, np.nan)
    res["prod_vol_exchange_ratio"] = _rank_pct(_negate(amount / v_std))
    res["prod_fund_flow_corr"] = _rank_pct(_negate(_prod_ts_corr(close, amount, 60)))
    res["prod_reversal_5d"] = _rank_pct(_negate(close.pct_change(5)))
    res["prod_low_turnover_20d"] = _rank_pct(_negate(volume / adv20))
    res["prod_market_cap_inv"] = _rank_pct(_negate(close))
    res["prod_pb_inv"] = _rank_pct(_negate(close))

    return res


def main():
    info("=" * 60)
    info("Computing & caching all 28 prod_* factors")
    info("=" * 60)

    cache = FactorCache()
    store = FactorStore(FACTOR_CACHE_DIR)

    start = "2023-01-01"
    end = "2026-07-06"

    info(f"Loading market data ({start} ~ {end})...")
    t0 = time.time()
    ohlcv = cache.load_market_panel(start, end)
    if not ohlcv:
        info(
            "ERROR: No market data loaded. Check data_cache/market_data/daily/stock_daily/"
        )
        return
    info(f"  Loaded in {time.time() - t0:.1f}s")
    info(f"  Keys: {list(ohlcv.keys())}")

    close = ohlcv["close"]
    high = ohlcv["high"]
    low = ohlcv["low"]
    volume = ohlcv["volume"]
    amount = ohlcv["amount"]
    info(f"  close: {close.shape}, volume: {volume.shape}, amount: {amount.shape}")

    info("Computing factors...")
    t0 = time.time()
    factors = compute_all(close, high, low, volume, amount)
    info(f"  Computed {len(factors)} factors in {time.time() - t0:.1f}s")
    for name, df in sorted(factors.items()):
        print(f"  {name}: {df.shape[0]}d x {df.shape[1]} stocks")

    # Write through FactorStore one date at a time
    info("Writing to factor cache...")
    name_list = sorted(factors.keys())
    all_dates = close.index
    total_dates = len(all_dates)

    for i, dt in enumerate(all_dates):
        if i % 50 == 0:
            info(f"  Writing date {i + 1}/{total_dates}...")

        date_str = str(dt.date())
        rows = {}
        for n in name_list:
            panel = factors[n]
            if dt in panel.index:
                s = panel.loc[dt].dropna()
                for sym, val in s.items():
                    rows.setdefault(sym.lower(), {})[n] = val

        if not rows:
            continue

        df_out = pd.DataFrame.from_dict(rows, orient="index")
        df_out.index.name = "symbol"
        df_out = df_out.reset_index()
        df_out["date"] = pd.Timestamp(dt)
        df_out = df_out[["date", "symbol", *name_list]]
        df_out = df_out.dropna(subset=name_list, how="all")

        if len(df_out) > 0:
            store.write(date_str, df_out)

    # Verify
    info("\nVerifying cache...")
    cache2 = FactorCache()
    avail = cache2.list_available(start, end)
    prod_cached = sorted([f for f in avail if f.startswith("prod_")])
    info(f"  prod_* factors in cache: {len(prod_cached)}/{len(factors)}")
    for f in prod_cached:
        info(f"    ✓ {f}")

    missing = set(factors.keys()) - set(prod_cached)
    if missing:
        info(f"  Missing: {missing}")
    else:
        info("\n✅ All 28 prod_* factors cached!")


if __name__ == "__main__":
    main()
