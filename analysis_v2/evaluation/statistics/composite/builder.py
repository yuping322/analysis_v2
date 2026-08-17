"""
Composite Factor Module — 因子去重聚类 + 复合因子枚举 + 复合研究流程

Input: pre-computed factor panels and IC evaluation results
(not raw OHLCV — factor computation is done by analysis_v2.factors)

Provides:
- compute_correlation: time-series average Spearman rank correlation
- cluster_factors: hierarchical clustering with configurable distance
- fast_ic_eval_single: vectorized IC evaluation for a composite panel
- run_enumeration: parallel composite factor enumeration
- build_composite: weighted composite panel construction
- load_panels: load factor panels from cache
- run_composite_research: end-to-end composite factor research workflow
"""

from __future__ import annotations

import glob
import logging
import os
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_OUT_DIR = os.path.join(
    os.path.dirname(__file__),
    "..",  # statistics
    "..",  # evaluation
    "..",  # analysis_v2
    "..",  # project root
    "data_cache",
    "temp",
    "evaluation",
    "factor_pool_scan",
)
ALL_IC_CSV = os.path.join(_OUT_DIR, "all_factors_ic.csv")


def build_composite(
    combo: Sequence[str],
    scheme: str,
    zscore_panels: dict[str, pd.DataFrame],
    weights: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Build a weighted composite from z-score normalized factor panels."""
    ws = [weights[n][scheme] for n in combo]
    total_w = sum(ws)
    result = None
    for name, w in zip(combo, ws, strict=False):
        z = zscore_panels[name] * w
        result = z.copy() if result is None else result + z
    return result / total_w


def load_panels(cache_dir, start, end):
    """Load factor panels (compatible with legacy format)."""
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

    sdirs = sorted(glob.glob(str(base / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    logger.info(f"Loading {len(sdirs)} stock_daily dirs...")
    dfs = []
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            f = os.path.join(d, fname)
            if os.path.exists(f):
                date_str = d.split("date=")[1]
                df = pd.read_parquet(
                    f,
                    columns=[
                        "symbol",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                    ],
                )
                df["date"] = date_str
                dfs.append(df)
                break
    ohlcv = pd.concat(dfs, ignore_index=True) if dfs else None
    if ohlcv is not None:
        if "adjust" in ohlcv.columns:
            before = len(ohlcv)
            ohlcv = ohlcv[ohlcv["adjust"] == "hfq"]
            logger.info(f"Filtered to adjust=hfq: {len(ohlcv)}/{before} rows")
        dedup = ohlcv.duplicated(subset=["date", "symbol"]).sum()
        if dedup:
            logger.warning(f"Dropping {dedup} duplicate (date, symbol) rows")
            ohlcv = ohlcv.drop_duplicates(subset=["date", "symbol"])

    vdirs = sorted(glob.glob(str(base / "stock_valuation" / f"date=[{start[0]}]*")))
    vdirs = [d for d in vdirs if start <= d.split("date=")[1] <= end]
    vdfs = []
    for d in vdirs:
        date_str = d.split("date=")[1]
        for fname in (
            "data.parquet",
            "part_0000.parquet",
            "part_0001.parquet",
            "part_0002.parquet",
            "part_0003.parquet",
            "part_0004.parquet",
        ):
            fpath = os.path.join(d, fname)
            if os.path.exists(fpath):
                df = pd.read_parquet(
                    fpath, columns=["symbol", "pe_ratio", "market_cap"]
                )
                df["date"] = date_str
                vdfs.append(df)
                break
    val = pd.concat(vdfs, ignore_index=True) if vdfs else None

    def pivot(df, col):
        return (
            df.pivot(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(float)
        )

    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")
    rets = c.pct_change()

    adv = a.rolling(60, min_periods=20).mean()
    top_mask = adv.rank(axis=1, ascending=False) <= 800
    trading_symbols = top_mask.any(axis=0)
    trading_symbols = sorted(
        set(trading_symbols[trading_symbols].index)
        & set(c.columns)
        & set(o.columns)
        & set(h.columns)
        & set(l.columns)
        & set(v.columns)
        & set(a.columns)
    )
    c, o, h, l, v, a, rets = [x[trading_symbols] for x in [c, o, h, l, v, a, rets]]

    pe = (
        pivot(val, "pe_ratio").reindex(index=c.index, columns=c.columns)
        if val is not None and "pe_ratio" in val.columns
        else None
    )
    mc = (
        pivot(val, "market_cap").reindex(index=c.index, columns=c.columns)
        if val is not None and "market_cap" in val.columns
        else None
    )

    panels = {}

    def reg(name, panel):
        if panel is None:
            return
        if not isinstance(panel, pd.DataFrame):
            panel = panel.to_frame()
        panel = panel.reindex(index=c.index, columns=c.columns)
        panels[name] = panel

    def safe_div(a, b):
        return a.div(b.replace(0, np.nan))

    if mc is not None:
        reg("size", np.log(mc.replace(0, np.nan)))
    reg("vwap_rat", (c / safe_div(a, v) - 1))
    reg("ma20_bias", (c / c.rolling(20).mean() - 1))
    reg("vol_20", rets.rolling(20, min_periods=10).std())
    reg("skew_60", rets.rolling(60, min_periods=20).skew())
    reg("kurt_60", rets.rolling(60, min_periods=20).kurt())
    reg("dvol_20", safe_div(a, a.rolling(20, min_periods=10).mean()))
    reg("vma_20", safe_div(v, v.rolling(20, min_periods=10).mean()))
    reg("mom_20", c.pct_change(20))
    gain14 = rets.where(rets > 0, 0).rolling(14).mean()
    loss14 = (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan)
    reg("rsi_14", (100 - 100 / (1 + safe_div(gain14, loss14))).fillna(50))
    reg("body", safe_div(abs(c - o), (h - l)))
    if pe is not None:
        reg("ep", (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)))
    reg("mf_net", (-rets * v))

    for w in [5, 10, 20, 60, 120]:
        ma = c.rolling(w).mean()
        reg(f"ma_{w}", ma)
        reg(f"bias_{w}", (c / ma - 1))
        reg(f"ema_{w}", c.ewm(span=w, adjust=False).mean())
        reg(f"vol_ma_{w}", v.rolling(w).mean())
        reg(f"amount_ma_{w}", a.rolling(w).mean())

    for w in [5, 10, 20, 60, 120]:
        reg(
            f"volatility_{w}",
            rets.rolling(w, min_periods=max(5, w // 4)).std(),
        )
    reg("atr_14", (h - l).rolling(14).mean())
    reg("atr_6", (h - l).rolling(6).mean())

    for w in [3, 5, 10, 20, 60, 120]:
        reg(f"momentum_{w}", c.pct_change(w))
    for w in [6, 12, 20, 60]:
        reg(f"roc_{w}", c.pct_change(w))

    for w in [6, 14, 20]:
        g = rets.where(rets > 0, 0).rolling(w).mean()
        l2 = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        reg(f"rsi_{w}", (100 - 100 / (1 + safe_div(g, l2))).fillna(50))

    e12, e26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    dif = e12 - e26
    dea = dif.ewm(span=9).mean()
    reg("macd_dif", dif)
    reg("macd_dea", dea)
    reg("macd_hist", (2 * (dif - dea)))

    reg("vwap", safe_div(a, v))
    reg("volume_ratio", safe_div(v, v.rolling(5).mean()))
    reg("amount_ratio", safe_div(a, a.rolling(5).mean()))
    for w in [60, 120]:
        reg(f"dvol_{w}", safe_div(a, a.rolling(w, min_periods=max(10, w // 6)).mean()))

    tp = (h + l + c) / 3
    raw_mf = tp * v
    pos_mf = raw_mf.where(rets > 0, 0).rolling(14).sum()
    neg_mf = raw_mf.where(rets < 0, 0).rolling(14).sum()
    reg("mfi_14", (100 - 100 / (1 + safe_div(pos_mf, neg_mf))).fillna(50))
    reg(
        "cmf_20",
        ((tp - tp.rolling(20).mean()) * v)
        .rolling(20)
        .sum()
        .div(v.rolling(20).sum().replace(0, np.nan)),
    )

    obv = (v * np.sign(rets.fillna(0))).cumsum()
    reg("obv", obv)
    reg("obv_ma_20", obv.rolling(20).mean())

    hl_s = (h - l).replace(0, np.nan)
    reg("body_ratio", safe_div(abs(c - o), h - l))
    reg("upper_shadow", safe_div(h - np.maximum(c, o), h - l))
    reg("lower_shadow", safe_div(np.minimum(c, o) - l, h - l))
    reg("close_location", safe_div(c - l, h - l))

    for w in [1, 5, 10, 20]:
        reg(f"log_return_{w}", np.log(c / c.shift(1)).rolling(w).sum())
        reg(f"return_{w}", c.pct_change(w))

    for w in [20, 60, 120]:
        reg(f"skew_{w}", rets.rolling(w, min_periods=max(10, w // 3)).skew())
        reg(f"kurt_{w}", rets.rolling(w, min_periods=max(10, w // 3)).kurt())

    tp2 = (h + l + c) / 3
    sma_tp = tp2.rolling(20).mean()
    mad_tp = tp2.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    reg("cci_20", safe_div(tp2 - sma_tp, 0.015 * mad_tp))

    reg(
        "corr_cv_20",
        np.log(c / c.shift(1)).rolling(20).corr(np.log(v / v.shift(1)).fillna(0)),
    )
    reg(
        "corr_cv_60",
        np.log(c / c.shift(1)).rolling(60).corr(np.log(v / v.shift(1)).fillna(0)),
    )

    for w in [20, 60, 120]:
        reg(f"sharpe_{w}", safe_div(rets.rolling(w).mean(), rets.rolling(w).std()))

    def aroon(c, w):
        up = c.rolling(w).apply(
            lambda x: (
                (w - 1 - x.values.argmax()) / (w - 1) * 100 if len(x) == w else np.nan
            ),
            raw=False,
        )
        dn = c.rolling(w).apply(
            lambda x: (
                (w - 1 - x.values.argmin()) / (w - 1) * 100 if len(x) == w else np.nan
            ),
            raw=False,
        )
        return up, dn

    for w in [14, 25]:
        au, ad = aroon(c, w)
        reg(f"aroon_up_{w}", au)
        reg(f"aroon_down_{w}", ad)
        reg(f"aroon_osc_{w}", (au - ad))

    t1 = c.ewm(span=12).mean()
    t2 = t1.ewm(span=12).mean()
    t3 = t2.ewm(span=12).mean()
    reg("trix", t3.pct_change())

    for w in [14, 20]:
        hh = h.rolling(w).max()
        ll = l.rolling(w).min()
        reg(f"williams_r_{w}", safe_div(hh - c, hh - ll) * -100)

    for w in [20, 60, 120]:
        hh = c.rolling(w).max()
        ll = c.rolling(w).min()
        reg(f"dist_high_{w}", safe_div(hh - c, c))
        reg(f"dist_low_{w}", safe_div(c - ll, ll))

    reg("vol_ratio_20", safe_div(v, v.rolling(20).mean()))
    reg("turnover_ratio", safe_div(v, v.rolling(252).mean()))

    if pe is not None:
        reg("pe_inv", (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)))
        reg("pe_log", np.log(pe.replace(0, np.nan).clip(lower=1)))

    base_f = Path(cache_dir) / "factors"
    if base_f.exists():
        yr_dirs = sorted(
            glob.glob(str(base_f / "2025/0[5-9]*/factors.parquet"))
            + glob.glob(str(base_f / "2025/1[0-2]*/factors.parquet"))
            + glob.glob(str(base_f / "2026/0[1-4]*/factors.parquet"))
        )
        fdfs = []
        for f in sorted(yr_dirs):
            try:
                fdfs.append(pd.read_parquet(f))
            except Exception:
                pass
        if fdfs:
            fdf = pd.concat(fdfs, ignore_index=True).drop_duplicates(
                subset=["date", "symbol"]
            )
            raw_cols = {"date", "symbol"} | {
                c
                for c in fdf.columns
                if c.startswith("raw_")
                or c
                in (
                    "agriculture_forestry_fishery",
                    "mining",
                    "chemical",
                    "steel",
                    "nonferrous_metals",
                    "electronics",
                    "automobile",
                    "household_appliances",
                    "food_beverage",
                    "textile_apparel",
                    "light_manufacturing",
                    "pharmaceutical_biotech",
                    "utilities",
                    "transportation",
                    "real_estate",
                    "retail_trade",
                    "social_services",
                    "banking",
                    "nonbank_finance",
                    "building_materials",
                    "building_decoration",
                    "power_equipment",
                    "national_defense",
                    "computer",
                    "media",
                    "communications",
                    "machinery",
                    "environmental_protection",
                )
            }
            cached_cols = [c for c in fdf.columns if c not in raw_cols]
            for col in cached_cols:
                if col not in panels:
                    pivot = fdf.pivot(index="date", columns="symbol", values=col)
                    pivot.index = pd.to_datetime(pivot.index)
                    pivot = pivot.reindex(index=c.index, columns=c.columns)
                    panels[col] = pivot
            logger.info(f"Loaded {len(cached_cols)} cached factors")

    logger.info(f"Total panels: {len(panels)} ({time.time() - t0:.1f}s)")
    return panels
