"""批处理回填 — 预计算所有 batch 列并跨日期补齐

预计算 ~80+ 列组（VOL/BIAS/ROC/CCI/MACD/ATR 等），然后遍历
指定日期范围的所有 factors.parquet，添加/覆盖缺失列。
"""

from __future__ import annotations

import glob
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..core.cache.store import FactorStore, _escape_sql_str
from ..core.config import CACHE_DIR, FACTOR_CACHE_DIR, LOOKBACK_DAYS
from ..core.field_mapping import normalize_symbol, normalize_symbols

logger = logging.getLogger(__name__)

_BACKFILL_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _require_iso_date(s: str, name: str = "date") -> str:
    """Require calendar date string YYYY-MM-DD for safe SQL embedding."""
    if not isinstance(s, str) or not _BACKFILL_ISO_DATE.match(s):
        raise ValueError(f"{name} must be YYYY-MM-DD, got {s!r}")
    return s


def _precompute_batch_columns(
    dates: list[str],
    symbols: list[str] | None = None,
) -> tuple:
    """预计算所有 batch 列组，返回 (daily, C) 其中 daily 为 OHLCV 数据，C 为列字典"""
    t_total = time.time()

    base = str(CACHE_DIR / "market_data" / "daily" / "stock_daily")
    start = (pd.Timestamp(dates[0]) - pd.Timedelta(days=LOOKBACK_DAYS)).strftime(
        "%Y-%m-%d"
    )
    end = dates[-1]

    all_parts = sorted(glob.glob(f"{base}/date=*"))
    t0 = time.time()
    frames = []
    skipped_corrupt = 0
    # 提前计算 symbol 集合，用于循环内提前过滤（减少内存）
    _in_loop_symbols = set(symbols) if symbols else None
    for p in all_parts:
        dt = p.split("date=")[1]
        parquet_file = Path(f"{p}/data.parquet")
        if start <= dt <= end and parquet_file.exists():
            try:
                seg = pd.read_parquet(parquet_file)
            except Exception as e:
                logger.warning("Skipping corrupt parquet %s: %s", dt, e)
                skipped_corrupt += 1
                continue
            seg["date"] = pd.to_datetime(seg["date"], errors="coerce").dt.strftime(
                "%Y-%m-%d"
            )
            # adjust 值标准化：小写 + 非标准值映射为 qfq
            if "adjust" in seg.columns:
                seg["adjust"] = seg["adjust"].str.lower().fillna("qfq")
                seg["adjust"] = seg["adjust"].replace({"": "qfq", "none": "qfq"})
                seg = seg[seg["adjust"] == "qfq"]
            # 循环内提前过滤 symbol，避免全部加载进内存
            if _in_loop_symbols is not None and "symbol" in seg.columns:
                seg = seg[seg["symbol"].isin(_in_loop_symbols)]
            if not seg.empty:
                frames.append(seg)
    if skipped_corrupt:
        logger.warning("Skipped %d corrupt parquet files", skipped_corrupt)

    daily = pd.concat(frames, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"]).dt.strftime("%Y-%m-%d")

    # 标准化 symbol 格式（存储层统一小写）
    if "symbol" in daily.columns:
        daily["symbol"] = daily["symbol"].apply(normalize_symbol).str.lower()

    # 过滤 symbols
    if symbols:
        symbols_set = {s.lower() for s in normalize_symbols(symbols)}
        daily = daily[daily["symbol"].isin(symbols_set)]

    daily = daily.drop_duplicates(subset=["symbol", "date"], keep="last")
    daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)

    # 标准化列名：vol -> volume
    # 场景：历史数据用 volume 列，新数据用 vol 列，需要统一
    if "vol" in daily.columns:
        if "volume" not in daily.columns:
            daily["volume"] = daily["vol"]
        else:
            # volume 列存在但部分为 NaN（来自不同数据源格式）
            # 用 vol 列填充 volume 列的 NaN
            vol_mask = daily["vol"].notna()
            vol_na_mask = daily["volume"].isna()
            fill_mask = vol_mask & vol_na_mask
            if fill_mask.any():
                daily.loc[fill_mask, "volume"] = daily.loc[fill_mask, "vol"]

    for col in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if col not in daily.columns:
            daily[col] = np.nan
    logger.info(
        "OHLCV: %d rows, %d days [%.1fs]",
        len(daily),
        daily["date"].nunique(),
        time.time() - t0,
    )

    t1 = time.time()
    g_close = daily["close"].groupby(daily["symbol"])
    g_vol = daily["volume"].groupby(daily["symbol"])
    daily["_tr_proxy"] = (
        daily["turnover_rate"] if "turnover_rate" in daily.columns else np.nan
    )
    if "turnover" in daily.columns:
        t_mask = daily["_tr_proxy"].isna() & daily["turnover"].notna()
        daily.loc[t_mask, "_tr_proxy"] = daily.loc[t_mask, "turnover"] * 100
    if "outstanding_share" in daily.columns:
        os_mask = (
            daily["_tr_proxy"].isna()
            & daily["outstanding_share"].notna()
            & daily["volume"].notna()
        )
        daily.loc[os_mask, "_tr_proxy"] = (
            daily.loc[os_mask, "volume"]
            * 100
            / daily.loc[os_mask, "outstanding_share"]
            * 100
        )
    fallback_mask = daily["_tr_proxy"].isna()
    if fallback_mask.any():
        daily.loc[fallback_mask, "_tr_proxy"] = daily.loc[fallback_mask, "volume"]
    g_tr = daily["_tr_proxy"].groupby(daily["symbol"])
    g_amt = daily["amount"].groupby(daily["symbol"])
    g_high = daily["high"].groupby(daily["symbol"])
    g_low = daily["low"].groupby(daily["symbol"])
    g_open = daily["open"].groupby(daily["symbol"])

    daily["volume_shares"] = daily["volume"] * 100
    g_vol_shares = daily["volume_shares"].groupby(daily["symbol"])

    C = {}

    for w in [5, 10, 20, 60, 120, 240]:
        C[f"VOL{w}"] = g_tr.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=ww).mean()
        ).values
    logger.info("  VOL [%.1fs]", time.time() - t1)
    t1 = time.time()

    _v120 = C["VOL120"]
    for w in [5, 10, 20]:
        C[f"DAVOL{w}"] = C[f"VOL{w}"] / np.where(_v120 != 0, _v120, np.nan)
    logger.info("  DAVOL [%.1fs]", time.time() - t1)
    t1 = time.time()

    vol_shares_arr = daily["volume_shares"].values
    tr_arr = daily["_tr_proxy"].values
    for w in [6, 12]:
        shifted = g_tr.transform(lambda x, ww=w: x.shift(ww - 1)).values
        denom = np.where(np.abs(shifted) > 1e-12, shifted, np.nan)
        C[f"VROC{w}"] = (tr_arr - shifted) / denom * 100
    logger.info("  VROC [%.1fs]", time.time() - t1)
    t1 = time.time()

    # VSTD: use volume(手) as base — corr=0.93 vs amount (corr=0.34)
    g_vol_raw = daily["volume"].groupby(daily["symbol"])
    for w in [10, 20]:
        C[f"VSTD{w}"] = g_vol_raw.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=w).std(ddof=0)
        ).values
    logger.info("  VSTD [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [5, 10, 12, 26]:
        C[f"VEMA{w}"] = g_vol_raw.transform(
            lambda x, ww=w: x.ewm(span=ww, adjust=False).mean()
        ).values
    logger.info("  VEMA [%.1fs]", time.time() - t1)
    t1 = time.time()

    v12 = g_vol_raw.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    v26_target = g_vol_raw.transform(
        lambda x: x.ewm(span=26, adjust=False).mean()
    ).replace(0, np.nan)
    C["VOSC"] = ((v12 - v26_target) / v26_target * 100).values
    logger.info("  VOSC [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [6, 20]:
        C[f"TVMA{w}"] = g_amt.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=w).mean()
        ).values
        C[f"TVSTD{w}"] = g_amt.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=w).std(ddof=0)
        ).values
    logger.info("  TVMA/TVSTD [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [5, 10, 20, 60]:
        sma = g_close.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=w).mean()
        ).replace(0, np.nan)
        C[f"BIAS{w}"] = ((daily["close"] - sma) / sma * 100).values
    logger.info("  BIAS [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [6, 12, 20, 60, 120]:
        shifted = g_close.transform(lambda x, ww=w: x.shift(ww)).replace(0, np.nan)
        C[f"ROC{w}"] = ((daily["close"] - shifted) / shifted * 100).values
    logger.info("  ROC [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [5, 10, 20, 60, 120]:
        sma = g_close.transform(lambda x, ww=w: x.rolling(ww, min_periods=w).mean())
        C[f"MAC{w}"] = (sma / daily["close"]).values
    logger.info("  MAC [%.1fs]", time.time() - t1)
    t1 = time.time()

    for d, name in [(21, "Price1M"), (63, "Price3M")]:
        sma = g_close.transform(lambda x, dd=d: x.rolling(dd, min_periods=dd).mean())
        C[name] = (daily["close"] / sma - 1).values
    shifted252 = g_close.transform(lambda x: x.shift(252))
    C["Price1Y"] = ((daily["close"] - shifted252) / shifted252).values
    logger.info("  Price [%.1fs]", time.time() - t1)
    t1 = time.time()

    # Volume1M: log(tr / 252d_avg_tr) — corr=0.65 vs rolling sum of vol (corr=0.19)
    tr252_avg = g_tr.transform(lambda x: x.rolling(252, min_periods=1).mean()).replace(
        0, np.nan
    )
    C["Volume1M"] = np.log(daily["_tr_proxy"].values / tr252_avg.values)
    logger.info("  Volume1M [%.1fs]", time.time() - t1)
    t1 = time.time()

    pc = g_close.transform(lambda x: x.pct_change().fillna(0))
    vpt = pc * daily["volume_shares"]
    C["single_day_VPT"] = vpt.values
    C["single_day_VPT_6"] = (
        vpt.groupby(daily["symbol"])
        .transform(lambda x: x.rolling(6, min_periods=1).mean())
        .values
    )
    C["single_day_VPT_12"] = (
        vpt.groupby(daily["symbol"])
        .transform(lambda x: x.rolling(12, min_periods=1).mean())
        .values
    )
    logger.info("  VPT [%.1fs]", time.time() - t1)
    t1 = time.time()

    # VDIFF/VDEA/VMACD: use volume(手) as base — corr=0.91-0.94 vs amount (corr=0.82-0.86)
    vema12_s = g_vol_raw.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    vema26_s = g_vol_raw.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    vdiff_s = vema12_s - vema26_s
    vdea_s = vdiff_s.groupby(daily["symbol"]).transform(
        lambda x: x.ewm(span=9, adjust=False).mean()
    )
    C["VDIFF"] = vdiff_s.values
    C["VDEA"] = vdea_s.values
    C["VMACD"] = (vdiff_s - vdea_s).values
    logger.info("  VDIFF/VDEA/VMACD [%.1fs]", time.time() - t1)
    t1 = time.time()

    def _arb(g):
        ho = (g["high"] - g["open"]).rolling(26, min_periods=1).sum()
        ol = (g["open"] - g["low"]).rolling(26, min_periods=1).sum().replace(0, np.nan)
        ar = ho / ol * 100
        hc = (g["high"] - g["close"].shift(1)).clip(lower=0)
        lc = (g["close"].shift(1) - g["low"]).clip(lower=0)
        br = (
            hc.rolling(26, min_periods=1).sum()
            / lc.rolling(26, min_periods=1).sum().replace(0, np.nan)
            * 100
        )
        return pd.DataFrame({"ar": ar, "br": br, "arbr": ar - br}, index=g.index)

    arb = daily.groupby("symbol", group_keys=False).apply(_arb, include_groups=False)
    C["AR"] = arb["ar"].values
    C["BR"] = arb["br"].values
    C["ARBR"] = arb["arbr"].values

    psy = g_close.transform(
        lambda x: x.diff().gt(0).rolling(12, min_periods=1).sum() / 12 * 100
    )
    C["PSY"] = psy.values
    logger.info("  PSY [%.1fs]", time.time() - t1)
    t1 = time.time()

    cl_diff = daily["close"].diff()
    vup = (
        daily["volume"]
        .where(cl_diff > 0, 0)
        .groupby(daily["symbol"])
        .transform(lambda x: x.rolling(26, min_periods=1).sum())
    )
    vdn = (
        daily["volume"]
        .where(cl_diff < 0, 0)
        .groupby(daily["symbol"])
        .transform(lambda x: x.rolling(26, min_periods=1).sum())
        .replace(0, np.nan)
    )
    C["VR"] = (vup / vdn * 100).values
    logger.info("  VR [%.1fs]", time.time() - t1)
    t1 = time.time()

    hl = daily["high"] - daily["low"]
    hl_grp = hl.groupby(daily["symbol"])
    ema1_s = hl_grp.transform(lambda x: x.ewm(span=9, adjust=False).mean())
    ema2_s = (
        ema1_s.groupby(daily["symbol"])
        .transform(lambda x: x.ewm(span=9, adjust=False).mean())
        .replace(0, np.nan)
    )
    C["MASS"] = (
        (ema1_s / ema2_s)
        .groupby(daily["symbol"])
        .transform(lambda x: x.rolling(25, min_periods=1).sum())
        .values
    )
    logger.info("  MASS [%.1fs]", time.time() - t1)
    t1 = time.time()

    def _wvad(g):
        cr = (g["close"] - g["open"]) / (g["high"] - g["low"]).replace(0, np.nan)
        wvad = (cr * g["volume_shares"]).rolling(6, min_periods=1).sum()
        return pd.DataFrame(
            {"wvad": wvad, "mawvad": wvad.rolling(6, min_periods=1).mean()},
            index=g.index,
        )

    wv = daily.groupby("symbol", group_keys=False).apply(_wvad, include_groups=False)
    C["WVAD"] = wv["wvad"].values
    C["MAWVAD"] = wv["mawvad"].values
    logger.info("  WVAD [%.1fs]", time.time() - t1)
    t1 = time.time()

    ema13 = g_close.transform(lambda x: x.ewm(span=13, adjust=False).mean())
    C["bear_power"] = ((daily["low"] - ema13) / daily["close"]).values
    C["bull_power"] = ((daily["high"] - ema13) / daily["close"]).values
    logger.info("  Bear/Bull [%.1fs]", time.time() - t1)
    t1 = time.time()

    close_arr = daily["close"].values
    sma20 = g_close.transform(lambda x: x.rolling(20, min_periods=1).mean())
    std20 = g_close.transform(lambda x: x.rolling(20, min_periods=2).std())
    C["boll_up"] = ((sma20 + 2 * std20) / close_arr).values
    C["boll_down"] = ((sma20 - 2 * std20) / close_arr).values
    ma3_b = g_close.transform(lambda x: x.rolling(3, min_periods=3).mean())
    ma6_b = g_close.transform(lambda x: x.rolling(6, min_periods=6).mean())
    ma12_b = g_close.transform(lambda x: x.rolling(12, min_periods=12).mean())
    ma24_b = g_close.transform(lambda x: x.rolling(24, min_periods=24).mean())
    C["BBIC"] = ((ma3_b + ma6_b + ma12_b + ma24_b) / 4 / daily["close"]).values
    logger.info("  Bollinger [%.1fs]", time.time() - t1)
    t1 = time.time()

    prev_mid = (
        g_high.transform(lambda x: x.shift(1)) + g_low.transform(lambda x: x.shift(1))
    ) / 2
    rise_s = (daily["high"] - prev_mid).clip(lower=0)
    fall_s = (prev_mid - daily["low"]).clip(lower=0)
    cr = (
        rise_s.groupby(daily["symbol"]).transform(lambda x: x.rolling(20).sum())
        / fall_s.groupby(daily["symbol"])
        .transform(lambda x: x.rolling(20).sum())
        .replace(0, np.nan)
        * 100
    )
    C["CR20"] = cr.values
    logger.info("  CR20 [%.1fs]", time.time() - t1)
    t1 = time.time()

    ema12_s = g_close.transform(lambda x: x.ewm(span=12, adjust=False).mean())
    ema26_s = g_close.transform(lambda x: x.ewm(span=26, adjust=False).mean())
    dif_s = ema12_s - ema26_s
    dea_s = dif_s.groupby(daily["symbol"]).transform(
        lambda x: x.ewm(span=9, adjust=False).mean()
    )
    C["MACDC"] = ((dif_s - dea_s) * 2 / daily["close"].replace(0, np.nan)).values

    for w in [5, 10, 12, 20, 26, 60, 120]:
        ema = g_close.transform(lambda x, ww=w: x.ewm(span=ww, adjust=False).mean())
        C[f"EMAC{w}"] = (ema / daily["close"]).values
    logger.info("  MACDC/EMAC [%.1fs]", time.time() - t1)
    t1 = time.time()

    def _atr_all(g):
        hh, ll, cc = g["high"], g["low"], g["close"]
        pc = cc.shift(1)
        tr = pd.concat([(hh - ll).abs(), (hh - pc).abs(), (ll - pc).abs()], axis=1).max(
            axis=1
        )
        atr6 = tr.ewm(alpha=1 / 6, adjust=False, min_periods=6).mean()
        atr14 = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        return pd.DataFrame({"a6": atr6, "a14": atr14}, index=g.index)

    atr = daily.groupby("symbol", group_keys=False).apply(
        _atr_all, include_groups=False
    )
    C["ATR6"] = atr["a6"].values
    C["ATR14"] = atr["a14"].values
    C["ATR6_raw"] = atr["a6"].values
    C["ATR14_raw"] = atr["a14"].values
    logger.info("  ATR [%.1fs]", time.time() - t1)
    t1 = time.time()

    ret = g_close.transform(lambda x: x.pct_change())
    rf = 0.03 / 252
    for w in [20, 60, 120]:
        rw = ret.groupby(daily["symbol"])
        C[f"Variance{w}"] = rw.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=2).var() * 252
        ).values
        C[f"Skewness{w}"] = rw.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=5).skew()
        ).values
        C[f"Kurtosis{w}"] = rw.transform(
            lambda x, ww=w: x.rolling(ww, min_periods=5).kurt()
        ).values
        mn = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).mean())
        sd = rw.transform(lambda x, ww=w: x.rolling(ww, min_periods=2).std()).replace(
            0, np.nan
        )
        C[f"sharpe_ratio_{w}"] = ((mn - rf) / sd * np.sqrt(252)).values
    logger.info("  Statistics [%.1fs]", time.time() - t1)
    t1 = time.time()

    # momentum: 189d window gives corr=0.90 vs 126d (corr=0.86)
    shifted189 = g_close.transform(lambda x: x.shift(189))
    C["momentum"] = ((daily["close"] - shifted189) / shifted189).values
    logger.info("  Momentum [%.1fs]", time.time() - t1)
    t1 = time.time()

    prev_c = g_close.transform(lambda x: x.shift(1)).replace(0, np.nan)
    dr = (daily["high"] - daily["low"]) / prev_c
    C["cumulative_range"] = (
        dr.groupby(daily["symbol"])
        .transform(lambda x: x.rolling(20, min_periods=1).mean())
        .values
    )
    logger.info("  Cumulative Range [%.1fs]", time.time() - t1)
    t1 = time.time()

    def _hist_sig(x):
        return x.pct_change().rolling(126, min_periods=2).std() * np.sqrt(252)

    C["historical_sigma"] = g_close.transform(_hist_sig).values
    logger.info("  Historical Sigma [%.1fs]", time.time() - t1)
    t1 = time.time()

    C["fifty_two_week_close_rank"] = (
        1
        - g_close.transform(
            lambda x: x.rolling(252, min_periods=1).rank(pct=True)
        ).values
    )
    logger.info("  52wk rank [%.1fs]", time.time() - t1)
    t1 = time.time()

    C["money_flow_20"] = g_amt.transform(
        lambda x: x.rolling(20, min_periods=1).sum()
    ).values

    C["close"] = daily["close"].values
    C["open"] = daily["open"].values
    C["high"] = daily["high"].values
    C["low"] = daily["low"].values
    C["volume"] = daily["volume_shares"].values
    C["amount"] = daily["amount"].values

    C["average_share_turnover_annual"] = g_tr.transform(
        lambda x: x.rolling(252, min_periods=1).mean()
    ).values
    C["share_turnover_monthly"] = g_tr.transform(
        lambda x: x.rolling(21, min_periods=1).mean()
    ).values
    C["turnover_volatility"] = g_tr.transform(
        lambda x: x.rolling(20, min_periods=2).std()
    ).values
    logger.info("  Turnover/MoneyFlow [%.1fs]", time.time() - t1)
    t1 = time.time()

    tp = (daily["high"] + daily["low"] + daily["close"]) / 3
    tp_g = tp.groupby(daily["symbol"])
    for w in [10, 15, 20, 88]:

        def _cci(x, ww=w):
            sma = x.rolling(ww, min_periods=ww).mean()

            def _mad(y):
                center = y.mean()
                return np.abs(y - center).mean()

            mad = x.rolling(ww, min_periods=ww).apply(_mad, raw=True)
            denom = 0.015 * mad.replace(0, np.nan)
            return (x - sma) / denom

        C[f"CCI{w}"] = tp_g.transform(_cci).values
    logger.info("  CCI [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [6, 12, 24]:
        c_g = daily["close"].groupby(daily["symbol"])

        def _plrc_norm(x, ww=w):
            def _norm_slope(y):
                if len(y) < ww:
                    return np.nan
                my = np.mean(y)
                if np.abs(my) < 1e-10:
                    return np.nan
                y_norm = y / my
                t = np.arange(len(y_norm))
                return np.polyfit(t, y_norm, 1)[0]

            return x.rolling(ww, min_periods=ww).apply(_norm_slope, raw=True)

        C[f"PLRC{w}"] = c_g.transform(_plrc_norm).values
    logger.info("  PLRC [%.1fs]", time.time() - t1)
    t1 = time.time()

    for w in [25]:

        def _aroon_group(g):
            h = g["high"].values
            l = g["low"].values
            n = len(h)
            up = np.full(n, np.nan)
            dn = np.full(n, np.nan)
            for i in range(w - 1, n):
                up[i] = (w - (w - 1 - np.argmax(h[i - w + 1 : i + 1]))) / w * 100
                dn[i] = (w - (w - 1 - np.argmin(l[i - w + 1 : i + 1]))) / w * 100
            return pd.DataFrame({"arron_up": up, "arron_down": dn}, index=g.index)

        ar = daily.groupby("symbol", group_keys=False).apply(
            _aroon_group, include_groups=False
        )
        C["arron_up_25"] = ar["arron_up"].values
        C["arron_down_25"] = ar["arron_down"].values
    logger.info("  Aroon [%.1fs]", time.time() - t1)
    t1 = time.time()

    logger.info(
        "Pre-computation done! %d column groups [%.1fs]", len(C), time.time() - t_total
    )
    return daily, C


def backfill_date(
    date_str: str,
    daily: pd.DataFrame,
    C: dict,
    factor_cache_dir: Path,
) -> dict:
    """对单个日期执行回填"""
    t1 = time.time()
    parquet_path = factor_cache_dir / date_str[:4] / date_str / "factors.parquet"
    if not parquet_path.exists():
        return {"date": date_str, "status": "skipped", "reason": "no_parquet"}

    lock_path = factor_cache_dir / date_str[:4] / date_str / "_backfill.lock"
    if lock_path.exists():
        lock_mtime = os.path.getmtime(lock_path)
        if time.time() - lock_mtime < 300:
            logger.warning("[%s] Another process is writing, skip", date_str)
            return {"date": date_str, "status": "skipped", "reason": "locked"}

    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.touch()

    try:
        df = pd.read_parquet(parquet_path)
        our_cols = set(df.columns) - {"date", "symbol"}
        target_mask = daily["date"] == date_str
        data = {"date": date_str, "symbol": daily.loc[target_mask, "symbol"].values}
        data.update(
            {col_name: col_vals[target_mask.values] for col_name, col_vals in C.items()}
        )
        res = pd.DataFrame(data)

        added_alias = 0
        our_lower = {c.lower().replace("_", ""): c for c in our_cols}
        new_cols = {}
        for c in sorted(res.columns):
            if c in ("date", "symbol"):
                continue
            cl = c.lower().replace("_", "")
            if c not in df.columns and cl in our_lower and our_lower[cl] in df.columns:
                new_cols[c] = df[our_lower[cl]].copy()
                added_alias += 1

        overwritten = 0
        added_batch = 0
        for col in sorted(res.columns):
            if col in ("date", "symbol"):
                continue
            merge_map = res.set_index("symbol")[col].to_dict()
            new_vals = df["symbol"].map(merge_map)
            if col in df.columns:
                new_cols[col] = new_vals.where(new_vals.notna(), df[col])
                overwritten += 1
            else:
                new_cols[col] = new_vals
                added_batch += 1

        if new_cols:
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
            df = df.loc[:, ~df.columns.duplicated(keep="last")]

        if added_alias > 0 or added_batch > 0 or overwritten > 0:
            store = FactorStore(factor_cache_dir)
            df, _ = store.merge_and_write(date_str, df, force=False)

        final_cols = set(df.columns) - {"date", "symbol"}
        logger.info(
            "Date %s: +%d alias, +%d batch, %d overwritten, %d total cols [%.1fs]",
            date_str,
            added_alias,
            added_batch,
            overwritten,
            len(final_cols),
            time.time() - t1,
        )
        return {
            "date": date_str,
            "status": "ok",
            "added_alias": added_alias,
            "added_batch": added_batch,
            "overwritten": overwritten,
            "total_cols": len(final_cols),
        }
    finally:
        if lock_path.exists():
            os.remove(lock_path)


def run_backfill(
    dates: list[str],
    factor_cache_dir: Path | None = None,
    symbols: list[str] | None = None,
):
    """运行批处理回填

    Parameters
    ----------
    dates : list[str]
        要回填的日期列表
    factor_cache_dir : Path | None
        因子缓存目录
    symbols : list[str] | None
        要处理的股票列表，默认使用商业指数成分股（约900支）
    """
    if factor_cache_dir is None:
        factor_cache_dir = CACHE_DIR / "factors"

    # 如果没有指定 symbols，使用商业指数成分股
    if symbols is None:
        from .runner import get_commercial_symbols

        symbols = get_commercial_symbols()
        logger.info("Using %d commercial symbols", len(symbols))

    daily, C = _precompute_batch_columns(dates, symbols=symbols)

    # 预先创建因子文件（只包含日期和股票代码）
    from ..core.cache import FactorStore

    store = FactorStore(factor_cache_dir)
    for date_str in dates:
        parquet_path = factor_cache_dir / date_str[:4] / date_str / "factors.parquet"
        if not parquet_path.exists():
            target_mask = daily["date"] == date_str
            syms = daily.loc[target_mask, "symbol"].unique()
            df = pd.DataFrame({"date": date_str, "symbol": syms})
            store.merge_and_write(date_str, df, force=True)

    results = []
    for date_str in dates:
        result = backfill_date(date_str, daily, C, factor_cache_dir)
        results.append(result)

    ok = sum(1 for r in results if r["status"] == "ok")
    skipped = sum(1 for r in results if r["status"] == "skipped")
    logger.info("Backfill done: %d ok, %d skipped / %d total", ok, skipped, len(dates))
    return {"ok": ok, "skipped": skipped, "total": len(dates), "results": results}


def run_sequential_backfill(
    dates: list[str] | None = None,
    symbols: list[str] | None = None,
    end_date: str = "2026-05-04",
    preload_session: bool = True,
    retries: int = 0,
    factor_names: list[str] | None = None,
    skip_factors: set[str] | None = None,
    force: bool = False,
) -> dict:
    """Sequential backfill using FactorComputer — one date at a time.

    If dates is None, auto-discovers all trading dates from market data
    that have missing or incomplete factor cache.

    Parameters
    ----------
    dates : list of str, optional
        Specific dates to process (YYYY-MM-DD). Auto-discover if None.
    symbols : list of str, optional
        Symbols to process. Uses commercial symbols if None.
    end_date : str
        End date for SessionDataSource preload.
    preload_session : bool
        Whether to preload SessionDataSource (faster but uses more memory).

    Returns
    -------
    dict with keys: processed, skipped, failed, total_time
    """
    import duckdb
    import pyarrow.parquet as pq

    _require_iso_date(end_date, "end_date")

    from ..core.cache import FactorStore as _FactorStore
    from ..core.config import CACHE_DIR as _BACKFILL_CACHE_DIR
    from ..data.abstract_data_source import DataSourceContext as _DataSourceContext
    from ..data.session_cache import SessionDataSource as _SessionDataSource
    from ..factors.base import FactorRegistry as _FactorRegistry
    from .computer import FactorComputer as _FactorComputer
    from .config import POSTPROCESS as _POSTPROCESS
    from .data import init_data_source as _init_data_source
    from .raw_formatter import format_raw_data as _format_raw_data
    from .runner import get_commercial_symbols as _get_commercial_symbols

    if symbols is None:
        symbols = _get_commercial_symbols()

    # 确定要计算的因子列表
    if factor_names is not None:
        all_factors = factor_names
    else:
        all_factors = [
            f
            for f in _FactorRegistry.list_factors()
            if _FactorRegistry.get(f).category not in ("intraday", "northbound")
        ]

    # 跳过指定的慢因子
    if skip_factors:
        all_factors = [f for f in all_factors if f not in skip_factors]

    core_f = all_factors

    if dates is None:
        con = duckdb.connect()
        try:
            path_glob = str(
                _BACKFILL_CACHE_DIR / "market_data" / "daily" / "stock_daily" / "**"
            )
            dates_raw = con.execute(
                "SELECT DISTINCT date::VARCHAR FROM '{}' WHERE date >= '{}' ORDER BY date".format(
                    _escape_sql_str(path_glob + "/*.parquet"),
                    _escape_sql_str("2022-06-23"),
                )
            ).fetchall()
        finally:
            con.close()
        all_dates = [r[0] for r in dates_raw]

        todo = []
        for d in all_dates:
            fp = FACTOR_CACHE_DIR / d[:4] / d / "factors.parquet"
            if not force and fp.exists():
                try:
                    cols = set(pq.read_schema(str(fp)).names)
                    existing = len([c for c in cols if c not in ("date", "symbol")])
                    if existing >= len(core_f):
                        continue
                except Exception:
                    pass
            todo.append(d)
        todo.reverse()
    else:
        # 当指定日期列表时，使用 force 逻辑（不检查现有数据）
        todo = sorted(_require_iso_date(d, "dates") for d in dates)
        if force:
            # force 模式下，先删除已存在的文件
            for d in todo:
                fp = FACTOR_CACHE_DIR / d[:4] / d / "factors.parquet"
                if fp.exists():
                    fp.unlink()
                    logger.info("Force removed: %s", fp)

    if preload_session and todo:
        base_ds = _init_data_source(str(_BACKFILL_CACHE_DIR / "market_data"))
        t0 = time.time()
        session = _SessionDataSource(base_ds, symbols, end_date=end_date)
        _DataSourceContext.set_data_source(session)
        logger.info("SessionDataSource preloaded in %.0fs", time.time() - t0)

    store = _FactorStore(FACTOR_CACHE_DIR)
    t_all = time.time()
    processed = 0
    skipped = 0
    failed = 0

    for idx, date in enumerate(todo):
        fp = FACTOR_CACHE_DIR / date[:4] / date / "factors.parquet"
        if fp.exists():
            try:
                cols = set(pq.read_schema(str(fp)).names)
                existing = len([c for c in cols if c not in ("date", "symbol")])
                if existing >= len(core_f):
                    skipped += 1
                    continue
            except Exception:
                pass

        t0 = time.time()
        try:
            computer = _FactorComputer(factor_names=core_f, postprocess=_POSTPROCESS)
            result = computer.compute(date, symbols, retries=retries)
            raw_df = _format_raw_data(date, symbols)
            combined = (
                result.df.merge(raw_df, on=["date", "symbol"], how="left")
                if not raw_df.empty
                else result.df
            )
            store.merge_and_write(
                date, combined, {"factor_count": len(combined.columns) - 2}
            )
            elapsed = time.time() - t0
            logger.info(
                "[%d/%d] %s: %.0fs %drows %dcols",
                idx + 1,
                len(todo),
                date,
                elapsed,
                len(combined),
                len(combined.columns) - 2,
            )
            processed += 1
        except Exception as e:
            elapsed = time.time() - t0
            logger.warning("Backfill failed for %s: %s", date, e)
            failed += 1

    total_elapsed = time.time() - t_all
    logger.info(
        "Sequential backfill done: %d processed, %d skipped, %d failed in %.0fs",
        processed,
        skipped,
        failed,
        total_elapsed,
    )
    return {
        "processed": processed,
        "skipped": skipped,
        "failed": failed,
        "total_time": total_elapsed,
    }


def run_batch_backfill(
    start_date: str = "2026-02-08",
    end_date: str = "2026-05-08",
    batch_size: int = 200,
    retries: int = 0,
    dry_run: bool = False,
    output_dir: Path | None = None,
    factor_names: list[str] | None = None,
    factor_category: str | None = None,
    data_dir: Path | None = None,
    skip_factors: set[str] | None = None,
) -> dict:
    """Batch backfill — process symbols in batches to reduce memory usage.

    Divides symbols into batches of ``batch_size``, preloads a fresh
    SessionDataSource per batch, then computes all factors date-by-date.

    Parameters
    ----------
    start_date : str
        Start date (YYYY-MM-DD).
    end_date : str
        End date (YYYY-MM-DD).
    batch_size : int
        Number of symbols per batch.
    dry_run : bool
        If True, only print what would be done without computing.
    output_dir : Path, optional
        Custom output directory for factors. Defaults to FACTOR_CACHE_DIR.
    factor_names : list of str, optional
        Specific factor names to compute. If provided, only these factors
        will be computed (ignores factor_category if both provided).
    factor_category : str, optional
        Filter factors by category (e.g., "guosheng", "technical").
        Only used if factor_names is not provided.
    data_dir : Path, optional
        Custom market data directory. Defaults to CACHE_DIR / "market_data".

    Returns
    -------
    dict with keys: dates, batches, total_time
    """
    import gc

    import duckdb
    import pyarrow.parquet as pq

    from ..core.cache import FactorStore as _FactorStore
    from ..core.config import CACHE_DIR as _BATCH_CACHE_DIR
    from ..data.abstract_data_source import DataSourceContext as _DataSourceContext
    from ..data.session_cache import SessionDataSource as _SessionDataSource
    from ..factors.base import FactorRegistry as _FactorRegistry
    from .computer import FactorComputer as _FactorComputer
    from .config import POSTPROCESS as _POSTPROCESS
    from .data import init_data_source as _init_data_source
    from .raw_formatter import format_raw_data as _format_raw_data
    from .runner import get_commercial_symbols as _get_commercial_symbols

    symbols = _get_commercial_symbols()
    sym_batches = [
        symbols[i : i + batch_size] for i in range(0, len(symbols), batch_size)
    ]

    start_date = _require_iso_date(start_date, "start_date")
    end_date = _require_iso_date(end_date, "end_date")

    # Use custom data directory if provided
    # data_dir should be the full path to market_data (e.g., CACHE_DIR / "market_data")
    _market_data_dir = data_dir if data_dir is not None else _BATCH_CACHE_DIR / "market_data"
    output_cache_dir = output_dir if output_dir is not None else FACTOR_CACHE_DIR

    con = duckdb.connect()
    try:
        path_glob = str(
            _market_data_dir / "daily" / "stock_daily" / "**"
        )
        dates = [
            r[0]
            for r in con.execute(
                "SELECT DISTINCT date::VARCHAR FROM '{}' WHERE date >= '{}' AND date <= '{}' ORDER BY date".format(
                    _escape_sql_str(path_glob + "/*.parquet"),
                    _escape_sql_str(start_date),
                    _escape_sql_str(end_date),
                )
            ).fetchall()
        ]
    finally:
        con.close()

    todo = []
    for d in dates:
        fp = output_cache_dir / d[:4] / d / "factors.parquet"
        if fp.exists():
            try:
                pf = pq.ParquetFile(str(fp))
                cols = set(pf.schema.names)
                has_raw = any(c.startswith("raw_") for c in cols)
                f_cols = len(
                    [
                        c
                        for c in cols
                        if c not in ("date", "symbol") and not c.startswith("raw_")
                    ]
                )
                row_count = pf.metadata.num_rows
                if has_raw and f_cols >= 600 and row_count >= 900:
                    continue
            except Exception:
                pass
        todo.append(d)

    if dry_run:
        logger.info(
            "[DRY RUN] Batch backfill: %d dates (%s ~ %s), %d symbol batches",
            len(todo),
            todo[0] if todo else "N/A",
            todo[-1] if todo else "N/A",
            (len(symbols) + batch_size - 1) // batch_size,
        )
        return {
            "dates": len(todo),
            "batches": (len(symbols) + batch_size - 1) // batch_size,
            "total_time": 0,
        }

    if factor_names is not None:
        all_factors = factor_names
    elif factor_category is not None:
        all_factors = [
            f
            for f in _FactorRegistry.list_factors(category=factor_category)
            if not f.startswith("alpha")
            and not f.startswith("ai_")
            and not f.startswith("qlib_alpha")
        ]
    else:
        all_factors = [
            f
            for f in _FactorRegistry.list_factors()
            if not f.startswith("alpha")
            and not f.startswith("ai_")
            and not f.startswith("qlib_alpha")
            and _FactorRegistry.get(f).category != "northbound"
        ]

    # 跳过指定的慢因子
    if skip_factors:
        all_factors = [f for f in all_factors if f not in skip_factors]

    base_ds = _init_data_source(str(_market_data_dir))
    store = _FactorStore(output_cache_dir)
    t_all = time.time()

    for bi, syms in enumerate(sym_batches):
        batch_t0 = time.time()
        gc.collect()
        session = _SessionDataSource(base_ds, syms, end_date=end_date)
        _DataSourceContext.set_data_source(session)

        for i, date in enumerate(todo):
            date_t0 = time.time()
            try:
                computer = _FactorComputer(
                    factor_names=all_factors, postprocess=_POSTPROCESS
                )
                result = computer.compute(date, syms, retries=retries)
                if result.df.empty:
                    continue
                raw_df = _format_raw_data(date, syms)
                combined = (
                    result.df.merge(raw_df, on=["date", "symbol"], how="left")
                    if not raw_df.empty
                    else result.df
                )
                merged, _ = store.merge_and_write(
                    date,
                    combined,
                    force=False,
                    on=["date", "symbol"],
                    preserve_old=["date", "symbol"],
                )
                elapsed = time.time() - date_t0
                n_factor = len(
                    [
                        c
                        for c in merged.columns
                        if c not in ("date", "symbol") and not c.startswith("raw_")
                    ]
                )
                logger.info(
                    "[b%d][%d/%d] %s: %drows, %dfactors, %.0fs",
                    bi + 1,
                    i + 1,
                    len(todo),
                    date,
                    len(merged),
                    n_factor,
                    elapsed,
                )
            except Exception as e:
                logger.warning(
                    "[b%d][%d/%d] %s: ERROR %s", bi + 1, i + 1, len(todo), date, e
                )

        _DataSourceContext.set_data_source(base_ds)

    total = time.time() - t_all
    logger.info(
        "Batch backfill done: %d dates x %d batches in %.0fs",
        len(todo),
        len(sym_batches),
        total,
    )
    return {"dates": len(todo), "batches": len(sym_batches), "total_time": total}
