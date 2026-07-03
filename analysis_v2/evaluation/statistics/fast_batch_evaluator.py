"""
Fast pre-screen / sampling path for the main evaluation pipeline.

Role: quickly compute IC across a large factor pool to surface candidates,
then route promising factors to UnifiedEvaluator for full Gate-based evaluation.

IC implementation sourced from analysis_v2.core.ic_core (single source of truth).
Full evaluation entry: analysis_v2.evaluation.reporting.unified.UnifiedEvaluator
"""
from __future__ import annotations

import glob
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger("factor_pool")


from analysis_v2.core import ic_core
from analysis_v2.core.metrics import annualized_return, max_drawdown
def load_raw_data(cache_dir, start, end):
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

    sdirs = sorted(glob.glob(str(base / "stock_daily" / "date=*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    dfs = []
    for d in sdirs:
        for fname in ("data_0.parquet", "data.parquet"):
            f = os.path.join(d, fname)
            if os.path.exists(f):
                date_str = d.split("date=")[1]
                try:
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
                            "adjust",
                        ],
                    )
                except Exception:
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
        ohlcv["symbol"] = ohlcv["symbol"].str.lower()
        # Filter to one adjust type — prefer qfq, fall back to none.
        # Both qfq and none produce identical pct_change() returns.
        if "adjust" in ohlcv.columns:
           before = len(ohlcv)
           adj_counts = ohlcv["adjust"].value_counts()
           if adj_counts.get("qfq", 0) > 0:
               ohlcv = ohlcv[ohlcv["adjust"] == "qfq"]
               logger.info(f"Filtered stock_daily to qfq: {len(ohlcv)}/{before} rows")
           elif adj_counts.get("none", 0) > 0:
               ohlcv = ohlcv[ohlcv["adjust"] == "none"]
               logger.info(f"Using adjust=none (qfq unavailable): {len(ohlcv)}/{before} rows")
           else:
               logger.warning(f"Unexpected adjust types in stock_daily: {dict(adj_counts)}")
        # Drop any residual duplicates before pivot
        dedup = ohlcv.duplicated(subset=["date", "symbol"]).sum()
        if dedup:
            logger.warning(f"Dropping {dedup} duplicate (date, symbol) rows")
            ohlcv = ohlcv.drop_duplicates(subset=["date", "symbol"])
        logger.info(
            f"OHLCV: {len(ohlcv)} rows, {ohlcv['symbol'].nunique()} syms, {ohlcv['date'].nunique()} days ({time.time() - t0:.1f}s)"
        )

    vdirs = sorted(glob.glob(str(base / "stock_valuation" / "date=*")))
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
                    fpath,
                    columns=[
                        "symbol",
                        "pe_ratio",
                        "market_cap",
                        "circulating_market_cap",
                    ],
                )
                df["date"] = date_str
                vdfs.append(df)
                break
    val = pd.concat(vdfs, ignore_index=True) if vdfs else None
    if val is not None and not val.empty:
        val["symbol"] = val["symbol"].str.lower()
    logger.info(f"Valuation: {len(val) if val is not None else 0} rows")

    def pivot(df, col):
        result = (
            df.pivot(index="date", columns="symbol", values=col)
            .sort_index()
            .astype(float)
        )
        result.index = pd.to_datetime(result.index)
        return result
    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")

    # PIT universe: per-date top 800 by rolling 60d ADV; union across dates
    adv = a.rolling(60, min_periods=20).mean()
    top_mask = adv.rank(axis=1, ascending=False) <= 800
    trading_symbols = top_mask.any(axis=0)
    trading_symbols = set(trading_symbols[trading_symbols].index) & set(c.columns) & set(o.columns) & set(h.columns) & set(l.columns) & set(v.columns) & set(a.columns)
    c, o, h, l, v, a = [x[sorted(trading_symbols & set(x.columns))] for x in [c, o, h, l, v, a]]

    rets = c.pct_change().shift(-1)
    concurrent_rets = c.pct_change()  # clean (no look-ahead) for factor construction

    pe = None
    mc = None
    if val is not None:
        pe = (
            pivot(val, "pe_ratio")[
                c.columns.intersection(pivot(val, "pe_ratio").columns)
            ]
            if "pe_ratio" in val.columns
            else None
        )
        mc = (
            pivot(val, "market_cap")[
                c.columns.intersection(pivot(val, "market_cap").columns)
            ]
            if "market_cap" in val.columns
            else None
        )

    logger.info(
        f"Aligned: {len(c)} days x{c.shape[1]} stocks ({time.time() - t0:.1f}s)"
    )
    return c, o, h, l, v, a, rets, concurrent_rets, pe, mc


def make_factors(c, o, h, l, v, a, pe, mc):
    t0 = time.time()
    rets = c.pct_change()
    log_ret = np.log(c / c.shift(1))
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
    reg("dvol_20", (a / a.rolling(20, min_periods=10).mean()))
    reg("vma_20", (v / v.rolling(20, min_periods=10).mean()))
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
    tr1 = h.values - l.values
    tr2 = np.abs(h.values - c.shift(1).values)
    tr3 = np.abs(l.values - c.shift(1).values)
    tr = pd.DataFrame(
        np.maximum(np.maximum(tr1, tr2), tr3), index=h.index, columns=h.columns
    )
    reg("atr_14", tr.ewm(alpha=1 / 14, adjust=False).mean())
    reg("atr_6", tr.ewm(alpha=1 / 6, adjust=False).mean())

    for w in [3, 5, 10, 20, 60, 120]:
        reg(f"momentum_{w}", c.pct_change(w))
    for w in [6, 12, 20, 60]:
        reg(f"roc_{w}", c.pct_change(w))

    for w in [6, 14, 20]:
        g = rets.where(rets > 0, 0).rolling(w).mean()
        l2 = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        reg(f"rsi_{w}", (100 - 100 / (1 + safe_div(g, l2))).fillna(50))

    for w, name in [(9, "9"), (14, "14")]:
        hh, ll = h.rolling(w).max(), l.rolling(w).min()
        rsv = safe_div(c - ll, hh - ll) * 100
        k = rsv.ewm(com=2).mean().fillna(50)
        d = k.ewm(com=2).mean().fillna(50)
        reg(f"kdj_k_{name}", k)
        reg(f"kdj_d_{name}", d)
        reg(f"kdj_j_{name}", (3 * k - 2 * d).fillna(50))

    for w in [20, 60]:
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        reg(f"boll_upper_{w}", ma + 2 * std)
        reg(f"boll_mid_{w}", ma)
        reg(f"boll_lower_{w}", ma - 2 * std)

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

    hl = h - l
    hl_s = hl.replace(0, np.nan)
    body = abs(c - o)
    reg("body_ratio", safe_div(body, hl))
    reg("upper_shadow", safe_div(h - np.maximum(c, o), hl))
    reg("lower_shadow", safe_div(np.minimum(c, o) - l, hl))
    reg("close_location", safe_div(c - l, hl))

    for w in [1, 5, 10, 20]:
        reg(f"log_return_{w}", log_ret.rolling(w).sum())
        reg(f"return_{w}", c.pct_change(w))

    for w in [20, 60, 120]:
        reg(f"skew_{w}", rets.rolling(w, min_periods=max(10, w // 3)).skew())
        reg(f"kurt_{w}", rets.rolling(w, min_periods=max(10, w // 3)).kurt())

    for w in [20, 60]:
        trend = (c - c.shift(w)).abs()
        noise = c.diff().abs().rolling(w).sum()
        reg(f"efficiency_ratio_{w}", safe_div(trend, noise))

    tp2 = (h + l + c) / 3
    sma_tp = tp2.rolling(20).mean()
    mad_tp = tp2.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    reg("cci_20", safe_div(tp2 - sma_tp, 0.015 * mad_tp))

    vol_chg = np.log(v / v.shift(1)).fillna(0)
    reg("corr_cv_20", log_ret.rolling(20).corr(vol_chg))
    reg("corr_cv_60", log_ret.rolling(60).corr(vol_chg))

    for w in [20, 60, 120]:
        reg(f"sharpe_{w}", safe_div(rets.rolling(w).mean(), rets.rolling(w).std()))

    def aroon(high, low, w):
        up = high.rolling(w).apply(
            lambda x: (w - 1 - x.values.argmax()) / (w - 1) * 100
            if len(x) == w
            else np.nan,
            raw=False,
        )
        dn = low.rolling(w).apply(
            lambda x: (w - 1 - x.values.argmin()) / (w - 1) * 100
            if len(x) == w
            else np.nan,
            raw=False,
        )
        return up, dn

    for w in [14, 25]:
        au, ad = aroon(c, c, w)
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

    avg_v = v.rolling(20).mean()
    reg("vol_ratio_20", safe_div(v, avg_v))
    reg("turnover_ratio", safe_div(v, v.rolling(252).mean()))

    if pe is not None:
        reg("pe_inv", (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)))
        reg("pe_log", np.log(pe.replace(0, np.nan).clip(lower=1)))

    logger.info(f"Built {len(panels)} factor panels ({time.time() - t0:.1f}s)")
    return panels


def fast_ic_eval(panels, rets, min_dates=20, min_stocks=50):
    t0 = time.time()
    records = []
    names = sorted(panels.keys())

    for idx, name in enumerate(names):
        fp = panels[name]
        # Skip non-DataFrame values (e.g. internal tracking flags like __growth_rebuilt)
        if not isinstance(fp, (pd.DataFrame, pd.Series)):
            continue
        # Defensive: composite factors (e.g. defense_composite) are Series.
        # Promote to 1-column DataFrame so downstream .columns / .shape[1] work.
        if isinstance(fp, pd.Series):
            fp = fp.to_frame(name)
        common_d = fp.index.intersection(rets.index)
        common_s = fp.columns.intersection(rets.columns)
        if len(common_d) < min_dates or len(common_s) < min_stocks:
            continue
        f = fp.loc[common_d, common_s]
        r = rets.loc[common_d, common_s]

        # Skip if all-NaN (common with cached factors that do not align with eval period)
        if f.isna().all().all():
            continue
        if f.notna().sum().sum() < min_stocks:
            continue


        # Market-level detection: per-row std ~ 0 means every stock carries
        # the same value on a given date (sector rotation strength, fund
        # flow aggregate, etc.). For these we evaluate against the equal-
        # weight market return instead of per-stock rank-IC.
        per_row_std = f.std(axis=1)
        per_row_mean = f.abs().mean(axis=1).replace(0, np.nan)
        is_market_level = bool(
            per_row_mean.notna().any() and
            (per_row_std / per_row_mean).fillna(0).median() < 1e-6
        )
        level = "market" if is_market_level else "stock"

        if is_market_level:
            f_daily = f.mean(axis=1)
            market_ret = r.mean(axis=1)
            f_daily, market_ret = f_daily.align(market_ret, join="inner")
            valid = f_daily.notna() & market_ret.notna()
            f_daily = f_daily[valid]
            market_ret = market_ret[valid]
            if len(f_daily) < 60:
                continue
            win = 60
            rank_ic = pd.Series([
                f_daily.iloc[i - win:i].rank().corr(
                    market_ret.iloc[i - win:i].rank())
                for i in range(win, len(f_daily) + 1)
            ], index=f_daily.index[win - 1:])
            rank_ic = rank_ic.dropna()
        else:
            rank_ic = ic_core.cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()

        if len(rank_ic) < min_dates:
            continue

        ic_mean = ic_core.ic_mean(rank_ic)
        ic_std = ic_core.ic_std(rank_ic)
        ic_ir = ic_core.ic_ir(rank_ic)
        ic_pos = ic_core.ic_positive_ratio(rank_ic)
        ic_pval = ic_core.ic_significance(rank_ic)
        ic_decay = ic_core.ic_decay(rank_ic)

        try:
            q = f.rank(axis=1, pct=True)
            q1_mask = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
            q5_mask = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
            q1_ret = (r * q1_mask).sum(axis=1) / q1_mask.sum(axis=1)
            q5_ret = (r * q5_mask).sum(axis=1) / q5_mask.sum(axis=1)
            spread = (q5_ret - q1_ret).dropna()
            if len(spread) == 0:
                spr_mean = 0.0
                spr_ann = 0.0
                spr_t = 0.0
                max_dd = 0.0
                raise ValueError("empty spread")
            spr_mean = float(spread.mean())
            spr_ann = annualized_return(spread, 252)
            spr_t = (
                float(spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread))))
                if len(spread) > 1 and spread.std() > 1e-10
                else 0.0
            )
            max_dd = max_drawdown(spread)
        except Exception:
            spr_mean = spr_ann = spr_t = max_dd = 0.0

        roll_ic_std = (
            float(rank_ic.rolling(60).std().mean())
            if len(rank_ic) >= 60
            else float(rank_ic.std())
        )

        pos_mean = f.abs().mean(axis=1).mean()
        turnover = (
            float(f.diff().abs().mean(axis=1).mean() / pos_mean)
            if pos_mean > 1e-10
            else 0.0
        )

        # Guard against NaN propagation (streak/event factors -> empty spread)
        _spr = 0.0 if np.isnan(spr_mean) else abs(spr_mean) * 10000 * 0.20
        _ic = 0.0 if np.isnan(ic_mean) else abs(ic_mean) * 200 * 0.35
        _ir = 0.0 if np.isnan(ic_ir) else abs(ic_ir) / 0.3 * 100 * 0.30
        _ri = 0.0 if np.isnan(roll_ic_std) else max(0, 100 - roll_ic_std * 200) * 0.15
        score = min(
            100,
            max(
                0,
                _ic + _ir + _spr + _ri,
            ),
        )

        records.append(
            {
                "factor": name,
                "n_dates": len(rank_ic),
                "n_stocks": f.shape[1],
                "ic_mean": ic_mean,
                "ic_std": ic_std,
                "ic_ir": ic_ir,
                "ic_pos_ratio": ic_pos,
                "ic_pvalue": round(ic_pval, 6),
                "ic_decay": ic_decay,
                "spread_return": spr_mean,
                "annualized_spread": spr_ann,
                "spread_t_stat": spr_t,
                "max_drawdown": max_dd,
                "turnover": turnover,
                "score": score,
            }
        )

        if (idx + 1) % 50 == 0:
            logger.info(
                f"  [{idx + 1}/{len(names)}] {name}: IC={ic_mean:.4f} IR={ic_ir:.4f} ({time.time() - t0:.0f}s)"
            )

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values("score", ascending=False).reset_index(drop=True)
    logger.info(f"Evaluated {len(df)} factors ({time.time() - t0:.1f}s total)")
    return df




def candidates_to_unified(
    result: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    rets: pd.DataFrame,
    top_n: int = 20,
    **ue_kwargs,
):
    """Route top candidates from fast_ic_eval to UnifiedEvaluator for full Gate evaluation.

    Returns a list of (row_dict, FactorCertificate) tuples for the top-N candidates.

    Args:
        result: DataFrame returned by fast_ic_eval(), sorted by score descending.
        panels: {name: panel} dict from make_factors() or _load_cached_factors().
        rets: Forward returns panel aligned with factor panels.
        top_n: Number of top candidates to route.
        **ue_kwargs: Passed to UnifiedEvaluator.evaluate().
    """
    from analysis_v2.evaluation.unified_types import FactorCertificate, FactorSpec
    from analysis_v2.evaluation.reporting.unified import UnifiedEvaluator

    candidates = result.head(top_n)
    ue = UnifiedEvaluator()
    certificates: list[tuple[dict, FactorCertificate]] = []

    for _, row in candidates.iterrows():
        name = row.get("factor", "")
        panel = panels.get(name)
        if panel is None:
            logger.warning("candidates_to_unified: panel for %r not found, skipping", name)
            continue
        try:
            spec = FactorSpec(
                name=name,
                panel=panel,
                meta={"ic_mean": row.get("ic_mean", 0.0), "ic_ir": row.get("ic_ir", 0.0)},
            )
            cert = ue.evaluate(spec, returns=rets, **ue_kwargs)
            certificates.append((row.to_dict(), cert))
            logger.info(
                "Route %s: status=%s score=%.2f gates=%d",
                name, cert.status, cert.score, len(cert.gates),
            )
        except Exception:
            logger.warning("candidates_to_unified: UnifiedEvaluator failed for %r", name, exc_info=True)

    return certificates


def _load_cached_factors(cache_dir, c, panels, start_date=None, end_date=None):
    base = Path(cache_dir) / "factors"
    if not base.exists():
        return panels

    all_fp = sorted(glob.glob(str(base / "**/factors.parquet"), recursive=True))
    all_fp += sorted(glob.glob(str(base / "**/factors_*.parquet"), recursive=True))

    if start_date and end_date:
        s_dt = pd.to_datetime(start_date)
        e_dt = pd.to_datetime(end_date)
        filtered_fp = []
        for f in all_fp:
            fdate_str = Path(f).parent.name
            try:
                fdate = pd.to_datetime(fdate_str)
                if s_dt <= fdate <= e_dt:
                    filtered_fp.append(f)
            except Exception:
                filtered_fp.append(f)
        all_fp = filtered_fp

    logger.info(
        f"Found {len(all_fp)} cached factor files (date-filtered to {start_date}~{end_date})"
    )
    fdfs = []
    for f in sorted(all_fp):
        try:
            fdfs.append(pd.read_parquet(f))
        except Exception:
            pass
    if fdfs:
        fdf = pd.concat(fdfs, ignore_index=True).drop_duplicates(
            subset=["date", "symbol"]
        )
        # Normalize symbol case to lowercase before pivoting (avoids case mismatch
        # where both 000001.SZ and 000001.sz exist as separate columns)
        fdf["symbol"] = fdf["symbol"].str.lower()
        if start_date and end_date:
            fdf["date"] = pd.to_datetime(fdf["date"])
            fdf = fdf[
                (fdf["date"] >= pd.to_datetime(start_date))
                & (fdf["date"] <= pd.to_datetime(end_date))
            ]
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
            if col not in panels or (isinstance(panels.get(col), pd.DataFrame) and panels[col].notna().sum().sum() == 0):
                # Overwrite if panel missing or entirely NaN (stale cached panel)
                # This ensures yoy_* factors from financials get rebuilt when cached
                # NaN-only panels exist from a previous partial run
                pivot = fdf.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
                pivot.index = pd.to_datetime(pivot.index)
                pivot = pivot.reindex(index=c.index, columns=c.columns)
                panels[col] = pivot
        logger.info(f"Added {len(cached_cols)} cached factors ({len(panels)} total)")
    return panels


def run_factor_pool(
    cache_dir: str = "data_cache",
    start_date: str = "2025-05-01",
    end_date: str = "2026-04-30",
    min_dates: int = 20,
    min_stocks: int = 50,
    output_dir: str | None = None,
    route_candidates: bool = False,
    top_n: int = 20,
    **ue_kwargs,
) -> pd.DataFrame:
    if output_dir:
        out_dir = Path(output_dir)
    else:
        from analysis_v2.core.config import TEMP_DIR

        out_dir = TEMP_DIR / "evaluation" / "factor_pool_scan"
    os.makedirs(out_dir, exist_ok=True)

    logger.info("Loading raw data...")
    c, o, h, l, v, a, rets, _, pe, mc = load_raw_data(cache_dir, start_date, end_date)

    logger.info("Building factors...")
    panels = make_factors(c, o, h, l, v, a, pe, mc)

    logger.info("Loading cached factor parquets...")
    panels = _load_cached_factors(cache_dir, c, panels, start_date, end_date)

    logger.info(f"Total factor panels to evaluate: {len(panels)}")

    result = fast_ic_eval(panels, rets, min_dates, min_stocks)

    result.to_csv(f"{out_dir}/all_factors_ic.csv", index=False)
    logger.info(f"Saved to {out_dir}/all_factors_ic.csv")

    candidates = result[result.ic_ir.abs() > 0.05].copy()
    candidates.to_csv(f"{out_dir}/candidates_icir_0.05.csv", index=False)

    if route_candidates and len(result) > 0:
        logger.info("Routing top %d candidates to UnifiedEvaluator...", top_n)
        try:
            certs = candidates_to_unified(result, panels, rets, top_n=top_n, **ue_kwargs)
            cert_output = out_dir / "unified_certificates"
            cert_output.mkdir(parents=True, exist_ok=True)
            import json
            for i, (row_data, cert) in enumerate(certs):
                summary = cert.summary()
                summary["rank"] = i + 1
                summary["ic_mean"] = row_data.get("ic_mean", 0.0)
                summary["ic_ir"] = row_data.get("ic_ir", 0.0)
                cert_path = cert_output / f"{cert.factor_name}_certificate.json"
                with open(cert_path, "w") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            logger.info("Certificates saved to %s (%d factors)", cert_output, len(certs))
        except Exception:
            logger.warning("UnifiedEvaluator routing failed", exc_info=True)

    return result
