"""
全量因子快速评估 (速度优化版)

加载原始 OHLCV 数据 → 向量化计算所有可用因子 → 1d rank IC 评估

用法:
    python scripts/fast_factor_pool.py
    python scripts/fast_factor_pool.py --start 2025-05-01 --end 2026-04-30
"""
import sys, os, time, glob, argparse, logging
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from scipy import stats
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('fast_factor_pool')

OUT = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 'factor_pool_scan')
os.makedirs(OUT, exist_ok=True)


def load_raw_data(cache_dir, start, end):
    """加载 OHLCV + PE/MC 数据, 返回 (date × symbol) 矩阵"""
    t0 = time.time()
    base = Path(cache_dir) / "market_data" / "daily"

    # ── stock_daily (OHLCV) ──
    sdirs = sorted(glob.glob(str(base / "stock_daily" / f"date=[{start[0]}]*")))
    sdirs = [d for d in sdirs if start <= d.split("date=")[1] <= end]
    dfs = []
    for d in sdirs:
        f = os.path.join(d, "data_0.parquet")
        if os.path.exists(f):
            date_str = d.split("date=")[1]
            df = pd.read_parquet(f, columns=["symbol","open","high","low","close","volume","amount"])
            df["date"] = date_str
            dfs.append(df)
    ohlcv = pd.concat(dfs, ignore_index=True)
    logger.info(f"OHLCV: {len(ohlcv)} rows, {ohlcv['symbol'].nunique()} syms, {ohlcv['date'].nunique()} days ({time.time()-t0:.1f}s)")

    # ── stock_valuation (PE/MC) ──
    vdirs = sorted(glob.glob(str(base / "stock_valuation" / f"date=[{start[0]}]*")))
    vdirs = [d for d in vdirs if start <= d.split("date=")[1] <= end]
    vdfs = []
    for d in vdirs:
        date_str = d.split("date=")[1]
        df = pd.read_parquet(os.path.join(d, "data.parquet"), columns=["symbol","pe_ratio","market_cap","circulating_market_cap"])
        df["date"] = date_str
        vdfs.append(df)
    val = pd.concat(vdfs, ignore_index=True) if vdfs else None
    logger.info(f"Valuation: {len(val) if val is not None else 0} rows")

    def pivot(df, col):
        return df.pivot_table(index="date", columns="symbol", values=col).sort_index().astype(float)

    c = pivot(ohlcv, "close")
    o = pivot(ohlcv, "open")
    h = pivot(ohlcv, "high")
    l = pivot(ohlcv, "low")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")

    # Align all to common symbols (top 500 by avg close)
    avg_close = c.mean().sort_values(ascending=False)
    top = avg_close.head(800).index.intersection(o.columns).intersection(h.columns).intersection(l.columns).intersection(v.columns).intersection(a.columns)
    c, o, h, l, v, a = [x[x.columns.intersection(top)] for x in [c, o, h, l, v, a]]

    # Forward returns (next-day)
    rets = c.pct_change().shift(-1)

    # Valuation
    pe = None
    mc = None
    if val is not None:
        pe = pivot(val, "pe_ratio")[c.columns.intersection(pivot(val, "pe_ratio").columns)] if "pe_ratio" in val.columns else None
        mc = pivot(val, "market_cap")[c.columns.intersection(pivot(val, "market_cap").columns)] if "market_cap" in val.columns else None

    logger.info(f"Aligned: {len(c)} days × {c.shape[1]} stocks ({time.time()-t0:.1f}s)")
    return c, o, h, l, v, a, rets, pe, mc


def make_factors(c, o, h, l, v, a, pe, mc):
    """向量化计算因子, 返回 {name: panel}"""
    t0 = time.time()
    rets = c.pct_change()
    log_ret = np.log(c / c.shift(1))
    panels = {}

    def reg(name, panel):
        if panel is None: return
        if not isinstance(panel, pd.DataFrame):
            panel = panel.to_frame()
        panel = panel.reindex(index=c.index, columns=c.columns).fillna(0)
        panels[name] = panel

    def safe_div(a, b):
        return a.div(b.replace(0, np.nan)).fillna(0)

    # ── Original 13 ──
    if mc is not None:
        reg('size', np.log(mc.replace(0, np.nan)).fillna(0))
    reg('vwap_rat', (c / safe_div(a, v) - 1).fillna(0))
    reg('ma20_bias', (c / c.rolling(20).mean() - 1).fillna(0))
    reg('vol_20', rets.rolling(20, min_periods=10).std().fillna(0))
    reg('skew_60', rets.rolling(60, min_periods=20).skew().fillna(0))
    reg('kurt_60', rets.rolling(60, min_periods=20).kurt().fillna(0))
    reg('dvol_20', (a / a.rolling(20, min_periods=10).mean()).fillna(0))
    reg('vma_20', (v / v.rolling(20, min_periods=10).mean()).fillna(0))
    reg('mom_20', c.pct_change(20).fillna(0))
    gain14 = rets.where(rets > 0, 0).rolling(14).mean()
    loss14 = (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan)
    reg('rsi_14', (100 - 100 / (1 + safe_div(gain14, loss14))).fillna(50))
    reg('body', safe_div(abs(c - o), (h - l)))
    if pe is not None:
        reg('ep', (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
    reg('mf_net', (-rets * v).fillna(0))

    # ── MA / Bias / EMA ──
    for w in [5, 10, 20, 60, 120]:
        ma = c.rolling(w).mean()
        reg(f'ma_{w}', ma)
        reg(f'bias_{w}', (c / ma - 1).fillna(0))
        reg(f'ema_{w}', c.ewm(span=w, adjust=False).mean())
        reg(f'vol_ma_{w}', v.rolling(w).mean())
        reg(f'amount_ma_{w}', a.rolling(w).mean())

    # ── Volatility ──
    for w in [5, 10, 20, 60, 120]:
        reg(f'volatility_{w}', rets.rolling(w, min_periods=max(5, w//4)).std().fillna(0))
    reg('atr_14', (h - l).rolling(14).mean().fillna(0))
    reg('atr_6', (h - l).rolling(6).mean().fillna(0))

    # ── Momentum ──
    for w in [3, 5, 10, 20, 60, 120]:
        reg(f'momentum_{w}', c.pct_change(w).fillna(0))
    for w in [6, 12, 20, 60]:
        reg(f'roc_{w}', c.pct_change(w).fillna(0))

    # ── RSI variants ──
    for w in [6, 14, 20]:
        g = rets.where(rets > 0, 0).rolling(w).mean()
        l2 = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        reg(f'rsi_{w}', (100 - 100 / (1 + safe_div(g, l2))).fillna(50))

    # ── KDJ ──
    for w, name in [(9, '9'), (14, '14')]:
        hh, ll = h.rolling(w).max(), l.rolling(w).min()
        rsv = safe_div(c - ll, hh - ll) * 100
        k = rsv.ewm(com=2).mean().fillna(50)
        d = k.ewm(com=2).mean().fillna(50)
        reg(f'kdj_k_{name}', k); reg(f'kdj_d_{name}', d)
        reg(f'kdj_j_{name}', (3 * k - 2 * d).fillna(50))

    # ── Bollinger ──
    for w in [20, 60]:
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        reg(f'boll_upper_{w}', ma + 2 * std)
        reg(f'boll_mid_{w}', ma)
        reg(f'boll_lower_{w}', ma - 2 * std)

    # ── MACD ──
    e12, e26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    dif = e12 - e26; dea = dif.ewm(span=9).mean()
    reg('macd_dif', dif); reg('macd_dea', dea)
    reg('macd_hist', (2 * (dif - dea)))

    # ── Volume / Money Flow ──
    reg('vwap', safe_div(a, v))
    reg('volume_ratio', safe_div(v, v.rolling(5).mean()))
    reg('amount_ratio', safe_div(a, a.rolling(5).mean()))
    for w in [60, 120]:
        reg(f'dvol_{w}', safe_div(a, a.rolling(w, min_periods=max(10, w//6)).mean()))

    # MFI 14
    tp = (h + l + c) / 3
    raw_mf = tp * v
    pos_mf = raw_mf.where(rets > 0, 0).rolling(14).sum()
    neg_mf = raw_mf.where(rets < 0, 0).rolling(14).sum()
    reg('mfi_14', (100 - 100 / (1 + safe_div(pos_mf, neg_mf))).fillna(50))
    # CMF 20
    reg('cmf_20', ((tp - tp.rolling(20).mean()) * v).rolling(20).sum().div(v.rolling(20).sum().replace(0, np.nan)).fillna(0))

    # OBV
    obv = (v * np.sign(rets.fillna(0))).cumsum()
    reg('obv', obv); reg('obv_ma_20', obv.rolling(20).mean())

    # ── Candlestick ──
    hl = h - l
    hl_s = hl.replace(0, np.nan)
    body = abs(c - o)
    reg('body_ratio', safe_div(body, hl))
    reg('upper_shadow', safe_div(h - np.maximum(c, o), hl))
    reg('lower_shadow', safe_div(np.minimum(c, o) - l, hl))
    reg('close_location', safe_div(c - l, hl))

    # ── Return-derived ──
    for w in [1, 5, 10, 20]:
        reg(f'log_return_{w}', log_ret.rolling(w).sum())
        reg(f'return_{w}', c.pct_change(w))

    # ── Skew / Kurt multi-window ──
    for w in [20, 60, 120]:
        reg(f'skew_{w}', rets.rolling(w, min_periods=max(10, w//3)).skew())
        reg(f'kurt_{w}', rets.rolling(w, min_periods=max(10, w//3)).kurt())

    # ── Efficiency Ratio ──
    for w in [20, 60]:
        trend = (c - c.shift(w)).abs()
        noise = c.diff().abs().rolling(w).sum()
        reg(f'efficiency_ratio_{w}', safe_div(trend, noise))

    # ── CCI ──
    tp2 = (h + l + c) / 3
    sma_tp = tp2.rolling(20).mean()
    mad_tp = tp2.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    reg('cci_20', safe_div(tp2 - sma_tp, 0.015 * mad_tp))

    # ── Correlation ──
    vol_chg = np.log(v / v.shift(1)).fillna(0)
    reg('corr_cv_20', log_ret.rolling(20).corr(vol_chg))
    reg('corr_cv_60', log_ret.rolling(60).corr(vol_chg))

    # ── Rolling Sharpe ──
    for w in [20, 60, 120]:
        reg(f'sharpe_{w}', safe_div(rets.rolling(w).mean(), rets.rolling(w).std()))

    # ── Aroon ──
    def aroon(high, low, w):
        up = high.rolling(w).apply(lambda x: (w - 1 - x.values.argmax()) / (w - 1) * 100 if len(x) == w else np.nan, raw=False)
        dn = low.rolling(w).apply(lambda x: (w - 1 - x.values.argmin()) / (w - 1) * 100 if len(x) == w else np.nan, raw=False)
        return up, dn
    for w in [14, 25]:
        au, ad = aroon(c, c, w)
        reg(f'aroon_up_{w}', au); reg(f'aroon_down_{w}', ad)
        reg(f'aroon_osc_{w}', (au - ad).fillna(0))

    # ── TRIX ──
    t1 = c.ewm(span=12).mean(); t2 = t1.ewm(span=12).mean(); t3 = t2.ewm(span=12).mean()
    reg('trix', t3.pct_change())

    # ── Williams %R ──
    for w in [14, 20]:
        hh = h.rolling(w).max(); ll = l.rolling(w).min()
        reg(f'williams_r_{w}', safe_div(hh - c, hh - ll) * -100)

    # ── Price Position ──
    for w in [20, 60, 120]:
        hh = c.rolling(w).max(); ll = c.rolling(w).min()
        reg(f'dist_high_{w}', safe_div(hh - c, c))
        reg(f'dist_low_{w}', safe_div(c - ll, ll))

    # ── Volume-based ──
    avg_v = v.rolling(20).mean()
    reg('vol_ratio_20', safe_div(v, avg_v))
    reg('turnover_ratio', safe_div(v, v.rolling(252).mean()))

    # ── Valuation factors (if available) ──
    if pe is not None:
        reg('pe_inv', (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
        reg('pe_log', np.log(pe.replace(0, np.nan).clip(lower=1)).fillna(0))

    logger.info(f"Built {len(panels)} factor panels ({time.time()-t0:.1f}s)")
    return panels


def fast_ic_eval(panels, rets, min_dates=20, min_stocks=50):
    """向量化 rank IC 评估"""
    t0 = time.time()
    records = []
    names = sorted(panels.keys())

    for idx, name in enumerate(names):
        fp = panels[name]
        common_d = fp.index.intersection(rets.index)
        common_s = fp.columns.intersection(rets.columns)
        if len(common_d) < min_dates or len(common_s) < min_stocks:
            continue
        f = fp.loc[common_d, common_s]
        r = rets.loc[common_d, common_s]

        # Daily rank IC
        rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
        if len(rank_ic) < min_dates:
            continue

        ic_mean = float(rank_ic.mean())
        ic_std = float(rank_ic.std(ddof=1))
        ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
        ic_pos = float((rank_ic > 0).mean())
        _, ic_pval = stats.ttest_1samp(rank_ic, 0)
        ic_decay = float(rank_ic.autocorr()) if len(rank_ic) > 5 else 0.0

        # Group spread (Q5-Q1, percentile rank-based)
        try:
            q = f.rank(axis=1, pct=True)
            q1_mask = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
            q5_mask = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
            q1_ret = (r * q1_mask).sum(axis=1) / q1_mask.sum(axis=1)
            q5_ret = (r * q5_mask).sum(axis=1) / q5_mask.sum(axis=1)
            spread = (q5_ret - q1_ret).dropna()
            spr_mean = float(spread.mean())
            spr_ann = spr_mean * 252
            spr_t = float(spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread)))) if len(spread) > 1 and spread.std() > 1e-10 else 0.0
            max_dd = float((1 + spread).cumprod().div((1 + spread).cumprod().cummax()).sub(1).min())
        except Exception:
            spr_mean = spr_ann = spr_t = max_dd = 0.0

        # Rolling IC std
        roll_ic_std = float(rank_ic.rolling(60).std().mean()) if len(rank_ic) >= 60 else float(rank_ic.std())

        # Turnover
        pos_mean = f.abs().mean(axis=1).mean()
        turnover = float(f.diff().abs().mean(axis=1).mean() / pos_mean) if pos_mean > 1e-10 else 0.0

        score = min(100, max(0,
            abs(ic_mean) * 200 * 0.35 +
            abs(ic_ir) / 0.3 * 100 * 0.30 +
            abs(spr_mean) * 10000 * 0.20 +
            max(0, 100 - roll_ic_std * 200) * 0.15
        ))

        records.append({
            'factor': name, 'n_dates': len(rank_ic), 'n_stocks': f.shape[1],
            'ic_mean': ic_mean, 'ic_std': ic_std, 'ic_ir': ic_ir,
            'ic_pos_ratio': ic_pos, 'ic_pvalue': round(ic_pval, 6),
            'ic_decay': ic_decay, 'spread_return': spr_mean,
            'annualized_spread': spr_ann, 'spread_t_stat': spr_t,
            'max_drawdown': max_dd, 'turnover': turnover, 'score': score,
        })

        if (idx + 1) % 50 == 0:
            logger.info(f"  [{idx+1}/{len(names)}] {name}: IC={ic_mean:.4f} IR={ic_ir:.4f} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values('score', ascending=False).reset_index(drop=True)
    logger.info(f"Evaluated {len(df)} factors ({time.time()-t0:.1f}s total)")
    return df


def _load_cached_factors(cache_dir, c, panels):
    """Load cached factor parquets and merge into panels dict."""
    base = Path(cache_dir) / "factors"
    if not base.exists():
        return panels
    yr_dirs = sorted(glob.glob(str(base / "2025/2*/factors.parquet")) + glob.glob(str(base / "2026/0*/factors.parquet")))
    yr_dirs2 = sorted(glob.glob(str(base / "2025/0[5-9]*/factors.parquet")) + glob.glob(str(base / "2025/1[0-2]*/factors.parquet")) + glob.glob(str(base / "2026/0[1-4]*/factors.parquet")))
    all_fp = list(set(yr_dirs + yr_dirs2))
    logger.info(f"Found {len(all_fp)} cached factor files")
    fdfs = []
    for f in sorted(all_fp):
        try:
            fdfs.append(pd.read_parquet(f))
        except Exception:
            pass
    if fdfs:
        fdf = pd.concat(fdfs, ignore_index=True).drop_duplicates(subset=["date","symbol"])
        # Get factor columns
        raw_cols = {"date","symbol"} | {c for c in fdf.columns if c.startswith("raw_") or c in ("agriculture_forestry_fishery","mining","chemical","steel","nonferrous_metals","electronics","automobile","household_appliances","food_beverage","textile_apparel","light_manufacturing","pharmaceutical_biotech","utilities","transportation","real_estate","retail_trade","social_services","banking","nonbank_finance","building_materials","building_decoration","power_equipment","national_defense","computer","media","communications","machinery","environmental_protection")}
        cached_cols = [c for c in fdf.columns if c not in raw_cols]
        for col in cached_cols:
            if col not in panels:
                pivot = fdf.pivot_table(index="date", columns="symbol", values=col)
                pivot.index = pd.to_datetime(pivot.index)
                pivot = pivot.reindex(index=c.index, columns=c.columns).fillna(0)
                panels[col] = pivot
        logger.info(f"Added {len(cached_cols)} cached factors ({len(panels)} total)")
    return panels


def run_factor_pool(cache_dir, start_date, end_date, min_dates=20, min_stocks=50):
    """Run the full factor pool evaluation pipeline.

    Returns DataFrame of IC evaluation results. Also saves to output directory.
    """
    # 1. Load data
    logger.info("Loading raw data...")
    c, o, h, l, v, a, rets, pe, mc = load_raw_data(cache_dir, start_date, end_date)

    # 2. Build factors
    logger.info("Building factors...")
    panels = make_factors(c, o, h, l, v, a, pe, mc)

    # 3. Also load cached factors from parquet
    logger.info("Loading cached factor parquets...")
    panels = _load_cached_factors(cache_dir, c, panels)

    logger.info(f"Total factor panels to evaluate: {len(panels)}")

    # 4. Fast IC evaluation
    result = fast_ic_eval(panels, rets, min_dates, min_stocks)

    # 5. Save
    result.to_csv(f'{OUT}/all_factors_ic.csv', index=False)
    logger.info(f"Saved to {OUT}/all_factors_ic.csv")

    # Save filtered candidates
    candidates = result[result.ic_ir.abs() > 0.05].copy()
    candidates.to_csv(f'{OUT}/candidates_icir_0.05.csv', index=False)

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', default='data_cache')
    parser.add_argument('--start', default='2025-05-01')
    parser.add_argument('--end', default='2026-04-30')
    parser.add_argument('--min-dates', type=int, default=20)
    parser.add_argument('--min-stocks', type=int, default=50)
    args = parser.parse_args()

    result = run_factor_pool(args.cache_dir, args.start, args.end, args.min_dates, args.min_stocks)

    # Summary
    print(f"\n{'='*90}")
    print(f"FACTOR POOL EVALUATION — {len(result)} factors with ≥{args.min_dates} days")
    print(f"{'='*90}")

    for label, cond in [
        ("POSITIVE IC_IR", result.ic_ir > 0),
        ("IC_IR > 0.05", result.ic_ir > 0.05),
        ("IC_IR > 0.1 ", result.ic_ir > 0.1),
        ("IC_IR > 0.2 ", result.ic_ir > 0.2),
        ("|IC_IR| > 0.05", result.ic_ir.abs() > 0.05),
        ("|IC_IR| > 0.1 ", result.ic_ir.abs() > 0.1),
    ]:
        print(f"  {label}: {cond.sum():4d} / {len(result)}")

    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 250)

    # Top positive IC
    print(f"\n{'Top 20 by IC_IR (positive)':^100}")
    print("-" * 100)
    top_pos = result[result.ic_ir > 0].nlargest(20, 'ic_ir')
    print(top_pos[['factor','ic_mean','ic_ir','ic_pos_ratio','ic_pvalue','annualized_spread','spread_t_stat','turnover','score']].to_string(index=False))

    # Top negative IC (invertible)
    print(f"\n{'Top 20 by abs(IC_IR) (negative, invertible)':^100}")
    print("-" * 100)
    top_neg = result[result.ic_ir < 0].nsmallest(20, 'ic_ir')
    print(top_neg[['factor','ic_mean','ic_ir','ic_pos_ratio','annualized_spread','spread_t_stat','score']].to_string(index=False))

    # Print candidates summary
    candidates = result[result.ic_ir.abs() > 0.05]
    print(f"\nCandidates saved: |IC_IR|>0.05 → {len(candidates)} factors")
    print(f"  Positive: {(candidates.ic_ir > 0).sum()}  Negative: {(candidates.ic_ir < 0).sum()}")

    return result


if __name__ == '__main__':
    main()
