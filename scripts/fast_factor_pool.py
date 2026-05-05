"""
全量因子快速评估 (速度优化版)

加载原始 OHLCV 数据 → 向量化计算所有可用因子 → 1d rank IC 评估
覆盖: technical, momentum, volatility, alpha101, alpha191, qlib, talib, volume, candlestick, sentiment, money_flow, 等

用法:
    python scripts/fast_factor_pool.py
    python scripts/fast_factor_pool.py --start 2025-05-01 --end 2026-04-30
"""
import sys, os, time, glob, argparse, pickle, itertools, gc
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
from scipy import stats
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger('fast_factor_pool')

OUT = os.path.join(os.path.dirname(__file__), '..', 'evaluation_results', 'factor_pool_scan')
os.makedirs(OUT, exist_ok=True)


def load_raw_data(cache_dir, start, end):
    """加载原始 OHLCV + PE + MC 数据, 返回 (date × symbol) 矩阵"""
    t0 = time.time()

    files = sorted(glob.glob(str(Path(cache_dir) / "market_data" / "daily" / "stock_daily" / "date=*-*-*" / "data.parquet")))
    logger.info(f"Found {len(files)} stock_daily parquets")

    dfs = []
    for f in files:
        date_str = f.split("date=")[1].split("/")[0]
        if date_str < start or date_str > end:
            continue
        df = pd.read_parquet(f, columns=["symbol", "open", "high", "low", "close", "volume", "amount"])
        df["date"] = date_str
        dfs.append(df)

    raw = pd.concat(dfs, ignore_index=True)
    raw = raw.dropna(subset=["close"])
    logger.info(f"Raw data: {len(raw)} rows, {raw['symbol'].nunique()} symbols, {raw['date'].nunique()} days ({time.time()-t0:.1f}s)")

    # Pivot to (date × symbol)
    def pivot(col):
        return raw.pivot_table(index="date", columns="symbol", values=col).sort_index()

    c = pivot("close")
    o = pivot("open")
    h = pivot("high")
    l = pivot("low")
    v = pivot("volume")
    a = pivot("amount")

    # Load PE, market_cap
    pe_df = load_extra_field(cache_dir, start, end, "pe_ttm")
    mc_df = load_extra_field(cache_dir, start, end, "market_cap")

    # Align symbols
    top = c.columns
    for df in [o, h, l, v, a]:
        top = top.intersection(df.columns)
    if pe_df is not None:
        pe_df = pe_df[pe_df.columns.intersection(top)]
    if mc_df is not None:
        mc_df = mc_df[mc_df.columns.intersection(top)]
    c, o, h, l, v, a = [x[x.columns.intersection(top)] for x in [c, o, h, l, v, a]]

    # Forward returns
    rets = c.pct_change().shift(-1)
    common = c.index.intersection(rets.index)
    for x in [c, o, h, l, v, a, rets]:
        x.index = pd.to_datetime(x.index)

    logger.info(f"Aligned: {len(c)} days × {c.shape[1]} stocks ({time.time()-t0:.1f}s)")
    return c, o, h, l, v, a, rets, pe_df, mc_df


def load_extra_field(cache_dir, start, end, field):
    """从 cache 加载额外数据字段 (pe, mc 等)"""
    files = sorted(glob.glob(str(Path(cache_dir) / "market_data" / "daily" / "stock_daily" / "date=*-*-*" / "data.parquet")))
    dfs = []
    for f in files:
        date_str = f.split("date=")[1].split("/")[0]
        if date_str < start or date_str > end:
            continue
        try:
            df = pd.read_parquet(f, columns=["symbol", field])
        except Exception:
            continue
        df["date"] = date_str
        dfs.append(df)
    if not dfs:
        return None
    raw = pd.concat(dfs, ignore_index=True)
    return raw.pivot_table(index="date", columns="symbol", values=field).sort_index()


def make_factors(c, o, h, l, v, a, pe, mc):
    """
    向量化计算所有因子, 返回 {name: panel (date × symbol)}
    统一用 0 填充 NaN, 确保所有 panel 索引/列对齐
    """
    t0 = time.time()
    rets = c.pct_change()
    log_ret = np.log(c / c.shift(1))
    panels = {}

    def register(name, panel):
        panel = panel.reindex(index=c.index, columns=c.columns).fillna(0)
        if isinstance(panel, pd.Series):
            panel = panel.to_frame()
        panels[name] = panel

    # ── Original 13 (from composite_scan) ──
    register('size', np.log(mc.fillna(0)).fillna(0))
    register('vwap_rat', (c / (a / v.replace(0, np.nan)).replace(0, np.nan) - 1).fillna(0))
    register('ma20_bias', (c / c.rolling(20).mean() - 1).fillna(0))
    register('vol_20', rets.rolling(20, min_periods=10).std().fillna(0))
    register('skew_60', rets.rolling(60, min_periods=20).skew().fillna(0))
    register('kurt_60', rets.rolling(60, min_periods=20).kurt().fillna(0))
    register('dvol_20', (a / a.rolling(20, min_periods=10).mean()).fillna(0))
    register('vma_20', (v / v.rolling(20, min_periods=10).mean()).fillna(0))
    register('mom_20', c.pct_change(20).fillna(0))
    register('rsi_14', (100 - 100 / (1 + rets.where(rets > 0, 0).rolling(14).mean()
                   / (-rets.where(rets < 0, 0)).rolling(14).mean().replace(0, np.nan))).fillna(50))
    register('body', (abs(c - o) / (h - l).replace(0, np.nan)).fillna(0))
    register('ep', (1.0 / pe.replace([np.inf, -np.inf, 0], np.nan)).fillna(0))
    register('mf_net', (-rets * v).fillna(0))

    # ── Technical / MA-based ──
    for w in [5, 10, 20, 60, 120]:
        ma = c.rolling(w).mean()
        register(f'ma_{w}', ma)
        register(f'bias_{w}', (c / ma - 1).fillna(0))
        register(f'ema_{w}', c.ewm(span=w, adjust=False).mean())
        register(f'vol_ma_{w}', v.rolling(w).mean())
        register(f'amount_ma_{w}', a.rolling(w).mean())

    # ── Volatility ──
    for w in [5, 10, 20, 60, 120]:
        register(f'volatility_{w}', rets.rolling(w, min_periods=max(5, w//4)).std().fillna(0))
    register('atr_14', (h - l).rolling(14).mean().fillna(0))
    register('atr_6', (h - l).rolling(6).mean().fillna(0))

    # ── Momentum ──
    for w in [5, 10, 20, 60, 120]:
        register(f'momentum_{w}', c.pct_change(w).fillna(0))
    for w in [3, 6, 12, 20, 60]:
        register(f'roc_{w}', c.pct_change(w).fillna(0))

    # ── RSI variants ──
    for w in [6, 14, 20]:
        gain = rets.where(rets > 0, 0).rolling(w).mean()
        loss = (-rets.where(rets < 0, 0)).rolling(w).mean().replace(0, np.nan)
        register(f'rsi_{w}', (100 - 100 / (1 + gain / loss)).fillna(50))

    # ── KDJ ──
    for w in [9, 14]:
        hh = h.rolling(w).max()
        ll = l.rolling(w).min()
        rsv = (c - ll) / (hh - ll).replace(0, np.nan) * 100
        k = rsv.ewm(com=2).mean()
        d = k.ewm(com=2).mean()
        j = 3 * k - 2 * d
        register(f'kdj_k_{w}', k.fillna(50))
        register(f'kdj_d_{w}', d.fillna(50))
        register(f'kdj_j_{w}', j.fillna(50))

    # ── Bollinger Bands ──
    for w in [20, 60]:
        ma = c.rolling(w).mean()
        std = c.rolling(w).std()
        register(f'boll_upper_{w}', (ma + 2 * std).fillna(0))
        register(f'boll_mid_{w}', ma.fillna(0))
        register(f'boll_lower_{w}', (ma - 2 * std).fillna(0))
        register(f'boll_width_{w}', ((ma + 2 * std) - (ma - 2 * std) / ma.replace(0, np.nan)).fillna(0))

    # ── MACD ──
    ema12 = c.ewm(span=12).mean()
    ema26 = c.ewm(span=26).mean()
    macd_dif = ema12 - ema26
    macd_dea = macd_dif.ewm(span=9).mean()
    register('macd_dif', macd_dif.fillna(0))
    register('macd_dea', macd_dea.fillna(0))
    register('macd_hist', (2 * (macd_dif - macd_dea)).fillna(0))

    # ── Volume / Money Flow ──
    register('vwap', (a / v.replace(0, np.nan)).fillna(0))
    register('volume_ratio', (v / v.rolling(5).mean()).fillna(0))
    register('amount_ratio', (a / a.rolling(5).mean()).fillna(0))
    register('dvol_60', (a / a.rolling(60, min_periods=10).mean()).fillna(0))
    register('dvol_120', (a / a.rolling(120, min_periods=20).mean()).fillna(0))

    # MFI
    typical_price = (h + l + c) / 3
    raw_mf = typical_price * v
    pos_mf = raw_mf.where(rets > 0, 0).rolling(14).sum()
    neg_mf = raw_mf.where(rets < 0, 0).rolling(14).sum()
    mfr = pos_mf / neg_mf.replace(0, np.nan)
    register('mfi_14', (100 - 100 / (1 + mfr)).fillna(50))
    register('cmf_20', ((typical_price - typical_price.rolling(20).mean()) * v).rolling(20).sum().div(v.rolling(20).sum().replace(0, np.nan)).fillna(0))

    # OBV
    obv = (v * np.sign(rets.fillna(0))).cumsum()
    register('obv', obv.fillna(0))
    register('obv_ma_20', obv.rolling(20).mean().fillna(0))

    # ── Candlestick ──
    register('upper_shadow', ((h - c.where(c > o, o)) / (h - l).replace(0, np.nan)).fillna(0))
    register('lower_shadow', (((c.where(c < o, o) - l) / (h - l).replace(0, np.nan))).fillna(0))
    register('high_low_ratio', ((c - l) / (h - l).replace(0, np.nan)).fillna(0.5))

    # ── Return-derived ──
    for w in [1, 5, 10, 20]:
        register(f'log_return_{w}', log_ret.rolling(w).sum().fillna(0))
        register(f'return_{w}', c.pct_change(w).fillna(0))

    # ── Price Position ──
    for w in [20, 60, 120]:
        register(f'percentile_{w}', (c.rank(axis=1) / c.shape[1]).fillna(0.5))
        hh = c.rolling(w).max()
        ll = c.rolling(w).min()
        register(f'distance_to_high_{w}', ((hh - c) / c.replace(0, np.nan)).fillna(0))
        register(f'distance_to_low_{w}', ((c - ll) / ll.replace(0, np.nan)).fillna(0))

    # ── Skewness / Kurtosis (multi-window) ──
    for w in [20, 60, 120]:
        register(f'skew_{w}', rets.rolling(w, min_periods=max(10, w//3)).skew().fillna(0))
        register(f'kurt_{w}', rets.rolling(w, min_periods=max(10, w//3)).kurt().fillna(0))

    # ── Correlation-based ──
    def rolling_corr(x, y, w):
        return x.rolling(w).corr(y).fillna(0)
    register('corr_close_vol_20', rolling_corr(log_ret, np.log(v / v.shift(1)).fillna(0), 20))
    register('corr_close_vol_60', rolling_corr(log_ret, np.log(v / v.shift(1)).fillna(0), 60))

    # ── Efficiency Ratio (Kaufman) ──
    for w in [20, 60]:
        direction = abs(c - c.shift(w))
        volatility = abs(c.diff()).rolling(w).sum()
        register(f'efficiency_ratio_{w}', (direction / volatility.replace(0, np.nan)).fillna(0))

    # ── Aroon ──
    for w in [25, 14]:
        aroon_up = (w - c.rolling(w).apply(lambda x: x.argmax() if len(x) == w else np.nan, raw=True)) / w * 100
        aroon_down = (w - c.rolling(w).apply(lambda x: x.argmin() if len(x) == w else np.nan, raw=True)) / w * 100
        register(f'aroon_up_{w}', aroon_up.fillna(50))
        register(f'aroon_down_{w}', aroon_down.fillna(50))

    # ── TRIX (1-day ROC of 3x EMA) ──
    ema1 = c.ewm(span=12).mean()
    ema2 = ema1.ewm(span=12).mean()
    ema3 = ema2.ewm(span=12).mean()
    register('trix', ema3.pct_change().fillna(0))

    # ── CCI ──
    tp = (h + l + c) / 3
    sma_tp = tp.rolling(20).mean()
    mad_tp = tp.rolling(20).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    register('cci_20', ((tp - sma_tp) / (0.015 * mad_tp.replace(0, np.nan))).fillna(0))

    logger.info(f"Built {len(panels)} factor panels ({time.time()-t0:.1f}s)")
    return panels


def fast_ic_eval(panels, rets, min_dates=20, min_stocks=50):
    """向量化 rank IC 评估, 返回 DataFrame"""
    t0 = time.time()
    records = []

    names = sorted(panels.keys())
    for idx, name in enumerate(names):
        t1 = time.time()
        fp = panels[name]
        common_d = fp.index.intersection(rets.index)
        common_s = fp.columns.intersection(rets.columns)
        f = fp.loc[common_d, common_s].dropna(how='all')
        r = rets.loc[common_d, common_s]

        if len(f) < min_dates or f.shape[1] < min_stocks:
            continue

        # Daily rank IC
        rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
        if len(rank_ic) < min_dates:
            continue

        ic_mean = float(rank_ic.mean())
        ic_std = float(rank_ic.std(ddof=1))
        ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
        ic_pos = float((rank_ic > 0).mean())
        ic_sig = float(stats.ttest_1samp(rank_ic, 0)[1])
        ic_decay = float(rank_ic.autocorr()) if len(rank_ic) > 5 else 0.0

        # Group spread (Q5 - Q1)
        try:
            q = f.rank(axis=1, pct=True)
            q1 = q.apply(lambda x: x <= 0.2).astype(float).replace(0, np.nan)
            q5 = q.apply(lambda x: x > 0.8).astype(float).replace(0, np.nan)
            q1_ret = (r * q1).sum(axis=1) / q1.sum(axis=1)
            q5_ret = (r * q5).sum(axis=1) / q5.sum(axis=1)
            spread = (q5_ret - q1_ret).dropna()
            spread_mean = float(spread.mean())
            spread_ann = spread_mean * 252
            spread_t = float(spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread)))) if len(spread) > 1 and spread.std() > 1e-10 else 0.0
            max_dd = float((1 + spread).cumprod().div((1 + spread).cumprod().cummax()).sub(1).min())
        except Exception:
            spread_mean = spread_ann = spread_t = max_dd = 0.0

        # Stability: rolling 60d IC std
        if len(rank_ic) >= 60:
            roll_ic_std = float(rank_ic.rolling(60).std().mean())
        else:
            roll_ic_std = float(rank_ic.std())

        # Turnover
        fl = f.fillna(0)
        pos_change = fl.diff().abs().mean(axis=1).mean()
        pos_mean = fl.abs().mean(axis=1).mean()
        turnover = float(pos_change / pos_mean) if pos_mean > 1e-10 else 0.0

        score = abs(ic_mean) * 200 * 0.35 + abs(ic_ir) / 0.3 * 100 * 0.30 + abs(spread_mean) * 10000 * 0.20 + max(0, 100 - roll_ic_std * 200) * 0.15
        score = min(100, max(0, score))

        records.append({
            'factor': name,
            'n_dates': len(rank_ic),
            'n_stocks': f.shape[1],
            'ic_mean': ic_mean,
            'ic_std': ic_std,
            'ic_ir': ic_ir,
            'ic_pos_ratio': ic_pos,
            'ic_pvalue': ic_sig,
            'ic_decay': ic_decay,
            'spread_return': spread_mean,
            'annualized_spread': spread_ann,
            'spread_t_stat': spread_t,
            'max_drawdown': max_dd,
            'turnover': turnover,
            'score': score,
            'time_sec': time.time() - t1,
        })

        if (idx + 1) % 50 == 0:
            logger.info(f"  [{idx+1}/{len(names)}] {name}: IC={ic_mean:.4f} IR={ic_ir:.4f} ({time.time()-t0:.0f}s)")

    df = pd.DataFrame(records)
    if len(df) > 0:
        df = df.sort_values('score', ascending=False).reset_index(drop=True)
    logger.info(f"Evaluated {len(df)} factors ({time.time()-t0:.1f}s total)")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cache-dir', default='data_cache')
    parser.add_argument('--start', default='2025-05-01')
    parser.add_argument('--end', default='2026-04-30')
    parser.add_argument('--min-dates', type=int, default=20)
    parser.add_argument('--min-stocks', type=int, default=50)
    args = parser.parse_args()

    # 1. Load raw data
    logger.info("Loading raw OHLCV data...")
    c, o, h, l, v, a, rets, pe, mc = load_raw_data(args.cache_dir, args.start, args.end)

    # 2. Load cached factors too
    logger.info("Loading pre-cached factors (44 core)...")
    from scripts.evaluate_cached_factors import load_factor_data
    try:
        factor_df = load_factor_data(args.cache_dir, args.start, args.end)
        raw_cols = {"date", "symbol"} | {c for c in factor_df.columns if c.startswith("raw_")}
        factor_cols = sorted(set(factor_df.columns) - raw_cols)
        cached_panels = {}
        for col in factor_cols:
            pivot = factor_df.pivot_table(index="date", columns="symbol", values=col)
            pivot.index = pd.to_datetime(pivot.index)
            pivot = pivot.reindex(index=c.index, columns=c.columns).fillna(0)
            cached_panels[col] = pivot
        logger.info(f"Loaded {len(cached_panels)} cached factors")
    except Exception as e:
        logger.warning(f"Could not load cached factors: {e}")
        cached_panels = {}

    # 3. Build computed factors
    logger.info("Building factors from OHLCV data...")
    computed_panels = make_factors(c, o, h, l, v, a, pe, mc)

    # 4. Merge
    all_panels = {**cached_panels, **computed_panels}
    logger.info(f"Total panels: {len(all_panels)}")

    # 5. Fast IC evaluation
    logger.info("Running fast IC evaluation...")
    result = fast_ic_eval(all_panels, rets, args.min_dates, args.min_stocks)

    # 6. Save
    result.to_csv(f'{OUT}/all_factors_ic.csv', index=False)
    logger.info(f"Saved {len(result)} results to {OUT}/all_factors_ic.csv")

    # 7. Print summary
    print("\n" + "=" * 90)
    print(f"ALL FACTORS IC EVALUATION — {len(result)} factors with ≥{args.min_dates} days")
    print("=" * 90)
    for label, cond, color in [
        ("POSITIVE IC_IR", result.ic_ir > 0, None),
        ("IC_IR > 0.1", result.ic_ir > 0.1, None),
        ("IC_IR > 0.3", result.ic_ir > 0.3, None),
        ("IC_IR > 0.5", result.ic_ir > 0.5, None),
    ]:
        print(f"  {label}: {cond.sum()} / {len(result)}")

    print(f"\n{'Top 30 by IC_IR (positive only)':^90}")
    print("-" * 90)
    top = result[result.ic_ir > 0].nlargest(30, 'ic_ir')
    cols = ['factor', 'ic_mean', 'ic_ir', 'ic_pos_ratio', 'ic_pvalue', 'annualized_spread', 'spread_t_stat', 'turnover', 'score']
    pd.set_option('display.max_columns', 20)
    pd.set_option('display.width', 200)
    print(top[cols].to_string(index=False))

    print(f"\n{'Top 30 by IC_IR (negative, can be inverted)':^90}")
    print("-" * 90)
    bottom = result[result.ic_ir < 0].nsmallest(30, 'ic_ir')
    print(bottom[cols].to_string(index=False))

    # 8. Filter candidates for composite
    candidates = result[(result.ic_ir.abs() > 0.05) & (result.ic_pvalue < 0.05)]
    candidates.to_csv(f'{OUT}/candidates.csv', index=False)
    print(f"\nCandidates for composite (|IC_IR|>0.05, p<0.05): {len(candidates)}")
    print(f"  Positive IC: {(candidates.ic_ir > 0).sum()} / {len(candidates)}")

    return result


if __name__ == '__main__':
    result = main()
