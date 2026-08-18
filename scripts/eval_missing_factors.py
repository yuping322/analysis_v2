"""
评估补充因子：防御基本面 + PIN/VPIN + 题材情绪

在 parquet 市场数据 + valuation 数据上计算新因子，
使用 rank IC / 分组收益 / 因子相关性 评估。
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

warnings.filterwarnings("ignore")

CACHE = "data_cache/market_data/daily"


# ═══════ 1. 稳健数据加载 ═══════
def load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500):
    """加载股票日线 + 估值数据，返回已对齐的 DataFrame 字典"""

    # ── 日线数据 ──
    stock_dir = os.path.join(CACHE, "stock_daily")
    dates = sorted(
        [
            d.split("=")[1]
            for d in os.listdir(stock_dir)
            if d.startswith("date=") and start <= d.split("=")[1] <= end
        ]
    )

    ohlcv_all = []
    for d in dates:
        dpath = os.path.join(stock_dir, f"date={d}")
        files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
        if not files:
            continue
        try:
            cols = ["symbol", "open", "high", "low", "close", "volume", "amount"]
            df = pd.read_parquet(os.path.join(dpath, files[0]), columns=cols)
        except:
            continue
        # Filter to adjust=hfq if available
        if "adjust" in df.columns:
            df = df[df["adjust"] == "hfq"]
        df["date"] = pd.to_datetime(d)
        ohlcv_all.append(df)

    ohlcv = pd.concat(ohlcv_all, ignore_index=True) if ohlcv_all else pd.DataFrame()
    ohlcv["symbol"] = ohlcv["symbol"].str.upper()

    # Pivot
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

    # Returns
    rets = c.pct_change()
    log_ret = np.log(c / c.shift(1))

    # ── 估值数据 ──
    val_dir = os.path.join(CACHE, "stock_valuation")
    vdates = sorted(
        [
            d.split("=")[1]
            for d in os.listdir(val_dir)
            if d.startswith("date=") and start <= d.split("=")[1] <= end
        ]
    )

    val_all = []
    for d in vdates:
        dpath = os.path.join(val_dir, f"date={d}")
        files = [f for f in os.listdir(dpath) if f.endswith(".parquet")]
        if not files:
            continue
        try:
            df = pd.read_parquet(os.path.join(dpath, files[0]))
        except:
            continue
        df["date"] = pd.to_datetime(d)
        val_all.append(df)

    val = pd.concat(val_all, ignore_index=True) if val_all else pd.DataFrame()
    val["symbol"] = val["symbol"].str.upper()

    # Pivot valuation columns
    pe = pb = ps = pcf = dv_ttm = dv_ratio = mc = None
    if not val.empty:
        pe = pivot(val, "pe_ratio")
        if "pb_ratio" in val.columns:
            pb = pivot(val, "pb_ratio")
        if "ps_ratio" in val.columns:
            ps = pivot(val, "ps_ratio")
        if "pcf_ratio" in val.columns:
            pcf = pivot(val, "pcf_ratio")
        if "dv_ttm" in val.columns:
            dv_ttm = pivot(val, "dv_ttm")
        if "dv_ratio" in val.columns:
            dv_ratio = pivot(val, "dv_ratio")
        if "market_cap" in val.columns:
            mc = pivot(val, "market_cap")

    # ── 对齐到共同日期和股票 ──
    common_dates = c.index.intersection(rets.index)
    c = c.loc[common_dates]
    o = o.loc[common_dates]
    h = h.loc[common_dates]
    l = l.loc[common_dates]
    v = v.loc[common_dates]
    a = a.loc[common_dates]
    rets = rets.loc[common_dates]

    # 找成交量最高的 top_n 股票
    recent_vol = v.tail(60).mean().sort_values(ascending=False)
    top = recent_vol.head(top_n).dropna().index

    # 再过滤到这些股票有数据和估值数据的
    valid_stocks = [s for s in top if s in c.columns]
    if len(valid_stocks) > top_n:
        valid_stocks = valid_stocks[:top_n]

    c = c[valid_stocks]
    o = o[valid_stocks]
    h = h[valid_stocks]
    l = l[valid_stocks]
    v = v[valid_stocks]
    a = a[valid_stocks]
    rets = rets[valid_stocks]

    # 估值数据对齐到这些股票
    pe = pe[pe.columns.intersection(valid_stocks)] if pe is not None else None
    pb = pb[pb.columns.intersection(valid_stocks)] if pb is not None else None
    ps = ps[ps.columns.intersection(valid_stocks)] if ps is not None else None
    pcf = pcf[pcf.columns.intersection(valid_stocks)] if pcf is not None else None
    dv_ttm = (
        dv_ttm[dv_ttm.columns.intersection(valid_stocks)]
        if dv_ttm is not None
        else None
    )
    dv_ratio = (
        dv_ratio[dv_ratio.columns.intersection(valid_stocks)]
        if dv_ratio is not None
        else None
    )
    mc = mc[mc.columns.intersection(valid_stocks)] if mc is not None else None

    return {
        "c": c,
        "o": o,
        "h": h,
        "l": l,
        "v": v,
        "a": a,
        "rets": rets,
        "pe": pe,
        "pb": pb,
        "ps": ps,
        "pcf": pcf,
        "dv_ttm": dv_ttm,
        "dv_ratio": dv_ratio,
        "mc": mc,
    }


# ═══════ 2. 因子计算 ═══════


def compute_defense_quality_factors(d):
    """防御基本面因子"""
    c, rets, pe, pb, ps, pcf = d["c"], d["rets"], d["pe"], d["pb"], d["ps"], d["pcf"]
    dv_ttm, dv_ratio, mc = d["dv_ttm"], d["dv_ratio"], d["mc"]
    v, a = d["v"], d["a"]

    panels = {}
    log_ret = np.log(c / c.shift(1))

    # ── Quality ──
    vol_60 = rets.rolling(60, min_periods=20).std()
    panels["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / vol_60.replace(
        0, np.nan
    )
    panels["quality_profitability"] = (
        rets.rolling(20).apply(
            lambda x: (x > 0).mean() if len(x) == 20 else np.nan, raw=True
        )
        - 0.5
    )
    panels["quality_price_stability"] = -vol_60 / c.rolling(60).mean().replace(
        0, np.nan
    )

    # ── Value (from valuation) ──
    if pe is not None:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan
        )
    if pb is not None:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
    if ps is not None:
        panels["value_sales_to_price"] = 1.0 / ps.replace(0, np.nan)
    if pcf is not None:
        panels["value_cashflow_to_price"] = 1.0 / pcf.replace(0, np.nan)

    # ── Dividend ──
    if dv_ttm is not None:
        panels["dividend_yield_ttm"] = dv_ttm
    if dv_ratio is not None:
        panels["dividend_yield_trailing"] = dv_ratio

    if dv_ttm is not None:
        dv_mean = dv_ttm.rolling(60, min_periods=10).mean()
        dv_std = dv_ttm.rolling(60, min_periods=10).std()
        panels["dividend_stability"] = -dv_std / dv_mean.replace(0, np.nan)
        panels["dividend_growth_ttm"] = (
            dv_ttm / dv_ttm.shift(252).replace(0, np.nan) - 1
        )

    return panels


def compute_vpin_factors(d):
    """知情交易概率（PIN/VPIN）因子"""
    c, rets, v, a = d["c"], d["rets"], d["v"], d["a"]

    panels = {}
    log_ret = np.log(c / c.shift(1))
    signed_vol = v * np.sign(log_ret.fillna(0))

    # VPIN
    for w in [5, 10, 20]:
        panels[f"vpin_{w}"] = signed_vol.rolling(w).sum().abs() / v.rolling(
            w
        ).sum().replace(0, np.nan)
        panels[f"order_imbalance_{w}"] = signed_vol.rolling(w).sum() / v.rolling(
            w
        ).sum().replace(0, np.nan)

    # Amihud Illiquidity
    ret_pct = c.pct_change()
    for w in [20, 60]:
        illiq = (ret_pct.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
        panels[f"amihud_illiq_{w}"] = -illiq  # negative = more liquid = better

    # Dollar Volume
    for w in [20, 60]:
        panels[f"dollar_volume_{w}"] = a.rolling(w, min_periods=10).mean()

    # Price Impact
    for w in [20]:
        impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
        panels[f"price_impact_{w}"] = -impact.rolling(w, min_periods=10).mean()

    return panels


def compute_sentiment_factors(d):
    """Baker-Wurgler 风格情绪因子"""
    c, rets, v, a = d["c"], d["rets"], d["v"], d["a"]
    mc = d.get("mc")

    panels = {}

    # ── 换手率变化 ──
    vol_ma20 = v.rolling(20, min_periods=10).mean()
    vol_std20 = v.rolling(20, min_periods=10).std()
    panels["sentiment_vol_abnormality"] = (v / vol_ma20).rank(axis=1, pct=True)
    panels["sentiment_amount_abnormality"] = (
        a / a.rolling(20, min_periods=10).mean()
    ).rank(axis=1, pct=True)

    # ── 波动率偏离 ──
    vol_20 = rets.rolling(20, min_periods=10).std()
    mkt_vol = vol_20.mean(axis=1)
    panels["sentiment_vol_deviation"] = vol_20.sub(mkt_vol, axis=0)

    # ── 涨跌比（市场情绪广度）──
    adv_ratio = rets.apply(lambda x: (x > 0).mean(), axis=1)
    for w in [1, 5, 10]:
        adv = adv_ratio.rolling(w).mean()
        panels[f"sentiment_adv_{w}d"] = adv.to_frame().reindex(
            columns=rets.columns, method="ffill"
        )

    # ── 成交量趋势背离 ──
    panels["sentiment_vol_trend"] = vol_ma20 / v.rolling(
        60, min_periods=20
    ).mean().replace(0, np.nan)

    # ── 题材动量（连板）──
    for w in [3, 5]:
        streak_up = rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        panels[f"sentiment_streak_up_{w}"] = streak_up
        streak_down = rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() if len(x) == w else np.nan, raw=True
        )
        panels[f"sentiment_streak_down_{w}"] = -streak_down

    return panels


# ═══════ 3. 评估引擎 ═══════


def rank_ic_eval(panel, rets, min_dates=15, min_stocks=30):
    """计算单个因子的 rank IC 和分组收益"""
    common_d = panel.index.intersection(rets.index)
    common_s = panel.columns.intersection(rets.columns)
    if len(common_d) < min_dates or len(common_s) < min_stocks:
        return None

    f = panel.loc[common_d, common_s]
    r = rets.loc[common_d, common_s]

    # Rank IC
    rank_ic = cross_sectional_ic(f, r, method="rank", min_stocks=10).dropna()
    if len(rank_ic) < min_dates:
        return None

    ic_mean = float(rank_ic.mean())
    ic_std = float(rank_ic.std(ddof=1))
    ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
    ic_pos = float((rank_ic > 0).mean())

    # Quintile returns
    cum_ret = (1 + r.tail(5)).prod() - 1
    q = f.tail(5).rank(axis=1, pct=True)
    q_avg = q.mean()
    q_bins = pd.qcut(q_avg, 5, labels=["Q1", "Q2", "Q3", "Q4", "Q5"], duplicates="drop")
    q_ret = cum_ret.groupby(q_bins).mean()

    # Top-bottom spread
    if len(q_ret) >= 5:
        spread = q_ret.iloc[-1] - q_ret.iloc[0]
    else:
        spread = 0.0

    return {
        "ic_mean": round(ic_mean, 4),
        "ic_std": round(ic_std, 4),
        "ic_ir": round(ic_ir, 4),
        "ic_pos_ratio": round(ic_pos, 3),
        "n_dates": len(rank_ic),
        "n_stocks": f.shape[1],
        "q1_ret": round(float(q_ret.iloc[0]) * 100, 2) if len(q_ret) >= 5 else None,
        "q5_ret": round(float(q_ret.iloc[-1]) * 100, 2) if len(q_ret) >= 5 else None,
        "spread_5d": round(float(spread) * 100, 2),
    }


def evaluate_all(panels, rets, min_dates=15, min_stocks=30):
    """评估所有因子"""
    results = []
    for name, panel in panels.items():
        result = rank_ic_eval(panel, rets, min_dates, min_stocks)
        if result is not None:
            result["factor"] = name
            results.append(result)

    df = pd.DataFrame(results)
    if len(df) > 0:
        df = df.sort_values("ic_ir", ascending=False).reset_index(drop=True)
    return df


# ═══════ 4. 主流程 ═══════

if __name__ == "__main__":
    print("=" * 60)
    print("  防御基本面 + PIN/VPIN + 题材情绪 因子补充评估")
    print("=" * 60)

    # Step 1: 加载数据
    print("\n[1/4] Loading market + valuation data...", end=" ")
    sys.stdout.flush()
    data = load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500)
    print(f"OK — {len(data['rets'])} days × {data['rets'].shape[1]} stocks")

    # Step 2: 计算三组补充因子
    print("[2/4] Computing new factor panels...")

    panels = {}

    print("  → Defense quality + value + dividend...", end=" ")
    dp = compute_defense_quality_factors(data)
    for k, v in dp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(dp)} panels")

    print("  → PIN/VPIN (informed trading)...", end=" ")
    vp = compute_vpin_factors(data)
    for k, v in vp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(vp)} panels")

    print("  → Baker-Wurgler sentiment composite...", end=" ")
    sp = compute_sentiment_factors(data)
    for k, v in sp.items():
        if not v.empty and v.shape[1] > 0:
            panels[k] = v
    print(f"{len(sp)} panels")

    print(f"\n  Total new factor panels: {len(panels)}")

    # Step 3: 评估
    print("[3/4] Evaluating rank IC and quintile returns...")
    results = evaluate_all(panels, data["rets"])

    # Step 4: 输出报告
    print("\n[4/4] Reporting...\n")

    categories = {
        "defense": [
            k for k in panels if k.startswith(("quality_", "value_", "dividend_"))
        ],
        "vpin": [
            k
            for k in panels
            if k.startswith(
                ("vpin_", "order_imbalance", "amihud_", "dollar_volume", "price_impact")
            )
        ],
        "sentiment": [k for k in panels if k.startswith("sentiment_")],
    }

    for cat_name, cat_keys in categories.items():
        cat_results = results[results["factor"].isin(cat_keys)]
        if len(cat_results) == 0:
            continue

        print(f"  ▸ {cat_name.upper()} ({len(cat_results)} factors)")
        print(f"    {'Factor':<28} {'IC':>7} {'IR':>7} {'Q1':>7} {'Q5':>7} {'Sprd':>7}")
        print(f"    {'-' * 28} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7}")
        for _, r in cat_results.iterrows():
            print(
                f"    {r['factor']:<28} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} "
                f"{r['q1_ret'] if r['q1_ret'] else 'N/A':>7} {r['q5_ret'] if r['q5_ret'] else 'N/A':>7} "
                f"{r['spread_5d']:>7.2f}%"
            )
        print()

    print("\n  ▸ ALL FACTORS sorted by IC_IR")
    print(f"    {'Factor':<30} {'IC':>7} {'IR':>7} {'N(days)':>8} {'N(stk)':>7}")
    print(f"    {'-' * 30} {'-' * 7} {'-' * 7} {'-' * 8} {'-' * 7}")
    for _, r in results.head(20).iterrows():
        print(
            f"    {r['factor']:<30} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} "
            f"{r['n_dates']:>8} {r['n_stocks']:>7}"
        )

    # Print also the bottom to show negative IC factors
    print("\n  ▸ BOTTOM 10 (negative IC)")
    for _, r in results.tail(10).iterrows():
        print(
            f"    {r['factor']:<30} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} "
            f"{r['n_dates']:>8} {r['n_stocks']:>7}"
        )

    # Save
    out_dir = Path("output/temp/evaluation/defense_alpha_theme")
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(out_dir / "missing_factors_eval.csv", index=False)
    print(f"\n  Results saved to {out_dir / 'missing_factors_eval.csv'}")

    # Summary stats
    print("\n  ─── Summary ───")
    for cat_name, cat_keys in categories.items():
        cat_results = results[results["factor"].isin(cat_keys)]
        if len(cat_results) > 0:
            avg_ic = cat_results["ic_mean"].mean()
            avg_ir = cat_results["ic_ir"].mean()
            best = cat_results.loc[cat_results["ic_ir"].idxmax()]
            print(
                f"  {cat_name}: avg_IC={avg_ic:.4f} avg_IR={avg_ir:.4f} best={best['factor']}(IR={best['ic_ir']:.4f})"
            )

    print("\nDone.")
