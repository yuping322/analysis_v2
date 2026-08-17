"""
缺失因子正确评估（修复 look-ahead bias）
复用 cross_sectional_ic，使用前向收益
"""

import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent.parent))
from analysis_v2.core.ic_core import cross_sectional_ic, ic_summary

CACHE = "data_cache/market_data/daily"


def load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500):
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
            cols = ["symbol", "close", "volume", "amount"]
            df = pd.read_parquet(os.path.join(dpath, files[0]), columns=cols)
        except:
            continue
        if "adjust" in df.columns:
            df = df[df["adjust"] == "hfq"]
        df = df.drop_duplicates(subset=["symbol"])
        df["date"] = pd.to_datetime(d)
        ohlcv_all.append(df)

    ohlcv = pd.concat(ohlcv_all, ignore_index=True) if ohlcv_all else pd.DataFrame()
    ohlcv["symbol"] = ohlcv["symbol"].str.upper()

    def pivot(df, col):
        return (
            df.pivot_table(index="date", columns="symbol", values=col, aggfunc="first")
            .sort_index()
            .astype(float)
        )

    c = pivot(ohlcv, "close")
    v = pivot(ohlcv, "volume")
    a = pivot(ohlcv, "amount")

    rets_1d = c.pct_change()

    # Top 500 by volume
    recent_vol = v.tail(60).mean().sort_values(ascending=False)
    top = recent_vol.head(top_n).dropna().index
    valid_stocks = [s for s in top if s in c.columns][:top_n]

    c = c[valid_stocks]
    v = v[valid_stocks]
    a = a[valid_stocks]
    rets_1d = rets_1d[valid_stocks]

    # Valuation data (stale but usable)
    val_dir = os.path.join(CACHE, "stock_valuation")
    vdates = sorted(
        [
            d.split("=")[1]
            for d in os.listdir(val_dir)
            if d.startswith("date=") and start <= d.split("=")[1] <= "2026-05-08"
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
        if len(df) < 100:
            continue
        df["date"] = pd.to_datetime(d)
        val_all.append(df)

    val = pd.concat(val_all, ignore_index=True) if val_all else pd.DataFrame()
    if not val.empty:
        val["symbol"] = val["symbol"].str.upper()

    pe = pb = ps = pcf = dv_ttm = mc = None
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
        if "market_cap" in val.columns:
            mc = pivot(val, "market_cap")

    # Forward-fill valuation to latest
    for vp in [pe, pb, ps, pcf, dv_ttm]:
        if vp is not None and not vp.empty:
            vp.index = pd.to_datetime(vp.index)

    return {
        "c": c,
        "v": v,
        "a": a,
        "rets_1d": rets_1d,
        "pe": pe,
        "pb": pb,
        "ps": ps,
        "pcf": pcf,
        "dv_ttm": dv_ttm,
        "mc": mc,
    }


# ═══════ 因子计算（所有因子 PANEL 为 date x symbol，使用截至 t 的数据）═══════
def compute_defense_factors(d):
    c, rets = d["c"], d["rets_1d"]
    pe, pb, ps, pcf, dv_ttm = d["pe"], d["pb"], d["ps"], d["pcf"], d["dv_ttm"]
    panels = {}
    log_ret = np.log(c / c.shift(1))

    vol_60 = rets.rolling(60, min_periods=20).std()
    panels["quality_raw"] = log_ret.rolling(60, min_periods=20).mean() / vol_60.replace(
        0, np.nan
    )
    panels["quality_profitability"] = (
        rets.rolling(20, min_periods=15).apply(
            lambda x: (x > 0).mean() if len(x) >= 15 else np.nan, raw=True
        )
        - 0.5
    )
    panels["quality_price_stability"] = -vol_60 / c.rolling(60).mean().replace(
        0, np.nan
    )

    if pe is not None:
        panels["value_earnings_yield"] = 1.0 / pe.clip(lower=1e-10).replace(
            [np.inf, -np.inf, 0], np.nan
        )
    if pb is not None:
        panels["value_book_to_price"] = 1.0 / pb.replace(0, np.nan)
    if dv_ttm is not None:
        panels["dividend_yield_ttm"] = dv_ttm

    return panels


def compute_vpin_factors(d):
    c, rets, v, a = d["c"], d["rets_1d"], d["v"], d["a"]
    panels = {}
    log_ret = np.log(c / c.shift(1))
    signed_vol = v * np.sign(log_ret.fillna(0))

    for w in [5, 10, 20]:
        panels[f"vpin_{w}"] = signed_vol.rolling(
            w, min_periods=3
        ).sum().abs() / v.rolling(w, min_periods=3).sum().replace(0, np.nan)
        panels[f"order_imbalance_{w}"] = signed_vol.rolling(
            w, min_periods=3
        ).sum() / v.rolling(w, min_periods=3).sum().replace(0, np.nan)

    ret_pct = c.pct_change()
    for w in [20, 60]:
        illiq = (ret_pct.abs() / a.replace(0, np.nan)).rolling(w, min_periods=10).mean()
        panels[f"amihud_illiq_{w}"] = -illiq
        panels[f"dollar_volume_{w}"] = np.log(a.rolling(w, min_periods=10).mean())

    impact = (ret_pct.abs() / v).replace([np.inf, -np.inf], np.nan)
    panels["price_impact_20"] = -impact.rolling(20, min_periods=10).mean()

    return panels


def compute_sentiment_factors(d):
    c, rets, v, a = d["c"], d["rets_1d"], d["v"], d["a"]
    panels = {}

    vol_ma20 = v.rolling(20, min_periods=10).mean()
    panels["sentiment_vol_abnormality"] = np.log(v / vol_ma20.replace(0, np.nan))
    panels["sentiment_amount_abnormality"] = np.log(
        a / a.rolling(20, min_periods=10).mean().replace(0, np.nan)
    )

    vol_20 = rets.rolling(20, min_periods=10).std()
    mkt_vol = vol_20.mean(axis=1)
    panels["sentiment_vol_deviation"] = vol_20.sub(mkt_vol, axis=0)

    adv_ratio = rets.apply(lambda x: (x > 0).mean(), axis=1)
    for w in [1, 5, 10]:
        adv = adv_ratio.rolling(w).mean()
        panels[f"sentiment_adv_{w}d"] = pd.DataFrame(
            np.broadcast_to(adv.values[:, None], (len(adv), len(rets.columns))),
            index=adv.index,
            columns=rets.columns,
        ).astype(float)

    panels["sentiment_vol_trend"] = np.log(
        vol_ma20 / v.rolling(60, min_periods=20).mean().replace(0, np.nan)
    )

    for w in [3, 5]:
        streak_up = rets.rolling(w).apply(
            lambda x: (x > 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
        )
        panels[f"sentiment_streak_up_{w}"] = streak_up
        streak_down = rets.rolling(w).apply(
            lambda x: (x < 0).all() * x.sum() / w if len(x) == w else np.nan, raw=True
        )
        panels[f"sentiment_streak_down_{w}"] = -streak_down

    return panels


# ═══════ 正确的评估（使用前向收益）═══════
def evaluate_factor_panel(
    panel, rets_1d, periods=(1, 5, 10), min_dates=15, min_stocks=30
):
    """用前向收益率正确评估因子"""
    results = []

    for name in list(panel.keys()):
        fp = panel[name].copy()
        if fp.isna().all(axis=1).mean() > 0.5:
            continue

        # Factor uses data UP TO date t
        # We predict forward returns starting from t+1
        for period in periods:
            # Forward return from t+1 to t+period
            fwd_rets = rets_1d.shift(-period).rolling(period).sum()

            # Align: factor at t predicts forward return at t
            common_d = fp.index.intersection(fwd_rets.index)
            if len(common_d) < min_dates:
                continue

            fp_a = fp.loc[common_d]
            fwd_a = fwd_rets.loc[common_d]

            # Drop factor rows that are all NaN
            valid_rows = fp_a.notna().any(axis=1)
            fp_a = fp_a[valid_rows]
            fwd_a = fwd_a[valid_rows]

            if len(fp_a) < min_dates or fp_a.shape[1] < min_stocks:
                continue

            try:
                ic_series = cross_sectional_ic(
                    fp_a, fwd_a, method="rank", min_stocks=min_stocks
                )
            except Exception as e:
                continue

            valid_ic = ic_series.dropna()
            if len(valid_ic) < min_dates:
                continue

            summary = ic_summary(valid_ic)
            results.append(
                {
                    "factor": name,
                    "period": period,
                    "ic_mean": round(summary["ic_mean"], 4),
                    "ic_std": round(summary["ic_std"], 4),
                    "ic_ir": round(summary["ic_ir"], 4),
                    "ic_pos_ratio": round(summary["ic_positive_ratio"], 3),
                    "n_dates": summary["n_dates"],
                    "n_stocks": fp_a.shape[1],
                }
            )

    return pd.DataFrame(results)


# ═══════ 主流程 ═══════
if __name__ == "__main__":
    print("=" * 65)
    print("  缺失因子——正确评估（无 look-ahead bias）")
    print("=" * 65)

    print("\n[1/3] 加载数据...", end=" ")
    sys.stdout.flush()
    d = load_stock_data(start="2025-09-01", end="2026-06-26", top_n=500)
    print(f"OK — {len(d['rets_1d'])} 天 × {d['rets_1d'].shape[1]} 只股票")

    print("[2/3] 计算因子面板...")
    panels = {}

    for name, func in [
        ("防御基本面", compute_defense_factors),
        ("PIN/VPIN", compute_vpin_factors),
        ("题材情绪", compute_sentiment_factors),
    ]:
        print(f"  → {name}...", end=" ")
        p = func(d)
        for k, v in p.items():
            if v is not None and not v.empty and v.shape[1] > 0:
                panels[k] = v
        print(
            f"{len(p)}面板 ({sum(1 for v in p.values() if v is not None and not v.empty)} OK)"
        )

    print(f"\n  总因子: {len(panels)}")

    print("[3/3] 评估前向IC（无look-ahead）...")
    results = evaluate_factor_panel(panels, d["rets_1d"], periods=(1, 5, 10))

    print(f"\n  评估完成: {len(results)} 个因子-周期组合\n")

    # Group by period
    for period in [1, 5, 10]:
        sub = results[results["period"] == period].sort_values("ic_ir", ascending=False)
        if len(sub) == 0:
            continue
        print(f"  ▸ 持有期 {period}日 ({len(sub)} 因子)")
        print(f"    {'Factor':<32} {'IC':>7} {'IR':>7} {'PosR':>6} {'N_dt':>5}")
        print(f"    {'-' * 32} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 5}")
        for _, r in sub.iterrows():
            print(
                f"    {r['factor']:<32} {r['ic_mean']:>7.4f} {r['ic_ir']:>7.4f} {r['ic_pos_ratio']:>6.3f} {r['n_dates']:>5}"
            )
        print()

    # Save
    out_dir = os.path.join("output", "temp", "evaluation", "defense_alpha_theme")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "missing_factors_eval_no_lookahead.csv")
    results.to_csv(out_path, index=False)
    print(f"  结果保存: {out_path}")
