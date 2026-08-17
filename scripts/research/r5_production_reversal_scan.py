#!/usr/bin/env python3
"""R5: Production & Reversal Factor Scan.

Scans 42 pre-computed factors: 28 prod_* + 14 momentum/reversal/bridge.
IC5d, rolling stability, top-3 correlation, composite, monthly long-short.

Period: 2020-01-01 to 2026-06-30
Output: data_cache/temp/reports/r5_production_scan/report.md
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from analysis_v2.core import FactorCache

START = "2020-01-01"
END = "2026-06-30"
OUT_DIR = Path("data_cache/temp/reports/r5_production_scan")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MIN_STOCKS = 30
ROLLING_W = 60

ALL_FACTORS = [
    "prod_amt_std",
    "prod_pv_anomaly_std",
    "prod_vol_mean_decline",
    "prod_close_rank_std",
    "prod_amp_vol_std",
    "prod_indneut_ret_amt_std",
    "prod_reversal_5d",
    "prod_low_turnover_20d",
    "prod_vwap_price_std",
    "prod_pv_neg_corr_10d",
    "prod_delta_pv_neg_corr",
    "prod_close_std",
    "prod_ret_amt_std",
    "prod_intraday_ret_std",
    "prod_rel_volume_momentum",
    "prod_vwap_deviation_decay",
    "prod_low_close_var",
    "prod_low_volume_var",
    "prod_volume_amplitude",
    "prod_ret_vol_combo",
    "prod_vwap_vol_combo",
    "prod_indneut_pv_neg_corr",
    "prod_indneut_price_momentum",
    "prod_indneut_ret_vol",
    "prod_vol_exchange_ratio",
    "prod_fund_flow_corr",
    "prod_market_cap_inv",
    "prod_pb_inv",
    "factor_momentum",
    "momentum_10",
    "price_1m",
    "rank_1m",
    "reversal_2y",
    "reverse_1m",
    "flow_net_mom_20",
    "mom_1y",
    "mom5",
    "mom10",
    "mom20",
    "mom60",
    "mom120",
    "talib_mom_10",
]

CATEGORY = {
    "prod_": "Production",
    "factor_momentum": "Momentum",
    "momentum_10": "Momentum",
    "price_1m": "Momentum",
    "rank_1m": "Momentum",
    "reversal_2y": "LongRev",
    "reverse_1m": "Reversal",
    "flow_net_mom_20": "FlowMom",
    "mom_1y": "Bridge",
    "mom5": "Bridge",
    "mom10": "Bridge",
    "mom20": "Bridge",
    "mom60": "Bridge",
    "mom120": "Bridge",
    "talib_mom_10": "Bridge",
}


def cat(name):
    for k, v in CATEGORY.items():
        if name.startswith(k) or name == k:
            return v
    return "Other"


def fmt(v, s="+.4f"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "N/A"
    return f"{v:{s}}"


def roll_stats(ic, w=60):
    c = ic.dropna()
    if len(c) < w // 2:
        return {"mean": np.nan, "std": np.nan, "pos": np.nan}
    r = c.rolling(w, min_periods=w // 2).mean().dropna()
    return {
        "mean": float(r.mean()),
        "std": float(r.std()),
        "pos": float((r > 0).mean()),
    }


def main():
    t0 = time.time()
    cache = FactorCache()

    print("Loading factors...", end=" ", flush=True)
    raw = dict(cache.get_many(ALL_FACTORS, START, END))
    factors = {}
    for n in ALL_FACTORS:
        p = raw.get(n)
        if p is not None and not p.empty and p.shape[1] >= MIN_STOCKS:
            factors[n] = p
    print(f"{len(factors)}")

    print("OHLCV...", end=" ", flush=True)
    o = cache.load_market_panel(START, END)
    close = o["close"]
    fwd5 = close.pct_change(5).shift(-5)
    cd = list(factors)[0]
    cd = factors[cd].index.intersection(fwd5.index)
    fwd5 = fwd5.loc[cd]

    ic_dat = {}
    nd_dat = {}
    fv_dat = {}
    print("IC5d...", end=" ", flush=True)
    for name, panel in factors.items():
        cf = panel.loc[cd]
        syms = cf.columns.intersection(fwd5.columns)
        cf = cf[syms]
        ret = fwd5[syms]
        vals, nds = [], []
        for d in cd:
            xs = cf.loc[d].dropna().astype(float)
            ys = ret.loc[d, xs.index].dropna().astype(float)
            ci = xs.index.intersection(ys.index)
            if len(ci) < MIN_STOCKS:
                continue
            r, _ = spearmanr(xs[ci], ys[ci])
            vals.append(r)
            nds.append(len(ci))
        ic_dat[name] = pd.Series(vals, index=cd[: len(vals)])
        nd_dat[name] = int(np.median(nds)) if nds else 0
        vm = panel.notna().sum(axis=1) >= MIN_STOCKS
        fv_dat[name] = vm[vm].index[0] if vm.any() else pd.NaT

    rows = []
    for name in sorted(factors):
        ic = ic_dat[name].dropna()
        nd = nd_dat[name]
        fd = fv_dat[name]
        cov = len(ic) / max(len(ic_dat[name]), 1)
        if len(ic) < 5:
            rows.append(
                {
                    "f": name,
                    "c": cat(name),
                    "ic": None,
                    "ir": None,
                    "t": None,
                    "cov": cov,
                    "n": nd,
                    "fd": fd,
                    "rm": None,
                    "rs": None,
                    "rp": None,
                }
            )
            continue
        mu = float(ic.mean())
        sd = float(ic.std())
        ir = mu / sd * np.sqrt(len(ic)) if sd > 1e-10 else 0.0
        t = mu / sd * np.sqrt(len(ic)) if sd > 1e-10 else 0.0
        rs = roll_stats(ic_dat[name])
        rows.append(
            {
                "f": name,
                "c": cat(name),
                "ic": mu,
                "ir": ir,
                "t": t,
                "cov": cov,
                "n": nd,
                "fd": fd,
                "rm": rs["mean"],
                "rs": rs["std"],
                "rp": rs["pos"],
            }
        )

    df = pd.DataFrame(rows)
    df["abs"] = df["ic"].abs()
    df = df.sort_values("abs", ascending=False).reset_index(drop=True)

    cutoff = pd.Timestamp("2020-03-01")
    good = df[(df["n"] >= 1000) & df["fd"].notna() & (df["fd"] <= cutoff)]
    top3 = good.head(3)["f"].tolist()
    if len(top3) < 2:
        top3 = df.head(3)["f"].tolist()

    t3p = {}
    for n in top3:
        t3p[n] = factors[n].loc[cd]
    cs = set(t3p[top3[0]].columns)
    for n in top3[1:]:
        cs &= set(t3p[n].columns)
    cs = sorted(cs)
    for n in top3:
        t3p[n] = t3p[n][cs]

    cor = {}
    for i in range(len(top3)):
        for j in range(i + 1, len(top3)):
            a = t3p[top3[i]].values.flatten()
            b = t3p[top3[j]].values.flatten()
            m = ~(np.isnan(a) | np.isnan(b))
            if m.sum() < 10:
                cor[(top3[i], top3[j])] = None
            else:
                r, _ = pearsonr(a[m], b[m])
                cor[(top3[i], top3[j])] = r

    cmu = cir = None
    if len(top3) >= 2:
        cr = sum(t3p[n].rank(axis=1, pct=True) for n in top3) / len(top3)
        cv = []
        for d in cr.index:
            xs = cr.loc[d].dropna().astype(float)
            ys = fwd5.loc[d, xs.index].dropna().astype(float)
            ci = xs.index.intersection(ys.index)
            if len(ci) < MIN_STOCKS:
                continue
            r, _ = spearmanr(xs[ci], ys[ci])
            cv.append(r)
        cc = pd.Series(cv).dropna()
        if len(cc) > 5:
            cmu = float(cc.mean())
            cir = (
                float(cc.mean() / cc.std() * np.sqrt(len(cc)))
                if cc.std() > 1e-10
                else 0.0
            )

    good2 = df[(df["n"] >= 1000) & df["fd"].notna() & (df["fd"] <= cutoff)]
    if len(good2) == 0:
        good2 = df.head(3)
    bn = good2.iloc[0]["f"]
    bp = factors[bn]

    dr = close.pct_change()
    bym = bp.index.to_series().dt.to_period("M")
    td = bp.groupby(bym).apply(lambda g: g.index[0])
    td = [d for d in td if pd.notna(d) and d in bp.index]

    ls20 = []
    for d in td:
        xs = bp.loc[d].dropna().astype(float)
        if len(xs) < 10:
            continue
        nl = max(1, int(len(xs) * 0.1))
        ns = max(1, int(len(xs) * 0.1))
        lg = xs.nlargest(nl).index
        sh = xs.nsmallest(ns).index
        try:
            idx = dr.index.get_loc(d)
        except:
            continue
        hd = dr.index[idx : idx + 20]
        if len(hd) < 5:
            continue
        lr = dr.loc[hd, [s for s in lg if s in dr.columns]].mean(axis=1)
        sr = dr.loc[hd, [s for s in sh if s in dr.columns]].mean(axis=1)
        ls20.append(float((1 + lr - sr - 0.002).prod() - 1))

    ar = av = sh = mdd = None
    if len(ls20) >= 3:
        ls = pd.Series(ls20)
        ar = float(ls.mean() * 12)
        av = float(ls.std() * np.sqrt(12))
        sh = ar / av if av > 1e-10 else 0.0
        cum = (1 + ls).cumprod()
        mdd = float(((cum - cum.expanding().max()) / cum.expanding().max()).min())

    buf = []

    def w(s=""):
        buf.append(s)

    w("# R5: Production & Reversal Factor Scan")
    w(
        f"\n**Period**: {START} ~ {END} | **Factors**: {len(factors)} | **Runtime**: {time.time() - t0:.0f}s\n"
    )
    w("## IC5d Panorama (sorted by |IC5d|)")
    w(
        "| Factor | Category | IC5d | IR5d | t-stat | Coverage | Med N | First | Roll μ | Roll σ | Roll >0 |"
    )
    w(
        "|--------|----------|------|------|--------|----------|-------|-------|--------|--------|---------|"
    )
    for _, r in df.iterrows():
        fd = str(r["fd"])[:10] if pd.notna(r["fd"]) else "N/A"
        w(
            f"| {r['f']} | {r['c']} | {fmt(r['ic'])} | {fmt(r['ir'], '+.2f')} | {fmt(r['t'], '+.2f')} | {fmt(r['cov'], '.0%')} | {r['n']} | {fd} | {fmt(r['rm'])} | {fmt(r['rs'])} | {fmt(r['rp'], '.0%')} |"
        )
    w(f"\n**Top-3 (reliable)**: {', '.join(top3)}")
    if bn != top3[0]:
        w(
            f"**Long-short factor**: {bn} (IC5d={fmt(good2.iloc[0]['ic'])}, N={int(good2.iloc[0]['n'])})"
        )

    w("\n## Top-3 Pairwise Correlation")
    for (a, b), r in sorted(cor.items()):
        w(
            f"- **{a}** vs **{b}**: r = {r:.4f}"
            if r is not None
            else f"- **{a}** vs **{b}**: N/A"
        )

    w("\n## Equal-Weight Composite vs Best Single")
    best = df.iloc[0]
    w(f"| Metric | Best Single ({best['f']}) | Composite (top-3 EW) |")
    w("|---|---|---|")
    w(f"| IC5d | {fmt(best['ic'])} | {fmt(cmu)} |")
    w(f"| IR5d | {fmt(best['ir'], '+.2f')} | {fmt(cir, '+.2f')} |")
    if cmu is not None and best["ic"] is not None:
        d = cmu - best["ic"]
        w(f"\nComposite **{'beats' if d > 0 else 'lags'}** best single by {abs(d):.4f}")

    w(f"\n## Monthly Long-Short: {bn}")
    w("Long top-10%, short bottom-10%, monthly rebalance, 20d hold, 0.2% cost")
    w("| Metric | Value |")
    w("|---|---|")
    w(f"| Ann Return | {fmt(ar, '+.2%')} |")
    w(f"| Ann Vol | {fmt(av, '.2%')} |")
    w(f"| Sharpe | {fmt(sh, '+.2f')} |")
    w(f"| Max DD | {fmt(mdd, '.2%')} |")
    w(f"| N Periods | {len(ls20)} |")

    w("\n---\n" + f"Report: `{OUT_DIR / 'report.md'}`")

    (OUT_DIR / "report.md").write_text("\n".join(buf))
    print("\n".join(buf))

    js = {
        "n_factors": len(factors),
        "top3": top3,
        "best_single_ic5d": float(best["ic"]) if best["ic"] else None,
        "composite_ic5d": cmu,
        "long_short": {"ann_ret": ar, "ann_vol": av, "sharpe": sh, "mdd": mdd},
        "runtime_s": round(time.time() - t0, 1),
    }
    (OUT_DIR / "result.json").write_text(json.dumps(js, indent=2, default=str))


if __name__ == "__main__":
    main()
