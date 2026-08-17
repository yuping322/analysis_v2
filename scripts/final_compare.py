"""
最终版：CPV/CGO/TeamCoin vs P1-P6 完全对齐比较
N=2000 / N=5000 同口径对比 2018-2025 | 20d调仓 | 等权Top-100
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

START = "2018-01-01"
END = "2025-12-31"
TOP_K = 100
REBAL = 20

P1_W = {
    "prod_amt_std": 1 / 6,
    "prod_pv_anomaly_std": 1 / 6,
    "prod_vol_mean_decline": 1 / 6,
    "prod_close_rank_std": 1 / 6,
    "prod_amp_vol_std": 1 / 6,
    "prod_indneut_ret_amt_std": 1 / 6,
}
P3_W = {
    **dict.fromkeys(P1_W, 0.14167),
    "prod_reversal_5d": 0.075,
    "prod_low_turnover_20d": 0.075,
}
P4_W = dict.fromkeys(
    [
        "prod_amt_std",
        "prod_pv_anomaly_std",
        "prod_vol_mean_decline",
        "prod_close_rank_std",
        "prod_vwap_price_std",
        "prod_pv_neg_corr_10d",
        "prod_amp_vol_std",
        "prod_delta_pv_neg_corr",
        "prod_indneut_ret_amt_std",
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
    ],
    0.04,
)
P4_W["prod_vol_exchange_ratio"] = 0.06
P4_W["prod_fund_flow_corr"] = 0.06
P5_F = [
    "prod_amt_std",
    "prod_ret_vol_combo",
    "prod_pv_neg_corr_10d",
    "prod_close_rank_std",
    "prod_indneut_ret_vol",
    "prod_low_volume_var",
    "prod_vol_mean_decline",
    "prod_indneut_price_momentum",
    "prod_rel_volume_momentum",
    "prod_fund_flow_corr",
]
P5_W = dict(zip(P5_F, [0.1] * 10, strict=False))
P6_W = {
    "prod_low_close_var": 0.3,
    "prod_low_volume_var": 0.25,
    "prod_low_turnover_20d": 0.25,
    "prod_close_rank_std": 0.2,
}
P_STRATS = [
    ("P1_ConcentratedV1", P1_W),
    ("P3_ConcentratedV3", P3_W),
    ("P4_BestV5", P4_W),
    ("P5_CleanV1", P5_W),
    ("P6_SecondSalaryV1", P6_W),
]

ALL_PROD = list({k for w in [P1_W, P3_W, P4_W, P5_W, P6_W] for k in w})


def load_data(N: int, load_prod: bool = True) -> dict:
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    md = cache.load_market_panel(START, END)
    close = md["close"].sort_index()
    amt = md.get("amount", close).sort_index()
    vol = md.get("volume", close).sort_index()
    opn = md.get("open", close).sort_index()
    cov = close.notna().sum()
    valid = cov[cov >= 200].index.tolist()
    avg = amt[valid].mean(axis=0).sort_values(ascending=False)
    syms = sorted(avg.head(N).index.tolist())
    for k in [close, amt, vol, opn]:
        k.drop(columns=[c for c in k.columns if c not in syms], inplace=True)
        k.sort_index(inplace=True)
    # novel
    ir = close / opn - 1.0
    v20 = ir.rolling(20, min_periods=10).std()
    r20 = ir.rolling(20, min_periods=10).mean()
    fl = v20.gt(v20.median(axis=1), axis=0).astype(float) * 2 - 1
    novel = {
        "cpv": (-close.rolling(20, min_periods=10).corr(vol)).rank(axis=1, pct=True),
        "cgo": ((close / close.rolling(20, min_periods=10).mean() - 1.0) * -1.0).rank(
            axis=1, pct=True
        ),
        "team_coin": (r20 * fl).rank(axis=1, pct=True),
    }
    # prod
    prod = {}
    if load_prod:
        for fn in ALL_PROD:
            try:
                df = cache.get(fn, START, END)
                if df is not None and not df.empty:
                    common = [s for s in syms if s in df.columns]
                    prod[fn] = df[common].sort_index()
            except Exception:
                pass
    return {"close": close, "symbols": syms, "novel": novel, "prod": prod}


def composite(w: dict, panels: dict, close: pd.DataFrame) -> pd.DataFrame:
    s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for fn, wt in w.items():
        if fn not in panels:
            continue
        p = (
            panels[fn]
            .reindex(index=close.index, columns=close.columns)
            .ffill()
            .bfill()
            .fillna(0.5)
        )
        s += p.rank(axis=1, pct=True) * wt
    return s


def bt(sc: pd.DataFrame, close: pd.DataFrame) -> dict:
    fw = close.shift(-REBAL) / close - 1.0
    rd = close.index[::REBAL]
    if len(rd) and rd[0] != close.index[0]:
        rd = close.index[[0]] + rd
    dr = pd.Series(index=close.index, dtype=float)
    ic = []
    for i, d in enumerate(rd):
        if d not in close.index:
            continue
        pe = rd[i + 1] if i + 1 < len(rd) else close.index[-1]
        s = sc.loc[d].dropna()
        if len(s) < TOP_K:
            continue
        pk = s.nlargest(TOP_K).index
        pr = close.index[(close.index >= d) & (close.index < pe)]
        if len(pr) <= 1:
            continue
        dr.loc[pr] = close.loc[pr, pk].pct_change(fill_method=None).mean(axis=1)
        fr = fw.loc[d] if d in fw.index else pd.Series(dtype=float)
        c = s.dropna().align(fr, join="inner")
        if len(c[0]) >= 20:
            from scipy.stats import spearmanr

            ic.append(spearmanr(c[0], c[1])[0])
    dr = dr.dropna()
    if len(dr) < 20:
        return {}
    cum = (1 + dr).cumprod()
    tr = float(cum.iloc[-1] - 1)
    ny = len(dr) / 252
    ar = (1 + tr) ** (1 / ny) - 1 if ny > 0 else 0
    av = float(dr.std() * np.sqrt(252))
    sp = ar / av if av > 0 else 0
    pk = cum.expanding().max()
    dd = (cum - pk) / pk
    md = float(dd.min())
    ca = ar / abs(md) if md < 0 else 0
    wr = float((dr > 0).mean())
    icm = float(np.nanmean(ic)) if ic else 0
    ics = float(np.nanstd(ic)) if len(ic) > 1 else 0
    icir = icm / ics * np.sqrt(252) if ics > 0 else 0
    yby = {
        str(k): float((1 + dr[dr.index.year == k]).prod() - 1)
        for k in dr.index.year.unique()
    }
    return {
        "ann_return": round(ar, 6),
        "sharpe": round(sp, 4),
        "max_dd": round(md, 6),
        "calmar": round(ca, 4),
        "win_rate": round(wr, 4),
        "avg_ic": round(icm, 4),
        "ic_ir": round(icir, 4),
        "total_return": round(tr, 6),
        "ann_vol": round(av, 6),
        "year_by_year": yby,
    }


def run(N: int, load_prod: bool = True) -> list[dict]:
    data = load_data(N, load_prod=load_prod)
    c = data["close"]
    nv = data["novel"]
    pr = data["prod"]
    print(f"  N={N}: close {c.shape}, prod factors loaded: {len(pr)}", flush=True)
    # P scores
    ps = {}
    if load_prod:
        for pn, pw in P_STRATS:
            sc = composite(pw, pr, c)
            if not sc.isna().all().all():
                ps[pn] = sc
    # Novel scores
    ns = {
        "CPV_only": nv["cpv"],
        "CGO_only": nv["cgo"],
        "TeamCoin_only": nv["team_coin"],
        "CGO+CPV": nv["cgo"] * 0.5 + nv["cpv"] * 0.5,
        "Novel3_equal": nv["cpv"] * 1 / 3 + nv["cgo"] * 1 / 3 + nv["team_coin"] * 1 / 3,
    }
    all_ = {**ps, **ns}
    results = []
    print(
        f"  {'Strategy':<25} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7} {'Win':>5}",
        flush=True,
    )
    print(f"  {'-' * 70}", flush=True)
    for sn, sc in sorted(all_.items()):
        r = bt(sc, c)
        if not r:
            continue
        r["name"] = sn
        results.append(r)
        print(
            f"  {sn:<25} {r['ann_return']:>+7.2%} {r['sharpe']:>7.3f} {r['max_dd']:>6.2%} {r['calmar']:>7.3f} {r['win_rate']:>4.1%}",
            flush=True,
        )
    print(f"  {'-' * 70}")
    return results


def main():
    t0 = time.time()
    all_res = {}
    for N, load_prod in [(2000, True), (5000, False)]:
        print(f"\n{'=' * 72}")
        print(f"  N={N}", flush=True)
        print(f"{'=' * 72}")
        all_res[f"N={N}"] = run(N, load_prod=load_prod)
    # Summary
    print(f"\n{'=' * 72}")
    print("  FINAL SUMMARY", flush=True)
    print(f"{'=' * 72}")
    for label in ["N=2000", "N=5000"]:
        print(f"\n  --- {label} ---")
        print(
            f"  {'Strategy':<25} {'AnnRet':>8} {'Sharpe':>7} {'MaxDD':>7} {'Calmar':>7}"
        )
        print(f"  {'-' * 65}")
        for r in sorted(all_res[label], key=lambda x: -x["sharpe"]):
            print(
                f"  {r['name']:<25} {r['ann_return']:>+7.2%} {r['sharpe']:>7.3f} {r['max_dd']:>6.2%} {r['calmar']:>7.3f}"
            )
    p = Path("data_cache/temp/research/compare_final.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(all_res, f, indent=2, default=str)
    print(f"\n  Total: {time.time() - t0:.0f}s")
    print(f"  Saved: {p}")


if __name__ == "__main__":
    main()
