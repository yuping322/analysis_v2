"""validate_shrinkage_fast.py — 快速验证 ."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy import stats as sp_stats

from analysis_v2.core import FactorCache

OUTPUT_DIR = Path("data_cache/temp/research/factor_groups")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
START, END = "2023-01-01", "2026-07-01"

GROUPS = {
    "G1_MomentumPower": [
        "price_1m",
        "factor_momentum",
        "defense_profitability",
        "dim_quality",
        "raw_money_flow_large_net_inflow_lag0",
        "raw_money_flow_super_large_net_inflow_lag0",
    ],
    "G3_GrowthEngine": ["price_1m", "yoy_roe", "yoy_ocfps_q"],
    "G5_GrowthQuality": [
        "price_1m",
        "yoy_roe",
        "yoy_ocfps_q",
        "sue",
        "defense_profitability",
        "xa_qvix500_mom10_amt_corr",
        "raw_money_flow_super_large_net_inflow_lag0",
        "rank_1m",
        "raw_daily_volume_lag0",
    ],
}

BARRA = [
    "beta",
    "momentum",
    "residual_volatility",
    "liquidity_barra",
    "book_to_price",
    "size",
    "non_linear_size",
    "growth",
    "leverage",
]
BENCH = [
    "amount_ma_5",
    "vol_ma_5",
    "vol_ma_10",
    "rsi_6",
    "momentum_3",
    "skew_60",
    "kurt_60",
    "obv",
    "cmf_20",
    "dvol_20",
]


def orthogonalized_ic(comp, ret, risk_panels):
    common_d = comp.index.intersection(ret.index)
    common_s = comp.columns.intersection(ret.columns)
    c, r = comp.loc[common_d, common_s], ret.loc[common_d, common_s]
    risk_vals = {k: v.loc[common_d, common_s] for k, v in risk_panels.items()}
    ric = []
    for dt in common_d:
        fv = c.loc[dt].fillna(0).values
        X = np.column_stack(
            [risk_vals[k].loc[dt].fillna(0).values for k in risk_panels]
        )
        X = np.column_stack([np.ones(X.shape[0]), X])
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(fv))
        if valid.sum() < 30:
            continue
        Xv, fvv = X[valid], fv[valid]
        pred = Xv @ np.linalg.lstsq(Xv, fvv, rcond=None)[0]
        res = fvv - pred
        rv = r.loc[dt, common_s[valid]].values
        if len(res) >= 10:
            corr, _ = sp_stats.spearmanr(res, rv)
            if not np.isnan(corr):
                ric.append((dt, corr))
    return pd.Series({d: v for d, v in ric})


def main():
    t0 = time.time()
    cache, eval_ = FactorCache(), FactorEval()
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)
    print(f"  Ret: {ret.shape}")

    panels = {}
    for fs in GROUPS.values():
        for f in fs:
            if f not in panels:
                try:
                    p = cache.get(f, START, END)
                    if p is not None and not p.empty:
                        panels[f] = p
                except:
                    pass
    risk_panels = {}
    for f in BARRA:
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty:
                risk_panels[f] = p
        except:
            pass
    bench_panels = {}
    for f in BENCH:
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty:
                bench_panels[f] = p
        except:
            pass

    print(
        f"  Panels: {len(panels)}, Risk: {len(risk_panels)}, Bench: {len(bench_panels)}"
    )

    all_rows = []
    for gname, fs in GROUPS.items():
        gp = {f: panels[f] for f in fs if f in panels}
        if len(gp) < 2:
            continue
        common_d = list(gp.values())[0].index
        common_s = list(gp.values())[0].columns

        # eq composite
        eq = pd.DataFrame(0.0, index=common_d, columns=common_s)
        for p in gp.values():
            rk = p.rank(axis=1, pct=True)
            eq += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
        eq /= len(gp)

        for label, comp in [("eq", eq)]:
            ic = eval_.ic(comp, ret).dropna()
            if len(ic) < 20:
                continue
            sm = eval_.ic_summary(ic)
            t, p = sp_stats.ttest_1samp(ic, 0)

            # Barra orthogonalized
            ric = orthogonalized_ic(comp, ret, risk_panels)
            ort_ic = {}
            if len(ric) >= 20:
                t_ort, p_ort = sp_stats.ttest_1samp(ric, 0)
                ort_ic = {
                    "mean": float(ric.mean()),
                    "ir": float(ric.mean() / ric.std() * np.sqrt(len(ric)))
                    if ric.std() > 1e-10
                    else 0,
                    "t": float(t_ort),
                    "p": float(p_ort),
                    "n": len(ric),
                }

            # Long-Short
            ls = eval_.long_short(comp, ret).dropna()
            ls_s = (
                float(ls.mean() / ls.std() * np.sqrt(252))
                if len(ls) > 5 and ls.std() > 1e-10
                else 0
            )

            c1 = sm["mean_ic"] > 0.03 and sm["ir"] > 0.5

            # Incremental IC vs bench
            inc = 0.0
            if bench_panels:
                be = pd.DataFrame(0.0, index=common_d, columns=common_s)
                for p in bench_panels.values():
                    rk = p.rank(axis=1, pct=True)
                    be += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
                be /= len(bench_panels)
                bic = eval_.ic(be, ret).dropna()
                cd = ic.index.intersection(bic.index)
                if len(cd) >= 20:
                    inc = float((ic.loc[cd] - bic.loc[cd]).mean())

            c2 = inc > 0.005
            all_rows.append(
                {
                    "group": gname,
                    "method": label,
                    "ic": round(sm["mean_ic"], 4),
                    "ir": round(sm["ir"], 2),
                    "t": round(t, 2),
                    "p": round(p, 4),
                    "ort_ic": round(ort_ic.get("mean", 0), 4),
                    "ort_t": round(ort_ic.get("t", 0), 2),
                    "ls_s": round(ls_s, 2),
                    "inc_ic": round(inc, 4),
                    "c1": c1,
                    "c2": c2,
                }
            )

            print(
                f"  {gname}/{label}: IC={sm['mean_ic']:.4f} IR={sm['ir']:.2f} ort_t={ort_ic.get('t', 0):.2f} LS={ls_s:.2f} inc={inc:.4f}"
            )

    # Find best per group
    for g in ["G1_MomentumPower", "G3_GrowthEngine", "G5_GrowthQuality"]:
        rs = [r for r in all_rows if r["group"] == g]
        if not rs:
            continue
        best = max(rs, key=lambda x: x.get("ls_s", 0))
        print(
            f"\n  Best {g}: {best['method']} LS={best['ls_s']} IC={best['ic']} IR={best['ir']} inc={best['inc_ic']}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_{ts}.json"
    out.write_text(
        json.dumps(
            {
                "results": all_rows,
                "params": {
                    "start": START,
                    "end": END,
                    "barra": len(risk_panels),
                    "bench": len(bench_panels),
                },
                "meta": {"elapsed": time.time() - t0},
            },
            indent=2,
            default=str,
        )
    )
    print(f"\nSaved: {out} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
