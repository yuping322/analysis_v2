"""validate_final_v2.py — 验证, 从 2024-01-01 开始 (因子需要预热)."""

from __future__ import annotations

import gc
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
START = "2024-01-01"
END = "2026-07-01"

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
BARRA = ["beta", "momentum", "size", "book_to_price", "residual_volatility"]
PROD = [
    "prod_amt_std",
    "prod_close_rank_std",
    "prod_volume_amplitude",
    "prod_ret_amt_std",
]


def orthogonalized_ic(comp, ret, risk_panels):
    common_d = comp.index.intersection(ret.index)
    common_s = comp.columns.intersection(ret.columns)
    c, r = comp.loc[common_d, common_s], ret.loc[common_d, common_s]
    vals = []
    for dt in common_d:
        fv = c.loc[dt].fillna(0).values
        X = np.column_stack(
            [risk_panels[k].loc[dt].fillna(0).values for k in risk_panels]
        )
        X = np.column_stack([np.ones(X.shape[0]), X])
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(fv))
        if valid.sum() < 30:
            continue
        coef = np.linalg.lstsq(X[valid], fv[valid], rcond=None)[0]
        res = fv[valid] - X[valid] @ coef
        rv = r.loc[dt, common_s[valid]].values
        corr, _ = sp_stats.spearmanr(res, rv)
        if not np.isnan(corr):
            vals.append((dt, float(corr)))
    return pd.Series({d: v for d, v in vals}) if vals else pd.Series(dtype=float)


def main():
    t0 = time.time()
    cache = FactorCache()
    eval_ = FactorEval()

    all_fs = sorted(set().union(*GROUPS.values()))
    print(f"Loading {len(all_fs)} factors from {START} to {END}...")
    fp = cache.get_many(all_fs, START, END, return_format="dict")
    print(f"  Got {len(fp)} panels")

    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)
    print(f"  Ret: {ret.shape}")

    extra = cache.get_many(BARRA + PROD, START, END, return_format="dict")
    gc.collect()
    rp = {k: extra[k] for k in BARRA if k in extra}
    pp = {k: extra[k] for k in PROD if k in extra}
    print(f"  Barra: {len(rp)}, Prod: {len(pp)}")

    res = {}
    for gname, fs in GROUPS.items():
        gp = {f: fp[f] for f in fs if f in fp}
        if len(gp) < 2:
            continue
        names = sorted(gp)
        cd, cs = gp[names[0]].index, gp[names[0]].columns

        # zscore EW composite
        comp = pd.DataFrame(0.0, index=cd, columns=cs)
        for n in names:
            rk = gp[n].rank(axis=1, pct=True)
            comp += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
        comp.fillna(0, inplace=True)
        comp /= len(names)

        cd2 = comp.index.intersection(ret.index)
        cs2 = comp.columns.intersection(ret.columns)
        c, r = comp.loc[cd2, cs2], ret.loc[cd2, cs2]
        if c.empty:
            continue

        ic = eval_.ic(c, r).dropna()
        if len(ic) < 20:
            continue
        sm = eval_.ic_summary(ic)
        t_ic, _p_ic = sp_stats.ttest_1samp(ic, 0)

        ric = orthogonalized_ic(c, r, rp)
        ort = {}
        if len(ric) >= 20:
            m, s = ric.mean(), ric.std()
            ir = m / s * np.sqrt(len(ric)) if s > 1e-10 else 0
            t_ort, _p_ort = sp_stats.ttest_1samp(ric, 0)
            ort = {"ic": round(m, 4), "ir": round(ir, 2), "t": round(t_ort, 2)}

        ls = eval_.long_short(c, r).dropna()
        ls_s = (
            float(ls.mean() / ls.std() * np.sqrt(252))
            if len(ls) > 5 and ls.std() > 1e-10
            else 0
        )

        inc = 0.0
        if len(pp) >= 2:
            pc = pd.DataFrame(0.0, index=cd2, columns=cs2)
            for pn in pp:
                rk = pp[pn].rank(axis=1, pct=True)
                pc += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
            pc /= len(pp)
            icp = eval_.ic(pc, r).dropna()
            ci = ic.index.intersection(icp.index)
            if len(ci) >= 20:
                inc = round(float((ic.loc[ci] - icp.loc[ci]).mean()), 5)

        c1 = sm["mean_ic"] > 0.03 and sm["ir"] > 0.5
        c2 = inc > 0.005

        res[gname] = {
            "n": len(gp),
            "n_dates": sm["n_days"],
            "raw_ic": round(sm["mean_ic"], 4),
            "ir": round(sm["ir"], 2),
            "t": round(t_ic, 2),
            "ort": ort,
            "ls_s": round(ls_s, 2),
            "inc": inc,
            "c1": c1,
            "c2": c2,
        }
        print(
            f"  {gname}({len(gp)}f): IC={sm['mean_ic']:.4f} IR={sm['ir']:.2f}"
            f" ort_t={ort.get('t', 0):.2f} LS={ls_s:.2f} inc={inc:.4f}"
        )

    c1 = any(r.get("c1", False) for r in res.values())
    c2 = any(r.get("c2", False) for r in res.values())
    res["_verdict"] = {"c1": c1, "c2": c2, "recommend": c1 and c2}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_v2_{ts}.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(f"\nDone ({time.time() - t0:.1f}s)")
    print(f"Verdict: C1={c1} C2={c2} -> {'implement' if c1 and c2 else 'skip'}")


if __name__ == "__main__":
    main()
