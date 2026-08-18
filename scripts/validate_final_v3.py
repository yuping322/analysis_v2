"""validate_final_v3.py — 修正版: 跳过预热期, 正确做 rank 对齐."""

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
DATA_START = "2023-06-01"
EVAL_START = "2024-01-01"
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
    cd = comp.index.intersection(ret.index)
    cs = comp.columns.intersection(ret.columns)
    c, r = comp.loc[cd, cs], ret.loc[cd, cs]
    vals = []
    for dt in cd:
        fv = c.loc[dt]
        common_sym = fv.dropna().index
        X_list = []
        for k in risk_panels:
            rv = risk_panels[k].loc[dt].reindex(common_sym)
            X_list.append(rv.values)
        X_arr = np.column_stack(X_list)
        X_arr = np.column_stack([np.ones(X_arr.shape[0]), X_arr])
        fv_arr = fv.loc[common_sym].values
        valid = ~(np.isnan(X_arr).any(axis=1) | np.isnan(fv_arr))
        if valid.sum() < 30:
            continue
        coef = np.linalg.lstsq(X_arr[valid], fv_arr[valid], rcond=None)[0]
        res = fv_arr[valid] - X_arr[valid] @ coef
        rv_arr = r.loc[dt, common_sym[valid]].values
        corr, _ = sp_stats.spearmanr(res, rv_arr)
        if not np.isnan(corr):
            vals.append((dt, float(corr)))
    return pd.Series({d: v for d, v in vals}) if vals else pd.Series(dtype=float)


def rank_zscore_composite(panels):
    names = sorted(panels)
    cd, cs = panels[names[0]].index, panels[names[0]].columns
    comp = pd.DataFrame(0.0, index=cd, columns=cs)
    for n in names:
        rk = panels[n].rank(axis=1, pct=True)
        mu = rk.mean(axis=1)
        sd = rk.std(axis=1).replace(0, np.nan)
        z = rk.sub(mu, axis=0).div(sd, axis=0)
        comp += z
    comp /= len(names)
    return comp


def main():
    t0 = time.time()
    cache = FactorCache()
    eval_ = FactorEval()

    all_fs = sorted(set().union(*GROUPS.values()))
    print(f"Loading {len(all_fs)} factors ...")
    fp = cache.get_many(all_fs, DATA_START, END, return_format="dict")
    print(f"  Got {len(fp)} panels")

    ohlcv = cache.load_market_panel(DATA_START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret_all = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)

    extra = cache.get_many(BARRA + PROD, DATA_START, END, return_format="dict")
    gc.collect()
    rp = {k: extra[k] for k in BARRA if k in extra}
    pp = {k: extra[k] for k in PROD if k in extra}
    print(f"  Barra: {len(rp)}, Prod: {len(pp)}")

    # Subset to eval period
    ret = ret_all.loc[EVAL_START:END]
    print(f"  Eval period: {ret.shape}")

    res = {}
    for gname, fs in GROUPS.items():
        gp = {f: fp[f] for f in fs if f in fp}
        # Remove factors with < 500 symbols (too sparse for cross-section)
        gp = {f: p for f, p in gp.items() if p.shape[1] >= 500}
        if len(gp) < 2:
            continue

        comp = rank_zscore_composite(gp)
        cd = comp.index.intersection(ret.index)
        cs = comp.columns.intersection(ret.columns)

        # Skip early dates where composite is too sparse
        valid_dates = []
        for dt in cd:
            nn = comp.loc[dt].notna().sum()
            nr = ret.loc[dt].notna().sum()
            both = comp.loc[dt].notna() & ret.loc[dt].notna()
            if both.sum() >= 100:
                valid_dates.append(dt)
        if not valid_dates:
            continue
        c = comp.loc[valid_dates, cs]
        r = ret.loc[valid_dates, cs]

        # Raw IC via core.factor_eval.ic
        ic = eval_.ic(c, r).dropna()
        if len(ic) < 20:
            continue
        sm = eval_.ic_summary(ic)
        t_ic, p_ic = sp_stats.ttest_1samp(ic, 0)

        # Barra orthogonalized IC
        ric = orthogonalized_ic(c, r, rp)
        ort = {}
        if len(ric) >= 20:
            m, s = ric.mean(), ric.std()
            ort["ic"] = round(m, 4)
            ort["ir"] = round(m / s * np.sqrt(len(ric)), 2) if s > 1e-10 else 0
            t_ort, _ = sp_stats.ttest_1samp(ric, 0)
            ort["t"] = round(t_ort, 2)

        # Long-Short
        ls = eval_.long_short(c, r).dropna()
        ls_s = (
            float(ls.mean() / ls.std() * np.sqrt(252))
            if len(ls) > 5 and ls.std() > 1e-10
            else 0
        )

        # Incremental IC vs prod EW
        inc = 0.0
        if len(pp) >= 2:
            pc = rank_zscore_composite(pp)
            pc = pc.loc[valid_dates, cs]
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
            "p": round(p_ic, 4),
            "ort": ort,
            "ls_s": round(ls_s, 2),
            "inc": inc,
            "c1": c1,
            "c2": c2,
        }
        print(
            f"  {gname}({len(gp)}f): IC={sm['mean_ic']:.4f} IR={sm['ir']:.2f} "
            f"ort_t={ort.get('t', 0):.2f} LS={ls_s:.2f} inc={inc:.4f}"
        )

    c1 = any(r.get("c1", False) for r in res.values())
    c2 = any(r.get("c2", False) for r in res.values())
    res["_verdict"] = {"c1": c1, "c2": c2, "recommend": c1 and c2}

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_v3_{ts}.json"
    out.write_text(json.dumps(res, indent=2, default=str))
    print(
        f"\nDone ({time.time() - t0:.1f}s) -> {'✅ implement' if c1 and c2 else '❌ skip'}"
    )


if __name__ == "__main__":
    main()
