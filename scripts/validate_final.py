"""validate_final.py — 用批量加载验证 G1/G3/G5 三因子组.

加载方式: FactorCache.get_many() 批量一次读.
输出: 最快能出结果的精简验证.
"""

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
START = "2023-01-01"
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
    """Date-by-date orthogonalization against risk factors, return residual IC."""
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
            vals.append((dt, corr))
    if not vals:
        return pd.Series(dtype=float)
    return pd.Series({d: v for d, v in vals})


def main():
    t0 = time.time()
    cache = FactorCache()
    eval_ = FactorEval()

    # 1) Load all unique factors via get_many (batch)
    all_factor_names = sorted(set().union(*GROUPS.values()))
    print(f"Loading {len(all_factor_names)} unique factors via get_many ...")
    factor_panels = cache.get_many(all_factor_names, START, END, return_format="dict")
    print(f"  Got {len(factor_panels)} panels")

    # 2) Load returns
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)
    print(f"  Returns: {ret.shape}")

    # 3) Load Barra + Prod
    print("Loading Barra + Prod factors ...")
    extra_names = BARRA + PROD
    extra_panels = cache.get_many(extra_names, START, END, return_format="dict")
    gc.collect()
    risk_panels = {k: v for k, v in extra_panels.items() if k in BARRA}
    prod_panels = {k: v for k, v in extra_panels.items() if k in PROD}
    print(f"  Barra: {len(risk_panels)}, Prod: {len(prod_panels)}")

    # 4) Build composites + evaluate
    results = {}
    for gname, fs in GROUPS.items():
        gp = {f: factor_panels[f] for f in fs if f in factor_panels}
        if len(gp) < 2:
            print(f"  {gname}: insufficient ({len(gp)}), skip")
            continue

        names = sorted(gp.keys())
        common_d = gp[names[0]].index
        common_s = gp[names[0]].columns

        # Equal-weight z-score composite
        comp = pd.DataFrame(0.0, index=common_d, columns=common_s)
        for n in names:
            rk = gp[n].rank(axis=1, pct=True)
            comp += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
        comp.fillna(0, inplace=True)
        comp /= len(names)

        # QC
        common_d = comp.index.intersection(ret.index)
        common_s = comp.columns.intersection(ret.columns)
        c, r = comp.loc[common_d, common_s], ret.loc[common_d, common_s]
        if c.empty or r.empty:
            continue

        # Raw IC
        ic = eval_.ic(c, r).dropna()
        if len(ic) < 20:
            print(f"  {gname}: insufficient IC dates ({len(ic)}), skip")
            continue
        sm = eval_.ic_summary(ic)
        t_ic, p_ic = sp_stats.ttest_1samp(ic, 0)

        # Barra orthogonalized IC
        ric = orthogonalized_ic(c, r, risk_panels)
        ort = {}
        if len(ric) >= 20:
            m, s = ric.mean(), ric.std()
            ir = m / s * np.sqrt(len(ric)) if s > 1e-10 else 0
            t_ort, p_ort = sp_stats.ttest_1samp(ric, 0)
            ort = {
                "ic": round(m, 4),
                "ir": round(ir, 2),
                "t": round(t_ort, 2),
                "p": round(p_ort, 4),
            }

        # Long-Short
        ls = eval_.long_short(c, r).dropna()
        ls_s = (
            float(ls.mean() / ls.std() * np.sqrt(252))
            if len(ls) > 5 and ls.std() > 1e-10
            else 0
        )

        # Incremental IC vs prod equally weighted
        inc = 0.0
        if len(prod_panels) >= 2:
            pc = pd.DataFrame(0.0, index=common_d, columns=common_s)
            for pn in prod_panels:
                rk = prod_panels[pn].rank(axis=1, pct=True)
                pc += (rk - rk.mean(axis=1)) / rk.std(axis=1).replace(0, np.nan)
            pc /= len(prod_panels)
            ic_prod = eval_.ic(pc, r).dropna()
            cd = ic.index.intersection(ic_prod.index)
            if len(cd) >= 20:
                inc = round(float((ic.loc[cd] - ic_prod.loc[cd]).mean()), 5)

        # C1 + C2 verdict
        c1 = sm["mean_ic"] > 0.03 and sm["ir"] > 0.5
        c2 = inc > 0.005

        results[gname] = {
            "n_factors": len(gp),
            "raw_ic": {
                "mean": sm["mean_ic"],
                "ir": sm["ir"],
                "t": round(t_ic, 2),
                "p": round(p_ic, 4),
                "n": sm["n_days"],
            },
            "barra_ort": ort,
            "ls_sharpe": round(ls_s, 2),
            "inc_ic_vs_prod": inc,
            "c1_pass": c1,
            "c2_pass": c2,
        }
        print(
            f"  {gname}({len(gp)}f): IC={sm['mean_ic']:.4f} IR={sm['ir']:.2f}"
            f" ort_t={ort.get('t', 0):.2f} LS={ls_s:.2f} inc={inc:.4f}"
            f" {'✓' if c1 else '✗'}{'✓' if c2 else '✗'}"
        )

    # Verdict
    c1_any = any(r.get("c1_pass", False) for r in results.values())
    c2_any = any(r.get("c2_pass", False) for r in results.values())
    best = max(results.values(), key=lambda x: x.get("ls_sharpe", 0)) if results else {}
    results["_verdict"] = {
        "any_c1": c1_any,
        "any_c2": c2_any,
        "recommend": c1_any and c2_any,
        "best_ls_sharpe": best.get("ls_sharpe", 0),
        "note": "should implement PC1 composite in ml/factor_combo"
        if (c1_any and c2_any)
        else "skip",
    }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_final_{ts}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nDone ({time.time() - t0:.1f}s): {out}")
    print(
        f"Verdict: C1={c1_any} C2={c2_any} → {'✅ implement' if c1_any and c2_any else '❌ skip'}"
    )


if __name__ == "__main__":
    main()
