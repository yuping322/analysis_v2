"""validate_deep_v4.py — 三种复合方式 × 两种调仓频率 × 三组因子.

复合: EW(等权), PC1(第一主成分), ridge(岭回归权重)
调仓: daily, rbd10(10日)
验证: IC + IR + LS Sharpe + Barra正交化后t值

输出: data_cache/temp/research/factor_groups/validation_deep_<ts>.json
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


def rank_zscore_composite(panels):
    names = sorted(panels)
    cd, cs = panels[names[0]].index, panels[names[0]].columns
    comp = pd.DataFrame(0.0, index=cd, columns=cs)
    for n in names:
        rk = panels[n].rank(axis=1, pct=True)
        mu = rk.mean(axis=1)
        sd = rk.std(axis=1).replace(0, np.nan)
        comp += rk.sub(mu, axis=0).div(sd, axis=0)
    return comp / len(names)


def pc1_composite(panels):
    from sklearn.decomposition import PCA

    names = sorted(panels)
    cd = panels[names[0]].index
    # Common symbols across all panels
    common_s = list(set.intersection(*[set(panels[n].columns) for n in names]))
    out = pd.DataFrame(np.nan, index=cd, columns=common_s)
    for dt in cd:
        arr = np.column_stack(
            [panels[n].loc[dt, common_s].fillna(0).values for n in names]
        )
        arr = (arr - arr.mean(axis=0)) / arr.std(axis=0).clip(1e-10)
        valid = ~(np.isnan(arr).any(axis=1) | np.isinf(arr).any(axis=1))
        if valid.sum() < 30:
            continue
        X = arr[valid]
        pca = PCA(n_components=1)
        pc = pca.fit_transform(X).ravel()
        if np.std(pc) > 1e-10:
            out.loc[dt, np.array(common_s)[valid]] = pc / np.std(pc)
    return out


def ridge_composite(panels, ret):
    names = sorted(panels)
    common_s = list(set.intersection(*[set(panels[n].columns) for n in names]))
    cd = panels[names[0]].index.intersection(ret.index)
    out = pd.DataFrame(
        np.nan, index=cd, columns=[s for s in common_s if s in ret.columns]
    )
    for dt in cd:
        X = np.column_stack(
            [panels[n].loc[dt, common_s].fillna(0).values for n in names]
        )
        y = ret.loc[dt].reindex(common_s).fillna(0).values
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        if valid.sum() < 30:
            continue
        Xv, yv = X[valid], y[valid]
        Xv = (Xv - Xv.mean(axis=0)) / Xv.std(axis=0).clip(1e-10)
        try:
            coef = np.linalg.solve(Xv.T @ Xv + 1.0 * np.eye(Xv.shape[1]), Xv.T @ yv)
            out.loc[dt, np.array(common_s)[valid]] = Xv @ coef
        except np.linalg.LinAlgError:
            continue
    return out


def orthogonalized_ic_simple(comp, ret, risk_panels):
    cd = comp.index.intersection(ret.index)
    cs = comp.columns.intersection(ret.columns)
    c, r = comp.loc[cd, cs], ret.loc[cd, cs]
    vals = []
    for dt in cd:
        fv = c.loc[dt]
        common = fv.dropna().index
        X_arr = np.column_stack(
            [risk_panels[k].loc[dt].reindex(common).values for k in risk_panels]
        )
        X_arr = np.column_stack([np.ones(X_arr.shape[0]), X_arr])
        fv_arr = fv[common].values
        valid = ~(np.isnan(X_arr).any(axis=1) | np.isnan(fv_arr))
        if valid.sum() < 30:
            continue
        coef = np.linalg.lstsq(X_arr[valid], fv_arr[valid], rcond=None)[0]
        res = fv_arr[valid] - X_arr[valid] @ coef
        rv = r.loc[dt, common[valid]].values
        corr, _ = sp_stats.spearmanr(res, rv)
        if not np.isnan(corr):
            vals.append((dt, float(corr)))
    return pd.Series({d: v for d, v in vals}) if vals else pd.Series(dtype=float)


def compute_metrics(comp_val, ret_val, risk_panels, eval_, name="", print_flag=False):
    """Compute all metrics for a composite series."""
    cd = comp_val.index.intersection(ret_val.index)
    cs = comp_val.columns.intersection(ret_val.columns)
    c, r = comp_val.loc[cd, cs], ret_val.loc[cd, cs]

    valid_dates = []
    for dt in cd:
        both = c.loc[dt].notna() & r.loc[dt].notna()
        if both.sum() >= max(50, min(100, c.shape[1] // 10)):
            valid_dates.append(dt)
    if len(valid_dates) < 20:
        return None

    c_f = c.loc[valid_dates, cs]
    r_f = r.loc[valid_dates, cs]

    # Raw IC
    ic = eval_.ic(c_f, r_f).dropna()
    if len(ic) < 20:
        return None
    sm = eval_.ic_summary(ic)
    t_ic, p_ic = sp_stats.ttest_1samp(ic, 0)

    # Barra orthogonalized IC
    ric = orthogonalized_ic_simple(c_f, r_f, risk_panels)
    ort = {}
    if len(ric) >= 20:
        m, s = ric.mean(), ric.std()
        ort = {
            "ic": round(m, 4),
            "ir": round(m / s * np.sqrt(len(ric)), 2) if s > 1e-10 else 0,
        }
        ort_t, _ = sp_stats.ttest_1samp(ric, 0)
        ort["t"] = round(ort_t, 2)

    # Long-Short (daily)
    ls = eval_.long_short(c_f, r_f).dropna()
    ls_d = (
        float(ls.mean() / ls.std() * np.sqrt(252))
        if len(ls) > 5 and ls.std() > 1e-10
        else 0
    )

    # Long-Short (10-day rebalance)
    ls_rbd = eval_.long_short(c_f, r_f).dropna()
    # Resample to 10-day: take every 10th entry
    ls_10 = ls_rbd.groupby(np.arange(len(ls_rbd)) // 10).mean()
    ls_rbd10 = (
        float(ls_10.mean() / ls_10.std() * np.sqrt(252 / 10))
        if len(ls_10) > 2 and ls_10.std() > 1e-10
        else 0
    )

    if print_flag:
        print(
            f"  {name}: IC={sm['mean_ic']:.4f} IR={sm['ir']:.2f} ort_t={ort.get('t', 0):.2f} LS_d={ls_d:.2f} LS_10={ls_rbd10:.2f}"
        )

    return {
        "ic": round(sm["mean_ic"], 4),
        "ir": round(sm["ir"], 2),
        "t": round(t_ic, 2),
        "p": round(p_ic, 4),
        "n": sm["n_days"],
        "ort": ort,
        "ls_daily": round(ls_d, 2),
        "ls_rbd10": round(ls_rbd10, 2),
    }


def main():
    t0 = time.time()
    cache, eval_ = FactorCache(), FactorEval()

    all_fs = sorted(set().union(*GROUPS.values()))
    print(f"Loading {len(all_fs)} factors ...")
    fp = cache.get_many(all_fs, DATA_START, END, return_format="dict")
    print(f"  Got {len(fp)} panels")

    ohlcv = cache.load_market_panel(DATA_START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret_all = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)

    extra = cache.get_many(BARRA, DATA_START, END, return_format="dict")
    gc.collect()
    rp = {k: extra[k] for k in BARRA if k in extra}
    print(f"  Barra: {len(rp)}")

    ret = ret_all.loc[EVAL_START:END]
    print(f"  Eval: {ret.shape}")

    # Single eta factor baseline: barra-weighted composite of 5 Barra factors
    # (proxy for "if you only had risk factors")
    barra_comp = rank_zscore_composite(rp) if len(rp) >= 2 else None

    results = {"_meta": {"groups": list(GROUPS.keys()), "barra_n": len(rp)}}
    all_rows = []

    for gname, fs in GROUPS.items():
        gp = {f: fp[f] for f in fs if f in fp}
        gp = {f: p for f, p in gp.items() if p.shape[1] >= 500}
        if len(gp) < 3:
            print(f"  {gname}: only {len(gp)} factors, skip (need >=3 for PC1/ridge)")
            continue

        comps = {}
        # EW
        comps["ew"] = rank_zscore_composite(gp)

        # PC1
        try:
            comps["pc1"] = pc1_composite(gp)
        except Exception as e:
            print(f"  {gname} PC1 failed: {e}")

        # Ridge
        try:
            comps["ridge"] = ridge_composite(gp, ret)
        except Exception as e:
            print(f"  {gname} ridge failed: {e}")

        for cname, comp in comps.items():
            m = compute_metrics(
                comp, ret, rp, eval_, f"{gname}/{cname}", print_flag=True
            )
            if m:
                m["group"] = gname
                m["composite"] = cname
                all_rows.append(m)

        results[gname] = {
            cname: m
            for cname, m in [
                (cn, compute_metrics(comp, ret, rp, eval_))
                for cn, comp in comps.items()
            ]
            if m is not None
        }

    # Also compute Barra baseline metrics
    if barra_comp is not None:
        bm = compute_metrics(
            barra_comp, ret, rp, eval_, "Barra_5factor", print_flag=True
        )
        if bm:
            bm["group"] = "_barra_baseline"
            bm["composite"] = "ew"
            all_rows.append(bm)

    results["_summary"] = all_rows

    # Best per metric
    if all_rows:
        best_ls = max(all_rows, key=lambda x: x.get("ls_daily", -99))
        best_ls10 = max(all_rows, key=lambda x: x.get("ls_rbd10", -99))
        best_ic = max(all_rows, key=lambda x: x.get("ic", -99))
        results["_best"] = {
            "best_ls_daily": f"{best_ls['group']}/{best_ls['composite']} (ls={best_ls['ls_daily']})",
            "best_ls_rbd10": f"{best_ls10['group']}/{best_ls10['composite']} (ls={best_ls10['ls_rbd10']})",
            "best_ic": f"{best_ic['group']}/{best_ic['composite']} (ic={best_ic['ic']})",
        }

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_deep_{ts}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\nDone ({time.time() - t0:.1f}s) -> {out}")


if __name__ == "__main__":
    main()
