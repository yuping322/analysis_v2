"""validate_shrinkage_composite_v2.py — 验证 G1/G3/G5 因子组 PC1 复合.

验证标准 (C1 + C2):
  C1: IC > 0.03 + IR > 0.5 + Barra 正交后 t > 2
  C2: 与现有因子组合增量 IC > 0.005

输出: data_cache/temp/research/factor_groups/validation_<ts>.json
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from analysis_v2.evaluation.unified import FactorEval
from scipy import stats as sp_stats
from sklearn.decomposition import PCA

from analysis_v2.core import FactorCache

CACHE_DIR = Path("data_cache")
OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "factor_groups"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2023-01-01"
END = "2026-07-01"

# 三组因子定义 (与 group_composition.json / shrinkage 对齐)
GROUPS = {
    "G1_MomentumPower": {
        "factors": [
            "price_1m",
            "factor_momentum",
            "defense_profitability",
            "dim_quality",
            "raw_money_flow_large_net_inflow_lag0",
            "raw_money_flow_super_large_net_inflow_lag0",
        ],
    },
    "G3_GrowthEngine": {
        "factors": ["price_1m", "yoy_roe", "yoy_ocfps_q"],
    },
    "G5_GrowthQuality": {
        "factors": [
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
    },
}

BARRA_FACTORS = [
    "beta",
    "beta_raw",
    "momentum",
    "relative_strength",
    "residual_volatility",
    "cumulative_range",
    "historical_sigma",
    "liquidity_barra",
    "earnings_yield",
    "book_to_price",
    "size",
    "non_linear_size",
    "profitability",
    "growth",
    "leverage",
    "bab",
]

BENCHMARK_FACTORS = [
    "amount_ma_5",
    "amount_ma_20",
    "bias_5",
    "bias_10",
    "vol_ma_5",
    "vol_ma_10",
    "vol_ma_20",
    "rsi_6",
    "rsi_14",
    "momentum_3",
    "momentum_5",
    "skew_60",
    "kurt_60",
    "kurt_120",
    "obv",
    "cmf_20",
    "dvol_20",
    "dvol_60",
    "dvol_120",
]


def ew_zscore_composite(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """等权 Z-score 复合."""
    names = list(panels.keys())
    if not names:
        return pd.DataFrame()
    result = pd.DataFrame(
        0.0, index=panels[names[0]].index, columns=panels[names[0]].columns
    )
    for n in names:
        p = panels[n].rank(axis=1, pct=True)
        p = (p - p.mean(axis=1)) / p.std(axis=1).replace(0, np.nan)
        result += p.fillna(0)
    return result / len(names)


def pc1_composite(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """组内 PCA 第 1 主成分复合."""
    names = list(panels.keys())
    if not names:
        return pd.DataFrame()
    common_idx = panels[names[0]].index
    common_cols = panels[names[0]].columns
    stacked = np.zeros((len(common_idx), len(common_cols)))
    valid = np.ones(len(common_idx), dtype=bool)
    for i, dt in enumerate(common_idx):
        arr = np.column_stack([panels[n].loc[dt].fillna(0).values for n in names])
        arr = (arr - arr.mean(axis=0)) / arr.std(axis=0).clip(1e-10)
        if np.isnan(arr).any() or np.isinf(arr).any() or arr.shape[1] < 2:
            valid[i] = False
            continue
        pca = PCA(n_components=1)
        pc = pca.fit_transform(arr).ravel()
        if np.std(pc) > 1e-10:
            stacked[i] = pc * (1 / np.std(pc))
    result = pd.DataFrame(stacked, index=common_idx, columns=common_cols)
    if not valid.all():
        result = result.where(pd.Series(valid, index=common_idx), np.nan)
    return result


def stacked_composite(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """全连接 Stacked (所有因子相加, 类似多因子等权)."""
    return ew_zscore_composite(panels)


def ridge_composite(
    panels: dict[str, pd.DataFrame], ret: pd.DataFrame, alpha: float = 1.0
) -> pd.DataFrame:
    """组内 Ridge 回归权重."""
    names = list(panels.keys())
    if not names:
        return pd.DataFrame()
    common_d = panels[names[0]].index.intersection(ret.index)
    common_s = panels[names[0]].columns.intersection(ret.columns)
    result = pd.DataFrame(np.nan, index=common_d, columns=common_s)
    for dt in common_d:
        X = np.column_stack([panels[n].loc[dt].fillna(0).values for n in names])
        y = ret.loc[dt].fillna(0).values
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        if valid.sum() < 30:
            continue
        Xv, yv = X[valid], y[valid]
        Xv = (Xv - Xv.mean(axis=0)) / Xv.std(axis=0).clip(1e-10)
        try:
            coef = np.linalg.solve(Xv.T @ Xv + alpha * np.eye(Xv.shape[1]), Xv.T @ yv)
            pred = Xv @ coef
            result.loc[dt, common_s[valid]] = pred
        except np.linalg.LinAlgError:
            continue
    return result


def orthogonalize(
    factor: pd.DataFrame, risk_panels: dict[str, pd.DataFrame]
) -> pd.DataFrame:
    """对风险因子做截面回归, 返回残差."""
    common_d = factor.index.intersection(
        list(risk_panels.values())[0].index if risk_panels else factor.index
    )
    common_s = factor.columns
    residual = factor.copy()
    risk_names = list(risk_panels.keys())
    for dt in common_d:
        f = factor.loc[dt].fillna(0).values
        X = np.column_stack(
            [risk_panels[n].loc[dt].fillna(0).values for n in risk_names]
        )
        X = np.column_stack([np.ones(X.shape[0]), X])
        valid = ~(np.isnan(X).any(axis=1) | np.isnan(f))
        if valid.sum() < 30:
            continue
        Xv, fv = X[valid], f[valid]
        try:
            coef = np.linalg.lstsq(Xv, fv, rcond=None)[0]
            pred = Xv @ coef
            res = fv - pred
            residual.loc[dt, common_s[valid]] = res
        except np.linalg.LinAlgError:
            continue
    return residual


def main():
    t0 = time.time()
    cache = FactorCache()
    eval_ = FactorEval()

    # ── Load data ──
    print("Loading returns ...")
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv.get("close", pd.DataFrame())
    ret = close.pct_change(fill_method=None).shift(-1).clip(-0.20, 0.20)

    print(f"  Ret shape: {ret.shape}")

    print("Loading group factor panels ...")
    all_panels = {}
    for group in GROUPS.values():
        for f in group["factors"]:
            if f not in all_panels:
                p = cache.get(f, START, END)
                if p is not None and not p.empty:
                    all_panels[f] = p
    print(f"  Loaded {len(all_panels)} unique factor panels")

    print("Loading Barra risk panels ...")
    barra_panels = {}
    for f in BARRA_FACTORS:
        p = cache.get(f, START, END)
        if p is not None and not p.empty:
            barra_panels[f] = p
    print(f"  Loaded {len(barra_panels)} Barra panels")

    print("Loading benchmark factors ...")
    bench_panels = {}
    for f in BENCHMARK_FACTORS:
        try:
            p = cache.get(f, START, END)
            if p is not None and not p.empty:
                bench_panels[f] = p
        except Exception:
            continue
    print(f"  Loaded {len(bench_panels)} benchmark factors")

    # ── Build composites ──
    results = {}
    for gname, group in GROUPS.items():
        panels = {f: all_panels[f] for f in group["factors"] if f in all_panels}
        if len(panels) < 2:
            print(f"  {gname}: insufficient panels ({len(panels)}), skip")
            continue

        composites = {
            "eq": ew_zscore_composite(panels),
            "pc1": pc1_composite(panels),
            "stacked": stacked_composite(panels),
        }

        # Ridge takes longer — add if panels are non-trivial
        if len(panels) >= 3:
            try:
                composites["ridge"] = ridge_composite(panels, ret)
            except Exception:
                pass

        group_results = {}
        for cname, composite in composites.items():
            if composite.empty or composite.shape[1] < 30:
                continue
            common_d = composite.index.intersection(ret.index)
            common_s = composite.columns.intersection(ret.columns)
            c = composite.loc[common_d, common_s]
            r = ret.loc[common_d, common_s]

            # Raw IC
            ic = eval_.ic(c, r)
            ic_clean = ic.dropna()
            if len(ic_clean) < 20:
                continue
            summary = eval_.ic_summary(ic_clean)
            t_stat, p_val = sp_stats.ttest_1samp(ic_clean, 0)

            # C1: Barra orthogonalized alpha
            barra_common_s = c.columns.intersection(
                list(barra_panels.values())[0].columns if barra_panels else c.columns
            )
            c_aligned = c[barra_common_s]
            residual = (
                orthogonalize(c_aligned, barra_panels) if barra_panels else c_aligned
            )
            r_aligned = r[barra_common_s]
            ic_resid = eval_.ic(residual, r_aligned).dropna()
            if len(ic_resid) >= 20:
                t_res, p_res = sp_stats.ttest_1samp(ic_resid, 0)
                barra_alpha = {
                    "ic_mean": round(float(ic_resid.mean()), 6),
                    "ic_ir": round(
                        float(ic_resid.mean() / ic_resid.std() * np.sqrt(len(ic_resid)))
                        if ic_resid.std() > 1e-10
                        else 0.0,
                        4,
                    ),
                    "t_stat": round(float(t_res), 4),
                    "p_value": round(float(p_res), 6),
                    "n_days": len(ic_resid),
                }
            else:
                barra_alpha = None

            c1_pass = (
                summary["mean_ic"] > 0.03
                and summary["ir"] > 0.5
                and (barra_alpha is not None and barra_alpha["t_stat"] > 2.0)
            )

            # Long-Short Sharpe
            ls = eval_.long_short(c, r, n_groups=5).dropna()
            ls_sharpe = (
                float(ls.mean() / ls.std() * np.sqrt(252))
                if len(ls) > 5 and ls.std() > 1e-10
                else 0.0
            )

            group_results[cname] = {
                "raw_ic": {
                    "mean_ic": summary["mean_ic"],
                    "std_ic": summary["std_ic"],
                    "ir": summary["ir"],
                    "t_stat": round(float(t_stat), 4),
                    "p_value": round(float(p_val), 6),
                    "pos_pct": summary["pos_pct"],
                    "n_days": summary["n_days"],
                },
                "barra_alpha": barra_alpha,
                "c1_pass": c1_pass,
                "ls_sharpe": round(ls_sharpe, 4),
            }

            # C2: incremental IC vs benchmark (equally-weighted bench panel)
            if bench_panels:
                bench_comp = ew_zscore_composite(bench_panels)
                bench_c = bench_comp.loc[common_d, common_s]
                bench_ic = eval_.ic(bench_c, r).dropna()
                inc_dates = ic_clean.index.intersection(bench_ic.index)
                if len(inc_dates) >= 20:
                    ic_a = ic_clean.loc[inc_dates].values
                    ic_b = bench_ic.loc[inc_dates].values
                    inc_ic = float(np.mean(ic_a - ic_b))
                    t_inc, p_inc = (
                        sp_stats.ttest_rel(ic_a, ic_b) if len(ic_a) > 1 else (0, 1)
                    )
                else:
                    inc_ic, t_inc, p_inc = 0.0, 0.0, 1.0
                group_results[cname]["incremental_ic_vs_benchmark"] = {
                    "delta_ic": round(inc_ic, 6),
                    "t_stat": round(float(t_inc), 4),
                    "p_value": round(float(p_inc), 6),
                    "n_days": len(inc_dates) if "inc_dates" in dir() else 0,
                }
                group_results[cname]["c2_pass"] = inc_ic > 0.005

            print(
                f"  {gname}/{cname}: IC={summary['mean_ic']:.4f} IR={summary['ir']:.2f}"
                f" {'C1=OK' if c1_pass else 'C1=--'} LS_Sharpe={ls_sharpe:.2f}"
            )

        results[gname] = group_results

    # ── Overall verdict ──
    verdict = {"c1_pass": {}, "c2_pass": {}, "recommend": False}
    for gname, grp in results.items():
        for cname, cres in grp.items():
            key = f"{gname}_{cname}"
            verdict["c1_pass"][key] = cres.get("c1_pass", False)
            verdict["c2_pass"][key] = cres.get("c2_pass", False)

    c1_any = any(verdict["c1_pass"].values())
    c2_any = any(verdict["c2_pass"].values())
    verdict["recommend"] = c1_any and c2_any
    verdict["summary"] = (
        f"{'✅ Recommend' if verdict['recommend'] else '❌ Skip'}: "
        f"PC1/ridge composite {'has' if c1_any else 'lacks'} independent alpha, "
        f"{'has' if c2_any else 'lacks'} incremental value over benchmarks"
    )
    results["_verdict"] = verdict

    # ── Save ──
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"validation_{ts}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    elapsed = time.time() - t0
    print(f"\nSaved: {out} ({elapsed:.1f}s)")
    print(f"Verdict: {verdict['summary']}")


if __name__ == "__main__":
    main()
