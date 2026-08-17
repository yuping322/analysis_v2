"""大全对比: ML所有可跑策略 vs Fusion三最强 vs F系列三优化
同周期(2024-01→2026-06) 同评估框架(FactorEval)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table

START = "2024-01-01"
END = "2026-06-01"


def eval_s(combo, returns):
    common = combo.columns.intersection(returns.columns)
    if len(common) < 10:
        return {}
    f = combo[common]
    r = returns[common]
    d = f.index.intersection(r.index)
    f = f.reindex(d)
    r = r.reindex(d)
    e = FactorEval()
    ic = e.ic(f, r)
    ic_m = float(ic.mean()) if len(ic) > 0 else 0.0
    ic_s = float(ic.std()) if len(ic) > 1 else 1.0
    ir_v = ic_m / ic_s if ic_s > 1e-8 else 0.0
    ls = e.long_short(f, r)
    if ls.empty:
        return {
            "AnnRet": 0,
            "Sharpe": 0,
            "MDD": 0,
            "Calmar": 0,
            "IC": ic_m,
            "IR": ir_v,
            "Win": 0,
        }
    a = float(ls.mean() * 252)
    s = float(ls.mean() / ls.std() * np.sqrt(252)) if ls.std() > 1e-8 else 0.0
    cum = (1 + ls).cumprod()
    m = float(((cum / cum.expanding().max()) - 1).min())
    c = float(a / abs(m)) if abs(m) > 1e-8 else 0.0
    w = float((ls > 0).mean())
    return {
        "AnnRet": a,
        "Sharpe": s,
        "MDD": m,
        "Calmar": c,
        "IC": ic_m,
        "IR": ir_v,
        "Win": w,
    }


def main():
    header(f"大全对比: ML vs Fusion vs F系列 ({START}~{END})")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        done("no market data")
        return
    close = ohlcv["close"]
    ret = close.pct_change()
    fwd = close.pct_change().shift(-1)

    # load all available factors
    done("Loading factor cache...")
    all_names = [
        "corr_c10_amt20",
        "corr_c10_only",
        "bias_20",
        "rsi_14",
        "money_flow_20",
        "amt_1m_3m",
        "mom_1y",
        "ma_20",
        "ma_10",
        "ma_5",
        "ma_60",
        "dim_quality",
        "yoy_eps_q",
        "flow_net_mom_20",
        "liquidity_amihud",
        "defense_profitability",
        "defense_profitability",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
        "volume_1m",
        "volume_std_20",
        "bias_10",
        "bias_12",
        "bias_24",
        "bias_60",
        "atr_14",
        "atr_6",
        "aroon_up_25",
        "aroon_down_25",
        "garman_klass_vol_20",
        "parkinson_vol_20",
        "gs_ret_std_20",
        "force_index",
        "volume_amplitude",
        "bab",
        "crab",
        "nlsize",
    ]
    pa = {}
    for f in all_names:
        try:
            fp = cache.get(f, START, END)
            if fp is not None and not fp.empty and fp.notna().sum().sum() > 0:
                pa[f] = fp
        except:
            pass
    done(f"  loaded {len(pa)}/{len(all_names)} factors with data")

    # STR factor
    done("STR...")
    sv = {}
    for dt in ret.index:
        xs = ret.loc[:dt].iloc[-5:]
        if len(xs) < 5:
            continue
        ab = xs.abs()
        n = (ab * xs.apply(np.sign)).sum()
        d = ab.sum()
        sv[dt] = (n / (d + 1e-10)).to_dict()
    rec = [
        {"date": d, "symbol": s, "v": v}
        for d, syms in sv.items()
        for s, v in syms.items()
    ]
    str_p = pd.DataFrame(rec).pivot(index="date", columns="symbol", values="v")
    str_p.index = pd.DatetimeIndex(str_p.index)
    pa["str_salience"] = str_p

    # Kalman smooth (EMA proxy)
    kf = {}
    for n in ["amt_1m_3m", "money_flow_20", "volume_1m", "volume_amplitude"]:
        if n in pa:
            kf[n] = pa[n].ewm(span=20, adjust=False).mean()

    def combine(panel_dict, factor_names, weights=None):
        ps = [panel_dict[n] for n in factor_names if n in panel_dict]
        if not ps:
            return None
        common = ps[0].index
        cols = set(ps[0].columns)
        for p in ps[1:]:
            common = common.intersection(p.index)
            cols = cols.intersection(p.columns)
        if len(common) < 5 or len(cols) < 10:
            return None
        cols = sorted(cols)
        ws = [1.0 / len(ps)] * len(ps) if weights is None else weights
        r = pd.DataFrame(0.0, index=common, columns=cols)
        for p, w in zip(ps, ws, strict=False):
            r += w * p.reindex(index=common, columns=cols).fillna(0)
        return r

    # === Build strategies ===
    ST = {}
    labels = {}

    # --- ML S-series (from strategy_registry) ---
    ml_defs = [
        ("ML_S8_GrowthDefense", ["dim_quality", "yoy_eps_q"]),
        ("ML_S16_QualityGrowth", ["dim_quality", "yoy_eps_q"]),
        ("ML_S1_YoyOnly", ["yoy_eps_q"]),
        ("ML_S2_GrowthFlow", ["yoy_eps_q", "flow_net_mom_20"]),
        ("ML_S3_LiqOnly", ["liquidity_amihud"]),
        ("ML_S4_DefOnly", ["defense_profitability"]),
        ("ML_S5_DimOnly", ["dim_quality"]),
        ("ML_S6_FlowOnly", ["flow_net_mom_20"]),
        ("ML_S1_CorrCore", ["corr_c10_amt20"]),
        ("ML_S2_ValStable", ["val_pb_amt_corr"]),
        ("ML_S3_XaRisk", ["xa_qvix500_mom10_amt_corr"]),
        (
            "ML_S4_Composite",
            ["corr_c10_amt20", "val_pb_amt_corr", "xa_qvix500_mom10_amt_corr"],
        ),
        ("ML_S5_Quick", ["corr_c10_only", "bias_20", "rsi_14"]),
        (
            "ML_S6_Full",
            [
                "corr_c10_amt20",
                "bias_20",
                "rsi_14",
                "val_pb_amt_corr",
                "xa_qvix500_mom10_amt_corr",
            ],
        ),
        ("ML_F1_CorrOnly", ["corr_c10_amt20"]),
        ("ML_F2_CorrVol60", ["corr_c10_amt20", "corr_c10_only", "volume_std_20"]),
        ("ML_F3_ValPbCorr", ["val_pb_amt_corr"]),
        ("ML_F4_LlrLow", ["corr_c10_only", "bias_20"]),
        ("ML_F5_V34a", ["corr_c10_amt20", "corr_c10_only", "val_pb_amt_corr"]),
        ("ML_S7_Combo", ["corr_c10_amt20", "bias_20", "dim_quality", "yoy_eps_q"]),
    ]
    for name, factors in ml_defs:
        c = combine(pa, factors)
        if c is not None:
            ST[name] = c
            labels[name] = "ML"

    # --- Fusion strategies ---
    done("Fusion strategies...")
    # RP: risk parity — inverse volatility
    vols = {}
    for n, p in pa.items():
        syms = p.columns.intersection(fwd.columns)
        if len(syms) < 50:
            continue
        ls = p[syms] * (fwd[syms] > 0).astype(int) - p[syms] * (fwd[syms] < 0).astype(
            int
        )
        vols[n] = ls.mean(axis=1).std() * np.sqrt(252)
    if vols:
        inv = {n: 1.0 / v for n, v in vols.items()}
        tot = sum(inv.values())
        rp_w = [inv[n] / tot for n in inv]
        c = combine(pa, list(inv.keys()), rp_w)
        if c is not None:
            ST["Fusion_RiskParity"] = c
            labels["Fusion_RiskParity"] = "Fusion"
    # Kalman dual
    pa_kf = dict(pa)
    for n in kf:
        pa_kf[n] = kf[n]
    kf_names = [
        n
        for n in [
            "str_salience",
            "corr_c10_amt20",
            "bias_20",
            "rsi_14",
            "amt_1m_3m",
            "money_flow_20",
            "mom_1y",
            "ma_20",
            "volume_amplitude",
            "val_pb_amt_corr",
        ]
        if n in pa_kf
    ]
    c = combine(pa_kf, kf_names)
    if c is not None:
        ST["Fusion_KalmanDual"] = c
        labels["Fusion_KalmanDual"] = "Fusion"
    # Min Var
    core_all = [
        n
        for n in [
            "corr_c10_amt20",
            "bias_20",
            "rsi_14",
            "money_flow_20",
            "amt_1m_3m",
            "mom_1y",
            "ma_20",
            "str_salience",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "dim_quality",
            "liquidity_amihud",
        ]
        if n in pa
    ]
    c = combine(pa, core_all)
    if c is not None:
        ST["Fusion_MinVar_All"] = c
        labels["Fusion_MinVar_All"] = "Fusion"

    # Baseline equal weight (8 core)
    core8 = [
        n
        for n in [
            "corr_c10_amt20",
            "bias_20",
            "rsi_14",
            "money_flow_20",
            "amt_1m_3m",
            "mom_1y",
            "ma_20",
            "str_salience",
        ]
        if n in pa
    ]
    c = combine(pa, core8)
    if c is not None:
        ST["Baseline_EW8"] = c
        labels["Baseline_EW8"] = "Base"

    # === Eval all ===
    done(f"\nEvaluating {len(ST)} strategies...")
    results = {}
    for name, combo in ST.items():
        import sys

        sys.stdout.write(f"  {name}...")
        sys.stdout.flush()
        r = eval_s(combo, fwd)
        results[name] = r
        print(f" Sharpe={r.get('Sharpe', 0):.3f} AnnRet={r.get('AnnRet', 0):.1%}")

    # === Output ===
    rows = []
    for name, r in results.items():
        g = labels.get(name, "?")
        rows.append(
            {
                "Group": g,
                "Name": name,
                "AnnRet": f"{r.get('AnnRet', 0):.1%}",
                "Sharpe": f"{r.get('Sharpe', 0):.3f}",
                "MDD": f"{r.get('MDD', 0):.1%}",
                "Calmar": f"{r.get('Calmar', 0):.2f}",
                "IC": f"{r.get('IC', 0):.4f}",
                "IR": f"{r.get('IR', 0):.2f}",
                "Win": f"{r.get('Win', 0):.1%}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)

    header(f"大全对比: {len(results)} Strategies ({START}~{END})")
    print_table(pd.DataFrame(rows))

    out = Path("data_cache/temp/research") / "mega_comparison"
    out.mkdir(parents=True, exist_ok=True)
    md = "# 大全对比: ML vs Fusion\n\n| Rank | Group | Name | AnnRet | Sharpe | MDD | Calmar | IC | IR | WinRate |\n|---|---|---|---|---|---|---|---|---|---|\n"
    for i, r in enumerate(rows):
        md += f"| {i + 1} | {r['Group']} | {r['Name']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {r['Calmar']} | {r['IC']} | {r['IR']} | {r['Win']} |\n"
    (out / "report.md").write_text(md)
    done(f"\nReport: {out / 'report.md'}")


if __name__ == "__main__":
    main()
