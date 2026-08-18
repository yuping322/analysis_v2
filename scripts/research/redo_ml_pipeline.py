"""ML pipeline 验证 3 个改进
轻量版：用 IC/Long-Short 替代完整 LightGBM 训练
对比 baseline vs +STR vs +Extreme vs +Kalman vs 全上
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
END = "2025-12-31"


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
        return {"AnnRet": 0, "Sharpe": 0, "MDD": 0, "IC": ic_m, "IR": ir_v, "Win": 0}
    a = float(ls.mean() * 252)
    s = float(ls.mean() / ls.std() * np.sqrt(252)) if ls.std() > 1e-8 else 0.0
    cum = (1 + ls).cumprod()
    m = float(((cum / cum.expanding().max()) - 1).min())
    w = float((ls > 0).mean())
    return {"AnnRet": a, "Sharpe": s, "MDD": m, "IC": ic_m, "IR": ir_v, "Win": w}


def combine(panels: list, weights: list | None = None) -> pd.DataFrame | None:
    ps = [p for p in panels if p is not None and not p.empty]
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


def main():
    header(f"ML Pipeline 验证 3 个改进 ({START}~{END})")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        done("no market data")
        return
    close = ohlcv["close"]
    ret = close.pct_change()
    fwd = close.pct_change().shift(-1)

    # 加载因子
    fnames = [
        "corr_c10_amt20",
        "bias_20",
        "rsi_14",
        "money_flow_20",
        "amt_1m_3m",
        "mom_1y",
        "ma_20",
    ]
    pa = {}
    for f in fnames:
        fp = cache.get(f, START, END)
        if fp is not None and not fp.empty:
            pa[f] = fp
    done(f"loaded {len(pa)} factors")

    # STR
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

    # Kalman(EMA代理)平滑版
    kf = {}
    for n in ["amt_1m_3m", "money_flow_20"]:
        if n in pa:
            kf[n] = pa[n].ewm(span=20, adjust=False).mean()
    # V3 Kalman版因子集: 波动率类用平滑,其他用原始
    pa_kf = dict(pa)
    for n in kf:
        pa_kf[n] = kf[n]

    # 极端样本标注版: 对y(未来收益)做top/bottom 10%过滤
    def extreme_filter(fp, fwd_ret, pct=0.10):
        common = fp.columns.intersection(fwd_ret.columns)
        if len(common) < 50:
            return fp
        fp_e = fp[common].copy()
        fwd_e = fwd_ret[common]
        common_d = fp_e.index.intersection(fwd_e.index)
        fp_e = fp_e.reindex(common_d)
        fwd_e = fwd_e.reindex(common_d)
        for date in fp_e.index:
            r_row = fwd_e.loc[date].dropna()
            syms = fp_e.columns.intersection(r_row.index)
            if len(syms) < 30:
                continue
            r_common = r_row[syms]
            t = max(1, int(len(r_common) * pct))
            lo = r_common.nsmallest(t).max()
            hi = r_common.nlargest(t).min()
            mask = (r_common <= lo) | (r_common >= hi)
            nan_syms = syms[~mask.values]
            fp_e.loc[date, nan_syms] = np.nan
        return fp_e

    pa_extreme = {n: extreme_filter(p, fwd) for n, p in pa.items()}

    # V0: baseline 等权
    core = [n for n in fnames if n in pa] + ["str_salience"]
    v0 = combine([pa[n] for n in core], None)
    # V1: +STR (baseline 已经是有STR的, 所以V0=V1)
    # 但我们可以比较"baseline无STR"和"baseline有STR":
    core_no_str = [n for n in fnames if n in pa]
    v0_no_str = combine([pa[n] for n in core_no_str], None)
    v1 = combine([pa[n] for n in core], None)  # 相同

    # V2: +Extreme 用极端样本过滤后的因子值
    v2 = combine([pa_extreme[n] for n in core_no_str], None)
    # V3: +Kalman
    v3 = combine([pa_kf[n] for n in core], None)
    # V4: 全上 (extreme + kalman)
    pa_kf_e = {n: extreme_filter(p, fwd) for n, p in pa_kf.items()}
    v4 = combine([pa_kf_e.get(n, pa_kf.get(n)) for n in core], None)

    # 评估
    versions = {
        "V0_Baseline(无STR)": v0_no_str,
        "V1_Baseline(+STR)": v1,
        "V2_+Extreme": v2,
        "V3_+Kalman": v3,
        "V4_全上": v4,
    }
    results = {}
    for name, combo in versions.items():
        if combo is None:
            done(f"  {name}: SKIP")
            continue
        r = eval_s(combo, fwd)
        results[name] = r
        done(
            f"  {name}: Sharpe={r.get('Sharpe', 0):.3f} AnnRet={r.get('AnnRet', 0):.1%}"
        )

    # 输出表
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "Version": name,
                "AnnRet": f"{r.get('AnnRet', 0):.1%}",
                "Sharpe": f"{r.get('Sharpe', 0):.3f}",
                "MDD": f"{r.get('MDD', 0):.1%}",
                "IC": f"{r.get('IC', 0):.4f}",
                "IR": f"{r.get('IR', 0):.2f}",
                "Win": f"{r.get('Win', 0):.1%}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)
    header("ML Pipeline 3改进验证")
    print_table(pd.DataFrame(rows))

    out = Path("data_cache/temp/research") / "redo_ml_pipeline"
    out.mkdir(parents=True, exist_ok=True)
    md = "# ML Pipeline 3改进验证\n\n| Version | AnnRet | Sharpe | MDD | IC | IR | WinRate |\n|---|---|---|---|---|---|---|\n"
    for _i, r in enumerate(rows):
        md += f"| {r['Version']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {r['IC']} | {r['IR']} | {r['Win']} |\n"
    (out / "report.md").write_text(md)
    done(f"Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
