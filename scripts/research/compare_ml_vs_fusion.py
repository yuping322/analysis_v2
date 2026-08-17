"""统一对比：ML最佳策略 vs 3个融合策略
同一周期(2024-01→2026-06) 同一评估框架(FactorEval)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table

CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data_cache"
OUTPUT_DIR = CACHE_DIR / "temp" / "research" / "ml_vs_fusion"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

START = "2024-01-01"
END = "2026-06-01"


def eval_single(factor_panel: pd.DataFrame, returns_panel: pd.DataFrame) -> dict:
    eval_ = FactorEval()
    ic = eval_.ic(factor_panel, returns_panel)
    ic_mean = float(ic.mean()) if len(ic) > 0 else 0.0
    ic_std = float(ic.std()) if len(ic) > 1 else 1.0
    ir_val = float(ic_mean / ic_std) if ic_std > 1e-8 else 0.0
    ls = eval_.long_short(factor_panel, returns_panel)
    if ls.empty:
        return {
            "AnnRet": 0,
            "Sharpe": 0,
            "MDD": 0,
            "Calmar": 0,
            "IC": ic_mean,
            "IR": ir_val,
            "WinRate": 0,
        }
    ann_ret = float(ls.mean() * 252)
    sharpe = float(ls.mean() / ls.std() * np.sqrt(252)) if ls.std() > 1e-8 else 0.0
    cum = (1 + ls).cumprod()
    mdd = float(((cum / cum.expanding().max()) - 1).min())
    calmar = float(ann_ret / abs(mdd)) if abs(mdd) > 1e-8 else 0.0
    win = float((ls > 0).mean())
    return {
        "AnnRet": ann_ret,
        "Sharpe": sharpe,
        "MDD": mdd,
        "Calmar": calmar,
        "IC": ic_mean,
        "IR": ir_val,
        "WinRate": win,
    }


def main():
    header(f"ML vs Fusion — 统一对比 ({START} ~ {END})")
    cache = FactorCache()
    done("Loading market data...")
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        done("  FAILED: no market data")
        return
    close = ohlcv["close"]
    returns = close.pct_change().shift(-1)

    done("Loading base factors...")
    CORE_FACTOR_NAMES = [
        "corr_c10_amt20",
        "bias_20",
        "rsi_14",
        "money_flow_20",
        "amt_1m_3m",
        "mom_1y",
        "ma_20",
        "corr_c10_only",
    ]
    core_panels = {}
    for f in CORE_FACTOR_NAMES:
        fp = cache.get(f, START, END)
        if fp is not None and not fp.empty:
            core_panels[f] = fp
    done(f"  loaded {len(core_panels)}/{len(CORE_FACTOR_NAMES)} factors")

    # ── Compute STR factor ────────
    done("Computing STR factor...")
    ret = close.pct_change()
    str_vals = {}
    for date in ret.index:
        xsec = ret.loc[:date].iloc[-5:]
        if len(xsec) < 5:
            continue
        abs_r = xsec.abs()
        num = (abs_r * xsec.apply(np.sign)).sum()
        den = abs_r.sum()
        str_vals[date] = (num / (den + 1e-10)).to_dict()
    records = [
        {"date": d, "symbol": sym, "v": v}
        for d, syms in str_vals.items()
        for sym, v in syms.items()
    ]
    str_panel = pd.DataFrame(records).pivot(index="date", columns="symbol", values="v")
    str_panel.index = pd.DatetimeIndex(str_panel.index)
    done(f"  STR: {str_panel.shape}")

    all_factor_names = [*list(core_panels.keys()), "str_salience"]
    all_panels = {**core_panels, "str_salience": str_panel}

    # ── Build strategies ──────────
    def combine(
        factor_list: list[str], weights: list[float] | None = None
    ) -> pd.DataFrame | None:
        ps = [all_panels[f] for f in factor_list if f in all_panels]
        if not ps:
            return None
        common = ps[0].index
        cols = set(ps[0].columns)
        for p in ps[1:]:
            common = common.intersection(p.index)
            cols = cols.intersection(p.columns)
        if len(common) < 10 or len(cols) < 10:
            return None
        cols = sorted(cols)
        if weights is None:
            w = [1.0 / len(ps)] * len(ps)
        else:
            w = weights
        result = pd.DataFrame(0.0, index=common, columns=cols)
        for p, wi in zip(ps, w, strict=False):
            result += wi * p.reindex(index=common, columns=cols).fillna(0)
        return result

    strategies = {}

    # 1) ML P6 — 4 prod_* 因子
    P6_FACTORS = [
        "prod_low_close_var",
        "prod_low_volume_var",
        "prod_low_turnover_20d",
        "prod_close_rank_std",
    ]
    p6_panels = {}
    for f in P6_FACTORS:
        fp = cache.get(f, START, END)
        if fp is not None and not fp.empty:
            p6_panels[f] = fp
    done(f"  P6 prod factors loaded: {len(p6_panels)}/{len(P6_FACTORS)}")
    p6_weights = {
        "prod_low_close_var": 0.30,
        "prod_low_volume_var": 0.25,
        "prod_low_turnover_20d": 0.25,
        "prod_close_rank_std": 0.20,
    }
    valid_p6 = [f for f in P6_FACTORS if f in p6_panels]
    if valid_p6:
        w_sum = sum(p6_weights[f] for f in valid_p6)
        p6_w = [p6_weights[f] / w_sum for f in valid_p6]
        strategies["ML_P6_SecondSalary"] = combine(valid_p6, p6_w)
    else:
        done("  ⚠ P6 factors not available, using corr_*+bias as ML proxy")
        strategies["ML_P6_SecondSalary"] = combine(all_factor_names)

    # 2) Kalman 双轨 (AGENT05)
    kf_panels = {
        name: p.ewm(span=20, adjust=False).mean() for name, p in core_panels.items()
    }
    kf_all = {**kf_panels, "str_salience": str_panel}
    strategies["AGENT05_KalmanDual"] = combine(list(kf_all.keys()))

    # 3) 风险平价 (AGENT03) — 简化：逆波动率
    vol_panels = {}
    for name, p in all_panels.items():
        syms = p.columns.intersection(returns.columns)
        if len(syms) < 50:
            continue
        ls_ret = p[syms] * (returns[syms] > 0).astype(int) - p[syms] * (
            returns[syms] < 0
        ).astype(int)
        ls_daily = ls_ret.mean(axis=1)
        vol = ls_daily.std() * np.sqrt(252)
        vol_panels[name] = vol
    if vol_panels:
        total_inv = sum(1.0 / v for v in vol_panels.values())
        rp_weights = [(1.0 / v) / total_inv for v in vol_panels.values()]
        strategies["AGENT03_RiskParity"] = combine(list(vol_panels.keys()), rp_weights)

    # 4) 最小方差 (AGENT08)
    strategies["AGENT08_MinVar"] = combine(list(all_panels.keys()))

    # 5) 等权全因子 (baseline)
    strategies["Baseline_EqualWeight"] = combine(all_factor_names)

    # ── Evaluate all ──────────────
    results = {}
    for name, combo in strategies.items():
        if combo is None or combo.empty:
            done(f"  {name}: SKIP (no data)")
            continue
        common = combo.columns.intersection(returns.columns)
        if len(common) < 10:
            done(f"  {name}: SKIP (no common symbols)")
            continue
        r = eval_single(combo[common], returns[common])
        results[name] = r
        done(
            f"  {name}: Sharpe={r['Sharpe']:.3f} AnnRet={r['AnnRet']:.1%} MDD={r['MDD']:.1%}"
        )

    # ── Output ─────────────────────
    rows = []
    for name, r in results.items():
        rows.append(
            {
                "Strategy": name,
                "AnnRet": f"{r['AnnRet']:.1%}",
                "Sharpe": f"{r['Sharpe']:.2f}",
                "MDD": f"{r['MDD']:.1%}",
                "Calmar": f"{r['Calmar']:.2f}",
                "IC": f"{r['IC']:.4f}",
                "IR": f"{r['IR']:.2f}",
                "WinRate": f"{r['WinRate']:.1%}",
            }
        )
    rows.sort(key=lambda x: float(x["Sharpe"]), reverse=True)

    header(f"ML vs Fusion — Summary ({START} ~ {END})")
    print_table(pd.DataFrame(rows))

    # Save
    json_path = OUTPUT_DIR / "result.json"
    json_path.write_text(json.dumps({"strategies": rows}, indent=2))
    md_path = OUTPUT_DIR / "report.md"
    md_lines = [
        "# ML vs Fusion 统一对比\n",
        "| Rank | Strategy | AnnRet | Sharpe | MDD | Calmar | IC | IR | WinRate |\n",
        "|---|---|---|---|---|---|---|---:|\n",
    ]
    for i, r in enumerate(rows):
        md_lines.append(
            f"| {i + 1} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {r['Calmar']} | {r['IC']} | {r['IR']} | {r['WinRate']} |\n"
        )
    md_path.write_text("".join(md_lines))
    done(f"Saved: {json_path} / {md_path}")


if __name__ == "__main__":
    main()
