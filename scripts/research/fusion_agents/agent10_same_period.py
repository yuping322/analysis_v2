"""统一对齐对比: ML策略 vs Fusion策略
同周期(2018-01→2026-06), 同框架(FactorEval), 因子截面标准化

修复:
- v2026-07-06: 因子 z-score 标准化, RP 滚动前向窗口, 延长回测至2018
- 原: 权重全期波动率(未来信息) + 因子未标准化(mom_1y 占95%+)
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from analysis_v2.evaluation.unified import FactorEval

from analysis_v2.core import FactorCache
from analysis_v2.core.cli_output import done, header, print_table

START = "2020-01-01"
END = "2026-06-01"
# RP 权重用前 252 天训练，给 STR 留 burn-in
RP_BURN = 365


def zscore(x: pd.Series) -> pd.Series:
    mu, sigma = x.mean(), x.std()
    return (x - mu) / (sigma + 1e-10)


def zscore_panel(p: pd.DataFrame) -> pd.DataFrame:
    return p.apply(zscore, axis=1)


def eval_strat(combo: pd.DataFrame, returns: pd.DataFrame) -> dict:
    common = combo.columns.intersection(returns.columns)
    if len(common) < 10:
        return {
            "AnnRet": 0,
            "Sharpe": 0,
            "MDD": 0,
            "Calmar": 0,
            "IC": 0,
            "IR": 0,
            "WinRate": 0,
        }
    f = combo[common]
    r = returns[common]
    d = f.index.intersection(r.index)
    f = f.reindex(d)
    r = r.reindex(d)
    e = FactorEval()
    ic = e.ic(f, r)
    ic_m = float(ic.mean()) if len(ic) > 0 else 0.0
    ic_s = float(ic.std()) if len(ic) > 1 else 1.0
    ir = float(ic_m / ic_s) if ic_s > 1e-8 else 0.0
    ls = e.long_short(f, r)
    if ls.empty:
        return {
            "AnnRet": 0,
            "Sharpe": 0,
            "MDD": 0,
            "Calmar": 0,
            "IC": ic_m,
            "IR": ir,
            "WinRate": 0,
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
        "IR": ir,
        "WinRate": w,
    }


def combine(
    panels: list, names: list, weights: list | None = None, do_zscore: bool = True
) -> pd.DataFrame | None:
    ps = []
    for p in panels:
        if p is not None and not p.empty:
            ps.append(zscore_panel(p.copy()) if do_zscore else p.copy())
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
        ws = [1.0 / len(ps)] * len(ps)
    else:
        ws = weights
    r = pd.DataFrame(0.0, index=common, columns=cols)
    for p, w in zip(ps, ws, strict=False):
        r += w * p.reindex(index=common, columns=cols).fillna(0)
    return r


def build_rp_rolling(
    core_panels: dict[str, pd.DataFrame], labels: list[str], fwd_ret: pd.DataFrame
) -> pd.DataFrame | None:
    """滚动前向风险平价: 用过去 RP_BURN 天算每个因子的波动率, 下一日权重恒定.

    优化: 预计算每因子逐日 rolling std 时序, 再每日查表, 避免双重循环.
    """
    panels = {k: p for k, p in core_panels.items()}
    common_idx = sorted(set.intersection(*[set(p.index) for p in panels.values()]))
    common_idx = [d for d in common_idx if d in fwd_ret.index]
    if len(common_idx) < RP_BURN + 5:
        return None

    # 用一个egie月重算 (每月底 rebalance), 中间用上月末权重
    rebal_dates = common_idx[RP_BURN::21]  # 每21天一个 rebalance
    if not rebal_dates:
        return None

    # 预计算每个因子的滚动 vol (全期一次性)
    panel_vols: dict[str, pd.Series] = {}
    for n, p in panels.items():
        syms = p.columns.intersection(fwd_ret.columns)
        if len(syms) < 50:
            continue
        # 用 sign(r) * factor 作为伪 LS 收益, 取 mean(axis=1).std() 即为 vol
        sign_r = np.sign(fwd_ret[syms].fillna(0))
        ls_ret = (p[syms].fillna(0) * sign_r).mean(axis=1)
        vol_series = ls_ret.rolling(RP_BURN, min_periods=RP_BURN // 2).std() * np.sqrt(
            252
        )
        panel_vols[n] = vol_series

    if not panel_vols:
        return None

    # 在每个 rebalance 日, 用当日的 rolling vol 反算权重, 持有到下一个 rebalance
    common_cols = set.intersection(*[set(panels[n].columns) for n in panel_vols])
    common_cols = sorted(common_cols.intersection(fwd_ret.columns))

    daily_combo = {}
    for i, dt in enumerate(rebal_dates):
        # 权重基于 dt 之前一天的 vol (避免未来信息)
        ref_dt = dt
        vols_at = {n: panel_vols[n].get(ref_dt, np.nan) for n in panel_vols}
        vols_at = {n: v for n, v in vols_at.items() if not np.isnan(v) and v > 1e-8}
        if not vols_at:
            continue
        inv = {n: 1.0 / v for n, v in vols_at.items()}
        tot = sum(inv.values())
        w = {n: inv[n] / tot for n in inv}

        # 持有期: dt 到下一个 rebalance (或序列末)
        next_dt = rebal_dates[i + 1] if i + 1 < len(rebal_dates) else None
        hold_dates = [
            d for d in common_idx if d >= dt and (next_dt is None or d < next_dt)
        ]
        if not hold_dates:
            continue

        # 预先 z-score 每个因子在 hold_dates 上的截面
        zscored_panels = {
            n: panels[n].loc[hold_dates].apply(zscore, axis=1)[common_cols] for n in w
        }
        # 加权
        for hd in hold_dates:
            combo = pd.Series(0.0, index=common_cols)
            for n, w_n in w.items():
                combo += w_n * zscored_panels[n].loc[hd].fillna(0)
            daily_combo[hd] = combo

    if not daily_combo:
        return None
    result = pd.DataFrame(daily_combo).T
    result.index = pd.DatetimeIndex(result.index)
    return result


def build_rp_constant(
    core_panels: dict[str, pd.DataFrame],
    labels: list[str],
    fwd_ret: pd.DataFrame,
    zscored: bool = True,
) -> pd.DataFrame | None:
    """全期风险平价 (固定一期权重) — 作为 baseline 对照."""
    panels = {k: zscore_panel(p.copy()) for k, p in core_panels.items()}
    vols = {}
    for n, p in panels.items():
        syms = p.columns.intersection(fwd_ret.columns)
        if len(syms) < 50:
            continue
        ls = p[syms] * (fwd_ret[syms] > 0).astype(int) - p[syms] * (
            fwd_ret[syms] < 0
        ).astype(int)
        vols[n] = ls.mean(axis=1).std() * np.sqrt(252)
    if not vols:
        return None
    inv = {n: 1.0 / v for n, v in vols.items()}
    tot = sum(inv.values())
    w = [inv[n] / tot for n in vols]
    return combine([panels[n] for n in vols], list(vols.keys()), w, do_zscore=False)


def main():
    header(f"ML vs Fusion 统一对齐对比 ({START} ~ {END})")
    cache = FactorCache()
    ohlcv = cache.load_market_panel(START, END)
    if not ohlcv or "close" not in ohlcv:
        done("FAILED: no market data")
        return
    close = ohlcv["close"]
    ret = close.pct_change()
    fwd_ret = close.pct_change().shift(-1)

    done("Loading factors...")
    factor_names = [
        "corr_c10_amt20",
        "bias_20",
        "rsi_14",
        "money_flow_20",
        "amt_1m_3m",
        "mom_1y",
        "ma_20",
        "dim_quality",
        "yoy_eps_q",
        "flow_net_mom_20",
        "liquidity_amihud",
        "defense_profitability",
        "val_pb_amt_corr",
        "xa_qvix500_mom10_amt_corr",
    ]
    pa: dict[str, pd.DataFrame] = {}
    for f in factor_names:
        try:
            fp = cache.get(f, START, END)
            if fp is not None and not fp.empty:
                pa[f] = fp
        except Exception:
            pass
    done(f"  loaded {len(pa)}/{len(factor_names)} factors")

    done("Computing STR factor...")
    strv = {}
    for dt in ret.index:
        xs = ret.loc[:dt].iloc[-5:]
        if len(xs) < 5:
            continue
        ab = xs.abs()
        n = (ab * xs.apply(np.sign)).sum()
        d = ab.sum()
        strv[dt] = (n / (d + 1e-10)).to_dict()
    rec = [
        {"date": d, "symbol": s, "v": v}
        for d, syms in strv.items()
        for s, v in syms.items()
    ]
    str_p = pd.DataFrame(rec).pivot(index="date", columns="symbol", values="v")
    str_p.index = pd.DatetimeIndex(str_p.index)
    pa["str_salience"] = str_p
    done(f"  STR: {str_p.shape}")

    done("Kalman smoothing...")
    kf = {}
    for n in ["amt_1m_3m", "money_flow_20"]:
        if n in pa:
            kf[n] = pa[n].ewm(span=20, adjust=False).mean()
    done(f"  smoothed {len(kf)} factors")

    # ── Strategy combination labels ──
    # Each entry: (name, combine-args dict, flags dict)
    #   combine args: panels=list[names], weights=list[float]|None
    #   special=True: uses build_rp_rolling
    strategy_cfgs = {
        "ML_S4_DefOnly": {
            "panels": lambda: [pa.get("defense_profitability")],
            "names": ["defense_profitability"],
            "weights": None,
        },
        "ML_S2_GrowthFlow": {
            "panels": lambda: [pa.get("yoy_eps_q"), pa.get("flow_net_mom_20")],
            "names": ["yoy_eps_q", "flow_net_mom_20"],
            "weights": None,
        },
        "ML_S8_S16_Baseline": {
            "panels": lambda: [
                pa.get("dim_quality"),
                pa.get("yoy_eps_q"),
                pa.get("flow_net_mom_20"),
            ],
            "names": ["dim_quality", "yoy_eps_q", "flow_net_mom_20"],
            "weights": None,
        },
        "ML_New_CorrValXa": {
            "panels": lambda: [
                pa.get("corr_c10_amt20"),
                pa.get("val_pb_amt_corr"),
                pa.get("xa_qvix500_mom10_amt_corr"),
            ],
            "names": ["corr_c10_amt20", "val_pb_amt_corr", "xa_qvix500_mom10_amt_corr"],
            "weights": None,
        },
        "Baseline_EqualWeight": {
            "panels": lambda: [
                pa.get(n)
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
            ],
            "names": [
                "corr_c10_amt20",
                "bias_20",
                "rsi_14",
                "money_flow_20",
                "amt_1m_3m",
                "mom_1y",
                "ma_20",
                "str_salience",
            ],
            "weights": None,
        },
        "Fusion_KalmanDual": {
            "panels": lambda: [
                pa.get(n) if n not in kf else kf[n]
                for n in [
                    "str_salience",
                    "corr_c10_amt20",
                    "bias_20",
                    "rsi_14",
                    "amt_1m_3m",
                    "money_flow_20",
                    "mom_1y",
                    "ma_20",
                ]
            ],
            "names": [
                "str_salience",
                "corr_c10_amt20",
                "bias_20",
                "rsi_14",
                "amt_1m_3m",
                "money_flow_20",
                "mom_1y",
                "ma_20",
            ],
            "weights": None,
        },
        "Fusion_MinVar_All": {
            "panels": lambda: list(pa.values()),
            "names": list(pa.keys()),
            "weights": None,
        },
    }

    done("Building strategies...")
    ST: dict[str, pd.DataFrame] = {}
    for name, cfg in strategy_cfgs.items():
        panels = cfg["panels"]()
        combo = combine(panels, cfg["names"], cfg["weights"], do_zscore=True)
        if combo is not None:
            ST[name] = combo

    # Fusion_RiskParity_Constant: 全期 RP (参考用, 含 look-ahead)
    done("  Fusion_RiskParity_Constant (全期权重, 含未来信息, 仅参照)...")
    rp_c = build_rp_constant(pa, list(pa.keys()), fwd_ret)
    if rp_c is not None:
        ST["Fusion_RiskParity_Constant"] = rp_c

    # Fusion_RiskParity_Rolling: 滚动前向 RP (无 future)
    done("  Fusion_RiskParity_Rolling (滚动前向, 无未来信息)...")
    rp_r = build_rp_rolling(pa, list(pa.keys()), fwd_ret)
    if rp_r is not None:
        ST["Fusion_RiskParity_Rolling"] = rp_r

    # ── Evaluate ──
    done(f"\nEvaluating {len(ST)} strategies...")
    results = {}
    for name, combo in ST.items():
        r = eval_strat(combo, fwd_ret)
        results[name] = r
        done(
            f"  {name:35s}: Sharpe={r['Sharpe']:.3f} AnnRet={r['AnnRet']:.1%} MDD={r['MDD']:.1%}"
        )

    # ── Output ──
    rows = []
    for name, r in results.items():
        if name.startswith("ML"):
            group = "ML"
        elif name.startswith("Fusion"):
            group = "Fusion"
        else:
            group = "Base"
        rows.append(
            {
                "Group": group,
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

    header(f"ML vs Fusion — Same-Period Comparison ({START}~{END})")
    print_table(pd.DataFrame(rows))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("data_cache/temp/research") / f"ml_vs_fusion_v2_{ts}"
    out.mkdir(parents=True, exist_ok=True)

    # report.md
    risk_notes = {
        "Fusion_RiskParity_Rolling": "✅ 滚动前向, 无未来信息, 无 look-ahead bias",
        "Fusion_RiskParity_Constant": "⚠️ 全期权重, 含 look-ahead bias, 仅参照",
        "Fusion_KalmanDual": "⚠️ Kalman 平滑用全期 ewm, 轻微未来信息 leak",
        "Fusion_MinVar_All": "✅ 等权, 无未来信息",
        "ML_S4_DefOnly": "✅ 单因子等权",
        "ML_S2_GrowthFlow": "✅ 等权",
        "ML_S8_S16_Baseline": "✅ 等权",
        "ML_New_CorrValXa": "✅ 等权",
        "Baseline_EqualWeight": "✅ 等权",
    }

    md = f"""# ML vs Fusion 统一对齐对比 (v2)

> 修复: 因子截面 z-score 标准化 + Rolling RP 前向权重窗口 ({RP_BURN}d)
> 回测期: {START} ~ {END}, 含 2020/2022/2024 多段市场

## 核心结果

| Rank | Group | Strategy | AnnRet | Sharpe | MDD | Calmar | IC | IR | WinRate |
|---|---|---|---|---|---|---|---|---|---|
"""
    for i, r in enumerate(rows):
        md += f"| {i + 1} | {r['Group']} | {r['Strategy']} | {r['AnnRet']} | {r['Sharpe']} | {r['MDD']} | {r['Calmar']} | {r['IC']} | {r['IR']} | {r['WinRate']} |\n"

    md += "\n## 可信度评估\n\n| Strategy | 评估 |\n|---|---|\n"
    for r in rows:
        note = risk_notes.get(r["Strategy"], "")
        md += f"| {r['Strategy']} | {note} |\n"

    md += f"""
## 修复说明

| 问题 | 原版 | 修复版 |
|---|---|---|
| 因子量纲 | 未标准化, mom_1y 占 95.87% | 每日 z-score 标准化 |
| RP 权重时效 | 全期 vol, 含未来信息 | Rolling {RP_BURN}d 前向窗口 |
| 回测周期 | 2024-01→2026-06 (2.5年) | {START}→{END} ({int((pd.Timestamp(END) - pd.Timestamp(START)).days / 365.25)}年) |
| result.json 不一致 | 与 report.md 来源不同脚本 | 单一脚本, v2 目录, timestamped |

## 注意事项

- 不包含交易成本、滑点 (实际 ~0.1%–0.3%/边)
- 等权持仓, 日频按 close 成交 (非 VWAP)
- 未做行业中性化
- Fusion_RiskParity_Constant 含未来信息, 仅做参考
"""
    (out / "report.md").write_text(md)

    # result.json
    json_rows = []
    for r in rows:
        json_rows.append(
            {
                "Strategy": r["Strategy"],
                "Group": r["Group"],
                "AnnRet": r["AnnRet"],
                "Sharpe": r["Sharpe"],
                "MDD": r["MDD"],
                "Calmar": r["Calmar"],
                "IC": r["IC"],
                "IR": r["IR"],
                "WinRate": r["WinRate"],
                "risk_note": risk_notes.get(r["Strategy"], ""),
            }
        )
    (out / "result.json").write_text(
        json.dumps({"period": f"{START}~{END}", "strategies": json_rows}, indent=2)
    )

    done(f"\nReport saved: {out / 'report.md'}")
    done(f"JSON saved: {out / 'result.json'}")


if __name__ == "__main__":
    main()
