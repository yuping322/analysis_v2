#!/usr/bin/env python3
"""P13 成长质量低波 vs P4/P6 — 独立回测脚本，不经过策略注册."""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
from analysis_v2.core import FactorCache

START, END = "2023-01-01", "2026-07-01"
TOP_K = 30
REBALANCE_DAYS = 20
COST_BP = 10
MIN_STOCKS = 200
OUT_DIR = PROJ / "data_cache/temp/research/p13_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 硬编码策略权重
STRATEGIES = {
    "P13_GrowthQualityLowVol": {
        "display": "成长质量低波 (yoy+dim+prod*)",
        "weights": {
            "yoy_eps_q": 0.35,
            "dim_quality": 0.20,
            "prod_amt_std": 0.15,
            "prod_pv_anomaly_std": 0.15,
            "prod_vwap_vol_combo": 0.15,
        },
    },
    "P4_BestV5": {
        "display": "最佳V5 (21因子混合)",
        "weights": {
            "prod_pv_anomaly_std": 0.04,
            "prod_vol_mean_decline": 0.04,
            "prod_close_rank_std": 0.04,
            "prod_vwap_price_std": 0.04,
            "prod_pv_neg_corr_10d": 0.04,
            "prod_amp_vol_std": 0.04,
            "prod_delta_pv_neg_corr": 0.04,
            "prod_close_std": 0.04,
            "prod_ret_amt_std": 0.04,
            "prod_rel_volume_momentum": 0.04,
            "prod_vwap_deviation_decay": 0.04,
            "prod_low_close_var": 0.04,
            "prod_low_volume_var": 0.04,
            "prod_volume_amplitude": 0.04,
            "prod_ret_vol_combo": 0.04,
            "prod_vwap_vol_combo": 0.04,
            "prod_indneut_pv_neg_corr": 0.04,
            "prod_indneut_price_momentum": 0.04,
            "prod_indneut_ret_vol": 0.04,
            "prod_vol_exchange_ratio": 0.06,
            "prod_fund_flow_corr": 0.06,
        },
    },
    "P6_SecondSalaryV1": {
        "display": "第二工资V1 (4稳定因子)",
        "weights": {
            "prod_low_close_var": 0.30,
            "prod_low_volume_var": 0.25,
            "prod_low_turnover_20d": 0.25,
            "prod_close_rank_std": 0.20,
        },
    },
    "S16_QualityGrowth": {
        "display": "品质增长 (dim+yoy)",
        "weights": {"dim_quality": 0.60, "yoy_eps_q": 0.40},
    },
    "S1_YoyOnly": {"display": "纯成长 (yoy_eps_q)", "weights": {"yoy_eps_q": 1.0}},
}


def top_k_backtest(composite, returns):
    dates = sorted(composite.index.intersection(returns.index))
    if len(dates) < 60:
        return {
            "ann_ret": None,
            "sharpe": None,
            "mdd": None,
            "n_days": 0,
            "rebalances": 0,
        }
    daily_ret = pd.Series(index=dates, dtype=float)
    pos = None
    rebal_cnt = 0
    cpb = COST_BP / 10000.0
    for i, dt in enumerate(dates):
        is_rebal = i % REBALANCE_DAYS == 0
        if is_rebal:
            fv = composite.loc[dt].dropna()
            if len(fv) < TOP_K:
                continue
            new_pos = set(fv.nlargest(TOP_K).index)
            pos = new_pos
            rebal_cnt += 1
        if pos is None or len(pos) == 0:
            continue
        rv = returns.loc[dt]
        holders = [s for s in pos if s in rv.index and not np.isnan(rv[s])]
        daily_ret[dt] = float(rv[holders].mean()) if holders else 0.0
    ret = daily_ret.dropna()
    if len(ret) < 60:
        return {
            "ann_ret": None,
            "sharpe": None,
            "mdd": None,
            "n_days": len(ret),
            "rebalances": rebal_cnt,
        }
    ann = float(np.exp(np.log(1 + ret).sum() * 252 / len(ret)) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": len(ret),
        "rebalances": rebal_cnt,
    }


def build_composite(panels, weights):
    dates = sorted(set.union(*[set(p.index) for p in panels.values()]))
    out = {}
    for dt in dates:
        weighted = None
        n = 0
        for fn, w in weights.items():
            if fn not in panels or dt not in panels[fn].index:
                continue
            s = panels[fn].loc[dt].dropna()
            if len(s) < MIN_STOCKS:
                continue
            r = s.rank(pct=True)
            weighted = r * abs(w) if weighted is None else weighted + r * abs(w)
            n += 1
        if weighted is None or n == 0:
            continue
        out[dt] = weighted / n
    if not out:
        return pd.DataFrame()
    all_syms = sorted(set.union(*[set(s.index) for s in out.values()]))
    df = pd.DataFrame(np.nan, index=sorted(out.keys()), columns=all_syms)
    for dt, s in out.items():
        df.loc[dt, s.index] = s.values
    return df


t0 = time.time()
cache = FactorCache()
close = cache.load_market_panel(START, END)["close"]
returns = close.pct_change().shift(-1).iloc[:-1]

mk = returns.mean(axis=1).dropna()
cum = np.cumprod(1 + mk.values)
results = [
    {
        "name": "MarketEqualWeight",
        "display": "全市场等权",
        "group": "benchmark",
        "ann_ret": float(np.exp(np.log(1 + mk).sum() * 252 / len(mk)) - 1),
        "sharpe": float(mk.mean() / mk.std() * np.sqrt(252)) if mk.std() > 0 else 0.0,
        "mdd": float(
            np.min((cum - np.maximum.accumulate(cum)) / np.maximum.accumulate(cum))
        ),
        "n_days": len(mk),
        "rebalances": 0,
        "n_factors": 0,
    }
]

all_factor_names = set()
for cfg in STRATEGIES.values():
    all_factor_names.update(cfg["weights"].keys())
print(f"加载 {len(all_factor_names)} 个因子...")
all_panels = cache.get_many(list(all_factor_names), START, END)

for name, cfg in STRATEGIES.items():
    weights = cfg["weights"]
    panels = {
        k: all_panels[k]
        for k in weights
        if k in all_panels and all_panels[k] is not None and not all_panels[k].empty
    }
    missing = set(weights) - set(panels)
    if missing:
        print(f"  {name}: 缺 {missing}")
        continue
    comp = build_composite({k: v.ffill(limit=90) for k, v in panels.items()}, weights)
    cd = sorted(comp.index.intersection(returns.index))
    cs = comp.columns.intersection(returns.columns)
    bt = top_k_backtest(comp.loc[cd, cs], returns.loc[cd, cs])
    results.append(
        {
            "name": name,
            "display": cfg["display"],
            "group": "production",
            "n_factors": len(panels),
            **bt,
        }
    )
    if bt["sharpe"] is not None:
        print(
            f"  {name:35s} Sharpe={bt['sharpe']:+7.2f}  Ann={bt['ann_ret']:+7.1%}  MDD={bt['mdd']:+6.1%}  n={bt['n_days']}d",
            flush=True,
        )
    else:
        print(f"  {name:35s} bt failed n={bt['n_days']}d")

valid = sorted(results, key=lambda x: -(x["sharpe"] or 0))
bm = [r for r in valid if r["name"] == "MarketEqualWeight"]
others = [r for r in valid if r["name"] != "MarketEqualWeight"]
sorted_results = bm + others

elapsed = time.time() - t0
print(f"\n{'=' * 80}")
print(
    f"{'Rank':<5} {'Strategy':<35} {'Sharpe':>8} {'AnnRet':>9} {'MDD':>8}  {'Days':>5}  {'Rebal':>5}"
)
print(f"{'=' * 80}")
for i, r in enumerate(sorted_results):
    rank = "—" if r["name"] == "MarketEqualWeight" else f"{i:>2}"
    print(
        f"{rank:<5} {r['name']:<35} {r['sharpe']:+8.2f} {r['ann_ret']:+8.1%} {r['mdd']:+7.1%}  {r['n_days']:>5}  {r.get('rebalances', 0):>5}"
    )

lines = [
    f"# P13 GrowthQualityLowVol 对比 — {START} ~ {END}",
    f"TopK={TOP_K} | Rebalance={REBALANCE_DAYS}d | Cost={COST_BP}bp | Long-only | Equal-weight | T+1",
    "",
    "| Rank | Strategy | Group | Factors | AnnReturn | **Sharpe** | MaxDD | Days |",
    "|:---:|:---|---:|:---:|---:|---:|---:|---:|",
]
for i, r in enumerate(sorted_results):
    rank = "—" if r["name"] == "MarketEqualWeight" else str(i)
    lines.append(
        f"| {rank} | **{r['name']}** | {r.get('group', '')} | {r.get('n_factors', 0)} | "
        f"{r['ann_ret']:+7.2%} | **{r['sharpe']:+7.2f}** | {r['mdd']:+7.2%} | {r['n_days']} |"
    )
lines.append(f"\n*⏱️ {elapsed:.0f}s*")
(OUT_DIR / "report.md").write_text("\n".join(lines), encoding="utf-8")
print(f"\n✅ {OUT_DIR / 'report.md'}")
