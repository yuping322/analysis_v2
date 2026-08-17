#!/usr/bin/env python3
"""分析复合因子 + 生成 QuantGPT 图表"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, "/Users/fengzhi/Downloads/git2/QuantGPT")

import numpy as np
import pandas as pd

# ── 1. 加载因子面板 ──
FACTORS = {
    "mf_rev": [
        ("amount", -0.35),
        ("volume", -0.25),
        ("single_day_vpt_12", -0.15),
        ("force_index_ma", -0.15),
        ("champion_gen_1", 0.10),
    ],
    "aplus_emac_gate": [
        ("champion_gen_1", 0.25),
        ("champion_gen_7", 0.18),
        ("champion_gen_8", 0.18),
        ("emac_120", 0.15),
        ("bbic", 0.12),
        ("amount", -0.07),
        ("volume", -0.05),
        ("_gate", "emac_120"),
    ],
    "champ_trend": [
        ("champion_gen_1", 0.20),
        ("champion_gen_10", 0.15),
        ("emac_120", 0.20),
        ("bbic", 0.15),
        ("amount", -0.15),
        ("volume", -0.10),
        ("force_index_ma", -0.05),
    ],
    "pure_mf_gate": [
        ("amount", -0.30),
        ("volume", -0.25),
        ("single_day_vpt_12", -0.15),
        ("force_index_ma", -0.15),
        ("champion_gen_1", 0.15),
        ("_gate", "bbic"),
    ],
}
CHAMP = {"champion_gen_1", "champion_gen_7", "champion_gen_8", "champion_gen_10"}

print("Loading factor panels...")
import pyarrow.parquet as pq

base = Path("data_cache/factors")
all_f = sorted(
    {f for fw in FACTORS.values() for f, w in fw if f not in ("_gate", "_gate2")}
    | {"close"}
)
cols = ["symbol", *all_f]
frames = []
for year in sorted(base.iterdir()):
    if not year.is_dir() or not year.name.isdigit():
        continue
    for d in sorted(year.iterdir()):
        fp = d / "factors.parquet"
        if not fp.exists():
            continue
        try:
            s = pq.read_schema(str(fp))
            if not all(c in s.names for c in all_f):
                continue
            df = pq.read_table(str(fp), columns=cols).to_pandas()
            df["_date"] = d.name
            frames.append(df)
        except:
            pass

full = pd.concat(frames, ignore_index=True)
sc = full.groupby("symbol").size()
full = full[full["symbol"].isin(sc[sc >= int(len(full["_date"].unique()) * 0.3)].index)]

panels = {}
for c in all_f:
    panels[c] = full.pivot_table(
        index="_date", columns="symbol", values=c, aggfunc="first"
    ).sort_index()
close = panels.pop("close").ffill().bfill()
dates = sorted(close.index)
print(f"  {len(dates)} dates, {close.shape[1]} stocks")


# ── 2. Rank normalize & build composites ──
def rank_cs(p):
    return p.rank(axis=1, pct=True).fillna(0.5)


rn = {f: rank_cs(panels[f]) for f in panels}
rn["close"] = close
common_d = sorted(set.intersection(*(set(p.index) for p in rn.values())))
common_s = sorted(set.intersection(*(set(p.columns) for p in rn.values())))
aligned = {
    n: p.loc[common_d, [c for c in common_s if c in p.columns]] for n, p in rn.items()
}
close_a = aligned.pop("close")


def build(zs, fw):
    gf = next((w for f, w in fw if f == "_gate"), None)
    wt = [(f, w) for f, w in fw if f not in ("_gate", "_gate2")]
    r = None
    for f, w in wt:
        p = zs[f].copy()
        if gf and f in CHAMP and gf in zs:
            p[zs[gf] <= 0.5] = 0.0
        p *= w
        r = p if r is None else r + p
    return r


print("Building composites...")
composite_panels = {}
for name, fw in FACTORS.items():
    c = build(aligned, fw)
    composite_panels[name] = c
    print(f"  {name}: {c.shape}")

# ── 3. Compute daily returns (Q1-Q5 spread) ──
fwd = close_a.shift(-1) / close_a - 1
fwd = fwd.iloc[:-1]


def factor_daily_returns(factor_panel, fwd_ret):
    cd = factor_panel.index.intersection(fwd_ret.index)
    cs = factor_panel.columns.intersection(fwd_ret.columns)
    f, r = factor_panel.loc[cd, cs], fwd_ret.loc[cd, cs]
    nq = 5
    fq = (f.rank(axis=1, pct=True) * nq).clip(0, nq - 1).astype(int)
    long_short = pd.Series(index=f.index, dtype=float)
    for dt in f.index:
        row = fq.loc[dt]
        ret = r.loc[dt]
        q5 = ret[row == 4].mean() if (row == 4).any() else np.nan
        q1 = ret[row == 0].mean() if (row == 0).any() else np.nan
        long_short[dt] = (q5 - q1) if (pd.notna(q5) and pd.notna(q1)) else 0.0
    return long_short


factor_returns = {}
for name, cp in composite_panels.items():
    factor_returns[name] = factor_daily_returns(cp, fwd)
    print(f"  {name} LS returns: {len(factor_returns[name])} days")

# Ensemble: rank-normalize each composite, average, then compute returns
print("\nBuilding ensemble...")
ens_panels = [composite_panels[n].rank(axis=1, pct=True) for n in FACTORS]
ens_composite = sum(ens_panels) / len(ens_panels)
ens_returns = factor_daily_returns(ens_composite, fwd)
print(f"  ensemble LS returns: {len(ens_returns)} days")

# ── 4. Feed into QuantGPT analyzer ──
print("\nRunning QuantGPT Analyzer...")
fr = pd.DataFrame(factor_returns).dropna()
fr.index = pd.DatetimeIndex(fr.index)
port_rets = {"Ensemble(等权)": ens_returns.dropna()}
port_rets = {
    k: pd.Series(v.values, index=pd.DatetimeIndex(v.index))
    for k, v in port_rets.items()
}

from analyzer.config import AnalyzerConfig
from analyzer.pipeline import AnalysisPipeline, AnalyzerInput

cfg = AnalyzerConfig()
inp = AnalyzerInput(
    factor_returns=fr,
    portfolio_returns=port_rets,
    factor_labels=list(FACTORS.keys()),
    config=cfg,
)
pipe = AnalysisPipeline(inp)

# Manually run steps that work with 51 data points, skip calendar/stress
print("=" * 60)
print(
    f"Analysis: {fr.shape[1]} factors, {fr.shape[0]} samples, {len(port_rets)} portfolios"
)
print("=" * 60)
pipe._step_metrics()
pipe._step_dsr()
pipe._step_random_distribution()
pipe._step_attribution()
pipe._step_interactions()
pipe._step_markowitz()
# Skip regime (needs 60-day window), calendar, stress_tests
print("[skip] 体制检测 (需要 >60 样本)")
print("[skip] 日历效应 (需要 >60 样本)")
print("[skip] 压力测试 (需要 >60 样本)")
pipe._step_yearly()

report = pipe.report

# ── 5. Generate charts ──
print("\nGenerating charts...")
out_dir = "output/composite_mining/charts"
from analyzer.plotting import (
    plot_dashboard,
    plot_dsr_random_distribution,
    plot_equity_curves,
    plot_factor_attribution,
    plot_interaction_heatmap,
    plot_markowitz_weights,
)

charts = {}
charts["equity"] = plot_equity_curves(
    report.portfolio_returns, f"{out_dir}/chart01_equity.png", cfg
)
charts["dsr"] = plot_dsr_random_distribution(
    report.dsr_results,
    report.factor_returns,
    report.random_stats,
    report.portfolio_sharpes,
    f"{out_dir}/chart02_dsr.png",
    cfg,
)
charts["attribution"] = plot_factor_attribution(
    report.mc_attribution, report.shapley, f"{out_dir}/chart03_attribution.png", cfg
)
charts["interaction"] = plot_interaction_heatmap(
    report.interactions, f"{out_dir}/chart04_interaction.png", cfg
)
charts["markowitz"] = plot_markowitz_weights(
    report.mvo_weights,
    report.factor_labels,
    f"{out_dir}/chart06_markowitz.png",
    report.mvo_summary,
    cfg,
)
charts["dashboard"] = plot_dashboard(report, f"{out_dir}/chart09_dashboard.png", cfg)

for name, path in charts.items():
    print(f"  {'✓' if path else '✗'} {name}: {path}")

# Save metrics
report.to_json("output/composite_mining/analyzer_report.json")

# Print key metrics
print("\n=== Portfolio Metrics ===")
for label, m in report.portfolio_metrics.items():
    print(
        f"  {label}: Sharpe={m['sharpe']} AnnRet={m['ann_ret_pct']:.1f}% "
        f"Vol={m['ann_vol_pct']:.1f}% MDD={m['mdd_pct']:.1f}% "
        f"WinRate={m['win_rate']:.2f} N={m['n_days']}"
    )

print(f"\nDone. Charts in {out_dir}/")
