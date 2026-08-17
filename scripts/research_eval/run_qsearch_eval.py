#!/usr/bin/env python3
"""analysis_v2 因子质量评估 — qsearch 桥接版 (逐因子流式处理)"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

# 仓库根从 __file__ 推导（scripts/research_eval/ → 上两级），不要写死本机路径。
ANALYSIS_V2 = Path(__file__).resolve().parents[2]
# qsearch 是独立仓库（ADR-0006：只通过因子文件契约通信），默认假设与本仓库
# 平级，可用 QSEARCH_ROOT 覆盖。
QSEARCH = Path(os.environ.get("QSEARCH_ROOT", ANALYSIS_V2.parent / "qsearch"))
sys.path.insert(0, str(ANALYSIS_V2))

warnings.filterwarnings("ignore")
os.environ["PYTHONUNBUFFERED"] = "1"

T0 = time.time()
import pandas as pd

from analysis_v2.evaluation.statistics import FactorScorer, QualityGate

FACTOR_DATA = QSEARCH / "output/research/factor_data/all_stocks_factors_5y.parquet"
FWD_RET_DIR = QSEARCH / "output/research/factor_data"
META_PATH = QSEARCH / "output/research/factor_data/factor_metadata.json"
OUTPUT_DIR = QSEARCH / "output/research/factor_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(META_PATH) as f:
    factors = json.load(f)["factors"]
factor_names = [f["name"] for f in factors]
factor_families = {f["name"]: f["family"] for f in factors}
families = sorted(set(factor_families.values()))

# Load forward returns
fwd_rets = {}
for h in [1, 5, 10, 20]:
    panel = pd.read_parquet(FWD_RET_DIR / f"fwd_ret_{h}d.parquet")
    panel.index.name = None  # QualityGate expects unnamed index
    panel.columns.name = None
    panel.index = pd.to_datetime(panel.index)
    fwd_rets[h] = panel

# QualityGate + Scorer
qg = QualityGate(
    config={
        "ic_threshold": 0.03,
        "ic_ir_threshold": 0.3,
        "spread_threshold": 0.02,
        "rolling_window": 60,
        "groups": 5,
        "min_periods": 30,
        "periods": [1, 5, 10, 20],
    }
)
scorer = FactorScorer()

results = {}
statuses = {"PASSED": 0, "WARNING": 0, "FAILED": 0}
t_load = 0.0
t_eval = 0.0

print(
    f"Factors: {len(factors)} | Stocks: {fwd_rets[5].shape[1]} | Dates: {fwd_rets[5].shape[0]}",
    flush=True,
)
print(f"Families: {', '.join(families)}", flush=True)
print(flush=True)

for i, finfo in enumerate(factors):
    name = finfo["name"]
    family = finfo["family"]
    t0 = time.time()

    # Load ONE factor column from parquet (column projection)
    df = pd.read_parquet(FACTOR_DATA, columns=["trade_date", "stock_code", name])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    t_load += time.time() - t0

    if len(df) < 1000:
        print(f"[{i + 1:2d}/{len(factors)}] — {name:<24} SKIP (<1k rows)", flush=True)
        continue

    t1 = time.time()
    panel = (
        df.dropna(subset=[name])
        .pivot_table(index="trade_date", columns="stock_code", values=name)
        .sort_index()
    )
    panel.index.name = None  # QualityGate expects unnamed index
    panel.columns.name = None  # QualityGate expects unnamed columns

    common_d = panel.index.intersection(fwd_rets[5].index)
    panel = panel.loc[common_d]
    if len(panel) < 30:
        print(
            f"[{i + 1:2d}/{len(factors)}] — {name:<24} SKIP ({len(panel)} dates)",
            flush=True,
        )
        continue

    rets = {}
    for h in [1, 5, 10, 20]:
        cd = panel.index.intersection(fwd_rets[h].index)
        cs = panel.columns.intersection(fwd_rets[h].columns)
        rets[h] = fwd_rets[h].loc[cd, cs]

    try:
        qgr = qg.validate_factor(panel, rets, name)
        sc = scorer.score(qgr, period=5, factor_name=name)
        results[name] = {
            "family": family,
            "result": qgr,
            "score": sc,
            "time": time.time() - t1,
        }
        statuses[qgr.status] += 1
        t_eval += time.time() - t1

        ic = qgr.ic_analysis
        mk = "✅" if qgr.status == "pass" else ("⚠️" if qgr.status == "warn" else "❌")
        print(
            f"[{i + 1:2d}/{len(factors)}] {mk} {name:<22} IC={ic.ic_mean:+.5f} IR={ic.ic_ir:.3f} Score={sc.total_score:.1f} Grade={sc.grade}  {family}",
            flush=True,
        )
    except Exception as e:
        import traceback

        tb = traceback.format_exc()
        print(f"[{i + 1:2d}/{len(factors)}] ❌ {name:<24} ERROR: {e!r}", flush=True)
        # Print last 8 lines of traceback (actual error location)
        lines = tb.strip().split("\n")
        for l in lines[-10:]:
            print(f"    {l.strip()}", flush=True)

TOTAL = time.time() - T0
print(f"\n{'=' * 70}", flush=True)
print(
    f"Done: {len(results)} factors | Status: {statuses} | Time: {TOTAL:.1f}s",
    flush=True,
)
print(f"Load: {t_load:.1f}s | Eval: {t_eval:.1f}s", flush=True)

# ── Build score table ──
rows = []
for name, d in results.items():
    r = d["result"]
    ic = r.ic_analysis
    gp = r.group_analysis
    st = r.stability_analysis
    cp = r.capacity_analysis
    sc = d["score"]
    rows.append(
        {
            "factor": name,
            "family": d["family"],
            "score": sc.total_score,
            "grade": sc.grade,
            "ic_mean": ic.ic_mean,
            "ic_std": ic.ic_std,
            "ic_ir": ic.ic_ir,
            "ic_pos": ic.ic_positive_ratio,
            "ic_sig": ic.ic_significance,
            "ic_half_life": ic.ic_half_life,
            "spread": gp.spread_return,
            "ann_spread": gp.annualized_spread,
            "mono": gp.monotonicity,
            "spread_t": gp.spread_t_stat,
            "max_dd": gp.max_drawdown,
            "roll_ic_mean": st.rolling_ic_mean,
            "roll_ic_std": st.rolling_ic_std,
            "turnover": st.turnover_ratio,
            "seasonal": st.seasonality_score,
            "coverage": cp.coverage_ratio,
            "n_eff": cp.avg_effective_stocks,
            "status": r.status,
        }
    )

sdf = pd.DataFrame(rows)
sdf = sdf.sort_values("ic_ir", ascending=False).reset_index(drop=True)
sdf.index += 1
sdf.index.name = "rank"
sdf.to_csv(OUTPUT_DIR / "analysis_v2_factor_scores.csv", float_format="%.6f")

print(f"\n{'=' * 70}", flush=True)
print("Top 20 by IC_IR:", flush=True)
print(
    f"{'Rank':>5} {'Factor':<22} {'IC':>9} {'IR':>7} {'Pos%':>6} {'Spread':>8} {'Score':>7} {'Grade':>5}  {'Family':<12}",
    flush=True,
)
print(f"{'─' * 80}", flush=True)
for idx, row in sdf.head(20).iterrows():
    print(
        f" {idx:>4}  {row['factor']:<22} {row['ic_mean']:>+8.5f} {row['ic_ir']:>6.3f} {row['ic_pos']:>5.1%} {row['ann_spread']:>+7.3f} {row['score']:>6.1f} {row['grade']:>5}  {row['family']:<12}",
        flush=True,
    )

# ── Family summary ──
fam = (
    sdf.groupby("family")
    .agg(
        N=("factor", "count"),
        IC=("ic_mean", "mean"),
        IR=("ic_ir", "mean"),
        Score=("score", "mean"),
        Spread=("ann_spread", "mean"),
    )
    .sort_values("IC", ascending=False)
)
print("\nFamily summary:", flush=True)
print(
    f"{'Family':<16} {'N':>3} {'Avg IC':>9} {'Avg IR':>8} {'Score':>7} {'Spread':>10}",
    flush=True,
)
print(f"{'─' * 54}", flush=True)
for idx, row in fam.iterrows():
    print(
        f" {idx:<14} {row['N']:>3} {row['IC']:>+8.5f} {row['IR']:>7.3f} {row['Score']:>6.1f} {row['Spread']:>+9.4f}",
        flush=True,
    )

# ── Grade distribution ──
gd = sdf["grade"].value_counts().sort_index()
print(f"\nGrade dist: {gd.to_dict()}", flush=True)

# ── Detailed JSON ──
detailed = {}
for name, d in results.items():
    r = d["result"]
    ic = r.ic_analysis
    gp = r.group_analysis
    st = r.stability_analysis
    cp = r.capacity_analysis
    sc = d["score"]
    detailed[name] = {
        "family": d["family"],
        "score": sc.total_score,
        "grade": sc.grade,
        "dim_scores": {k: round(v, 2) for k, v in sc.dimension_scores.items()},
        "ic_mean": round(float(ic.ic_mean), 6),
        "ic_std": round(float(ic.ic_std), 6),
        "ic_ir": round(float(ic.ic_ir), 4),
        "ic_pos": round(float(ic.ic_positive_ratio), 4),
        "ic_half_life": round(float(ic.ic_half_life), 1),
        "ic_decay": round(float(ic.ic_decay), 4),
        "ann_spread": round(float(gp.annualized_spread), 4),
        "monotonicity": round(float(gp.monotonicity), 4),
        "spread_t": round(float(gp.spread_t_stat), 2),
        "max_dd": round(float(gp.max_drawdown), 4),
        "q1": round(float(gp.q1_return), 6),
        "q5": round(float(gp.q5_return), 6),
        "roll_ic_mean": round(float(st.rolling_ic_mean), 6),
        "roll_ic_std": round(float(st.rolling_ic_std), 6),
        "turnover": round(float(st.turnover_ratio), 4),
        "seasonal": round(float(st.seasonality_score), 4),
        "coverage": round(float(cp.coverage_ratio), 4),
        "n_eff": round(float(cp.avg_effective_stocks), 1),
        "status": r.status,
    }

with open(OUTPUT_DIR / "analysis_v2_detailed_results.json", "w") as f:
    json.dump(detailed, f, indent=2)

# ── Strategy weights ──
cand = sdf[(sdf["ic_mean"] > 0) & (sdf["ic_ir"] > 0.3) & (sdf["score"] >= 50)].copy()
if len(cand) > 0:
    cand["w"] = cand["ic_mean"] * cand["ic_ir"] * cand["ic_ir"]
    cand["wp"] = (cand["w"] / cand["w"].sum() * 100).round(2)
    cand = cand.sort_values("wp", ascending=False)
    print("\nIC²-weighted strategy weights:", flush=True)
    print(f"{'Factor':<22}{'IC':>9}{'IR':>7}{'Weight%':>8}", flush=True)
    print(f"{'─' * 50}", flush=True)
    for _, rw in cand.head(15).iterrows():
        print(
            f" {rw['factor']:<22} {rw['ic_mean']:>+8.5f} {rw['ic_ir']:>6.3f} {rw['wp']:>7.2f}%",
            flush=True,
        )
    cand[["factor", "family", "wp"]].head(15).to_json(
        OUTPUT_DIR / "analysis_v2_strategy_weights.json", orient="records", indent=2
    )

# ── Report JSON ──
report = {
    "generated_at": pd.Timestamp.now().isoformat(),
    "n_factors_processed": len(results),
    "status_summary": statuses,
    "top10_ic_ir": sdf.head(10).to_dict("records"),
    "family_summary": fam.reset_index().to_dict("records"),
    "grade_distribution": gd.to_dict(),
    "total_time_seconds": round(TOTAL, 1),
}
with open(OUTPUT_DIR / "analysis_v2_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n{'=' * 70}", flush=True)
print(f"✅ Complete: {len(results)} factors in {TOTAL:.1f}s", flush=True)
print(f"Output: {OUTPUT_DIR}", flush=True)
print(f"{'=' * 70}", flush=True)
