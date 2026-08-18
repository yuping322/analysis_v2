"""Production factor: cross-period validation + weight optimization + IS/OOS + stock selection"""

import json
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data_cache/ml_data/factors_all")
OUT = Path("output/production_factor")
OUT.mkdir(parents=True, exist_ok=True)
META = ["instrument", "trade_date", "close"]
TARGETS = [
    "VSTD10",
    "VROC12",
    "DAVOL5",
    "residual_volatility",
    "TVSTD6",
    "VROC6",
    "ARBR",
    "AR",
    "Skewness60",
    "Skewness20",
    "Kurtosis20",
    "CCI88",
    "Price1Y",
    "ROC120",
    "BR",
    "fixed_asset_ratio",
    "capital_reserve_fund_per_share",
    "LVGI",
    "total_asset_growth_rate",
    "EMAC12",
    "beta",
    "raw_beta",
    "Size",
    "momentum",
    "relative_strength",
    "Variance20",
    "Variance60",
    "sharpe_ratio_20",
    "sharpe_ratio_120",
    "bull_power",
    "CR20",
    "VR",
    "Price3M",
    "BIAS60",
    "net_asset_per_share",
    "operating_revenue_per_share",
    "ROAEBITTTM",
    "roe_ttm",
    "gross_income_ratio",
    "profit_margin_ttm",
]
keep = set(META + TARGETS)

t_start = time.time()

# ── 1. Load data ──
avail_per_year = {}
for y in ["2025", "2026"]:
    first = sorted((DATA / y).glob("factors_*.csv"))[0]
    avail_per_year[y] = keep & set(pd.read_csv(first, nrows=1).columns)
dfs = []
for y in ["2025", "2026"]:
    cols = avail_per_year[y]
    for f in sorted((DATA / y).glob("factors_*.csv")):
        dfs.append(pd.read_csv(f, usecols=cols))
full = pd.concat(dfs, ignore_index=True)
full["trade_date"] = pd.to_datetime(full["trade_date"])
full = full.sort_values(["instrument", "trade_date"]).reset_index(drop=True)
available = [c for c in TARGETS if c in full.columns]
print(
    f"[{time.time() - t_start:.0f}s] Loaded {len(full)} rows, {full['trade_date'].nunique()} days, {len(available)} factors"
)

# ── 2. Panels ──
cp = full.pivot_table(index="trade_date", columns="instrument", values="close")
panels = {}
for col in available:
    panels[col] = full.pivot_table(index="trade_date", columns="instrument", values=col)
print(f"[{time.time() - t_start:.0f}s] Panels: cp={cp.shape}")

# ── 3. Pre-rank ──
r = cp.shift(-1) / cp - 1
r = r.iloc[:-1]
r_ranked = r.rank(axis=1)
ranked = {col: panels[col].rank(axis=1) for col in available}
print(f"[{time.time() - t_start:.0f}s] Pre-ranked")


# ── 4. Fast IC ──
def ic_stats(comp_ranked, r_ranked):
    idx = comp_ranked.index.intersection(r_ranked.index)
    cols = comp_ranked.columns.intersection(r_ranked.columns)
    f = comp_ranked.loc[idx, cols].values.astype(float)
    ret = r_ranked.loc[idx, cols].values.astype(float)
    f_c = f - np.nanmean(f, axis=1, keepdims=True)
    r_c = ret - np.nanmean(ret, axis=1, keepdims=True)
    numer = np.nansum(f_c * r_c, axis=1)
    denom = np.sqrt(np.nansum(f_c**2, axis=1) * np.nansum(r_c**2, axis=1))
    ic_arr = np.where((denom > 1e-10) & (~np.isnan(numer)), numer / denom, np.nan)
    valid = ~np.isnan(ic_arr)
    if valid.sum() < 5:
        return 0.0, 0.0
    ic_m = float(np.mean(ic_arr[valid]))
    ic_s = float(np.std(ic_arr[valid])) if valid.sum() > 1 else 1.0
    return ic_m, ic_m / ic_s if ic_s > 0 else 0.0


# ── 5. Individual scan ──
scan = {}
for col in available:
    ic_m, ic_ir = ic_stats(ranked[col], r_ranked)
    scan[col] = {"ic": ic_m, "ir": ic_ir}
    if abs(ic_m) >= 0.01:
        print(f"  {col:30s} IC={ic_m:+.4f} IR={ic_ir:.3f}")

# ── 6. Pool (cap at 15 for combo feasibility) ──
top_pool = sorted(
    [k for k, v in scan.items() if abs(v["ic"]) >= 0.01],
    key=lambda x: -abs(scan[x]["ic"]),
)[:15]
invert_set = {k for k in top_pool if scan[k]["ic"] < 0}
print(f"[{time.time() - t_start:.0f}s] Pool ({len(top_pool)}): {', '.join(top_pool)}")
print(f"  Invert: {len(invert_set)} factors")


# ── 7. Normalized panels ──
def zscore_norm(p):
    m = p.mean(axis=1)
    s = p.std(axis=1).replace(0, np.nan)
    return p.subtract(m, axis=0).div(s, axis=0).fillna(0)


zs, rk = {}, {}
for col in top_pool:
    p = panels[col].copy()
    if col in invert_set:
        p = -p
    zs[col] = zscore_norm(p)
    rk[col] = p.rank(axis=1, pct=True)
ranked_zs = {col: zs[col].rank(axis=1) for col in top_pool}
ranked_rk = {col: rk[col].rank(axis=1) for col in top_pool}

# ── 8. Combo enumeration (fast: IC only) ──
print(f"[{time.time() - t_start:.0f}s] Enumerating combos k=2..4...")
t3 = time.time()
results = []
total = sum(len(list(combinations(top_pool, k))) for k in [2, 3, 4])
done = 0
for k in [2, 3, 4]:
    for combo in combinations(top_pool, k):
        for method, rnk in [("zscore", ranked_zs), ("rank", ranked_rk)]:
            comp = sum(rnk[n] for n in combo) / k
            ic_m, ic_ir = ic_stats(comp, r_ranked)
            score = abs(ic_m) * 500 + ic_ir * 25
            results.append((score, ic_m, ic_ir, method, k, combo))
        done += 1
        if done % 1000 == 0:
            print(f"  [{time.time() - t_start:.0f}s] {done}/{total} combos")

results.sort(key=lambda x: -x[0])
print(f"[{time.time() - t_start:.0f}s] Enumeration done: {len(results)} combos")


# ── 9. Full eval for top 50 ──
def ls_sharpe(comp, cp):
    idx = comp.index.intersection(cp.index)
    cols = comp.columns.intersection(cp.columns)
    f = comp.loc[idx, cols]
    c = cp.loc[idx, cols]
    ret = c.shift(-1) / c - 1
    ret = ret.iloc[:-1]
    q = f.rank(1, pct=True)
    hi = (q >= 0.8).astype(float).replace(0, np.nan)
    lo = (q <= 0.2).astype(float).replace(0, np.nan)
    spr = ((ret * hi).sum(1) / hi.sum(1)) - ((ret * lo).sum(1) / lo.sum(1))
    spr = spr.dropna()
    return (
        float(spr.mean() / spr.std() * np.sqrt(252))
        if len(spr) >= 10 and spr.std() > 0
        else 0.0
    )


def monotonicity(comp, cp):
    idx = comp.index.intersection(cp.index)
    cols = comp.columns.intersection(cp.columns)
    f = comp.loc[idx, cols]
    c = cp.loc[idx, cols]
    ret = c.shift(-1) / c - 1
    ret = ret.iloc[:-1]
    q = f.rank(1, pct=True)
    qrets = []
    for i in range(5):
        mask = (q >= i / 5) & (q < (i + 1) / 5)
        mask = mask.astype(float).replace(0, np.nan)
        qrets.append(float(((ret * mask).sum(1) / mask.sum(1)).dropna().mean()))
    return sum(1 for i in range(4) if qrets[i + 1] > qrets[i]) / 4


def turnover(comp):
    q = comp.rank(1, pct=True)
    return float(q.diff().abs().mean().mean()) if len(q) > 1 else 1.0


print(f"[{time.time() - t_start:.0f}s] Full eval for top 50 combos...")
for idx in range(min(50, len(results))):
    s, ic_m, ic_ir, method, k, combo = results[idx]
    rnk = ranked_zs if method == "zscore" else ranked_rk
    comp = sum(rnk[n] for n in combo) / k
    sh = ls_sharpe(comp, cp)
    mono = monotonicity(comp, cp)
    turn = turnover(comp)
    score2 = abs(ic_m) * 500 + ic_ir * 25 + sh * 10 + mono * 25
    results[idx] = (score2, ic_m, ic_ir, sh, mono, turn, method, k, combo)

results.sort(key=lambda x: -x[0])
print(f"[{time.time() - t_start:.0f}s] Full eval done")

print("\n=== Top 15 Combos ===")
print(
    f"{'Score':>6s} {'IC':>8s} {'IR':>6s} {'LSShp':>7s} {'Mono':>5s} {'Turn':>6s} {'Method':>7s} k  Factors"
)
print("-" * 95)
for s, ic, ir, sh, mono, turn, method, k, combo in results[:15]:
    print(
        f"{s:6.1f} {ic:+8.4f} {ir:6.3f} {sh:7.2f} {mono:5.2f} {turn:6.3f} {method:>7s} {k:2d}  {','.join(combo)[:55]}"
    )

# ── 10. IS/OOS for top 5 ──
print(f"\n[{time.time() - t_start:.0f}s] IS/OOS validation...")
cp_is = cp[cp.index < "2026-01-01"]
cp_oos = cp[cp.index >= "2026-01-01"]

for s, ic, ir, sh, mono, turn, method, k, combo in results[:5]:
    rnk = ranked_zs if method == "zscore" else ranked_rk
    comp = sum(rnk[n] for n in combo) / k
    comp_is = comp[comp.index < "2026-01-01"]
    comp_oos = comp[comp.index >= "2026-01-01"]

    ic_is, ir_is = ic_stats(comp_is, r_ranked[r_ranked.index < "2026-01-01"])
    ic_oos, ir_oos = ic_stats(comp_oos, r_ranked[r_ranked.index >= "2026-01-01"])
    sh_is = ls_sharpe(comp_is, cp_is)
    sh_oos = ls_sharpe(comp_oos, cp_oos)
    deg = (sh_oos - sh_is) / sh_is if sh_is != 0 else 0

    print(f"\n  {','.join(combo)[:50]}")
    print(f"    IS  (2025):  IC={ic_is:+.4f}  IR={ir_is:.3f}  Sharpe={sh_is:.2f}")
    print(f"    OOS (2026):  IC={ic_oos:+.4f}  IR={ir_oos:.3f}  Sharpe={sh_oos:.2f}")
    print(f"    Sharpe degradation: {deg:+.1%}")

# ── 11. Weight optimization for best ──
best = results[0]
best_combo, best_method = best[8], best[6]
print(
    f"\n[{time.time() - t_start:.0f}s] Weight optimization: {','.join(best_combo)} ({best_method})"
)
rnk = ranked_zs if best_method == "zscore" else ranked_rk


def full_eval(comp, cp):
    ic_m, ic_ir = ic_stats(comp, r_ranked)
    sh = ls_sharpe(comp, cp)
    mono = monotonicity(comp, cp)
    turn = turnover(comp)
    return {"ic": ic_m, "ir": ic_ir, "sharpe": sh, "mono": mono, "turn": turn}


best_w = None
best_sc = 0
best_r = None
base_panels = [rnk[n] for n in best_combo]

if len(best_combo) == 2:
    for w1 in np.arange(0.2, 0.81, 0.05):
        w2 = 1 - w1
        comp = base_panels[0] * w1 + base_panels[1] * w2
        r = full_eval(comp, cp)
        sc = abs(r["ic"]) * 500 + r["ir"] * 25 + r["sharpe"] * 10 + r["mono"] * 25
        if sc > best_sc:
            best_sc, best_w, best_r = sc, (w1, w2), r
elif len(best_combo) == 3:
    for w1 in np.arange(0.2, 0.71, 0.05):
        for w2 in np.arange(0.15, 0.66, 0.05):
            w3 = 1 - w1 - w2
            if w3 < 0.1 or w3 > 0.7:
                continue
            comp = base_panels[0] * w1 + base_panels[1] * w2 + base_panels[2] * w3
            r = full_eval(comp, cp)
            sc = abs(r["ic"]) * 500 + r["ir"] * 25 + r["sharpe"] * 10 + r["mono"] * 25
            if sc > best_sc:
                best_sc, best_w, best_r = sc, (w1, w2, w3), r

weights_dict = (
    dict(zip(best_combo, best_w, strict=False))
    if best_w
    else {n: 1.0 / len(best_combo) for n in best_combo}
)
if best_r:
    print(f"  Best weights: {weights_dict}")
    print(
        f"  IC={best_r['ic']:+.4f}  IR={best_r['ir']:.3f}  Sharpe={best_r['sharpe']:.2f}  Mono={best_r['mono']:.2f}  Turn={best_r['turn']:.3f}"
    )

# ── 12. Final composite ──
final_comp = sum(rnk[n] * weights_dict[n] for n in best_combo)

# ── 13. Stock selection ──
last_date = final_comp.index[-1]
last_values = final_comp.loc[last_date].dropna().sort_values(ascending=False)
top20 = last_values.head(20)
bot20 = last_values.tail(20)

print(f"\n=== Latest: {last_date.strftime('%Y-%m-%d')} ===")
print("Top 20 (Long):")
for i, (stock, val) in enumerate(top20.items(), 1):
    print(f"  {i:2d}. {stock:12s}  factor={val:.3f}")
print("\nBottom 20 (Short):")
for i, (stock, val) in enumerate(bot20.items(), 1):
    print(f"  {i:2d}. {stock:12s}  factor={val:.3f}")

# ── 14. Save ──
invert_list = [c for c in best_combo if c in invert_set]
factor_def = {
    "name": "composite_alpha_v1",
    "factors": list(best_combo),
    "weights": {str(k): float(v) for k, v in weights_dict.items()},
    "method": best_method,
    "invert": invert_list,
    "normalization": "zscore_per_date" if best_method == "zscore" else "rank_per_date",
    "metrics": {k: float(v) for k, v in best_r.items()} if best_r else {},
    "top20_latest": {str(last_date.date()): dict(top20)},
    "bottom20_latest": {str(last_date.date()): dict(bot20)},
}
(OUT / "factor_definition.json").write_text(
    json.dumps(factor_def, indent=2, default=str)
)
final_comp.to_csv(OUT / "composite_panel.csv")
top20.to_csv(OUT / "top20_stocks.csv")
bot20.to_csv(OUT / "bottom20_stocks.csv")

cols = ["score", "ic", "ir", "sharpe", "mono", "turn", "method", "k", "combo"]
pd.DataFrame(results, columns=cols).to_csv(OUT / "combo_results.csv", index=False)

print(f"\n[{time.time() - t_start:.0f}s] Saved to {OUT}/")
for f in sorted(OUT.glob("*")):
    print(f"  {f.name}")
