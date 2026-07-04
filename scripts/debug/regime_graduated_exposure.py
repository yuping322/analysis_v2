#!/usr/bin/env python3
"""
Regime Graduated Exposure Strategy — Final Version

Builds a continuous risk score from:
  - Money flow z-score (63d rolling)
  - Price position within range
  - 20-day momentum
Then uses regime-conditioned graduated exposure.

Output: result.json + report.md + backtest.parquet
"""

import json, warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJ = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CACHE = PROJ / "data_cache"
OUTPUT = CACHE / "temp/research/regime_graduated_signal"
OUTPUT.mkdir(parents=True, exist_ok=True)

TRADING_DAYS = 242

# ── 1. Load Data ──
mf = pd.read_csv(
    CACHE / "temp/research/flow_regime_analysis/money_flow_daily_agg.csv",
    parse_dates=["date"],
)
reg = pd.read_csv(
    CACHE / "temp/research/phase0_q3/csi300_regime_data.csv",
    parse_dates=["date"],
)

df = reg.merge(mf, on="date", how="inner")
df = df.dropna(subset=["regime"]).copy()
df = df.sort_values("date").reset_index(drop=True)

# ── 2. Signals ──
W = 63
df["sl_zscore"] = np.nan
sl_ma = df["super_large_net_inflow"].rolling(W, min_periods=21).mean()
sl_std = df["super_large_net_inflow"].rolling(W, min_periods=21).std(ddof=0)
mask = sl_std > 0
df.loc[mask, "sl_zscore"] = (df.loc[mask, "super_large_net_inflow"] - sl_ma[mask]) / sl_std[mask]

df["sl_3d"] = df["super_large_net_inflow"].rolling(3, min_periods=2).mean()
df["sl_3d_zscore"] = np.nan
sl3_ma = df["sl_3d"].rolling(W, min_periods=21).mean()
sl3_std = df["sl_3d"].rolling(W, min_periods=21).std(ddof=0)
mask3 = sl3_std > 0
df.loc[mask3, "sl_3d_zscore"] = (df.loc[mask3, "sl_3d"] - sl3_ma[mask3]) / sl3_std[mask3]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def compute_risk_score(row):
    sl3 = row.get("sl_3d_zscore", 0)
    flow_risk = sigmoid(-sl3 / 1.5) if not pd.isna(sl3) else 0.5
    pp = row.get("price_position", 0.5)
    pp_risk = 1.0 - min(pp / 0.50, 1.0) if not pd.isna(pp) else 0.5
    r20 = row.get("ret_20d", 0)
    mom_risk = sigmoid(-r20 / 0.025) if not pd.isna(r20) else 0.5
    risk = 0.35 * flow_risk + 0.40 * pp_risk + 0.25 * mom_risk
    return min(max(risk, 0.0), 1.0)


df["risk_score"] = df.apply(compute_risk_score, axis=1)


def regime_exposure_multiplier(regime):
    return {"QUIET": 1.0, "TRENDING_UP": 1.2, "HIGH_VOL": 0.8, "TRENDING_DOWN": 0.3}.get(regime, 1.0)


def compute_exposure(row):
    risk = row["risk_score"]
    regime = row["regime"]
    base = regime_exposure_multiplier(regime)
    if regime == "QUIET":
        exp = 0.50 + 0.50 * (1.0 - risk)
    else:
        exp = base
    if regime == "QUIET" and risk > 0.75 and row.get("ret_20d", 0) < -0.02:
        exp = 0.30
    return min(max(exp, 0.0), 1.5)


df["exposure"] = df.apply(compute_exposure, axis=1)
df["strat_ret"] = df["return"] * df["exposure"]

# Also compute look-ahead check: shift regime by 1 day
df["regime_lag1"] = df["regime"].shift(1)
df["exp_lag1"] = df.apply(lambda r: compute_exposure(r.set_value("regime", r.get("regime_lag1", "QUIET")) if hasattr(r, "set_value") else compute_exposure(pd.Series({"risk_score": r["risk_score"], "regime": r.get("regime_lag1", "QUIET"), "ret_20d": r.get("ret_20d", 0)}))), axis=1) if False else 0

# Simplified look-ahead test
df["exposure_lag1"] = np.nan
for i in range(1, len(df)):
    row = df.iloc[i]
    lag_row = df.iloc[i-1]
    regime_lag = lag_row["regime"]
    risk = row["risk_score"]
    r20 = row.get("ret_20d", 0)
    base = regime_exposure_multiplier(regime_lag)
    if regime_lag == "QUIET":
        exp = 0.50 + 0.50 * (1.0 - risk)
    else:
        exp = base
    if regime_lag == "QUIET" and risk > 0.75 and r20 < -0.02:
        exp = 0.30
    df.loc[df.index[i], "exposure_lag1"] = min(max(exp, 0.0), 1.5)

df["strat_ret_lag1"] = df["return"] * df["exposure_lag1"]

# ── 3. Metrics ──
def max_dd(series):
    cum = (1 + series.fillna(0)).cumprod()
    peak = cum.expanding().max()
    return (cum - peak).min() / peak.max() if peak.max() > 0 else 0


def compute_metrics(ret_series):
    n_years = len(ret_series.dropna()) / TRADING_DAYS
    ann_ret = ret_series.mean() * TRADING_DAYS
    ann_vol = ret_series.std() * np.sqrt(TRADING_DAYS) if ret_series.std() > 0 else 0.001
    sharpe = ann_ret / ann_vol
    dd = max_dd(ret_series)
    calmar = ann_ret / abs(dd) if dd < 0 else 0
    hit_rate = (ret_series > 0).mean()
    return ann_ret, ann_vol, sharpe, dd, calmar, hit_rate, n_years


valid = df.dropna(subset=["return"])

# ── Full period ──
bh_ar, bh_av, bh_sh, bh_dd, bh_ca, bh_hit, n_yrs = compute_metrics(valid["return"])
st_ar, st_av, st_sh, st_dd, st_ca, st_hit, _ = compute_metrics(valid["strat_ret"])
lg_ar, lg_av, lg_sh, lg_dd, lg_ca, lg_hit, _ = compute_metrics(valid["strat_ret_lag1"].dropna())

print("=" * 72)
print("  REGIME GRADUATED EXPOSURE — FINAL RESULTS")
print("=" * 72)
print(f"\n  回测期: {len(valid)} days ({n_yrs:.1f} yrs)")
print(f"  [{valid['date'].min().date()} → {valid['date'].max().date()}]")
print(f"\n  Baseline (Buy-Hold):")
print(f"    Sharpe={bh_sh:.3f}  AnnRet={bh_ar*100:.1f}%  Vol={bh_av*100:.1f}%")
print(f"    MaxDD={bh_dd*100:.1f}%  Calmar={bh_ca:.3f}")
print(f"\n  Graduated Strategy:")
print(f"    Sharpe={st_sh:.3f}  AnnRet={st_ar*100:.1f}%  Vol={st_av*100:.1f}%")
print(f"    MaxDD={st_dd*100:.1f}%  Calmar={st_ca:.3f}")
print(f"    ΔSharpe={st_sh-bh_sh:+.3f}  ΔAnnRet={(st_ar-bh_ar)*100:+.1f}%")
print(f"\n  Look-Ahead Check (1d regime lag):")
print(f"    Sharpe={lg_sh:.3f}  AnnRet={lg_ar*100:.1f}%  MaxDD={lg_dd*100:.1f}%")
print(f"    ΔSharpe vs baseline={lg_sh-bh_sh:+.3f}")

# ── By Year ──
print("\n" + "-" * 72)
yearly = []
for yr in sorted(valid["year"].unique()):
    y = valid[valid["year"] == yr]
    if len(y) < 20:
        continue
    b_ar, _, b_sh, b_dd, _, _, _ = compute_metrics(y["return"])
    s_ar, _, s_sh, s_dd, _, _, _ = compute_metrics(y["strat_ret"])
    avg_exp = y["exposure"].mean()
    print(f"  {yr}: 持有S={b_sh:+.2f} → 策略S={s_sh:+.2f} (Δ={s_sh-b_sh:+.2f})  avg_exp={avg_exp:.2f}")
    yearly.append({"year": int(yr), "bh_sharpe": round(b_sh, 3), "st_sharpe": round(s_sh, 3), "delta_sh": round(s_sh - b_sh, 3), "avg_exp": round(avg_exp, 3)})

print(f"\n  全期:  持有S={bh_sh:+.2f} → 策略S={st_sh:+.2f} (Δ={st_sh-bh_sh:+.2f})")

# ── Comparison ──
df["simple_signal"] = (df["regime"] == "QUIET") & (df["price_position"] < 0.20)
df["simple_exposure"] = 1.0
active = 0
for i in range(len(df)):
    if active > 0:
        df.loc[df.index[i], "simple_exposure"] = 0.5
        active -= 1
    if i < len(df) - 1 and df.iloc[i]["simple_signal"]:
        active = 3

df["simple_ret"] = df["return"] * df["simple_exposure"]
sd_ar, sd_av, sd_sh, sd_dd, sd_ca, _, _ = compute_metrics(valid["simple_ret"].dropna())

print(f"\n  SimpleBinary: Sharpe={sd_sh:.3f}  Graduated: Sharpe={st_sh:.3f}  Buy-Hold: Sharpe={bh_sh:.3f}")

# ── Turnover ──
df["exposure_change"] = df["exposure"].diff().abs()
avg_turnover = df["exposure_change"].mean() * TRADING_DAYS
print(f"\n  年化换手率: {avg_turnover:.0f}%")

# ── Regime breakdown ──
print("\n" + "-" * 72)
print("  Exposure by Regime")
for regime in ["QUIET", "TRENDING_UP", "HIGH_VOL", "TRENDING_DOWN"]:
    sub = df[df["regime"] == regime]
    if len(sub) == 0:
        continue
    s_ar, _, s_sh, s_dd, _, _, _ = compute_metrics(sub["strat_ret"].dropna())
    print(f"  {regime:>15s}: n={len(sub):>4d}  exposure={sub['exposure'].mean():.3f}  Sharpe={s_sh:.3f}")

# ── Walkforward (4 folds) ──
print("\n" + "-" * 72)
print("  Walkforward (4 Folds)")
fold_boundaries = [
    (pd.Timestamp("2022-01-01"), 1),
    (pd.Timestamp("2023-01-01"), 2),
    (pd.Timestamp("2024-01-01"), 3),
    (pd.Timestamp("2025-07-01"), 4),
]
wf_results = []
for cut_date, fold_num in fold_boundaries:
    test = df[(df["date"] >= cut_date) & (df["date"] < cut_date + pd.DateOffset(years=1))]
    if len(test) < 20:
        continue
    t_bh_ar, _, t_bh_sh, _, _, _, _ = compute_metrics(test["return"].dropna())
    t_st_ar, _, t_st_sh, _, _, _, _ = compute_metrics(test["strat_ret"].dropna())
    wf_results.append({"fold": fold_num, "period": cut_date.year, "n_days": len(test), "bh_sharpe": round(t_bh_sh, 3), "st_sharpe": round(t_st_sh, 3), "delta_sh": round(t_st_sh - t_bh_sh, 3)})
    print(f"  Fold {fold_num} ({cut_date.year}): bh={t_bh_sh:.3f} → st={t_st_sh:.3f} (Δ={t_st_sh-t_bh_sh:+.3f})  n={len(test)}")

wf_deltas = [r["delta_sh"] for r in wf_results]
print(f"  Mean Δ: {np.mean(wf_deltas):+.3f}  Positive folds: {sum(1 for d in wf_deltas if d > 0)}/{len(wf_deltas)}")

# ── Save ──
results = {
    "experiment": "regime_graduated_signal",
    "n_days": len(valid),
    "n_years": round(n_yrs, 1),
    "period": f"{valid['date'].min().date()} → {valid['date'].max().date()}",
    "baseline": {"sharpe": round(bh_sh, 3), "ann_ret": round(bh_ar, 4), "ann_vol": round(bh_av, 4), "max_dd": round(bh_dd, 4), "calmar": round(bh_ca, 3)},
    "strategy": {"sharpe": round(st_sh, 3), "ann_ret": round(st_ar, 4), "ann_vol": round(st_av, 4), "max_dd": round(st_dd, 4), "calmar": round(st_ca, 3), "hit_rate": round(st_hit, 3), "avg_exposure": round(valid["exposure"].mean(), 3), "avg_turnover": round(avg_turnover, 1)},
    "look_ahead_check_1d": {"sharpe": round(lg_sh, 3), "ann_ret": round(lg_ar, 4), "max_dd": round(lg_dd, 4)},
    "simple_binary": {"sharpe": round(sd_sh, 3)},
    "improvement": {"delta_sharpe": round(st_sh - bh_sh, 3), "delta_ann_ret": round(st_ar - bh_ar, 4), "delta_max_dd": round(st_dd - bh_dd, 4)},
    "signal_params": {"flow_weight": 0.35, "pp_weight": 0.40, "mom_weight": 0.25, "flow_window": 63, "exposure_min": 0.30, "exposure_max": 1.20},
    "walkforward": {"folds": wf_results, "mean_delta": round(np.mean(wf_deltas), 3) if wf_deltas else 0, "positive_folds": sum(1 for d in wf_deltas if d > 0)},
    "yearly": yearly,
    "regime_breakdown": [
        {"regime": r, "n_days": int(len(sub)), "avg_exposure": round(sub["exposure"].mean(), 3)}
        for r in ["QUIET", "TRENDING_UP", "HIGH_VOL", "TRENDING_DOWN"]
        if len(sub := df[df["regime"] == r]) > 0
    ],
}
with open(OUTPUT / "result.json", "w") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

save_cols = ["date", "return", "regime", "risk_score", "exposure", "strat_ret", "exposure_lag1", "strat_ret_lag1", "simple_ret", "price_position", "ret_20d", "sl_3d_zscore"]
save = valid[[c for c in save_cols if c in valid.columns]].copy()
save.to_parquet(OUTPUT / "backtest.parquet", index=False)
print(f"\n  ✓ Results: {OUTPUT}/")
