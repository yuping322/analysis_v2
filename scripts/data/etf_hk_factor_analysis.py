#!/usr/bin/env python3
"""HK ETF Multi-Factor Cross-Sectional Analysis

Pipeline:
  1. Load 333 HK ETF OHLCV data
  2. Compute 15+ technical factor panels (date x symbol)
  3. Evaluate factor predictive power (IC + group returns + LS spread)
  4. Compute multi-factor composite score -> ETF ranking
  5. Detect trends (MACD/RSI/Efficiency Ratio/Bollinger)
  6. Generate investment signals (BUY/OVERWEIGHT/HOLD/REDUCE/AVOID)
  7. Output report, data, result.json, manifest.json

All existing components reused (zero new development):
  indicators/indicators.py       -- RSI, MACD, Bollinger, momentum, efficiency_ratio, etc.
  factors/etf_alpha_layer.py     -- R2-momentum, alpha score
  evaluation/statistics/facade.py -- FactorEval (IC, group returns, significance)
  scoring/etf/                   -- classification, tags, hard filters
  data/etf_pool.py               -- OHLCV loading

Usage:
    uv run python3 scripts/data/etf_hk_factor_analysis.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.data.etf_pool import load_etf_close_panel, load_etf_ohlcv_panel
from analysis_v2.evaluation.statistics.facade import FactorEval
from analysis_v2.factors.etf_alpha_layer import _etf_alpha_score, _etf_r2_momentum
from analysis_v2.indicators.indicators import (
    boll,
    close_location_value,
    efficiency_ratio,
    macd,
    momentum_acceleration,
    price_momentum_strength,
    rsi,
    volatility,
)
from analysis_v2.scoring.etf.categories import classify_etf

START = "2020-01-01"
EVAL_START = "2026-01-01"
END = "2026-07-17"
MIN_DATA = 60
RUN_ID = f"etf_factor_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUT = REPO / f"data_cache/temp/data/etf_hk_factor_analysis/{RUN_ID}"
t_start = time.time()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _rd(x, d=4):
    if x is None or (isinstance(x, float) and (np.isnan(x) or not np.isfinite(x))):
        return None
    return round(float(x), d)


def _ensure_no_inf(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def _make_panel(close: pd.DataFrame, fn, fn_kwargs: dict | None = None) -> pd.DataFrame:
    """Apply fn to each column of close, return date x symbol panel."""
    fn_kwargs = fn_kwargs or {}
    cols = {}
    for col in close.columns:
        try:
            cols[col] = fn(close[col].dropna(), **fn_kwargs)
        except Exception:
            cols[col] = pd.Series(dtype=float)
    result = pd.DataFrame(cols)
    result = result.reindex(close.index)
    return _ensure_no_inf(result)


def _forward_returns(close: pd.DataFrame, period: int) -> pd.DataFrame:
    fr = close.pct_change(period).shift(-period)
    return _ensure_no_inf(fr)


# ---------------------------------------------------------------------------
# 1 - Data Loading
# ---------------------------------------------------------------------------

print("=" * 64)
print(" 2026 HK ETF Multi-Factor Analysis")
print("=" * 64)
print(f"  Run ID: {RUN_ID}")

print("\n[1/6] Loading data...")
t0 = time.time()

# 1a - ETF list
snapshot = max(
    (MARKET_DATA_DIR / "meta/etf_list").glob("fetch_date=*/"),
    key=lambda p: p.name,
)
meta = pd.read_parquet(snapshot / "data.parquet")
hk = meta[meta["is_hk_etf"] == True].copy()
code_info = hk.set_index("etf_code").to_dict("index")
codes = list(hk["etf_code"])
print(f"  HK ETFs in registry: {len(codes)}")

# 1b - OHLCV
close = load_etf_close_panel(symbols=codes, start=START, end=END)
ohlcv = load_etf_ohlcv_panel(symbols=codes, start=START, end=END)
if close.empty:
    print("  ERROR: No price data loaded. Try: analysis-v2 data sync daily")
    sys.exit(1)

# Keep only ETFs with sufficient history
valid = close.columns[close.notna().sum() >= MIN_DATA]
close = close[valid]
print(f"  ETFs with >= {MIN_DATA} days: {close.shape[1]}")
print(f"  Date range: {close.index[0].date()} ~ {close.index[-1].date()}")
print(f"  Trading days: {close.shape[0]}")
print(f"  Time: {time.time() - t0:.1f}s")

# 1c - evaluation period slice
ret_5d = _forward_returns(close, 5)
ret_20d = _forward_returns(close, 20)


# ---------------------------------------------------------------------------
# 2 - Factor Computation
# ---------------------------------------------------------------------------

print("\n[2/6] Computing factors...")
t0 = time.time()

FACTOR_DEFS: dict[str, tuple] = {
    # name: (fn, kwargs, category, description)
    # --- Momentum ---
    "mom_5d": (
        lambda s: price_momentum_strength(s, 5),
        {},
        "momentum",
        "5-day price momentum",
    ),
    "mom_20d": (
        lambda s: price_momentum_strength(s, 20),
        {},
        "momentum",
        "20-day price momentum",
    ),
    "mom_60d": (
        lambda s: price_momentum_strength(s, 60),
        {},
        "momentum",
        "60-day price momentum",
    ),
    "mom_accel": (
        lambda s: momentum_acceleration(s),
        {},
        "momentum",
        "momentum acceleration (mom5 - mom20)",
    ),
    "r2_momentum": (
        lambda s: _etf_r2_momentum(s, window=20),
        {},
        "momentum",
        "ETF R2 momentum (log-linear growth x R2)",
    ),
    # --- Trend ---
    "alpha_score": (
        lambda s: _etf_alpha_score(s, window=20),
        {},
        "trend",
        "ETF alpha score (R2-mom x 0.7 + rank(-vol) x 0.3)",
    ),
    "efficiency_ratio": (
        lambda s: efficiency_ratio(s, 20),
        {},
        "trend",
        "efficiency ratio (20d, 1=trend 0=choppy)",
    ),
    "mom_strength": (
        lambda s: price_momentum_strength(s, 20),
        {},
        "trend",
        "price momentum strength",
    ),
    # --- Mean Reversion ---
    "rsi_14": (
        lambda s: rsi(s, 14),
        {},
        "mean_reversion",
        "RSI(14)",
    ),
    "bollinger_pctb": (
        lambda s: (s - boll(s, 20)[1]) / (boll(s, 20)[2] - boll(s, 20)[1] + 1e-10),
        {},
        "mean_reversion",
        "Bollinger %B (close: lower=0 mid=0.5 upper=1)",
    ),
    "close_location": (
        lambda s: close_location_value(
            ohlcv.get("high", close).get(s.name, s),
            ohlcv.get("low", close).get(s.name, s),
            s,
        ),
        {},
        "mean_reversion",
        "candle position (0=low 1=high)",
    ),
    # --- Volatility ---
    "vol_20d": (
        lambda s: volatility(s, 20) / 100,
        {},
        "volatility",
        "20d annualized volatility",
    ),
    "vol_60d": (
        lambda s: volatility(s, 60) / 100,
        {},
        "volatility",
        "60d annualized volatility",
    ),
}

# Compute all factor panels via _make_panel
factor_panels: dict[str, pd.DataFrame] = {}
for fname, (fn, kwargs, cat, desc) in FACTOR_DEFS.items():
    try:
        panel = _make_panel(close, fn, kwargs)
        if panel is not None and not panel.empty and panel.notna().sum().sum() > 0:
            factor_panels[fname] = panel
            print(
                f"  + {fname:20s}  {panel.shape[1]:4d} ETFs, {panel.notna().sum().sum():8d} obs"
            )
        else:
            print(f"  - {fname:20s}  empty (skipped)")
    except Exception as e:
        print(f"  ! {fname:20s}  error: {e}")

# Volume factors: compute separately as panels (not via _make_panel)
volume_panel = ohlcv.get("volume", pd.DataFrame())
amount_panel = ohlcv.get("amount", pd.DataFrame())

if not volume_panel.empty and volume_panel.shape[1] > 0:
    vol_ratio = volume_panel / volume_panel.rolling(20).mean().replace(0, np.nan)
    fp_vol = _ensure_no_inf(vol_ratio.reindex(close.index))
    if fp_vol.notna().sum().sum() > 0:
        factor_panels["volume_ratio_20"] = fp_vol
        # Add to FACTOR_DEFS for reporting
        FACTOR_DEFS["volume_ratio_20"] = (
            None,
            {},
            "volume",
            "volume ratio (today/20d avg)",
        )
        print(
            f"  + volume_ratio_20    {fp_vol.shape[1]:4d} ETFs, {fp_vol.notna().sum().sum():8d} obs"
        )

if not amount_panel.empty and amount_panel.shape[1] > 0:
    amt_ratio = amount_panel / amount_panel.rolling(20).mean().replace(0, np.nan)
    fp_amt = _ensure_no_inf(amt_ratio.reindex(close.index))
    if fp_amt.notna().sum().sum() > 0:
        factor_panels["amt_ratio_20"] = fp_amt
        FACTOR_DEFS["amt_ratio_20"] = (
            None,
            {},
            "volume",
            "amount ratio (today/20d avg)",
        )
        print(
            f"  + amt_ratio_20       {fp_amt.shape[1]:4d} ETFs, {fp_amt.notna().sum().sum():8d} obs"
        )

print(f"  Time: {time.time() - t0:.1f}s")
print(f"  Total factors: {len(factor_panels)}")


# ---------------------------------------------------------------------------
# 3 - Factor Evaluation (IC + group returns)
# ---------------------------------------------------------------------------

print("\n[3/6] Evaluating factors...")
t0 = time.time()

eval_ = FactorEval()
factor_results = []

for fname, panel in factor_panels.items():
    _, _, cat, desc = FACTOR_DEFS.get(fname, (None, {}, "", ""))

    # slice to eval period
    panel_eval = panel.loc[panel.index >= EVAL_START].dropna(how="all", axis=1)
    ret5_eval = ret_5d.loc[ret_5d.index >= EVAL_START]
    ret20_eval = ret_20d.loc[ret_20d.index >= EVAL_START]

    # align
    common_5 = panel_eval.index.intersection(ret5_eval.index)
    panel_5 = panel_eval.loc[common_5].dropna(how="all", axis=1)
    ret5 = ret5_eval.loc[common_5]
    common_20 = panel_eval.index.intersection(ret20_eval.index)
    panel_20 = panel_eval.loc[common_20].dropna(how="all", axis=1)
    ret20 = ret20_eval.loc[common_20]

    # only evaluate if enough data
    if panel_5.shape[1] < 30 or len(panel_5) < 5:
        factor_results.append(
            {
                "name": fname,
                "category": cat,
                "description": desc,
                "ic_5d_mean": None,
                "ic_5d_ir": None,
                "ic_5d_p": None,
                "ic_5d_n": 0,
                "ic_20d_mean": None,
                "ic_20d_ir": None,
                "ic_20d_p": None,
                "grp_spread": None,
            }
        )
        continue

    try:
        ic_5d = eval_.ic(panel_5, ret5, method="rank", min_stocks=30)
        ic_20d = eval_.ic(panel_20, ret20, method="rank", min_stocks=30)
    except Exception:
        ic_5d = pd.Series(dtype=float)
        ic_20d = pd.Series(dtype=float)

    sum5 = eval_.ic_summary(ic_5d)
    sum20 = eval_.ic_summary(ic_20d)

    spread = None
    try:
        grp = eval_.group_returns(panel_5, ret5, n_groups=5)
        cols = grp.columns
        top = grp[cols[-1]].mean()
        bot = grp[cols[0]].mean()
        spread = float(top - bot)
    except Exception:
        pass

    factor_results.append(
        {
            "name": fname,
            "category": cat,
            "description": desc,
            "ic_5d_mean": sum5.get("mean_ic"),
            "ic_5d_ir": sum5.get("ir"),
            "ic_5d_p": sum5.get("p_value"),
            "ic_5d_pos_pct": sum5.get("pos_pct"),
            "ic_5d_n": sum5.get("n_days", 0),
            "ic_20d_mean": sum20.get("mean_ic"),
            "ic_20d_ir": sum20.get("ir"),
            "ic_20d_p": sum20.get("p_value"),
            "grp_spread": spread,
            "grp_spread_ann": spread * 252 if spread is not None else None,
        }
    )

print(f"  Time: {time.time() - t0:.1f}s")

fr_df = pd.DataFrame(factor_results)
valid_factors = fr_df.dropna(subset=["ic_5d_mean"]).copy()

# Print effectiveness summary
print("\n  Factor Effectiveness (ranked by |IC(5d)|):")
valid_factors["_sort_key"] = valid_factors["ic_5d_mean"].abs()
for _, r in valid_factors.sort_values("_sort_key", ascending=False).iterrows():
    sig = " *" if (r.get("ic_5d_p") is not None and r["ic_5d_p"] < 0.1) else ""
    ic5 = _rd(r["ic_5d_mean"], 4) or "N/A"
    ir5 = _rd(r["ic_5d_ir"], 3) or "N/A"
    sp = _rd(r.get("grp_spread"), 4) or "N/A"
    print(
        f"    {r['name']:20s}  IC={ic5:>8s}  IR={ir5:>6s}  "
        f"p={r.get('ic_5d_p', 1) or 1:.3f}  spread={sp:>8s}{sig}"
    )


# ---------------------------------------------------------------------------
# 4 - Composite Scoring
# ---------------------------------------------------------------------------

print("\n[4/6] Composite scoring...")
t0 = time.time()

# Select factors with |IC| > 0.02 (5d or 20d)
effective = valid_factors[
    (valid_factors["ic_5d_mean"].notna() & (valid_factors["ic_5d_mean"].abs() > 0.02))
    | (
        valid_factors["ic_20d_mean"].notna()
        & (valid_factors["ic_20d_mean"].abs() > 0.02)
    )
].copy()

# Dedup by category: keep highest |IC| per category
effective = effective.sort_values("_sort_key", ascending=False)
selected = []
seen_cats = set()
for _, r in effective.iterrows():
    if r["category"] in seen_cats:
        continue
    selected.append(r["name"])
    seen_cats.add(r["category"])

if not selected:
    # fallback: top 3 by |IC|
    selected = valid_factors.nlargest(3, "_sort_key")["name"].tolist()

print(f"  Selected factors: {selected} (categories: {seen_cats})")

# Weights = |IC(5d)| normalized
weights = {}
sel_df = valid_factors[valid_factors["name"].isin(selected)]
total_ic = sel_df["ic_5d_mean"].abs().sum()
if total_ic > 0:
    for _, r in sel_df.iterrows():
        weights[r["name"]] = abs(r["ic_5d_mean"]) / total_ic
else:
    for f in selected:
        weights[f] = 1.0 / len(selected)
for f, w in weights.items():
    print(f"    {f}: weight={w:.1%}")

# Latest 10-day avg for stable snapshot
snap_start = close.index[-min(20, len(close))]
latest_date = close.index[-1]

snap_data = {}
for fname in selected:
    panel = factor_panels[fname]
    snap = panel.loc[snap_start:latest_date].mean()
    snap_data[fname] = snap

snap_df = pd.DataFrame(snap_data)

# Cross-sectional z-score
z_scores = (snap_df - snap_df.mean()) / snap_df.std().replace(0, np.nan)

# Direction: mean_reversion factors reversed
direction = {}
for fname in selected:
    cat = FACTOR_DEFS.get(fname, (None, {}, "", ""))[2]
    direction[fname] = -1 if cat == "mean_reversion" else 1

composite = pd.Series(0.0, index=z_scores.index)
for fname in selected:
    d = direction.get(fname, 1)
    composite += weights.get(fname, 0) * d * z_scores[fname].fillna(0)

composite = composite.dropna().sort_values(ascending=False)
print(f"  Scored {len(composite)} ETFs")
print(f"  Time: {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# 5 - Trend & Signal Detection
# ---------------------------------------------------------------------------

print("\n[5/6] Detecting trends & signals...")
t0 = time.time()


def _macd_signal(c: pd.Series) -> str:
    try:
        d, s, _ = macd(c)
        d, s = d.dropna(), s.dropna()
        if len(d) < 2 or len(s) < 2:
            return "N/A"
        return (
            "BULL_CROSS"
            if (d.iloc[-2] <= s.iloc[-2] and d.iloc[-1] > s.iloc[-1])
            else "BEAR_CROSS"
            if (d.iloc[-2] >= s.iloc[-2] and d.iloc[-1] < s.iloc[-1])
            else "BULLISH"
            if d.iloc[-1] > s.iloc[-1]
            else "BEARISH"
        )
    except Exception:
        return "N/A"


signal_data = {}
for code in composite.index:
    c = close[code].dropna()
    if len(c) < 30:
        continue

    macd_sig = _macd_signal(c)

    rsi_vals = rsi(c, 14).dropna()
    rsi_val = rsi_vals.iloc[-1] if len(rsi_vals) > 0 else float("nan")
    rsi_reg = (
        "OVERBOUGHT"
        if (not np.isnan(rsi_val) and rsi_val > 70)
        else ("OVERSOLD" if (not np.isnan(rsi_val) and rsi_val < 30) else "NORMAL")
    )

    eff_vals = efficiency_ratio(c, 20).dropna()
    eff_val = eff_vals.iloc[-1] if len(eff_vals) > 0 else float("nan")
    eff_reg = (
        "STRONG_TREND"
        if (not np.isnan(eff_val) and eff_val > 0.5)
        else "WEAK_TREND"
        if (not np.isnan(eff_val) and eff_val > 0.3)
        else "CHOPPY"
    )

    try:
        up, mid, low = boll(c, 20)
        last_c = c.iloc[-1]
        boll_pct = (last_c - low.iloc[-1]) / (up.iloc[-1] - low.iloc[-1] + 1e-10)
        boll_reg = (
            "ABOVE_UPPER"
            if last_c > up.iloc[-1]
            else ("BELOW_LOWER" if last_c < low.iloc[-1] else "INSIDE")
        )
    except Exception:
        boll_pct, boll_reg = float("nan"), "N/A"

    ret_1m = (c.iloc[-1] / c.iloc[-min(21, len(c))] - 1) if len(c) >= 21 else 0.0
    ret_3m = (c.iloc[-1] / c.iloc[-min(63, len(c))] - 1) if len(c) >= 63 else 0.0

    bull = sum(
        [
            macd_sig in ("BULL_CROSS", "BULLISH"),
            not np.isnan(rsi_val) and rsi_val > 50,
            eff_reg == "STRONG_TREND",
            boll_reg == "ABOVE_UPPER",
            ret_1m > 0.05,
        ]
    )
    bear = sum(
        [
            macd_sig in ("BEAR_CROSS", "BEARISH"),
            not np.isnan(rsi_val) and rsi_val < 50,
            eff_reg == "CHOPPY",
            boll_reg == "BELOW_LOWER",
            ret_1m < -0.05,
        ]
    )
    trend_dir = (
        "UP"
        if bull >= 3
        else "DOWN"
        if bear >= 3
        else "WEAK_UP"
        if bull >= bear
        else "WEAK_DOWN"
        if bear > bull
        else "NEUTRAL"
    )

    category = classify_etf(code_info.get(code, {}).get("name", code))

    signal_data[code] = {
        "code": code,
        "name": code_info.get(code, {}).get("name", code),
        "category": category,
        "composite_score": float(composite.get(code, float("nan"))),
        "composite_rank": int(composite.index.get_loc(code) + 1)
        if code in composite.index
        else -1,
        "macd_signal": macd_sig,
        "rsi": _rd(rsi_val, 1),
        "rsi_regime": rsi_reg,
        "efficiency_ratio": _rd(eff_val, 3),
        "trend_regime": eff_reg,
        "bollinger_pct": _rd(boll_pct, 3),
        "ret_1m_pct": _rd(ret_1m * 100, 1),
        "ret_3m_pct": _rd(ret_3m * 100, 1),
        "trend_direction": trend_dir,
    }

print(f"  Signaled {len(signal_data)} ETFs")
print(f"  Time: {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# 6 - Final Ranking
# ---------------------------------------------------------------------------

print("\n[6/6] Scoring & ranking...")
t0 = time.time()

signal_df = pd.DataFrame(signal_data.values())
if signal_df.empty:
    print("  ERROR: No signal data")
    sys.exit(1)

# Trend score
score_map = {"UP": 2, "WEAK_UP": 1, "NEUTRAL": 0, "WEAK_DOWN": -1, "DOWN": -2}
signal_df["trend_score"] = signal_df["trend_direction"].map(score_map)

# Final score: 50% composite + 30% trend + 20% MACD
score_range = signal_df["trend_score"].max() - signal_df["trend_score"].min() + 1e-10
macd_map = {
    "BULL_CROSS": 1.0,
    "BULLISH": 0.5,
    "N/A": 0.0,
    "BEARISH": -0.3,
    "BEAR_CROSS": -0.5,
}
signal_df["final_score"] = (
    signal_df["composite_score"].rank(pct=True) * 0.5
    + (signal_df["trend_score"] - signal_df["trend_score"].min()) / score_range * 0.3
    + signal_df["macd_signal"].map(macd_map).fillna(0) * 0.2
)
signal_df = signal_df.sort_values("final_score", ascending=False)


def _rating(sc, trend):
    if trend == "UP" and sc > 0.6:
        return "BUY"
    if trend in ("UP", "WEAK_UP") and sc > 0.3:
        return "OVERWEIGHT"
    if trend in ("DOWN", "WEAK_DOWN") or sc < -0.3:
        return "AVOID"
    return "HOLD" if sc > 0 else "REDUCE"


signal_df["rating"] = signal_df.apply(
    lambda r: _rating(r["final_score"], r["trend_direction"]), axis=1
)

print(f"  Done. {len(signal_df)} ETFs ranked.")
rating_counts = signal_df["rating"].value_counts().to_dict()
for r, c in sorted(
    rating_counts.items(),
    key=lambda x: {"BUY": 0, "OVERWEIGHT": 1, "HOLD": 2, "REDUCE": 3, "AVOID": 4}.get(
        x[0], 5
    ),
):
    print(f"    {r}: {c}")
print(f"  Time: {time.time() - t0:.1f}s")


# ---------------------------------------------------------------------------
# 7 - Output
# ---------------------------------------------------------------------------

OUT.mkdir(parents=True, exist_ok=True)
t_elapsed = time.time() - t_start

# 7a - result.json
result = {
    "run_id": RUN_ID,
    "n_etfs_loaded": close.shape[1],
    "n_etfs_scored": len(composite),
    "n_etfs_signaled": len(signal_data),
    "n_factors": len(factor_panels),
    "date_range": {"start": START, "eval_start": EVAL_START, "end": END},
    "selected_factors": selected,
    "factor_weights": {f: _rd(w) for f, w in weights.items()},
    "factor_effectiveness": factor_results,
    "top10": signal_df.head(10)[
        ["code", "name", "category", "final_score", "rating", "trend_direction"]
    ].to_dict("records"),
    "bottom10": signal_df.tail(10)[
        ["code", "name", "category", "final_score", "rating", "trend_direction"]
    ].to_dict("records"),
    "rating_counts": rating_counts,
}
(OUT / "result.json").write_text(
    json.dumps(result, ensure_ascii=False, default=str, indent=2), encoding="utf-8"
)

# 7b - raw data
signal_df.to_csv(OUT / "etf_signals.csv", index=False)
signal_df.to_parquet(OUT / "etf_signals.parquet", index=False)
fr_df.to_csv(OUT / "factor_effectiveness.csv", index=False)

# 7c - manifest
(OUT / "manifest.json").write_text(
    json.dumps(
        {
            "run_id": RUN_ID,
            "cmd": "uv run python3 scripts/data/etf_hk_factor_analysis.py",
            "exit_code": 0,
            "elapsed_seconds": round(t_elapsed, 1),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
        ensure_ascii=False,
        indent=2,
    ),
    encoding="utf-8",
)

# 7d - report
print("\nGenerating report...")
lines = []
W = lines.append
H = lambda t: W(f"\n## {t}")
T = lambda t: W(f"\n### {t}")

W("# HK ETF Multi-Factor Cross-Sectional Analysis Report")
W("")
W(f"- Coverage: {close.shape[1]} HK ETFs (filtered >= {MIN_DATA} trading days)")
W(f"- Factor eval period: {EVAL_START} ~ {END}")
W(f"- Factor snapshot: {snap_start.date()} ~ {latest_date.date()}")
W(f"- Runtime: {t_elapsed:.1f}s")

H("1. Factor Effectiveness")

valid_sorted = valid_factors.sort_values("_sort_key", ascending=False)
W("| Factor | Category | IC(5d) | IR(5d) | IC(20d) | Spread(5d) | Sig |")
W("|--------|----------|--------|--------|---------|------------|-----|")
for _, r in valid_sorted.iterrows():
    p = r.get("ic_5d_p")
    sig = ""
    if p is not None and not (isinstance(p, float) and np.isnan(p)):
        sig = "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.1 else ""
    ic5 = str(_rd(r["ic_5d_mean"], 4) if pd.notna(r.get("ic_5d_mean")) else "N/A")
    ir5 = str(_rd(r["ic_5d_ir"], 3) if pd.notna(r.get("ic_5d_ir")) else "N/A")
    ic20 = str(_rd(r["ic_20d_mean"], 4) if pd.notna(r.get("ic_20d_mean")) else "N/A")
    sp = str(_rd(r.get("grp_spread"), 4) if pd.notna(r.get("grp_spread")) else "N/A")
    W(
        f"| {r['name']:20s} | {r['category']:15s} | {ic5:>8s} | {ir5:>6s} | {ic20:>8s} | {sp:>10s} | {sig:>3s} |"
    )

W("")
W("_Significance: *** p<0.01, ** p<0.05, * p<0.1_")
W("_Spread = quintile 5 - quintile 1 (5d forward return)_")
W("")
W("**Selected factors (1 per category, highest |IC|):**")
for f in selected:
    w = weights.get(f, 0)
    d = "positive" if direction.get(f, 1) > 0 else "negative (reversed)"
    W(f"- **{f}**: weight={w:.1%}, direction={d}")

H("2. Category Summary")

summ = (
    signal_df.groupby("category")
    .agg(
        n=("code", "count"),
        avg_score=("final_score", "mean"),
        avg_trend=("trend_score", "mean"),
        n_buy=("rating", lambda x: (x == "BUY").sum()),
        n_avoid=("rating", lambda x: (x == "AVOID").sum()),
        avg_1m=("ret_1m_pct", lambda x: x.mean()),
    )
    .sort_values("avg_score", ascending=False)
)

W("| Category | Count | Avg Score | Trend | Buy | Avoid | 1m Ret% |")
W("|----------|-------|-----------|-------|-----|-------|---------|")
for _, r in summ.iterrows():
    W(
        f"| {r.name!s:15s} | {int(r['n']):4d} | {r['avg_score']:.3f} | {r['avg_trend']:+.2f} | "
        f"{int(r['n_buy']):3d} | {int(r['n_avoid']):3d} | {r['avg_1m']:+.1f} |"
    )

H("3. Top 20 Ranking")

W("| # | Code | Name | Category | Score | Rating | Trend | MACD | RSI | 1m% | 3m% |")
W("|---|------|------|----------|-------|--------|-------|------|-----|-----|-----|")
marks = {"BUY": "G", "OVERWEIGHT": "B", "HOLD": "-", "REDUCE": "Y", "AVOID": "R"}
for i, (_, r) in enumerate(signal_df.head(20).iterrows()):
    mk = marks.get(r["rating"], " ")
    n = str(r.get("name", ""))[:24]
    cat = str(r.get("category", ""))[:10]
    rs = str(r.get("rsi", "N/A"))
    r1 = str(r.get("ret_1m_pct", "N/A"))
    r3 = str(r.get("ret_3m_pct", "N/A"))
    W(
        f"| {i + 1:3d} | {r['code']:10s} | {n:24s} | {cat:10s} | {r['final_score']:.3f} | "
        f"{mk}{r['rating']:>9s} | {r['trend_direction']:>8s} | {r['macd_signal']:>10s} | "
        f"{rs:>5s} | {r1:>6s} | {r3:>6s} |"
    )

H("4. Bottom 10")

W("| # | Code | Name | Score | Rating | Trend | MACD | RSI | 1m% |")
W("|---|------|------|-------|--------|-------|------|-----|-----|")
bottom = signal_df.tail(10).sort_values("final_score")
offset = len(signal_df) - len(bottom)
for i, (_, r) in enumerate(bottom.iterrows()):
    mk = marks.get(r["rating"], " ")
    n = str(r.get("name", ""))[:24]
    rs = str(r.get("rsi", "N/A"))
    r1 = str(r.get("ret_1m_pct", "N/A"))
    W(
        f"| {offset + i + 1:3d} | {r['code']:10s} | {n:24s} | {r['final_score']:.3f} | "
        f"{mk}{r['rating']:>9s} | {r['trend_direction']:>8s} | {r['macd_signal']:>10s} | "
        f"{rs:>5s} | {r1:>6s} |"
    )

H("5. Trend & Signal Distribution")

for label, col in [
    ("Trend Direction", "trend_direction"),
    ("MACD Signal", "macd_signal"),
]:
    dist = signal_df[col].value_counts()
    W("")
    W(f"**{label}:**")
    W("| Signal | Count | % |")
    W("|--------|-------|---|")
    for s, c in dist.items():
        W(f"| {s:>12s} | {c:4d} | {c / len(signal_df) * 100:.1f}% |")

H("6. Rating Distribution")

rating_order = ["BUY", "OVERWEIGHT", "HOLD", "REDUCE", "AVOID"]
rating_desc = {
    "BUY": "Strong uptrend + high score, overweight recommended",
    "OVERWEIGHT": "Positive trend + medium score, consider adding",
    "HOLD": "Neutral score, hold or wait",
    "REDUCE": "Weak score, consider reducing position",
    "AVOID": "Downtrend + weak score, avoid",
}
W("| Rating | Count | % | Advice |")
W("|--------|-------|---|--------|")
for rd in rating_order:
    c = rating_counts.get(rd, 0)
    desc = rating_desc.get(rd, "")
    W(f"| {rd:>10s} | {c:4d} | {c / len(signal_df) * 100:.1f}% | {desc} |")

H("7. Notable Signals")

# MACD golden cross
bull_cross = signal_df[signal_df["macd_signal"] == "BULL_CROSS"].head(8)
if len(bull_cross) > 0:
    T("MACD Bullish Crossovers")
    for _, r in bull_cross.iterrows():
        W(
            f"- {r['name']} ({r['code']}) - RSI={r['rsi']}, 1m={r['ret_1m_pct']}%, "
            f"Rating={r['rating']}, Trend={r['trend_direction']}"
        )

# Oversold bounce opportunities
oversold = signal_df[
    (signal_df["rsi_regime"] == "OVERSOLD")
    & (signal_df["rating"].isin(["BUY", "OVERWEIGHT", "HOLD"]))
].head(8)
if len(oversold) > 0:
    T("RSI Oversold Bounce Candidates")
    for _, r in oversold.iterrows():
        W(
            f"- {r['name']} ({r['code']}) - RSI={r['rsi']}, 1m={r['ret_1m_pct']}%, "
            f"Trend={r['trend_direction']}, Rating={r['rating']}"
        )

# Strong trend
strong_trend = signal_df[
    (signal_df["trend_regime"] == "STRONG_TREND")
    & (signal_df["rating"].isin(["BUY", "OVERWEIGHT"]))
].head(8)
if len(strong_trend) > 0:
    T("Strong Trend (ER > 0.5)")
    for _, r in strong_trend.iterrows():
        W(
            f"- {r['name']} ({r['code']}) - ER={r['efficiency_ratio']}, 1m={r['ret_1m_pct']}%, "
            f"Trend={r['trend_direction']}, Rating={r['rating']}"
        )

# Overbought warning
overbought = signal_df[signal_df["rsi_regime"] == "OVERBOUGHT"].head(8)
if len(overbought) > 0:
    T("RSI Overbought Warning")
    for _, r in overbought.iterrows():
        W(
            f"- {r['name']} ({r['code']}) - RSI={r['rsi']}, 1m={r['ret_1m_pct']}%, "
            f"MACD={r['macd_signal']}, Rating={r['rating']}"
        )

H("8. Methodology")

W("### Factor Universe")
W("| Category | Factor | Description |")
W("|----------|--------|-------------|")
for fname, (_, _, cat, desc) in FACTOR_DEFS.items():
    W(f"| {cat:15s} | {fname:20s} | {desc} |")

W("")
W("### Scoring Method")
W("1. **Factor panels**: compute 15+ technical indicators on each ETF time series")
W("2. **IC evaluation**: cross-sectional rank IC (Spearman) vs 5d/20d forward returns")
W("3. **Factor selection**: 1 factor per category, keep highest |IC|")
W("4. **Weights**: |IC(5d)| normalized across selected factors")
W("5. **Composite score**: cross-sectional z-score weighted combination")
W("6. **Trend direction**: MACD + RSI + Efficiency Ratio + Bollinger + recent returns")
W("7. **Final score**: 50% composite + 30% trend + 20% MACD signal")
W("8. **Rating**: BUY/OVERWEIGHT/HOLD/REDUCE/AVOID")
W("")
W("---")
W(f"*Generated: {datetime.now(timezone.utc).isoformat()} | Runtime: {t_elapsed:.1f}s*")

report = "\n".join(lines)
(OUT / "report.md").write_text(report, encoding="utf-8")

print(f"\n{'=' * 64}")
print(f"  Output: {OUT}")
print("  Report: report.md")
print("  Data:   etf_signals.csv, etf_signals.parquet")
print("  Factors: factor_effectiveness.csv")
print(f"  Total: {t_elapsed:.1f}s")
print(f"{'=' * 64}")
