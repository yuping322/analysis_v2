#!/usr/bin/env python3
"""Fast IC stability analysis — 24 base factors × 6 transforms = 144 candidates.
Loads 14 cached factors + computes 10 technical factors from OHLCV on-the-fly.
All in one pass. Builds ensemble. Backtests.

Usage:
    python scripts/mining/fast_ic_ensemble.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["PYTHONWARNINGS"] = "ignore"
logging.basicConfig(level=logging.WARNING)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

output_dir = Path("output/ic_ensemble")
output_dir.mkdir(parents=True, exist_ok=True)

# ── Factors ────────────────────────────────────────────────────────────
# 14 from cache (3 years available)
CACHE_FACTORS = [
    "pe_ratio", "pb_ratio", "ps_ratio", "pcf_ratio",
    "market_cap", "circulating_market_cap", "natural_log_of_market_cap", "cube_of_size",
    "ema_5", "ema_12", "ema_26",
    "macd_dif", "macd_dea", "macd_hist",
]

# 10 computed from OHLCV on-the-fly
TECH_FACTORS = [
    "ma_5", "ma_10", "ma_20",
    "rsi_14",
    "kdj_k", "kdj_d",
    "bias_5", "bias_10",
    "vol_ma_5", "amount_ma_5",
]

ALL_FACTORS = CACHE_FACTORS + TECH_FACTORS

TRANSFORMS: list[tuple[str | None, str]] = [
    (None, "raw"), ("abs", "abs"), ("log", "log"),
    ("sqrt", "sqrt"), ("rank", "rank"), ("zscore", "zscore"),
]


def load_ohlcv(start: str, end: str, symbols: set[str]) -> pd.DataFrame:
    """Load OHLCV data for given symbols and date range."""
    import duckdb
    md_base = Path("data_cache/market_data/daily/stock_daily")
    paths = []
    for d in sorted(md_base.iterdir()):
        ds = d.name.replace("date=", "")
        if start <= ds <= end:
            for pf in d.iterdir():
                if pf.suffix == ".parquet":
                    paths.append(str(pf))
    conn = duckdb.connect()
    pl = ", ".join(f"'{p}'" for p in paths)
    df = conn.execute(
        f"SELECT symbol, date, open, high, low, close, volume, amount, turnover_rate "
        f"FROM read_parquet([{pl}], union_by_name=true) WHERE close IS NOT NULL "
        f"ORDER BY symbol, date"
    ).fetchdf()
    conn.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["symbol"].isin(symbols)]
    return df


def compute_technicals(ohlcv: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    """Compute 10 technical factor columns from OHLCV data."""
    print(f"  Computing technical factors for {len(symbols)} symbols...")
    t0 = time.time()

    rows = []
    for sym in symbols:
        sd = ohlcv[ohlcv["symbol"] == sym].sort_values("date").copy()
        if len(sd) < 30:
            continue
        c = sd["close"].values.astype(float)
        h = sd["high"].values.astype(float)
        l = sd["low"].values.astype(float)
        v = sd["volume"].values.astype(float)
        a = sd["amount"].values.astype(float)
        dates = sd["date"].values

        def rolling(arr, w):
            out = np.full(len(arr), np.nan)
            for i in range(w - 1, len(arr)):
                out[i] = np.mean(arr[i - w + 1 : i + 1])
            return out

        ma5 = rolling(c, 5)
        ma10 = rolling(c, 10)
        ma20 = rolling(c, 20)
        bias5 = (c / ma5 - 1) * 100
        bias10 = (c / ma10 - 1) * 100
        vol_ma5 = rolling(v, 5)
        amount_ma5 = rolling(a, 5)

        # RSI 14
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = rolling(gain, 14)
        avg_loss = rolling(loss, 14)
        rs = avg_gain / np.maximum(avg_loss, 1e-10)
        rsi14 = 100 - 100 / (1 + rs)

        # KDJ
        low14 = np.full(len(c), np.nan)
        high14 = np.full(len(c), np.nan)
        for i in range(13, len(c)):
            low14[i] = np.min(l[i - 13 : i + 1])
            high14[i] = np.max(h[i - 13 : i + 1])
        rsv = (c - low14) / np.maximum(high14 - low14, 1e-10) * 100
        k = np.full(len(c), np.nan)
        d = np.full(len(c), np.nan)
        for i in range(len(c)):
            if i == 0:
                k[i], d[i] = 50, 50
            else:
                k[i] = 2 / 3 * (k[i - 1] if not np.isnan(k[i - 1]) else 50) + 1 / 3 * (rsv[i] if not np.isnan(rsv[i]) else 50)
                d[i] = 2 / 3 * (d[i - 1] if not np.isnan(d[i - 1]) else 50) + 1 / 3 * k[i]

        for i in range(len(dates)):
            rows.append({
                "symbol": sym, "date": dates[i],
                "ma_5": ma5[i], "ma_10": ma10[i], "ma_20": ma20[i],
                "rsi_14": rsi14[i], "kdj_k": k[i], "kdj_d": d[i],
                "bias_5": bias5[i], "bias_10": bias10[i],
                "vol_ma_5": vol_ma5[i], "amount_ma_5": amount_ma5[i],
            })

    result = pd.DataFrame(rows)
    print(f"  Technical factors done [{time.time()-t0:.0f}s]: {result.shape}")
    return result


def main():
    t0 = time.time()
    period = ("2023-01-01", "2025-12-31")
    n_symbols = 500

    print("=" * 70)
    print("  FAST IC STABILITY — 24 factors × 6 transforms = 144 candidates")
    print("=" * 70)
    print(f"  Period: {period[0]} → {period[1]}")
    print(f"  Symbols: {n_symbols}")
    print(f"  Cache factors: {len(CACHE_FACTORS)}")
    print(f"  Technical factors: {len(TECH_FACTORS)}")
    print(f"  Total candidates: {len(ALL_FACTORS) * len(TRANSFORMS)}")

    # ── 1. Build panel ──────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  [1/4] Building panel...")
    print(f"{'─'*70}")

    # Load 14 cached factors
    from analysis_v2.mining.factor_panel import build_factor_panel as bfp
    panel_cache = bfp(period[0], period[1], max_symbols=n_symbols,
                       return_horizon=1, winsorize=True, standardize=True)
    symbols = set(panel_cache.index.get_level_values("symbol").unique())
    print(f"  Cached panel: {panel_cache.shape}")

    # Load OHLCV for those symbols
    ohlcv = load_ohlcv(period[0], period[1], symbols)
    print(f"  OHLCV loaded: {ohlcv.shape}")

    # Compute technical factors
    tech_df = compute_technicals(ohlcv, sorted(symbols))
    tech_df["date"] = pd.to_datetime(tech_df["date"])
    tech_df.set_index(["date", "symbol"], inplace=True)

    # Align and merge
    common_idx = panel_cache.index.intersection(tech_df.index)
    panel = panel_cache.loc[common_idx].copy()
    for col in TECH_FACTORS:
        if col in tech_df.columns:
            panel[col] = tech_df.loc[common_idx, col]

    # Winsorize + standardize tech factors
    from analysis_v2.mining.factor_panel import _winsorize_panel, _standardize_panel
    _winsorize_panel(panel, TECH_FACTORS)
    _standardize_panel(panel, TECH_FACTORS)

    panel = panel.dropna(subset=ALL_FACTORS, how="all")
    print(f"  Final panel: {panel.shape[0]} rows × {panel.shape[1]} cols")
    print(f"  Symbols: {panel.index.get_level_values('symbol').nunique()}")
    print(f"  Dates: {panel.index.get_level_values('date').nunique()}")
    print(f"  Returns non-null: {panel['returns'].notna().sum()} / {len(panel)}")
    t1 = time.time()
    print(f"  [{t1-t0:.0f}s]")

    # ── 2. Compute daily IC for each candidate ──────────────────────
    print(f"\n{'─'*70}")
    print(f"  [2/4] Computing daily IC for all 144 candidates...")
    print(f"{'─'*70}")

    from scipy.stats import spearmanr
    results = []
    ic_map: dict[str, pd.Series] = {}

    fac_list = [c for c in ALL_FACTORS if c in panel.columns]
    print(f"  Available base factors: {len(fac_list)}")

    for fi, factor in enumerate(fac_list):
        raw = panel[factor]
        for tf, tf_name in TRANSFORMS:
            name = f"{tf_name}({factor})" if tf_name != "raw" else factor

            if tf is None:
                tv = raw
            elif tf_name == "sq":
                tv = raw ** 2
            else:
                safe = {c: panel[c] for c in panel.columns}
                safe.update({
                    "np": np, "pd": pd,
                    "log": lambda x: np.log(x.abs().clip(lower=1e-12)),
                    "sqrt": lambda x: np.sqrt(x.clip(lower=0)),
                    "abs": np.abs,
                    "rank": lambda x: x.rank(pct=True),
                    "zscore": lambda x: (x - x.mean()) / (x.std() + 1e-12),
                })
                try:
                    tv = eval(f"{tf}({factor})", {"__builtins__": {}}, safe)
                    tv = tv.replace([np.inf, -np.inf], np.nan)
                except Exception:
                    continue

            # Daily IC
            df_ic = tv.to_frame("f")
            df_ic["r"] = panel["returns"]
            df_ic = df_ic.dropna()
            ics = {}
            for date, grp in df_ic.groupby(level="date"):
                fv, rv = grp["f"].values, grp["r"].values
                if len(fv) < 30 or np.all(fv == fv[0]) or np.all(rv == rv[0]):
                    continue
                try:
                    ic, _ = spearmanr(fv, rv)
                    if not np.isnan(ic):
                        ics[date] = ic
                except Exception:
                    continue
            ic_series = pd.Series(ics).sort_index()
            ic_series.index = pd.DatetimeIndex(ic_series.index)

            if len(ic_series) < 30:
                continue

            ic_map[name] = ic_series
            ic_mean = float(ic_series.mean())
            ic_std = float(ic_series.std())

            # Rolling 60-day IC_IR
            roll = ic_series.rolling(60, min_periods=30).apply(
                lambda x: x.mean() / (x.std() + 1e-10) * np.sqrt(60), raw=True
            ).dropna()
            roll_m = float(roll.mean())
            roll_s = float(roll.std())
            pos_pct = float((roll > 0).mean()) * 100

            autocorr = ic_series.autocorr()
            hl = -np.log(2) / np.log(max(abs(autocorr), 0.01)) if abs(autocorr) > 0.01 else 999

            results.append({
                "name": name, "factor": factor, "transform": tf_name,
                "ic_mean": round(ic_mean, 5),
                "ic_std": round(ic_std, 5),
                "roll_icir_mean": round(roll_m, 3),
                "roll_icir_std": round(roll_s, 3),
                "pos_pct": round(pos_pct, 1),
                "autocorr": round(autocorr, 3),
                "half_life": round(hl, 0),
                "n_dates": len(ic_series),
            })

    df_res = pd.DataFrame(results)
    df_res["stability"] = df_res.apply(
        lambda r: abs(r["roll_icir_mean"]) * (r["pos_pct"] / 100) / max(r["roll_icir_std"], 0.01),
        axis=1,
    )
    df_res.sort_values("stability", ascending=False, inplace=True)
    df_res.reset_index(drop=True, inplace=True)

    t2 = time.time()
    print(f"  Completed: {len(df_res)} valid candidates [{t2-t1:.0f}s]")

    # ── 3. Results ─────────────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  [3/4] TOP 25 — Ranked by Stability Score")
    print(f"{'─'*70}")
    print(f"  {'Rank':<5} {'Name':<33} {'IC_mean':<9} {'Roll_ICIR':<10} {'Pos%':<7} {'Stab':<7}")
    print(f"  {'─'*5} {'─'*33} {'─'*9} {'─'*10} {'─'*7} {'─'*7}")

    for i, r in df_res.head(25).iterrows():
        print(f"  {i+1:<5} {r['name']:<33} {r['ic_mean']:<9.5f} {r['roll_icir_mean']:<10.3f} {r['pos_pct']:<7.1f} {r['stability']:<7.2f}")

    # ── 4. Build ensemble ───────────────────────────────────────────
    print(f"\n{'─'*70}")
    print(f"  [4/4] Building ensemble (IC correlation clustering)...")
    print(f"{'─'*70}")

    top_n = 30
    top_fn = df_res.head(top_n)["name"].tolist()
    ic_df = pd.DataFrame({n: ic_map[n] for n in top_fn if n in ic_map})
    corr = ic_df.corr(method="spearman")

    # Greedy selection: pick most stable, drop correlated > 0.5
    selected = []
    ranked = df_res.head(top_n)["name"].tolist()
    remaining = set(ranked)

    for cand in ranked:
        if cand not in remaining:
            continue
        selected.append(cand)
        remaining.discard(cand)
        if cand in corr.columns:
            for hc in corr.columns[corr[cand].abs() > 0.5]:
                remaining.discard(hc)

    print(f"  Selected {len(selected)} ensemble members:")
    print(f"  {'Name':<35} {'Roll_ICIR':<10} {'IC_mean':<10} {'Pos%':<8}")
    print(f"  {'─'*35} {'─'*10} {'─'*10} {'─'*8}")
    for name in selected:
        r = df_res[df_res["name"] == name].iloc[0]
        print(f"  {name:<35} {r['roll_icir_mean']:<10.3f} {r['ic_mean']:<10.5f} {r['pos_pct']:<8.1f}")

    avg_corr = 0
    if len(selected) >= 2:
        ec = ic_df[selected].corr(method="spearman")
        avg_corr = (ec.sum().sum() - len(ec)) / (len(ec) * (len(ec) - 1))
        print(f"\n  Avg pairwise IC correlation: {avg_corr:.3f}")

    # ── Save ────────────────────────────────────────────────────────
    df_res.to_csv(output_dir / "ic_stability.csv", index=False)
    with open(output_dir / "ensemble.json", "w") as f:
        json.dump({"selected": selected, "avg_corr": round(avg_corr, 3)}, f, indent=2)
    with open(output_dir / "ic_details.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    total = time.time() - t0
    print(f"\n  Saved to {output_dir}/")
    print(f"  Total: {total:.0f}s ({total/60:.1f} min)")


if __name__ == "__main__":
    main()
