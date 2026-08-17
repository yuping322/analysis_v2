#!/usr/bin/env python3
"""E1/E2 Analysis script"""

from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
OUT = ROOT / "data_cache" / "temp" / "research" / "e1e2_analysis"


def q(sql):
    return duckdb.sql(sql).fetchdf()


def compute_ic(panel, factor_col, ret_col):
    ics = []
    for dt, grp in panel.groupby("td", sort=True):
        valid = grp[[factor_col, ret_col]].dropna()
        if len(valid) < 20:
            continue
        rho, p = spearmanr(valid[factor_col], valid[ret_col])
        ics.append(
            {"date": str(dt), "rankic": float(rho), "p": float(p), "n": len(valid)}
        )
    if not ics:
        return {"mean_ic": 0, "std_ic": 0, "ir": 0, "n_days": 0, "n_pos": 0}
    ic_df = pd.DataFrame(ics)
    m, s = ic_df["rankic"].mean(), ic_df["rankic"].std()
    return {
        "mean_ic": round(float(m), 4),
        "std_ic": round(float(s), 4),
        "ir": round(float(m / s), 4) if s > 0 else 0,
        "n_days": len(ic_df),
        "n_pos": int((ic_df["rankic"] > 0).sum()),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print("1. Loading stock_daily...", end=" ", flush=True)
    p = q("""
        SELECT symbol, date, close, pre_close, change_pct, amount, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet')
        WHERE date >= '2020-01-01' AND date <= '2026-07-03' AND amount>0 AND close>0
    """)
    p["td"] = pd.to_datetime(p["date"])
    cl = p.groupby("symbol")["close"]
    p["fwd_1d"] = cl.shift(-1) / p["close"] - 1
    p["fwd_3d"] = cl.shift(-3) / p["close"] - 1
    print(
        f"{len(p):,} rows, {p['td'].nunique()}d, {p['symbol'].nunique()} stocks [{time.time() - t0:.0f}s]"
    )

    print("2. Computing limit ratio...", end=" ", flush=True)
    p["up"] = p["change_pct"] >= 9.5
    p["dn"] = p["change_pct"] <= -9.5
    dl = p.groupby("td").agg(up=("up", "sum"), dn=("dn", "sum"))
    dl["up"] = dl["up"].clip(1)
    dl["dn"] = dl["dn"].clip(1)
    dl["lr"] = np.log(dl["up"] / dl["dn"])
    print(f"{len(dl)} days")

    print("3. Loading dragon_tiger...", end=" ", flush=True)
    dt = q("""
        SELECT LOWER(symbol) as symbol, date, net_amount, buy_amount, sell_amount
        FROM read_parquet('data_cache/market_data/daily/dragon_tiger/**/*.parquet')
        WHERE date >= '2020-01-01'
    """)
    dt["td"] = pd.to_datetime(dt["date"])
    dt["nr"] = dt["net_amount"] / (dt["buy_amount"] + dt["sell_amount"]).clip(1)
    dt["cs_nr"] = dt.groupby("td")["nr"].rank(pct=True)
    print(f"{len(dt):,} rows, {dt['td'].nunique()}d [{time.time() - t0:.0f}s]")

    print("4. Loading money_flow...", end=" ", flush=True)
    mf = q("""
        SELECT LOWER(symbol) as symbol, date, net_inflow, super_large_net_inflow
        FROM read_parquet('data_cache/market_data/daily/money_flow/**/*.parquet')
        WHERE date >= '2020-01-01'
    """)
    mf["td"] = pd.to_datetime(mf["date"])
    mf["z_ni"] = mf.groupby("td")["net_inflow"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else 0
    )
    mf["z_sl"] = mf.groupby("td")["super_large_net_inflow"].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else 0
    )
    print(f"{len(mf):,} rows, {mf['td'].nunique()}d")

    # premium dataset (ah_premium) is per-stock, not the expected single time series
    # skipping - needs a CSI300/HSI premium series
    pm = pd.DataFrame()

    # ── E1a: Market-level limit ratio ──
    print("\n=== E1a: Limit Ratio -> Market Returns ===")
    csi = q("""
        SELECT date, close FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet')
        WHERE index_code='000300.SH' AND date>='2020-01-01'
        ORDER BY date
    """)
    csi["td"] = pd.to_datetime(csi["date"])
    csi["change_pct"] = csi["close"].pct_change()
    csi["f1"] = csi["change_pct"].shift(-1)
    csi["f3"] = csi["change_pct"].shift(-1).rolling(3).sum()
    mx = dl.merge(csi[["td", "f1", "f3"]], on="td")
    for lab, col in [("fwd_1d", "f1"), ("fwd_3d", "f3")]:
        cl = mx[[col, "lr"]].dropna()
        if len(cl) > 30:
            r, p_ = spearmanr(cl["lr"], cl[col])
            print(f"  Limit Ratio {lab}: ρ={r:.4f}, p={p_:.6f}, n={len(cl)}")

    # ── E1b: DT cross-sectional RankIC ──
    print("\n=== E1b: DT Cross-Sectional RankIC ===")
    dtp = dt.merge(p[["symbol", "td", "fwd_1d", "fwd_3d"]], on=["symbol", "td"])
    for col, lab in [("fwd_1d", "f1"), ("fwd_3d", "f3")]:
        ic = compute_ic(dtp, "cs_nr", col)
        print(
            f"  DT net_ratio {lab}: IC={ic['mean_ic']}, IR={ic['ir']}, days={ic['n_days']}, pos={ic['n_pos']}/{ic['n_days']}"
        )

    # ── E1c: Money flow cross-sectional RankIC ──
    print("\n=== E1c: MF Cross-Sectional RankIC ===")
    mfp = mf.merge(p[["symbol", "td", "fwd_1d", "fwd_3d"]], on=["symbol", "td"])
    for col, lab in [("fwd_1d", "f1"), ("fwd_3d", "f3")]:
        ic = compute_ic(mfp, "z_ni", col)
        print(
            f"  MF net_inflow {lab}: IC={ic['mean_ic']}, IR={ic['ir']}, days={ic['n_days']}"
        )

    # ── E2: Combined ensemble ──
    print("\n=== E2: Combined Ensemble RankIC ===")
    dt_sig = dtp[["symbol", "td", "cs_nr", "fwd_1d", "fwd_3d"]].copy()
    dt_sig.columns = ["symbol", "td", "dt_nr", "f1", "f3"]
    mf_sig = mfp[["symbol", "td", "z_ni", "fwd_1d", "fwd_3d"]].copy()
    mf_sig.columns = ["symbol", "td", "mf_z", "mf_f1", "mf_f3"]
    lim_sig = dl[["lr"]].copy()
    ens = dt_sig.merge(
        mf_sig[["symbol", "td", "mf_z"]], on=["symbol", "td"], how="inner"
    ).merge(lim_sig, on="td", how="left")
    # Ensemble: 0.5*DT + -0.2*MF_reversal + 0.3*limit_ratio_rank
    ens["es"] = (
        0.5 * ens["dt_nr"]
        + -0.2 * ens["mf_z"]
        + 0.3 * ens.groupby("td")["lr"].rank(pct=True)
    )
    for col, lab in [("f1", "fwd_1d"), ("f3", "fwd_3d")]:
        ic = compute_ic(ens, "es", col)
        print(
            f"  Ensemble {lab}: IC={ic['mean_ic']}, IR={ic['ir']}, days={ic['n_days']}, pos={ic['n_pos']}/{ic['n_days']}"
        )

    # Save
    r = {
        "data": {
            "stock_daily": {
                "rows": len(p),
                "days": int(p["td"].nunique()),
                "stocks": int(p["symbol"].nunique()),
            },
            "dt": {"rows": len(dt), "days": int(dt["td"].nunique())},
            "mf": {"rows": len(mf), "days": int(mf["td"].nunique())},
        },
        "e1_market_limit_ratio": {},
        "e1_dt": {},
        "e1_mf": {},
        "e2_ensemble": {},
    }
    for lab, col in [("fwd_1d", "f1"), ("fwd_3d", "f3")]:
        cl = mx[[col, "lr"]].dropna()
        if len(cl) > 30:
            rho, p_ = spearmanr(cl["lr"], cl[col])
            r["e1_market_limit_ratio"][lab] = {
                "rho": round(float(rho), 4),
                "p": round(float(p_), 6),
            }
    for col, lab in [("fwd_1d", "f1"), ("fwd_3d", "f3")]:
        r["e1_dt"][lab] = compute_ic(dtp, "cs_nr", col)
        r["e1_mf"][lab] = compute_ic(mfp, "z_ni", col)
    for col, lab in [("f1", "fwd_1d"), ("f3", "fwd_3d")]:
        r["e2_ensemble"][lab] = compute_ic(ens, "es", col)
    (OUT / "results.json").write_text(json.dumps(r, indent=2))
    print(f"\nDone {time.time() - t0:.0f}s. Results: {OUT}/")


if __name__ == "__main__":
    main()
