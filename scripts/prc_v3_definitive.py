#!/usr/bin/env python3
"""
PRC v3: Definitive research combining PRC regime prediction + best exposure logic.

Key insights from v1/v2:
  - LogReg predictions work better than LightGBM (better calibration)
  - Exposure logic matters more than factor selection
  - quintile_reverse (Q1=1.0, Q5=0.2) dramatically improves Sharpe
  - Need higher frequency (5d/3d vs 10d)

This script tests:
  1. Multiple exposure logics (sent, qr, PRC, combinations)
  2. Multiple rebalance frequencies (10d, 5d)
  3. Regime-conditional factor weights throughout

Run: .venv/bin/python scripts/prc_v3_definitive.py
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

PATHS = {
    k: f"data_cache/temp/research/{v}"
    for k, v in {
        "regime": "phase0_q3/csi300_with_transitions.csv",
        "panel": "phase1_e1/factor_panel.parquet",
        "sentiment": "s1_final_results.csv",
    }.items()
}

RUN_ID = f"prc_v3_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT = Path(f"data_cache/temp/research/{RUN_ID}")
OUTPUT.mkdir(parents=True, exist_ok=True)

BASE_FEATURES = [
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "ret_60d",
    "vol_5d",
    "vol_10d",
    "vol_20d",
    "vol_60d",
    "skew_20d",
    "kurt_20d",
    "atr_ratio",
    "price_position",
]
TC = 0.002
INITIAL_CAPITAL = 1_000_000

REGIME_WEIGHTS = {
    "QUIET": {
        "VOL5": -2.0,
        "VOL10": -1.5,
        "TVMA6": -1.5,
        "money_flow_20": -1.0,
        "fifty_two_week_close_rank": 2.0,
        "cfo_to_ev": 1.5,
        "eps_ttm": 1.0,
        "roe_ttm": 0.5,
        "MAC60": 1.0,
        "BIAS10": -0.5,
    },
    "HIGH_VOL": {
        "Price1M": -2.0,
        "BIAS10": -1.5,
        "ROC6": -1.5,
        "MAC10": 1.5,
        "MAC20": 2.0,
        "VOL5": 1.5,
        "VOL10": 1.0,
        "fifty_two_week_close_rank": 1.0,
        "MFI14": -1.0,
    },
    "TRENDING_UP": {
        "MAC20": 2.0,
        "MAC10": 1.5,
        "MAC60": 1.0,
        "fifty_two_week_close_rank": 1.5,
        "VOL5": -0.5,
        "cfo_to_ev": 0.5,
    },
    "TRENDING_DOWN": {},
}

SENT_EXP = {"euphoria": 1.0, "normal": 1.0, "freezing": 0.0}
QR_EXP_REV = {
    1: 1.0,
    2: 0.8,
    3: 0.6,
    4: 0.4,
    5: 0.2,
}  # quintile_reverse: buy when low premium
QR_EXP_DIR = {1: 0.2, 2: 0.4, 3: 0.6, 4: 0.8, 5: 1.0}  # quintile_direct


# Load data
def load_all():
    fp = pd.read_parquet(PATHS["panel"])
    fp["date_str"] = fp["trade_date"].dt.strftime("%Y-%m-%d")
    reg = pd.read_csv(PATHS["regime"])
    reg["date"] = pd.to_datetime(reg["date"])
    reg["date_str"] = reg["date"].dt.strftime("%Y-%m-%d")
    reg["regime"] = reg["regime"].fillna("QUIET")
    sent = pd.read_csv(PATHS["sentiment"])
    sent["date_str"] = pd.to_datetime(sent["date"]).dt.strftime("%Y-%m-%d")
    sent = sent[["date_str", "regime", "prem_quintile"]].rename(
        columns={"regime": "sent_regime"}
    )
    bt_start, bt_end = fp["trade_date"].min(), fp["trade_date"].max()
    full_cal = pd.DataFrame(
        {"date_str": pd.date_range(bt_start, bt_end, freq="B").strftime("%Y-%m-%d")}
    )
    sent_ff = full_cal.merge(sent, on="date_str", how="left")
    sent_ff["sent_regime"] = sent_ff["sent_regime"].ffill()
    sent_ff["prem_quintile"] = sent_ff["prem_quintile"].ffill().astype(int)
    sent_ff = sent_ff.dropna(subset=["sent_regime"])
    fp = fp.merge(
        reg[["date_str", "regime", *BASE_FEATURES]], on="date_str", how="left"
    )
    fp = fp.merge(
        sent_ff[["date_str", "sent_regime", "prem_quintile"]], on="date_str", how="left"
    )
    fp = fp.dropna(subset=["regime", "sent_regime"])
    return fp, reg


# Build LogReg predictions (expanding window)
def build_preds(reg_df):
    df = reg_df.sort_values("date").dropna(subset=["regime"]).reset_index(drop=True)
    pm = {}
    for te in range(120, len(df), 20):
        be = min(te + 20, len(df))
        tr = df.iloc[:te].dropna(subset=[*BASE_FEATURES, "regime"])
        if len(tr) < 100:
            continue
        X = tr[BASE_FEATURES].values
        td_m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            X, (tr["regime"].values == "TRENDING_DOWN").astype(int)
        )
        hv_m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
            X, (tr["regime"].values == "HIGH_VOL").astype(int)
        )
        for j in range(te, be):
            xp = df.iloc[j - 1][BASE_FEATURES].values.astype(float).reshape(1, -1)
            if np.any(np.isnan(xp)):
                continue
            pm[str(df.iloc[j]["date_str"])] = {
                "P_TD": float(td_m.predict_proba(xp)[0, 1]),
                "P_HV": float(hv_m.predict_proba(xp)[0, 1]),
            }
    return pm


def score_stocks(dd, regime):
    w = REGIME_WEIGHTS.get(regime, {})
    sc = np.zeros(len(dd), dtype=float)
    ha = np.zeros(len(dd), dtype=bool)
    for fc, wt in w.items():
        if fc not in dd.columns:
            continue
        v = dd[fc].values
        ok = ~np.isnan(v)
        if ok.sum() < 20:
            continue
        o = np.argsort(v[ok])
        r = np.empty_like(o)
        r[o] = np.arange(len(o))
        z = (r / max(1, len(r) - 1)) * 2.0 - 1.0
        sc[ok] += wt * z
        ha[ok] = True
    sc[~ha] = np.nan
    return sc


def run_bt(
    dates,
    fp,
    close_lk,
    date_grps,
    reg_lk,
    factor_cols,
    freq=10,
    exp_type="sent_only",
    sent_lk=None,
    qlk=None,
    predictions=None,
):
    """exp_type: sent_only | qr_fear | prc_binary | prc_cont | prc_x_qr | prc_x_qr_fear"""
    pv = float(INITIAL_CAPITAL)
    hd = {}
    ce = 0.0
    rows = []
    for i, date in enumerate(dates):
        r = reg_lk.get(date, "QUIET")
        sr = sent_lk.get(date, "normal") if sent_lk else "normal"
        q = qlk.get(date, 3) if qlk else 3
        ir = i % freq == 0
        # Exposure
        t = 1.0
        if exp_type == "sent_only":
            t = SENT_EXP.get(sr, 1.0)
        elif exp_type == "qr_fear":
            t = QR_EXP_REV.get(q, 1.0)
            if sr == "freezing":
                t = 0.0
        elif exp_type == "prc_binary":
            p = predictions.get(date, {"P_TD": 0, "P_HV": 0})
            if p["P_TD"] > 0.5:
                t = 0.0
            elif p["P_HV"] > 0.6:
                t = 0.5
        elif exp_type == "prc_cont":
            p = predictions.get(date, {"P_TD": 0, "P_HV": 0})
            t = max(0, min(1, 1.0 - p["P_TD"] - 0.5 * p["P_HV"]))
        elif exp_type == "prc_x_qr":
            p = predictions.get(date, {"P_TD": 0, "P_HV": 0})
            prc_t = max(0, min(1, 1.0 - p["P_TD"] - 0.5 * p["P_HV"]))
            t = prc_t * QR_EXP_REV.get(q, 1.0)
        elif exp_type == "prc_x_sent":
            p = predictions.get(date, {"P_TD": 0, "P_HV": 0})
            prc_t = max(0, min(1, 1.0 - p["P_TD"] - 0.5 * p["P_HV"]))
            t = prc_t * SENT_EXP.get(sr, 1.0)
        elif exp_type == "qr+prc_exit":
            # qr_fear base, PRC can also trigger exit
            t = QR_EXP_REV.get(q, 1.0)
            if sr == "freezing":
                t = 0.0
            p = predictions.get(date, {"P_TD": 0, "P_HV": 0})
            if p["P_TD"] > 0.5:
                t = 0.0
            elif p["P_HV"] > 0.6:
                t = min(t, 0.5)
        ret = 0.0
        if hd:
            rs = []
            for inst, pc in list(hd.items()):
                c = close_lk.get((inst, date))
                if c and c > 0 and pc > 0:
                    rs.append(c / pc - 1.0)
                    hd[inst] = c
                else:
                    hd.pop(inst, None)
            if rs:
                ret = float(np.mean(rs)) * ce
        pv *= 1.0 + ret
        if ir:
            if t <= 0 or date not in date_grps or len(date_grps[date]) < 50:
                hd.clear()
                ce = 0.0
            else:
                dd = date_grps[date].copy()
                dd["sc"] = score_stocks(dd, r)
                vd = dd.dropna(subset=["sc"]).sort_values("sc", ascending=False)
                if len(vd) >= 30:
                    n_sel = max(1, int(len(vd) * 0.20))
                    sel = vd.head(n_sel)
                    nh = {}
                    for _, sr_ in sel.iterrows():
                        c = float(sr_["close"])
                        if c > 0:
                            nh[sr_["instrument"]] = c
                    if nh:
                        pv -= pv * t * TC * 2
                        hd = nh
                        ce = t
                    else:
                        hd.clear()
                        ce = 0.0
                else:
                    hd.clear()
                    ce = 0.0
        rows.append({"date": date, "port_val": round(pv, 2), "target_exp": ce})
    eq = np.array([r["port_val"] for r in rows])
    rets = np.diff(eq) / eq[:-1]
    ar = float(np.mean(rets) * 252)
    av = float(np.std(rets, ddof=1) * np.sqrt(252))
    sp = ar / av if av > 0 else 0
    cum = np.cumprod(1 + rets)
    dd = cum / np.maximum.accumulate(cum) - 1
    md = float(np.min(dd))
    low_exp = (pd.DataFrame(rows)["target_exp"] < 0.99).sum() / len(rows)
    return {
        "sharpe": sp,
        "ann_ret": ar,
        "max_dd": md,
        "calmar": ar / abs(md) if md < 0 else 99,
        "total_ret": float(cum[-1] - 1),
        "n_days": len(dates),
        "intervention_pct": low_exp,
    }


def main():
    t0 = time.time()
    print(f"PRC v3 Definitive — {RUN_ID}")
    fp, reg_df = load_all()
    print(f"Data: {len(fp):,} rows, {fp['date_str'].nunique()} dates")
    close_lk = {}
    [
        close_lk.update({(r["instrument"], r["date_str"]): float(r["close"])})
        for _, r in fp.iterrows()
    ]
    date_grps = dict(tuple(fp.groupby("date_str")))
    reg_lk = dict(zip(fp["date_str"], fp["regime"], strict=False))
    sent_lk = dict(zip(fp["date_str"], fp["sent_regime"], strict=False))
    qlk = dict(zip(fp["date_str"], fp["prem_quintile"], strict=False))
    factor_cols = [
        c
        for c in fp.columns
        if c
        not in (
            "instrument",
            "trade_date",
            "close",
            "date_str",
            "regime",
            "sent_regime",
            "prem_quintile",
        )
    ]
    dates_sorted = sorted(fp["date_str"].unique())
    is_dates = [d for d in dates_sorted if d < "2025-07-01"]
    oos_dates = [d for d in dates_sorted if d >= "2025-07-01"]
    print(f"IS={len(is_dates)} OOS={len(oos_dates)}")

    print("\nBuilding predictions...")
    preds = build_preds(reg_df)
    print(f"  {len(preds)} prediction dates")

    print("\nRunning OOS experiments...")
    all_res = []

    # Exposure types to test:
    E = [
        "sent_only",
        "qr_fear",
        "prc_binary",
        "prc_cont",
        "prc_x_qr",
        "prc_x_sent",
        "qr+prc_exit",
    ]
    # Frequencies to test:
    F = [10, 5]

    for freq in F:
        print(f"\n--- Frequency: {freq}d ---")
        for et in E:
            m = run_bt(
                oos_dates,
                fp,
                close_lk,
                date_grps,
                reg_lk,
                factor_cols,
                freq=freq,
                exp_type=et,
                sent_lk=sent_lk,
                qlk=qlk,
                predictions=preds,
            )
            m["freq"] = freq
            m["exp_type"] = et
            m["scenario"] = f"{et}_{freq}d_OOS"
            all_res.append(m)
            print(
                f"  {et:20s} Sharpe={m['sharpe']:.4f} Ret={m['ann_ret'] * 100:.1f}% DD={m['max_dd'] * 100:.1f}% Int={m['intervention_pct'] * 100:.0f}%"
            )

    df = pd.DataFrame(all_res)
    df.to_csv(OUTPUT / "results.csv", index=False)

    print("\nSorted by Sharpe:")
    for _, r in df.sort_values("sharpe", ascending=False).iterrows():
        print(
            f"  {r['scenario']:30s} Sharpe={r['sharpe']:.4f} Ret={r['ann_ret'] * 100:.1f}% DD={r['max_dd'] * 100:.1f}% Calmar={r['calmar']:.2f}"
        )

    save_report(df, t0)
    print(f"\nDone. {time.time() - t0:.0f}s → {OUTPUT}/")


def save_report(df, t0):
    lines = [
        f"# PRC v3 Definitive — {RUN_ID}\n",
        f"**{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}** | {time.time() - t0:.0f}s\n\n## Results\n\n",
    ]
    lines.append(
        "| Scenario | Sharpe | AnnRet% | MaxDD% | Calmar | Interv% |\n|---|---:|---:|---:|---:|---:|\n"
    )
    for _, r in df.sort_values("sharpe", ascending=False).iterrows():
        lines.append(
            f"| {r['scenario']} | {r['sharpe']:.4f} | {r['ann_ret'] * 100:.1f}% | {r['max_dd'] * 100:.1f}% | {r['calmar']:.2f} | {r['intervention_pct'] * 100:.0f}% |\n"
        )
    (OUTPUT / "report.md").write_text("".join(lines))
    base_sharpe = df[(df["exp_type"] == "sent_only") & (df["freq"] == 10)][
        "sharpe"
    ].values[0]
    summary = {
        "run_id": RUN_ID,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_scenarios": len(df),
        "baseline_oos_sharpe": float(base_sharpe),
    }
    best = df.sort_values("sharpe", ascending=False).iloc[0]
    summary["best"] = {
        "scenario": best["scenario"],
        "sharpe": float(best["sharpe"]),
        "ann_ret": float(best["ann_ret"]),
        "max_dd": float(best["max_dd"]),
    }
    (OUTPUT / "result.json").write_text(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
