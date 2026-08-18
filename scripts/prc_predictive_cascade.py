#!/usr/bin/env python3
"""
PRC: Predictive Regime Cascade — PoC

用 CSI300 的 12 个滚动特征预测次日 Regime (TRENDING_DOWN / HIGH_VOL),
然后用预测概率做暴露决策, 跑在 Phase 3 的 10d 因子回测框架上。

对比: 反应式(Phase 3) vs 预测式(PRC)
输出: result.json, report.md, equity curves, prc_predictions.parquet
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# ── Constants ──
PATHS = {
    "regime": "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv",
    "panel": "data_cache/temp/research/phase1_e1/factor_panel.parquet",
    "sentiment": "data_cache/temp/research/s1_final_results.csv",
}

RUN_ID = f"prc_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT = Path(f"data_cache/temp/research/{RUN_ID}")
OUTPUT.mkdir(parents=True, exist_ok=True)

FREQ = 10
TOP_K_PCT = 0.20
TC = 0.002
INITIAL_CAPITAL = 1_000_000

FEATURE_COLS = [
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

# Phase 2.2 / Phase 3 已验证的 Regime 条件化因子权重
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
ALL_FACTORS = set()
for w in REGIME_WEIGHTS.values():
    ALL_FACTORS.update(w.keys())

# ── Sentiment exposure (Phase 3 最佳: sent_only_exit_fear) ──
SENT_EXP = {"euphoria": 1.0, "normal": 1.0, "freezing": 0.0}


# ═══════════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════════
def load_data():
    print("[1/4] Loading data...", flush=True)
    fp = pd.read_parquet(PATHS["panel"])
    fp["date_str"] = fp["trade_date"].dt.strftime("%Y-%m-%d")
    print(
        f"  Factor panel: {len(fp):,} rows, {fp['date_str'].nunique()} dates",
        flush=True,
    )

    reg = pd.read_csv(PATHS["regime"])
    reg["date"] = pd.to_datetime(reg["date"])
    reg["date_str"] = reg["date"].dt.strftime("%Y-%m-%d")
    reg["regime"] = reg["regime"].fillna("QUIET")
    print(
        f"  Regime data: {len(reg):,} rows, {reg['date_str'].nunique()} dates",
        flush=True,
    )

    sent = pd.read_csv(PATHS["sentiment"])
    sent["date"] = pd.to_datetime(sent["date"])
    sent["date_str"] = sent["date"].dt.strftime("%Y-%m-%d")
    sent = sent[["date_str", "regime", "prem_quintile"]].rename(
        columns={"regime": "sent_regime"}
    )
    print(f"  Sentiment: {len(sent):,} rows", flush=True)

    # Forward-fill sentiment to all business days
    bt_start, bt_end = fp["trade_date"].min(), fp["trade_date"].max()
    full_cal = pd.DataFrame(
        {
            "date_str": pd.date_range(bt_start, bt_end, freq="B").strftime("%Y-%m-%d"),
        }
    )
    sent_ff = full_cal.merge(sent, on="date_str", how="left")
    sent_ff["sent_regime"] = sent_ff["sent_regime"].ffill()
    sent_ff["prem_quintile"] = sent_ff["prem_quintile"].ffill()
    sent_ff = sent_ff.dropna(subset=["sent_regime"])
    print(f"  Sentiment ff: {len(sent_ff)} calendar days", flush=True)

    # Merge
    fp = fp.merge(
        reg[["date_str", "regime", "ret_20d", "price_position"]],
        on="date_str",
        how="left",
    )
    fp = fp.merge(
        sent_ff[["date_str", "sent_regime", "prem_quintile"]],
        on="date_str",
        how="left",
    )
    fp = fp.dropna(subset=["regime", "sent_regime"])
    print(f"  Merged: {len(fp):,} rows, {fp['date_str'].nunique()} dates", flush=True)
    return fp, reg


# ═══════════════════════════════════════════════
# 2. Regime Prediction (Expanding Window)
# ═══════════════════════════════════════════════
def build_predictions(reg_df, train_buffer=120, train_every=20):
    """Expanding window: train on [0:train_end], predict batch_end."""
    print(
        f"\n[2/4] Building predictions (buffer={train_buffer}, every={train_every})...",
        flush=True,
    )
    df = reg_df.sort_values("date").dropna(subset=["regime"]).reset_index(drop=True)
    n = len(df)
    print(f"  Regime days: {n}", flush=True)

    pred_map = {}
    for train_end in range(train_buffer, n, train_every):
        batch_end = min(train_end + train_every, n)
        train = df.iloc[:train_end].dropna(subset=[*FEATURE_COLS, "regime"])
        if len(train) < 100:
            continue

        X_tr = train[FEATURE_COLS].values
        y_td = (train["regime"].values == "TRENDING_DOWN").astype(int)
        y_hv = (train["regime"].values == "HIGH_VOL").astype(int)

        try:
            td_m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                X_tr, y_td
            )
            hv_m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
                X_tr, y_hv
            )
        except Exception:
            continue

        for j in range(train_end, batch_end):
            if j == 0:
                continue
            row = df.iloc[j]
            X_pred = df.iloc[j - 1][FEATURE_COLS].values.astype(float).reshape(1, -1)
            if np.any(np.isnan(X_pred)):
                continue
            p_td = float(td_m.predict_proba(X_pred)[0, 1])
            p_hv = float(hv_m.predict_proba(X_pred)[0, 1])
            pred_map[str(row["date_str"])] = {"P_TD": p_td, "P_HV": p_hv}

    print(f"  Predictions for {len(pred_map)} dates", flush=True)
    return pred_map


# ═══════════════════════════════════════════════
# 3. Cross-sectional factor scoring
# ═══════════════════════════════════════════════
def score_stocks(day_data, regime, factor_cols):
    """Rank → z-score → weighted sum. Same as Phase 3."""
    w = REGIME_WEIGHTS.get(regime, {})
    scores = np.zeros(len(day_data), dtype=float)
    has_any = np.zeros(len(day_data), dtype=bool)
    for fc, weight in w.items():
        if fc not in day_data.columns:
            continue
        vals = day_data[fc].values
        valid = ~np.isnan(vals)
        if valid.sum() < 20:
            continue
        order = np.argsort(vals[valid])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        z = (rank / max(1, len(rank) - 1)) * 2.0 - 1.0
        scores[valid] += weight * z
        has_any[valid] = True
    scores[~has_any] = np.nan
    return scores


# ═══════════════════════════════════════════════
# 4. Backtest Engine
# ═══════════════════════════════════════════════
def run_bt(
    dates,
    fp,
    close_lk,
    date_grps,
    factor_cols,
    regime_lk,
    sent_lk,
    freq=10,
    use_pred=False,
    predictions=None,
    td_th=0.4,
    hv_th=0.6,
    sent_exp=None,
):
    port_val = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    rows, total_tc = [], 0.0

    for i, date in enumerate(dates):
        regime = regime_lk.get(date, "QUIET")
        sent_r = sent_lk.get(date, "normal")
        is_rebal = i % freq == 0

        # ── Target exposure ──
        if use_pred and predictions:
            p = predictions.get(date, {"P_TD": 0.0, "P_HV": 0.0})
            if p["P_TD"] > td_th:
                target = 0.0
            elif p["P_HV"] > hv_th:
                target = 0.5
            else:
                target = 1.0
        else:
            target = 1.0
            if regime == "TRENDING_DOWN":
                target = 0.0
            elif regime == "HIGH_VOL":
                target = 0.5

        if sent_exp:
            target = sent_exp.get(sent_r, target)

        # ── Daily PnL ──
        ret = 0.0
        if holdings:
            rs = []
            for inst, prev_c in list(holdings.items()):
                c = close_lk.get((inst, date))
                if c and c > 0 and prev_c > 0:
                    rs.append(c / prev_c - 1.0)
                    holdings[inst] = c
                else:
                    holdings.pop(inst, None)
            if rs:
                ret = float(np.mean(rs)) * cur_exp
        port_val *= 1.0 + ret

        # ── Rebalance ──
        if is_rebal:
            if target <= 0 or date not in date_grps or len(date_grps[date]) < 50:
                holdings.clear()
                cur_exp = 0.0
            else:
                dd = date_grps[date].copy()
                dd["sc"] = score_stocks(dd, regime, factor_cols)
                vd = dd.dropna(subset=["sc"]).sort_values("sc", ascending=False)
                if len(vd) >= 30:
                    n_sel = max(1, int(len(vd) * TOP_K_PCT))
                    selected = vd.head(n_sel)
                    new_h = {}
                    for _, sr in selected.iterrows():
                        c = float(sr["close"])
                        if c > 0:
                            new_h[sr["instrument"]] = c
                    if new_h:
                        tc_cost = port_val * target * TC * 2
                        total_tc += tc_cost
                        port_val -= tc_cost
                        holdings = new_h
                        cur_exp = target
                    else:
                        holdings.clear()
                        cur_exp = 0.0
                else:
                    holdings.clear()
                    cur_exp = 0.0

        rows.append(
            {
                "date": date,
                "regime": regime,
                "sent_regime": sent_r,
                "port_val": round(port_val, 2),
                "daily_ret": round(ret, 6),
                "n_held": len(holdings),
                "target_exp": cur_exp,
            }
        )

    return pd.DataFrame(rows), total_tc


def calc_metrics(df):
    eq = df["port_val"].values
    rets = np.diff(eq) / eq[:-1]
    if len(rets) < 20:
        return None
    ar = float(np.mean(rets) * 252)
    av = float(np.std(rets, ddof=1) * np.sqrt(252))
    sp = ar / av if av > 0 else 0
    cum = np.cumprod(1 + rets)
    dd = cum / np.maximum.accumulate(cum) - 1
    md = float(np.min(dd))
    return {
        "sharpe": sp,
        "ann_ret": ar,
        "ann_vol": av,
        "max_dd": md,
        "win_rate": float((rets > 0).mean()),
        "calmar": ar / abs(md) if md < 0 else 99,
        "total_ret": float(cum[-1] - 1),
        "n_days": len(df),
    }


# ═══════════════════════════════════════════════
# 5. Main
# ═══════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 60, flush=True)
    print(f" PRC PoC — {RUN_ID}", flush=True)
    print("=" * 60, flush=True)

    fp, reg_df = load_data()
    available = {c for c in fp.columns} & ALL_FACTORS
    print(f"  Factors available: {len(available)}/{len(ALL_FACTORS)}", flush=True)

    # Lookup structures
    close_lk = {}
    for _, r in fp.iterrows():
        close_lk[(r["instrument"], r["date_str"])] = float(r["close"])
    date_grps = dict(tuple(fp.groupby("date_str")))
    reg_lk = dict(zip(fp["date_str"], fp["regime"], strict=False))
    sent_lk = dict(zip(fp["date_str"], fp["sent_regime"], strict=False))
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
            "ret_20d",
            "price_position",
            "sent_regime",
            "prem_quintile",
        )
    ]

    dates_sorted = sorted(fp["date_str"].unique())
    split_pt = "2025-07-01"
    is_dates = [d for d in dates_sorted if d < split_pt]
    oos_dates = [d for d in dates_sorted if d >= split_pt]
    print(
        f"\n  Dates: {len(dates_sorted)} (IS={len(is_dates)}, OOS={len(oos_dates)})",
        flush=True,
    )

    # ── 2. Build predictions ──
    predictions = build_predictions(reg_df)
    pred_avail = sum(1 for d in dates_sorted if d in predictions)
    print(f"  Preds avail for BT: {pred_avail}/{len(dates_sorted)}", flush=True)

    # ── 3. Run experiments ──
    print("\n[3/4] Running backtests...", flush=True)
    all_results, all_eqs = [], {}

    def run_one(name, use_pred, td_th, hv_th, sent_exp):
        res = {}
        for pn, pd_list in [
            ("IS", is_dates),
            ("OOS", oos_dates),
            ("FULL", dates_sorted),
        ]:
            if len(pd_list) < 30:
                continue
            df, tc = run_bt(
                pd_list,
                fp,
                close_lk,
                date_grps,
                factor_cols,
                reg_lk,
                sent_lk,
                freq=FREQ,
                use_pred=use_pred,
                predictions=predictions,
                td_th=td_th,
                hv_th=hv_th,
                sent_exp=sent_exp,
            )
            m = calc_metrics(df)
            if m:
                m["scenario"] = f"{name}_{pn}"
                m["total_tc"] = tc
                all_results.append(m)
                res[pn] = m
                if pn == "OOS":
                    all_eqs[f"{name}_OOS"] = df
        return res

    # A: 基线 (Phase 3 sent_only_exit_fear)
    print("\n--- A: Baseline (sent_only_exit_fear) ---", flush=True)
    a_res = run_one("baseline", use_pred=False, td_th=0, hv_th=0, sent_exp=SENT_EXP)
    for pn, m in a_res.items():
        print(
            f"  {pn}: Sharpe={m['sharpe']:.4f} Ret={m['ann_ret'] * 100:.1f}% DD={m['max_dd'] * 100:.1f}%",
            flush=True,
        )

    # B: 反应式 Regime (no sentiment)
    print("\n--- B: Reactive Regime (no sentiment) ---", flush=True)
    b_res = run_one("reactive", use_pred=False, td_th=0, hv_th=0, sent_exp=None)
    for pn, m in b_res.items():
        print(
            f"  {pn}: Sharpe={m['sharpe']:.4f} Ret={m['ann_ret'] * 100:.1f}% DD={m['max_dd'] * 100:.1f}%",
            flush=True,
        )

    # C: PRC Grid Search
    print("\n--- C: PRC Grid Search ---", flush=True)
    td_ths = [0.25, 0.30, 0.35, 0.40, 0.50, 0.60]
    hv_ths = [0.40, 0.50, 0.60, 0.70]
    prc_rows = []
    for td_th in td_ths:
        for hv_th in hv_ths:
            c_res = run_one(
                f"PRC_TD{td_th:.2f}_HV{hv_th:.2f}",
                use_pred=True,
                td_th=td_th,
                hv_th=hv_th,
                sent_exp=None,
            )
            if "OOS" in c_res:
                prc_rows.append({**c_res["OOS"], "td_th": td_th, "hv_th": hv_th})

    # Sort & show
    prc_rows.sort(key=lambda x: x["sharpe"], reverse=True)
    print(
        f"\n  {'TD_th':>6} {'HV_th':>6} | {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'Calmar':>8}",
        flush=True,
    )
    print("  " + "-" * 55, flush=True)
    for r in prc_rows[:10]:
        print(
            f"  {r['td_th']:>6.2f} {r['hv_th']:>6.2f} | {r['sharpe']:>8.4f} "
            f"{r['ann_ret'] * 100:>7.1f}% {r['max_dd'] * 100:>7.1f}% {r['calmar']:>8.2f}",
            flush=True,
        )

    best_prc = prc_rows[0] if prc_rows else None
    if best_prc:
        print(
            f"\n  ★ Best PRC: TD_th={best_prc['td_th']:.2f}, HV_th={best_prc['hv_th']:.2f}, "
            f"Sharpe={best_prc['sharpe']:.4f}",
            flush=True,
        )

    # D: Best PRC + Sentiment
    if best_prc:
        print("\n--- D: Best PRC + Sentiment ---", flush=True)
        d_res = run_one(
            "PRC_best+sent",
            use_pred=True,
            td_th=best_prc["td_th"],
            hv_th=best_prc["hv_th"],
            sent_exp=SENT_EXP,
        )
        for pn, m in d_res.items():
            print(
                f"  {pn}: Sharpe={m['sharpe']:.4f} Ret={m['ann_ret'] * 100:.1f}% DD={m['max_dd'] * 100:.1f}%",
                flush=True,
            )

    # ── 4. Summary ──
    print("\n\n[4/4] Summary — All OOS Results", flush=True)
    results_df = pd.DataFrame(all_results)
    oos_only = results_df[results_df["scenario"].str.contains("_OOS$")].copy()
    oos_only = oos_only.sort_values("sharpe", ascending=False)
    print(
        f"\n{'Scenario':45s} {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'Calmar':>8} {'WinRate':>8}",
        flush=True,
    )
    print("-" * 85, flush=True)
    for _, r in oos_only.iterrows():
        print(
            f"{r['scenario']:45s} {r['sharpe']:>8.2f} "
            f"{r['ann_ret'] * 100:>7.1f}% {r['max_dd'] * 100:>7.1f}% "
            f"{r['calmar']:>8.2f} {r['win_rate']:>7.1%}",
            flush=True,
        )

    # ── Save ──
    results_df.to_csv(OUTPUT / "results.csv", index=False)
    print(f"\n  Results → {OUTPUT}/", flush=True)

    # Report
    lines = [
        "# PRC Predictive Regime Cascade — PoC\n",
        f"**{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}** | {time.time() - t0:.0f}s\n",
        "\n## 摘要\n",
    ]
    for _, r in oos_only.iterrows():
        lines.append(
            f"- **{r['scenario']}**: Sharpe={r['sharpe']:.4f}, "
            f"年化={r['ann_ret'] * 100:.1f}%, 回撤={r['max_dd'] * 100:.1f}%\n"
        )
    if best_prc:
        baseline_oos = oos_only[oos_only["scenario"] == "baseline_OOS"]
        if len(baseline_oos) > 0:
            imp = best_prc["sharpe"] - baseline_oos.iloc[0]["sharpe"]
            lines.append(f"\n**Δ Sharpe (PRC vs 基线)**: {imp:+.4f}\n")
    lines.append(
        "\n## OOS 全量\n\n| Scenario | Sharpe | AnnRet% | MaxDD% | Calmar | WinRate |\n"
    )
    lines.append("|---|---:|---:|---:|---:|---:|\n")
    for _, r in oos_only.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['sharpe']:.4f} | "
            f"{r['ann_ret'] * 100:.1f}% | {r['max_dd'] * 100:.1f}% | "
            f"{r['calmar']:.2f} | {r['win_rate']:.1%} |\n"
        )

    (OUTPUT / "report.md").write_text("".join(lines))

    # Save predictions
    pred_df = pd.DataFrame([{"date_str": k, **v} for k, v in predictions.items()])
    pred_df.to_parquet(OUTPUT / "prc_predictions.parquet")

    # Save eq curves
    for name, eqdf in all_eqs.items():
        eqdf.to_parquet(OUTPUT / f"eq_{name}.parquet")

    # JSON summary
    baseline_oos = oos_only[oos_only["scenario"] == "baseline_OOS"]
    summary = {
        "run_id": RUN_ID,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_scenarios": len(all_results),
        "best_baseline_oos": baseline_oos.iloc[0].to_dict()
        if len(baseline_oos) > 0
        else None,
        "best_prc_oos": best_prc or None,
    }
    (OUTPUT / "result.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"\nDone. {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
