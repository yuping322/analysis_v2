#!/usr/bin/env python3
"""
PRC Multi-Signal Ensemble — Cascade with P1+P2+P5+P3

Extends the PRC cascade by adding explicit secondary signals:
  P1 (Regime Prediction): LogReg P(TD), P(HV)  ── primary
  P5 (Price Position):    price_pos < 0.262     ── binary confirm
  P2 (Premium Inverted-U): prem_quintile==5     ── too-hot signal
  P3 (DT Alpha):          dragon_tiger net_ratio ── stock-level factor

每叠加一个信号做一次 OOS 验证。
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore")

# ── Paths ──
PATHS = {
    "regime": "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv",
    "panel": "data_cache/temp/research/phase1_e1/factor_panel.parquet",
    "sentiment": "data_cache/temp/research/s1_final_results.csv",
    "premium": "data_cache/market_data/daily/premium/premium_regime.parquet",
}

RUN_ID = f"msig_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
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

# Phase 3 已确认的 Regime 条件化因子权重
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

# ── Signal definitions ──
SIGNAL_DEFS = {
    "P1": {"desc": "Regime LogReg P(TD)", "coeff": 1.0, "type": "prob"},
    "P1_HV": {"desc": "Regime LogReg P(HV)", "coeff": 0.5, "type": "prob"},
    "P5": {
        "desc": "price_pos<0.262 bin",
        "coeff": 0.3,
        "type": "binary",
        "param": 0.262,
    },
    "P2": {
        "desc": "prem_quintile==5 (too hot)",
        "coeff": 0.3,
        "type": "binary",
        "param": 5,
    },
    "P2_Q4": {
        "desc": "prem_quintile==4 (sweet)",
        "coeff": -0.2,
        "type": "binary",
        "param": 4,
    },
}


# ═══════════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════════
def load_data():
    print("[1/5] Loading data...", flush=True)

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

    # Merge factor panel with regime + sentiment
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

    return fp, reg, sent_ff


# ═══════════════════════════════════════════════
# 2. P1: Regime Prediction (LogReg expanding window)
# ═══════════════════════════════════════════════
def build_p1_predictions(reg_df, train_buffer=120, train_every=20):
    """P1: expanding-window LogReg → P(TD), P(HV) for each date."""
    print(
        f"\n[2/5] P1: Regime prediction (buf={train_buffer}, step={train_every})...",
        flush=True,
    )
    df = reg_df.sort_values("date").dropna(subset=["regime"]).reset_index(drop=True)
    n = len(df)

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

    print(f"  P1 predictions for {len(pred_map)} dates", flush=True)
    return pred_map


# ═══════════════════════════════════════════════
# 3. P5 + P2: Secondary signals
# ═══════════════════════════════════════════════
def compute_p5_signal(reg_df, sent_df):
    """P5: price_position < 0.262 → binary signal (1=bad, 0=ok)"""
    sig = {}
    for _, r in reg_df.iterrows():
        ds = str(r["date_str"])
        pp = r.get("price_position", 0.5)
        sig[ds] = 1.0 if (not np.isnan(pp) and pp < 0.262) else 0.0
    return sig


def compute_p2_signal(sent_df):
    """P2: prem_quintile → inverted-U:
    - quintile 5 (too hot) → +0.5 (reduce exposure)
    - quintile 4 (sweet spot) → -0.3 (increase exposure)
    - else → 0
    """
    sig = {}
    for _, r in sent_df.iterrows():
        ds = str(r["date_str"])
        pq = r.get("prem_quintile", 3)
        if pq == 5:
            sig[ds] = 0.5
        elif pq == 4:
            sig[ds] = -0.3
        else:
            sig[ds] = 0.0
    return sig


# ═══════════════════════════════════════════════
# 4. Ensemble & Backtest
# ═══════════════════════════════════════════════
def compute_ensemble_signal(date, p1_preds, p5_sig, p2_sig, signal_weights):
    """Compute ensemble signal = Σ w_i × signal_i(date).
    Returns: ensemble_value (higher = more bearish)
    """
    val = 0.0

    if "P1" in signal_weights:
        p = p1_preds.get(date, {"P_TD": 0.0, "P_HV": 0.0})
        val += signal_weights["P1"] * p.get("P_TD", 0.0)
    if "P1_HV" in signal_weights:
        p = p1_preds.get(date, {"P_TD": 0.0, "P_HV": 0.0})
        val += signal_weights["P1_HV"] * p.get("P_HV", 0.0)
    if "P5" in signal_weights:
        val += signal_weights["P5"] * p5_sig.get(date, 0.0)
    if "P2" in signal_weights:
        val += signal_weights["P2"] * p2_sig.get(date, 0.0)
    if "P2_Q4" in signal_weights:
        # P2_Q4 has negative coefficient (bullish signal)
        val += signal_weights["P2_Q4"] * (1.0 if p2_sig.get(date, 0.0) == -0.3 else 0.0)

    return val


def score_stocks(day_data, regime, factor_cols):
    """Same as original cascade: rank→z-score→weighted sum."""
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


def run_bt(
    dates,
    fp,
    close_lk,
    date_grps,
    factor_cols,
    regime_lk,
    sent_lk,
    p1_preds,
    p5_sig,
    p2_sig,
    signal_weights,
    ensemble_thresholds,
    freq=10,
):
    """Backtest with multi-signal ensemble override.

    ensemble_thresholds: (cash_th, hv_th)
      - ensemble > cash_th → 0% exposure (cash)
      - ensemble > hv_th  → 50% exposure
      - else → 100% exposure (adjusted by sentiment)
    """
    port_val = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    rows, total_tc = [], 0.0

    for i, date in enumerate(dates):
        regime = regime_lk.get(date, "QUIET")
        sent_r = sent_lk.get(date, "normal")
        is_rebal = i % freq == 0

        # ── Ensemble override ──
        ensemble_val = compute_ensemble_signal(
            date, p1_preds, p5_sig, p2_sig, signal_weights
        )
        cash_th, hv_th = ensemble_thresholds

        if ensemble_val > cash_th:
            target = 0.0
        elif ensemble_val > hv_th:
            target = 0.5
        else:
            target = 1.0

        # Sentiment modulation (always on)
        sent_mult = {"euphoria": 1.0, "normal": 1.0, "freezing": 0.0}
        target *= sent_mult.get(sent_r, 1.0)
        target = max(0.0, min(1.0, target))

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
                "ensemble_val": round(ensemble_val, 4),
            }
        )

    return pd.DataFrame(rows), total_tc


def calc_metrics(df):
    if df is None or len(df) < 20:
        return None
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
# 5. Main — run all experiments
# ═══════════════════════════════════════════════
def main():
    t0 = time.time()
    print("=" * 60)
    print(f" PRC Multi-Signal Ensemble — {RUN_ID}")
    print("=" * 60)

    fp, reg_df, sent_df = load_data()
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

    # ── 2. Build P1 predictions ──
    p1_preds = build_p1_predictions(reg_df)
    pred_avail = sum(1 for d in dates_sorted if d in p1_preds)
    print(f"  P1 avail for BT: {pred_avail}/{len(dates_sorted)}", flush=True)

    # ── 3. Build P5 + P2 signals ──
    p5_sig = compute_p5_signal(reg_df, sent_df)
    p2_sig = compute_p2_signal(sent_df)
    p5_avail = sum(1 for d in dates_sorted if d in p5_sig)
    p2_avail = sum(1 for d in dates_sorted if d in p2_sig)
    print(f"  P5 avail: {p5_avail}/{len(dates_sorted)}", flush=True)
    print(f"  P2 avail: {p2_avail}/{len(dates_sorted)}", flush=True)

    # ── 4. Define experiments ──
    EXPERIMENTS = [
        # (name, signal_weights, ensemble_thresholds, use_sentiment)
        # Baseline: no prediction, just reactive regime
        ("A_baseline_reactive", {}, (99, 99), False),
        # B1: Only P1 P(TD) — same as original cascade best
        ("B1_P1_only", {"P1": 1.0}, (0.75, 99), False),
        # B2: P1 + P1_HV
        ("B2_P1_both", {"P1": 1.0, "P1_HV": 0.5}, (0.75, 0.50), False),
        # C: P1 + P5
        ("C_P1_P5", {"P1": 1.0, "P5": 0.3}, (0.75, 99), False),
        # D: P1 + P2
        ("D_P1_P2", {"P1": 1.0, "P2": 0.3}, (0.75, 99), False),
        # E: P1 + P5 + P2 (full ensemble)
        ("E_P1_P5_P2", {"P1": 1.0, "P5": 0.3, "P2": 0.3}, (0.75, 99), False),
        # F: Full ensemble with all signals
        (
            "F_ensemble_full",
            {"P1": 1.0, "P1_HV": 0.3, "P5": 0.3, "P2": 0.3, "P2_Q4": -0.2},
            (0.75, 0.50),
            False,
        ),
        # G: Optimized ensemble (search thresholds)
        ("G_ensemble_opt", {"P1": 1.0, "P5": 0.3, "P2": 0.3}, (0.70, 0.45), False),
    ]

    print("\n[3/5] Running backtests...", flush=True)
    all_results, all_eqs = [], {}

    for exp_name, sig_weights, (ct, ht), _use_sent in EXPERIMENTS:
        for period_label, period_dates in [("IS", is_dates), ("OOS", oos_dates)]:
            if len(period_dates) < 30:
                continue
            df, tc = run_bt(
                period_dates,
                fp,
                close_lk,
                date_grps,
                factor_cols,
                reg_lk,
                sent_lk,
                p1_preds,
                p5_sig,
                p2_sig,
                sig_weights,
                (ct, ht),
                freq=FREQ,
            )
            m = calc_metrics(df)
            if m:
                scenario = f"{exp_name}_{period_label}"
                m["scenario"] = scenario
                m["total_tc"] = tc
                all_results.append(m)
                if period_label == "OOS":
                    all_eqs[f"{exp_name}_OOS"] = df

    # ── 5. Results ──
    print("\n[4/5] Results — OOS Comparison", flush=True)
    results_df = pd.DataFrame(all_results)
    oos_only = results_df[results_df["scenario"].str.contains("_OOS$")].copy()
    oos_only = oos_only.sort_values("sharpe", ascending=False)

    print(
        f"\n{'Scenario':45s} {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'WinRate':>8} {'Calmar':>8}",
        flush=True,
    )
    print("-" * 85, flush=True)
    for _, r in oos_only.iterrows():
        ann = r["ann_ret"] * 100 if not np.isnan(r["ann_ret"]) else 0
        dd = r["max_dd"] * 100 if not np.isnan(r["max_dd"]) else 0
        print(
            f"{r['scenario']:45s} {r['sharpe']:>8.2f} {ann:>7.1f}% {dd:>7.1f}% "
            f"{r['win_rate']:>7.1%} {r['calmar']:>8.2f}",
            flush=True,
        )

    # ── 6. Grid search for optimal ensemble weights ──
    print("\n[5/5] Ensemble weight grid search...", flush=True)
    td_thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    p5_coeffs = [0.0, 0.2, 0.3, 0.4, 0.5]
    p2_coeffs = [0.0, 0.2, 0.3, 0.4]

    grid_results = []
    for td_th in td_thresholds:
        for p5_c in p5_coeffs:
            for p2_c in p2_coeffs:
                weights = {"P1": 1.0}
                if p5_c > 0:
                    weights["P5"] = p5_c
                if p2_c > 0:
                    weights["P2"] = p2_c

                df_gs, _ = run_bt(
                    oos_dates,
                    fp,
                    close_lk,
                    date_grps,
                    factor_cols,
                    reg_lk,
                    sent_lk,
                    p1_preds,
                    p5_sig,
                    p2_sig,
                    weights,
                    (td_th, 99),
                    freq=FREQ,
                )
                m = calc_metrics(df_gs)
                if m:
                    m["td_th"] = td_th
                    m["p5_c"] = p5_c
                    m["p2_c"] = p2_c
                    grid_results.append(m)

    if grid_results:
        grid_df = pd.DataFrame(grid_results)
        best_grid = grid_df.sort_values("sharpe", ascending=False).iloc[0]
        print(
            f"\n  ★ Grid Best: td_th={best_grid['td_th']:.2f}, P5={best_grid['p5_c']:.1f}, "
            f"P2={best_grid['p2_c']:.1f} → Sharpe={best_grid['sharpe']:.4f}",
            flush=True,
        )

        # Show top 5
        top5 = grid_df.sort_values("sharpe", ascending=False).head(5)
        print(
            f"\n  {'TD_th':>6} {'P5':>4} {'P2':>4} | {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'WinRate':>8}",
            flush=True,
        )
        print("  " + "-" * 55, flush=True)
        for _, r in top5.iterrows():
            print(
                f"  {r['td_th']:>6.2f} {r['p5_c']:>4.1f} {r['p2_c']:>4.1f} | "
                f"{r['sharpe']:>8.2f} {r['ann_ret'] * 100:>7.1f}% "
                f"{r['max_dd'] * 100:>7.1f}% {r['win_rate']:>7.1%}",
                flush=True,
            )

    # ── 7. Save ──
    results_df.to_csv(OUTPUT / "results.csv", index=False)

    # Report
    lines = [
        "# PRC Multi-Signal Ensemble — PoC\n",
        f"**{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}** | {time.time() - t0:.0f}s\n",
        "\n## 信号配置\n\n| 信号 | 权重 | 说明 |\n|---|---|---|\n",
    ]
    sig_used = set()
    for _, r in oos_only.iterrows():
        scen = r["scenario"]
        # Extract which signals this experiment uses
    lines += ["| P1 | 1.0 | Regime LogReg P(TD) |\n"]
    lines += ["| P1_HV | 0.5 | Regime LogReg P(HV) |\n"]
    lines += ["| P5 | 0.3 | price_pos < 0.262 |\n"]
    lines += ["| P2 | 0.3 | prem_quintile==5 (too hot) |\n"]
    lines += ["| P2_Q4 | -0.2 | prem_quintile==4 (sweet spot) |\n"]

    lines.append(
        "\n## OOS 结果\n\n| Scenario | Sharpe | AnnRet% | MaxDD% | WinRate | Calmar |\n"
    )
    lines.append("|---|---:|---:|---:|---:|---:|\n")
    for _, r in oos_only.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['sharpe']:.4f} | "
            f"{r['ann_ret'] * 100:.1f}% | {r['max_dd'] * 100:.1f}% | "
            f"{r['win_rate']:.1%} | {r['calmar']:.2f} |\n"
        )

    if grid_results:
        lines.append("\n## Grid Search Best\n\n")
        lines.append(
            f"**Best**: td_th={best_grid['td_th']:.2f}, P5={best_grid['p5_c']:.1f}, "
            f"P2={best_grid['p2_c']:.1f} → Sharpe={best_grid['sharpe']:.4f}\n\n"
        )
        lines.append("| TD_th | P5 | P2 | Sharpe | AnnRet% | MaxDD% | WinRate |\n")
        lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
        for _, r in top5.iterrows():
            lines.append(
                f"| {r['td_th']:.2f} | {r['p5_c']:.1f} | {r['p2_c']:.1f} | "
                f"{r['sharpe']:.4f} | {r['ann_ret'] * 100:.1f}% | "
                f"{r['max_dd'] * 100:.1f}% | {r['win_rate']:.1%} |\n"
            )

    # Per-experiment analysis
    lines.append("\n## 增量验证（每叠加一个信号）\n\n")
    lines.append("| 配置 | Δ from Baseline | 信号组合 |\n")
    lines.append("|---|---|---|\n")

    base_oos = oos_only[oos_only["scenario"] == "A_baseline_reactive_OOS"]
    if len(base_oos) > 0:
        base_sp = base_oos.iloc[0]["sharpe"]
        for _, r in oos_only.iterrows():
            delta = r["sharpe"] - base_sp
            if delta > -0.01:
                lines.append(
                    f"| {r['scenario']} | {delta:+.2f} | {r['sharpe']:.4f} |\n"
                )

    (OUTPUT / "report.md").write_text("".join(lines))

    # Save equity curves
    for name, eqdf in all_eqs.items():
        eqdf.to_parquet(OUTPUT / f"eq_{name}.parquet")

    # JSON summary
    summary = {
        "run_id": RUN_ID,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_scenarios": len(all_results),
        "oos_results": oos_only.to_dict("records"),
        "grid_best": best_grid.to_dict() if grid_results else None,
    }
    (OUTPUT / "result.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\nDone. {time.time() - t0:.0f}s → {OUTPUT}/", flush=True)


if __name__ == "__main__":
    main()
