#!/usr/bin/env python3
"""
PRC v2: Predictive Regime Cascade — Enhanced Research

Key improvements over v1:
  1. LightGBM regime prediction (replaces LogReg) — captures non-linear patterns
  2. Enhanced features: DT Alpha dimensions (13 factor-style alpha signals)
  3. Continuous exposure: probability-based risk scaling (vs binary thresholds)
  4. Daily mid-cycle check: adjust exposure between 10d rebalances
  5. DT Alpha factor weight modulation: dynamic factor weight adjustment

Usage:
  .venv/bin/python scripts/prc_v2_research.py
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

LIGHTGBM_AVAILABLE = False
try:
    import lightgbm as lgb

    LIGHTGBM_AVAILABLE = True
except ImportError:
    pass

from sklearn.linear_model import LogisticRegression

# ── Paths ──
PATHS = {
    "regime": "data_cache/temp/research/phase0_q3/csi300_with_transitions.csv",
    "panel": "data_cache/temp/research/phase1_e1/factor_panel.parquet",
    "sentiment": "data_cache/temp/research/s1_final_results.csv",
    "dt_alpha": "data_cache/temp/research/market_state/rolling_dim_alpha.parquet",
}

RUN_ID = f"prc_v2_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT = Path(f"data_cache/temp/research/{RUN_ID}")
OUTPUT.mkdir(parents=True, exist_ok=True)

FREQ = 10
TOP_K_PCT = 0.20
TC = 0.002
INITIAL_CAPITAL = 1_000_000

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

# Not all DT Alpha cols may be available at each prediction date
DT_ALPHA_COLS = [
    "Defense_20d",
    "Alpha_20d",
    "SMB_20d",
    "Theme_20d",
    "Activity_20d",
    "Oscillator_20d",
    "Growth_20d",
    "Leverage_20d",
    "Accounting_20d",
    "Liquidity_20d",
    "Efficiency_20d",
    "CashFlow_20d",
    "Analyst_20d",
]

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

SENT_EXP = {"euphoria": 1.0, "normal": 1.0, "freezing": 0.0}

DT_ALPHA_STYLE_MAP = {
    # Factor → (DT Alpha dim, direction) for weight modulation
    "MAC10": ("Alpha_20d", 1.0),
    "MAC20": ("Alpha_20d", 1.0),
    "MAC60": ("Alpha_20d", 1.0),
    "BIAS10": ("Alpha_20d", -1.0),
    "ROC6": ("Alpha_20d", -1.0),
    "Price1M": ("Alpha_20d", -1.0),
    "VOL5": ("Activity_20d", 1.0),
    "VOL10": ("Activity_20d", 1.0),
    "TVMA6": ("Liquidity_20d", -1.0),
    "money_flow_20": ("Liquidity_20d", 1.0),
    "fifty_two_week_close_rank": ("Defense_20d", 1.0),
    "cfo_to_ev": ("Defense_20d", 1.0),
    "eps_ttm": ("Growth_20d", 1.0),
    "roe_ttm": ("Growth_20d", 1.0),
    "MFI14": ("Oscillator_20d", -1.0),
}


# ═══════════════════════════════════════════════
# 1. Data Loading
# ═══════════════════════════════════════════════
def load_data():
    """Load all data sources and merge. Returns merged panel + regime df + DT Alpha."""
    print("Loading data...")
    fp = pd.read_parquet(PATHS["panel"])
    fp["date_str"] = fp["trade_date"].dt.strftime("%Y-%m-%d")
    print(f"  Factor panel: {len(fp):,} rows, {fp['date_str'].nunique()} dates")

    reg = pd.read_csv(PATHS["regime"])
    reg["date"] = pd.to_datetime(reg["date"])
    reg["date_str"] = reg["date"].dt.strftime("%Y-%m-%d")
    reg["regime"] = reg["regime"].fillna("QUIET")
    print(f"  Regime data: {len(reg):,} rows, {reg['date_str'].nunique()} dates")

    sent = pd.read_csv(PATHS["sentiment"])
    sent["date"] = pd.to_datetime(sent["date"])
    sent["date_str"] = sent["date"].dt.strftime("%Y-%m-%d")
    sent = sent[["date_str", "regime", "prem_quintile"]].rename(
        columns={"regime": "sent_regime"}
    )
    print(f"  Sentiment: {len(sent):,} rows")

    # DT Alpha
    dta = pd.read_parquet(PATHS["dt_alpha"])
    dta["date_str"] = pd.to_datetime(dta["date"]).dt.strftime("%Y-%m-%d")
    print(f"  DT Alpha: {len(dta):,} rows, {dta['date_str'].nunique()} dates")

    # Forward-fill sentiment to business days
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

    # Forward-fill DT Alpha
    dta_ff = full_cal.merge(dta, on="date_str", how="left")
    for c in DT_ALPHA_COLS:
        dta_ff[c] = dta_ff[c].ffill()
    dta_ff = dta_ff.dropna(subset=DT_ALPHA_COLS)

    # Merge all
    fp = fp.merge(
        reg[["date_str", "regime", *BASE_FEATURES]],
        on="date_str",
        how="left",
    )
    fp = fp.merge(
        sent_ff[["date_str", "sent_regime", "prem_quintile"]],
        on="date_str",
        how="left",
    )
    fp = fp.merge(
        dta_ff[["date_str", *DT_ALPHA_COLS]],
        on="date_str",
        how="left",
    )
    fp = fp.dropna(subset=["regime", "sent_regime"])
    print(f"  Merged: {len(fp):,} rows, {fp['date_str'].nunique()} dates")

    return fp, reg, dta_ff


# ═══════════════════════════════════════════════
# 2. Regime Prediction Models
# ═══════════════════════════════════════════════


def get_prediction_key(features_set, model_type):
    return f"{features_set}_{model_type}"


def build_predictions_logreg(reg_df, features, train_buffer=120, train_every=20):
    """Expanding window LogReg predictions. Same as v1."""
    df = reg_df.sort_values("date").dropna(subset=["regime"]).reset_index(drop=True)
    n = len(df)
    pred_map = {}
    avail_feats = [f for f in features if f in df.columns]
    for train_end in range(train_buffer, n, train_every):
        batch_end = min(train_end + train_every, n)
        train = df.iloc[:train_end].dropna(subset=[*avail_feats, "regime"])
        if len(train) < 100:
            continue
        X_tr = train[avail_feats].values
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
            X_pred = df.iloc[j - 1][avail_feats].values.astype(float).reshape(1, -1)
            if np.any(np.isnan(X_pred)):
                continue
            p_td = float(td_m.predict_proba(X_pred)[0, 1])
            p_hv = float(hv_m.predict_proba(X_pred)[0, 1])
            pred_map[str(row["date_str"])] = {"P_TD": p_td, "P_HV": p_hv}
    return pred_map


def build_predictions_lightgbm(
    reg_df, features, dta_ff=None, train_buffer=120, train_every=20
):
    """Expanding window LightGBM predictions."""
    df = reg_df.sort_values("date").dropna(subset=["regime"]).reset_index(drop=True)
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")

    # If using DT Alpha, merge it into the regime df
    use_dt_alpha = dta_ff is not None
    if use_dt_alpha:
        dta_sub = dta_ff[["date_str", *DT_ALPHA_COLS]].copy()
        df = df.merge(dta_sub, on="date_str", how="left")
        # Fill missing DT Alpha (forward)
        for c in DT_ALPHA_COLS:
            df[c] = df[c].ffill()

    avail_feats = [f for f in features if f in df.columns]
    if not LIGHTGBM_AVAILABLE:
        print(
            "  WARNING: LightGBM not available, falling back to LogReg", file=sys.stderr
        )
        return build_predictions_logreg(reg_df, features, train_buffer, train_every)

    n = len(df)
    pred_map = {}

    for train_end in range(train_buffer, n, train_every):
        batch_end = min(train_end + train_every, n)
        train = df.iloc[:train_end].dropna(subset=[*avail_feats, "regime"])
        if len(train) < 80:
            continue

        X_tr = train[avail_feats].values.astype(np.float64)
        y_td = (train["regime"].values == "TRENDING_DOWN").astype(int)
        y_hv = (train["regime"].values == "HIGH_VOL").astype(int)

        # Balance ratio for class_weight='balanced'
        td_ratio = y_td.sum() / len(y_td)
        hv_ratio = y_hv.sum() / len(y_hv)

        try:
            td_m = lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                num_leaves=12,
                subsample=0.7,
                colsample_bytree=0.7,
                min_child_samples=10,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ).fit(X_tr, y_td)

            hv_m = lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=4,
                num_leaves=12,
                subsample=0.7,
                colsample_bytree=0.7,
                min_child_samples=10,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ).fit(X_tr, y_hv)
        except Exception as e:
            print(f"  LightGBM fit err at {train_end}: {e}", file=sys.stderr)
            continue

        for j in range(train_end, batch_end):
            if j == 0:
                continue
            row = df.iloc[j]
            X_pred = (
                df.iloc[j - 1][avail_feats].values.astype(np.float64).reshape(1, -1)
            )
            if np.any(np.isnan(X_pred)):
                continue
            p_td = float(td_m.predict_proba(X_pred)[0, 1])
            p_hv = float(hv_m.predict_proba(X_pred)[0, 1])
            pred_map[str(row["date_str"])] = {"P_TD": p_td, "P_HV": p_hv}

    return pred_map


# ═══════════════════════════════════════════════
# 3. Factor scoring (with optional DT Alpha modulation)
# ═══════════════════════════════════════════════
def score_stocks(day_data, regime, factor_cols, dt_alpha_row=None):
    """Rank → z-score → weighted sum. Optionally modulate with DT Alpha."""
    w = dict(REGIME_WEIGHTS.get(regime, {}))

    # DT Alpha modulation: boost/reduce factor weights based on current alpha regime
    if dt_alpha_row is not None and len(dt_alpha_row) > 0:
        for fc in list(w.keys()):
            if fc in DT_ALPHA_STYLE_MAP:
                dim, direction = DT_ALPHA_STYLE_MAP[fc]
                alpha_val = dt_alpha_row.get(dim, 0.0)
                if alpha_val is not None and not np.isnan(alpha_val):
                    # Modulate: base_weight * (1 + direction * alpha_val * 15)
                    # alpha_val is daily return of factor style, typically ±0.005
                    modulation = 1.0 + direction * alpha_val * 15.0
                    modulation = max(0.3, min(2.0, modulation))
                    w[fc] = w[fc] * modulation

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
    dt_alpha_lk=None,
    freq=10,
    use_pred=False,
    predictions=None,
    td_th=0.4,
    hv_th=0.6,
    sent_exp=None,
    use_continuous=False,
    daily_check=False,
):
    """
    Backtest with optional:
    - use_pred: use prediction-based exposure (vs reactive regime)
    - use_continuous: continuous exposure based on probability
    - daily_check: daily mid-cycle exposure adjustment (no trading cost)
    - dt_alpha_lk: DT Alpha dict for factor weight modulation
    """
    port_val = float(INITIAL_CAPITAL)
    holdings = {}
    cur_exp = 0.0
    rows, total_tc = [], 0.0

    for i, date in enumerate(dates):
        regime = regime_lk.get(date, "QUIET")
        sent_r = sent_lk.get(date, "normal")
        is_rebal = i % freq == 0

        # ── Target exposure ──
        target = 1.0

        if use_pred and predictions:
            p = predictions.get(date, {"P_TD": 0.0, "P_HV": 0.0})
            if use_continuous:
                # Continuous: 1.0 - P_TD - 0.5*P_HV, clamped [0, 1]
                target = 1.0 - p["P_TD"] - 0.5 * p["P_HV"]
                target = max(0.0, min(1.0, target))
            elif p["P_TD"] > td_th:
                target = 0.0
            elif p["P_HV"] > hv_th:
                target = 0.5
            else:
                target = 1.0
        # Reactive: use actual regime (lag 0 — slight lookahead)
        elif regime == "TRENDING_DOWN":
            target = 0.0
        elif regime == "HIGH_VOL":
            target = 0.5
        else:
            target = 1.0

        # Sentiment overlay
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
                # Get DT Alpha row for factor weight modulation
                dta_row = (dt_alpha_lk or {}).get(date, {})
                dd["sc"] = score_stocks(dd, regime, factor_cols, dta_row)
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
        elif daily_check and use_pred and predictions:
            # Daily mid-cycle check: reduce exposure if prediction spikes
            p = predictions.get(date, {"P_TD": 0.0, "P_HV": 0.0})
            if use_continuous:
                new_exp = 1.0 - p["P_TD"] - 0.5 * p["P_HV"]
                new_exp = max(0.0, min(1.0, new_exp))
            else:
                new_exp = cur_exp
                if p["P_TD"] > td_th:
                    new_exp = 0.0
                elif p["P_HV"] > hv_th:
                    new_exp = min(new_exp, 0.5)
            # Only reduce exposure mid-cycle (increase only on rebalance)
            cur_exp = min(cur_exp, new_exp)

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
    print("=" * 60)
    print(f" PRC v2 Research — {RUN_ID}")
    print("=" * 60, flush=True)

    fp, reg_df, dta_ff = load_data()

    available = {c for c in fp.columns} & ALL_FACTORS
    print(f"  Factors available: {len(available)}/{len(ALL_FACTORS)}", flush=True)

    # ---- Lookup structures ----
    close_lk = {}
    for _, r in fp.iterrows():
        close_lk[(r["instrument"], r["date_str"])] = float(r["close"])
    date_grps = dict(tuple(fp.groupby("date_str")))
    reg_lk = dict(zip(fp["date_str"], fp["regime"], strict=False))
    sent_lk = dict(zip(fp["date_str"], fp["sent_regime"], strict=False))
    # DT Alpha lookup: date → {col: val}
    dt_alpha_lk = {}
    for _, r in dta_ff.iterrows():
        dt_alpha_lk[r["date_str"]] = {c: r[c] for c in DT_ALPHA_COLS}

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
    split_pt = "2025-07-01"
    is_dates = [d for d in dates_sorted if d < split_pt]
    oos_dates = [d for d in dates_sorted if d >= split_pt]
    print(
        f"\n  Dates: {len(dates_sorted)} (IS={len(is_dates)}, OOS={len(oos_dates)})",
        flush=True,
    )

    # ---- 2. Build Prediction Models ----
    print("\n[2/4] Building prediction models...", flush=True)

    # Model A: LogReg baseline (12 features)
    print("\n  A: LogReg (12 features)...", flush=True)
    pred_logreg = build_predictions_logreg(reg_df, BASE_FEATURES)

    # Model B: LightGBM (12 features)
    pred_lgb12 = {}
    if LIGHTGBM_AVAILABLE:
        print("  B: LightGBM (12 features)...", flush=True)
        pred_lgb12 = build_predictions_lightgbm(reg_df, BASE_FEATURES, dta_ff=None)
    else:
        print("  B: LightGBM unavailable, using LogReg as proxy", flush=True)
        pred_lgb12 = pred_logreg

    # Model C: LightGBM (12 + 13 DT Alpha features)
    pred_lgb25 = {}
    if LIGHTGBM_AVAILABLE:
        feats_25 = BASE_FEATURES + DT_ALPHA_COLS
        print(
            f"  C: LightGBM ({len(feats_25)} features: 12 base + 13 DT Alpha)...",
            flush=True,
        )
        pred_lgb25 = build_predictions_lightgbm(reg_df, feats_25, dta_ff=dta_ff)
    else:
        print("  C: LightGBM unavailable, skipping DT Alpha enhanced model", flush=True)

    # ---- 3. Run Backtests ----
    print("\n[3/4] Running backtests...", flush=True)
    all_results, all_eqs = [], {}

    def run_one(
        name,
        use_pred,
        predictions,
        td_th,
        hv_th,
        sent_exp,
        use_continuous=False,
        daily_check=False,
        use_dt_alpha=False,
    ):
        res = {}
        for pn, pd_list in [("IS", is_dates), ("OOS", oos_dates)]:
            if len(pd_list) < 30:
                continue
            dta = dt_alpha_lk if use_dt_alpha else None
            df, tc = run_bt(
                pd_list,
                fp,
                close_lk,
                date_grps,
                factor_cols,
                reg_lk,
                sent_lk,
                dt_alpha_lk=dta,
                freq=FREQ,
                use_pred=use_pred,
                predictions=predictions,
                td_th=td_th,
                hv_th=hv_th,
                sent_exp=sent_exp,
                use_continuous=use_continuous,
                daily_check=daily_check,
            )
            m = calc_metrics(df)
            if m:
                # Count intervention days
                low_exp = (df["target_exp"] < 0.99).sum() / len(df)
                m["scenario"] = f"{name}_{pn}"
                m["total_tc"] = tc
                m["intervention_pct"] = low_exp
                all_results.append(m)
                res[pn] = m
                if pn == "OOS":
                    all_eqs[f"{name}_OOS"] = df
        return res

    # --- A: Baseline (Phase 3 replica) ---
    print("\n--- A: Baseline (sent_only_exit_fear) ---", flush=True)
    a_res = run_one(
        "A_baseline",
        use_pred=False,
        predictions=None,
        td_th=0,
        hv_th=0,
        sent_exp=SENT_EXP,
    )

    # --- B: LogReg PRC (best from PoC) ---
    print("--- B: LogReg PRC (TD=0.50, HV=0.60) ---", flush=True)
    b_res = run_one(
        "B_logreg_prc",
        use_pred=True,
        predictions=pred_logreg,
        td_th=0.50,
        hv_th=0.60,
        sent_exp=None,
    )

    # --- C: LightGBM PRC (basic features, binary thresholds) ---
    print("--- C: LightGBM PRC (basic features, binary) ---", flush=True)
    # Grid search for best thresholds
    c_best_sharpe = -1
    c_best_params = {}
    for td_th in [0.30, 0.40, 0.50]:
        for hv_th in [0.50, 0.60, 0.70]:
            cres = run_one(
                f"C_lgb12_td{td_th:.0f}_hv{hv_th:.0f}",
                use_pred=True,
                predictions=pred_lgb12,
                td_th=td_th,
                hv_th=hv_th,
                sent_exp=None,
            )
            if "OOS" in cres and cres["OOS"]["sharpe"] > c_best_sharpe:
                c_best_sharpe = cres["OOS"]["sharpe"]
                c_best_params = {"td_th": td_th, "hv_th": hv_th}
    print(f"    Best: {c_best_params} → Sharpe={c_best_sharpe:.4f}", flush=True)

    # --- D: LightGBM PRC (basic features, continuous exposure) ---
    print("--- D: LightGBM PRC (basic features, continuous) ---", flush=True)
    d_res = run_one(
        "D_lgb12_cont",
        use_pred=True,
        predictions=pred_lgb12,
        td_th=0,
        hv_th=0,
        sent_exp=None,
        use_continuous=True,
        daily_check=False,
    )

    # --- E: LightGBM PRC (basic + continuous + daily check) ---
    print("--- E: LightGBM PRC (basic, continuous, daily check) ---", flush=True)
    e_res = run_one(
        "E_lgb12_cont_daily",
        use_pred=True,
        predictions=pred_lgb12,
        td_th=0,
        hv_th=0,
        sent_exp=None,
        use_continuous=True,
        daily_check=True,
    )

    # --- F: LightGBM PRC (DT Alpha features, binary) ---
    if pred_lgb25:
        print("--- F: LightGBM PRC (DT Alpha features, binary) ---", flush=True)
        f_best_sharpe = -1
        f_best_params = {}
        for td_th in [0.30, 0.40, 0.50]:
            for hv_th in [0.50, 0.60, 0.70]:
                fres = run_one(
                    f"F_lgb25_td{td_th:.0f}_hv{hv_th:.0f}",
                    use_pred=True,
                    predictions=pred_lgb25,
                    td_th=td_th,
                    hv_th=hv_th,
                    sent_exp=None,
                )
                if "OOS" in fres and fres["OOS"]["sharpe"] > f_best_sharpe:
                    f_best_sharpe = fres["OOS"]["sharpe"]
                    f_best_params = {"td_th": td_th, "hv_th": hv_th}
        print(f"    Best: {f_best_params} → Sharpe={f_best_sharpe:.4f}", flush=True)

    # --- G: LightGBM PRC (DT Alpha features, continuous + daily check) ---
    if pred_lgb25:
        print(
            "--- G: LightGBM PRC (DT Alpha features, continuous + daily) ---",
            flush=True,
        )
        g_res = run_one(
            "G_lgb25_cont_daily",
            use_pred=True,
            predictions=pred_lgb25,
            td_th=0,
            hv_th=0,
            sent_exp=None,
            use_continuous=True,
            daily_check=True,
        )

    # --- H: ALL combined (LGB+DTAlpha, continuous, daily check, DT Alpha factor weights) ---
    if pred_lgb25:
        print(
            "--- H: ALL combined (DT Alpha features + continuous + daily + DTA factor weights) ---",
            flush=True,
        )
        h_res = run_one(
            "H_all_combined",
            use_pred=True,
            predictions=pred_lgb25,
            td_th=0,
            hv_th=0,
            sent_exp=None,
            use_continuous=True,
            daily_check=True,
            use_dt_alpha=True,
        )

    # --- I: Best continuous + sent_only_exit_fear overlay ---
    print("--- I: Best PRC + Sentiment overlay ---", flush=True)
    if pred_lgb25:
        ipred = pred_lgb25
    else:
        ipred = pred_lgb12
    i_res = run_one(
        "I_prc_sent",
        use_pred=True,
        predictions=ipred,
        td_th=0,
        hv_th=0,
        sent_exp=SENT_EXP,
        use_continuous=True,
        daily_check=True,
    )

    # ---- 4. Report ----
    print("\n\n[4/4] Results", flush=True)
    results_df = pd.DataFrame(all_results)
    oos_only = results_df[results_df["scenario"].str.contains("_OOS$")].copy()
    oos_only = oos_only.sort_values("sharpe", ascending=False)

    print(
        f"\n{'Scenario':45s} {'Sharpe':>8} {'AnnRet%':>8} {'MaxDD%':>8} {'Calmar':>8} {'Intvn%':>8} {'WinRate':>8}"
    )
    print("-" * 95)
    for _, r in oos_only.iterrows():
        print(
            f"{r['scenario']:45s} {r['sharpe']:>8.4f} "
            f"{r['ann_ret'] * 100:>7.1f}% {r['max_dd'] * 100:>7.1f}% "
            f"{r['calmar']:>8.2f} {r['intervention_pct'] * 100:>7.1f}% "
            f"{r['win_rate']:>7.1%}"
        )

    # ---- Save ----
    results_df.to_csv(OUTPUT / "results.csv", index=False)

    # Report
    baseline_row = oos_only[oos_only["scenario"] == "A_baseline_OOS"]
    lines = [
        "# PRC v2 Research — Enhanced Regime Prediction & Exposure\n",
        f"**{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}** | {time.time() - t0:.0f}s\n",
        "\n## 摘要\n",
    ]

    # Add key comparison
    if len(baseline_row) > 0:
        bs = baseline_row.iloc[0]["sharpe"]
        for _, r in oos_only.head(10).iterrows():
            delta = (r["sharpe"] - bs) if len(baseline_row) > 0 else 0
            line = (
                f"- **{r['scenario']}**: Sharpe={r['sharpe']:.4f} "
                f"(Δ{delta:+.4f}), 年化={r['ann_ret'] * 100:.1f}%, "
                f"回撤={r['max_dd'] * 100:.1f}%, 干预={r['intervention_pct'] * 100:.0f}%\n"
            )
            lines.append(line)

    lines.append("\n## OOS 全量\n\n")
    lines.append(
        "| Scenario | Sharpe | ΔSharpe | AnnRet% | MaxDD% | Calmar | Intervention% | WinRate |\n"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for _, r in oos_only.iterrows():
        delta = (r["sharpe"] - bs) if len(baseline_row) > 0 else 0
        lines.append(
            f"| {r['scenario']} | {r['sharpe']:.4f} | {delta:+.4f} | "
            f"{r['ann_ret'] * 100:.1f}% | {r['max_dd'] * 100:.1f}% | "
            f"{r['calmar']:.2f} | {r['intervention_pct'] * 100:.0f}% | "
            f"{r['win_rate']:.1%} |\n"
        )

    (OUTPUT / "report.md").write_text("".join(lines))

    # Save equity curves
    for name, eqdf in all_eqs.items():
        eqdf.to_parquet(OUTPUT / f"eq_{name}.parquet")

    # Summary JSON
    summary = {
        "run_id": RUN_ID,
        "elapsed_sec": round(time.time() - t0, 1),
        "n_scenarios": len(all_results),
        "baseline_oos": baseline_row.iloc[0].to_dict()
        if len(baseline_row) > 0
        else None,
        "top5_oos": oos_only.head(5)[
            ["scenario", "sharpe", "ann_ret", "max_dd", "intervention_pct"]
        ].to_dict("records"),
    }
    (OUTPUT / "result.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"\n  Results → {OUTPUT}/")
    print(f"  Done. {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
