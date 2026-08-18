"""
PureAlpha + Regime Overlay + LightGBM — 完整 Walkforward 验证
Phase 1: 状态机 overlay
Phase 2: LightGBM 概率预测 overlay
输出：8-window walkforward 对比表 + 最优策略 NAV
"""

from __future__ import annotations

import json
import time
import warnings
from collections import OrderedDict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

DATA_START = "2020-01-01"
DATA_END = "2026-06-30"
TS = time.strftime("%Y%m%d_%H%M%S")
OUT = Path(f"data_cache/temp/research/regime_alpha_best_{TS}")
OUT.mkdir(parents=True, exist_ok=True)

COMM = 0.0003  # 3bps commission per side
SLIP = 0.0003  # 3bps slippage per side
ETF_COST = 2 * (COMM + SLIP)  # round trip
STOCK_COST = 2 * (COMM + SLIP) + 0.001  # round trip + stamp
ALPHA_TOP_N = 15

C = duckdb.connect()
t0 = time.time()

# ═══════════════════════════════════════════════════════════════════════════════
# Walkforward Windows (same as v5)
# ═══════════════════════════════════════════════════════════════════════════════

WINDOWS = [
    {
        "name": "w1_2022crash",
        "train": ("2020-06-01", "2021-12-31"),
        "test": ("2022-01-01", "2022-12-31"),
    },
    {
        "name": "w2_2022bear",
        "train": ("2021-01-01", "2022-06-30"),
        "test": ("2022-07-01", "2023-06-30"),
    },
    {
        "name": "w3_2023bottom",
        "train": ("2021-06-01", "2022-12-31"),
        "test": ("2023-01-01", "2023-12-31"),
    },
    {
        "name": "w4_2024recovery",
        "train": ("2022-01-01", "2023-06-30"),
        "test": ("2023-07-01", "2024-06-30"),
    },
    {
        "name": "w5_2024rally",
        "train": ("2022-06-01", "2023-12-31"),
        "test": ("2024-01-01", "2024-12-31"),
    },
    {
        "name": "w6_2025",
        "train": ("2023-01-01", "2024-06-30"),
        "test": ("2024-07-01", "2025-06-30"),
    },
    {
        "name": "w7_2025_2026",
        "train": ("2023-06-01", "2024-12-31"),
        "test": ("2025-01-01", "2025-12-31"),
    },
    {
        "name": "w8_2026",
        "train": ("2024-01-01", "2025-06-30"),
        "test": ("2025-07-01", "2026-06-30"),
    },
]

# ═══════════════════════════════════════════════════════════════════════════════
# PureAlpha Factor Config (from walkforward_v5, best performer)
# ═══════════════════════════════════════════════════════════════════════════════

ALPHA_CONFIG = OrderedDict(
    [
        ("quality", 0.25),
        ("value_multi", 0.20),
        ("turnover_mom", 0.15),
        ("mom20", 0.15),
        ("short_rev_5d", 0.10),
        ("lowvol_20d", 0.10),
        ("size", 0.05),
    ]
)

# ═══════════════════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════════════════


def load_hs300_data(start=DATA_START, end=DATA_END):
    """Load HS300 close and valuation for all constituents."""
    # PIT lookup
    pit_df = pd.read_parquet("data_cache/temp/hs300_pit_lookup.parquet")
    pit_lookup = {}
    for dt in sorted(pit_df["trade_date"].unique()):
        pit_lookup[dt] = set(
            pit_df[pit_df["trade_date"] == dt]["symbol"].str.upper().tolist()
        )
    all_syms = sorted(set(s.upper() for s in pit_df["symbol"].unique()))

    # Close prices
    ss = ", ".join(repr(s) for s in all_syms)
    df = C.execute(f"""SELECT UPPER(symbol) AS symbol, date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{start}' AND date<='{end}'
    """).fetchdf()
    close = (
        df.drop_duplicates(["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
        .astype(float)
    )

    # Valuation
    dfv = C.execute(f"""SELECT UPPER(symbol) AS symbol, date,
        pb_ratio,pe_ratio,ps_ratio,pcf_ratio,peg_ratio,dv_ratio,turnover_ratio,market_cap
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet',union_by_name=True)
        WHERE UPPER(symbol) IN ({ss}) AND date>='{start}' AND date<='{end}'
    """).fetchdf()
    valuation = {}
    for col in [
        "pb_ratio",
        "pe_ratio",
        "ps_ratio",
        "pcf_ratio",
        "peg_ratio",
        "dv_ratio",
        "turnover_ratio",
        "market_cap",
    ]:
        valuation[col] = (
            dfv.drop_duplicates(["date", "symbol"])
            .pivot(index="date", columns="symbol", values=col)
            .sort_index()
        )

    return close, valuation, pit_lookup, all_syms


def load_hs300_index():
    """Load HS300 index close for benchmark."""
    df = C.execute("""SELECT date, close
        FROM read_parquet('data_cache/market_data/daily/index_daily/*/data.parquet', union_by_name=True)
        WHERE index_code='000300.SH' ORDER BY date
    """).fetchdf()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date")["close"].astype(float)


def load_sentiment_cycle(start=DATA_START):
    """Load regime data."""
    df = pd.read_parquet(
        "data_cache/temp/research/market_state/sentiment_cycle.parquet"
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    meta = pd.json_normalize(df["metadata"])
    for col in meta.columns:
        df[col] = meta[col].values
    return df[df.index >= start]


# ═══════════════════════════════════════════════════════════════════════════════
# PureAlpha Factor Computation
# ═══════════════════════════════════════════════════════════════════════════════


def compute_alpha_scores(close, valuation):
    """Compute PureAlpha composite score. Returns DataFrame(date×symbol).
    Uses same logic as walkforward_v5 run_alpha_backtest."""
    result = {}
    for factor, weight in ALPHA_CONFIG.items():
        if weight == 0.0:
            continue
        if factor == "quality":
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            nc = 0
            if "pe_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["pe_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.4
                nc += 0.4
            if "dv_ratio" in valuation:
                val_s += (
                    valuation["dv_ratio"].fillna(0).rank(axis=1, pct=True).fillna(0)
                    * 0.3
                )
                nc += 0.3
            if "peg_ratio" in valuation:
                val_s += (
                    1.0 / (valuation["peg_ratio"].replace(0, np.nan).abs() + 1e-10)
                ).rank(axis=1, pct=True).fillna(0) * 0.3
                nc += 0.3
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "value_multi":
            val_s = pd.DataFrame(0.0, index=close.index, columns=close.columns)
            nc = 0
            for col, w in [("pb_ratio", 0.35), ("pe_ratio", 0.35), ("ps_ratio", 0.30)]:
                if col in valuation:
                    val_s += (
                        1.0 / (valuation[col].replace(0, np.nan).abs() + 1e-10)
                    ).rank(axis=1, pct=True).fillna(0) * w
                    nc += w
            result[factor] = val_s / max(nc, 0.01)
        elif factor == "turnover_mom" and "turnover_ratio" in valuation:
            result[factor] = (
                valuation["turnover_ratio"] / valuation["turnover_ratio"].shift(20) - 1
            ).clip(-5, 10)
        elif factor == "short_rev_5d":
            result[factor] = -(close / close.shift(5) - 1)
        elif factor == "size" and "market_cap" in valuation:
            mc = valuation["market_cap"].abs().replace(0, np.nan)
            result[factor] = (1.0 / (mc + 1e-10)).fillna(0)
        elif factor == "mom20":
            result[factor] = (close / close.shift(20) - 1).clip(-1, 10)
        elif factor == "lowvol_20d":
            result[factor] = np.log(close / close.shift(1)).rolling(
                20, min_periods=10
            ).std() * np.sqrt(250)
        else:
            continue

    score = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    for factor, w in ALPHA_CONFIG.items():
        if factor in result:
            fv = result[factor]
            if factor in ("lowvol_20d", "lowvol_60d"):
                score += (1 - fv.rank(axis=1, pct=True, ascending=True).fillna(0)) * w
            else:
                score += fv.rank(axis=1, pct=True).fillna(0) * w
    return score


# ═══════════════════════════════════════════════════════════════════════════════
# PureAlpha Daily NAV (monthly rebalance, top N)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_purealpha_nav(close, valuation, alpha_scores, pit_lookup):
    """Compute PureAlpha daily NAV (monthly rebalance, top 15)."""
    dates = close.index.tolist()
    nav = pd.Series(1.0, index=dates)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    pos = []  # [(symbol, weight), ...]
    cost_applied = False

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yd = dates[i - 1]

        # Return from existing positions
        if pos:
            dr = 0.0
            for sym, w in pos:
                if sym in close.columns and today in close.index and yd in close.index:
                    try:
                        pr = close.loc[today, sym] / close.loc[yd, sym] - 1
                        dr += w * pr if np.isfinite(pr) else 0
                    except:
                        pass
            nav.iloc[i] = nav.iloc[i - 1] * (1 + dr)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        # Monthly rebalance
        if today in rebal_dates:
            # Get eligible stocks (in HS300 at this date)
            pit_dates = sorted(k for k in pit_lookup if k <= yd)
            hs300_set = pit_lookup[pit_dates[-1]] if pit_dates else set()
            eligible = sorted(
                hs300_set & set(close.columns) & set(alpha_scores.columns)
            )

            if len(eligible) >= 10:
                ts = alpha_scores.loc[yd, eligible].dropna()
                top = ts.sort_values(ascending=False).head(ALPHA_TOP_N).index.tolist()
                if pos:
                    nav.iloc[i] *= 1 - STOCK_COST
                    cost_applied = True
                pos = [(s, 1.0 / len(top)) for s in top]
            else:
                pos = []

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Regime Signal (state machine)
# ═══════════════════════════════════════════════════════════════════════════════


def compute_regime_signal(regime_data):
    """Compute daily position from regime state machine.
    Returns DataFrame with signals and positions."""
    df = regime_data.copy()
    df["signal"] = 0
    df.loc[(df["regime"] == "ice") & (df["prem_z"] <= 0), "signal"] = (
        1  # Buy capitulation
    )
    df.loc[
        (df["regime"] == "hot") & (df["prem_z"] > 0), "signal"
    ] = -1  # Sell exhaustion
    df.loc[(df["regime"] == "neutral") & (df["prem_z"] <= 0), "signal"] = 1  # Mild buy
    return df


def compute_ml_features(regime_data, close_index):
    """Build feature DataFrame for ML model."""
    df = regime_data.copy()

    # Extract z-scores
    prem_z = df["prem_z"].values if "prem_z" in df.columns else df["prem_z"]
    limit_z = df["limit_z"].values if "limit_z" in df.columns else 0

    # Align to HS300
    idx_close = close_index.reindex(df.index)
    idx_ret = idx_close.pct_change()

    features = pd.DataFrame(index=df.index)
    features["prem_z"] = df["prem_z"]
    features["limit_z"] = df["limit_z"]
    features["premium_rate"] = df["premium_rate"]
    features["limit_count"] = df["limit_count"]

    # Regime dummies
    for regime in ["ice", "cold", "neutral", "hot", "overheat"]:
        features[f"r_{regime}"] = (df["regime"] == regime).astype(int)

    # Lagged prem_z
    for lag in [1, 2, 3, 5]:
        features[f"prem_z_lag{lag}"] = df["prem_z"].shift(lag)
        features[f"limit_z_lag{lag}"] = df["limit_z"].shift(lag)

    # HS300 returns
    features["ret_300"] = idx_ret
    for d in [5, 10, 20]:
        features[f"mom_{d}d"] = idx_close / idx_close.shift(d) - 1
    features["vol_20d"] = idx_ret.rolling(20).std() * np.sqrt(250)

    # Add index breadth (CSI1000 vs CSI300 to approximate breadth)
    features["ret_ma5"] = idx_ret.rolling(5).mean()

    # Target: regime_next (tomorrow's regime)
    features["regime_next"] = df["regime"].shift(-1)

    # Target: ret_next (tomorrow's return)
    features["ret_next"] = idx_ret.shift(-1)

    return features


def compute_metrics(nav: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute performance metrics from NAV."""
    if len(nav) < 5:
        return {}
    cum = (1 + nav).cumprod() if nav.iloc[0] == 1.0 else nav
    rets = cum.pct_change().dropna()
    if len(rets) < 2:
        return {}
    ann_ret = cum.iloc[-1] ** (250 / len(rets)) - 1
    ann_vol = rets.std() * np.sqrt(250)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0
    monthly = (1 + rets).resample("ME").prod() - 1
    mw = float((monthly > 0).mean())
    r = {
        "ann_ret": round(ann_ret, 4),
        "ann_vol": round(ann_vol, 4),
        "sharpe": round(sharpe, 4),
        "max_dd": round(max_dd, 4),
        "calmar": round(calmar, 4),
        "monthly_win": round(mw, 4),
    }
    if bench is not None:
        bb = bench.reindex(cum.index).ffill()
        br = bb.pct_change().dropna()
        ix = rets.index.intersection(br.index)
        ex = rets.loc[ix] - br.loc[ix]
        ir = (ex.mean() * 250) / (ex.std() * np.sqrt(250)) if ex.std() > 0 else 0
        r["ir"] = round(ir, 4)
        r["bench_ann"] = round((bb.iloc[-1] / bb.iloc[0]) ** (250 / len(br)) - 1, 4)
    return r


def compute_daily_returns(nav_series):
    """Compute daily returns from NAV series."""
    if nav_series.iloc[0] == 1.0:
        return nav_series.pct_change().fillna(0)
    return nav_series.pct_change().fillna(0)


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════


def main():
    print("=" * 70)
    print("BEST REGIME ALPHA — PureAlpha + Regime Overlay + LightGBM")
    print("=" * 70)
    print(f"  Data: {DATA_START} → {DATA_END}")
    print(f"  Windows: {len(WINDOWS)}")
    print(
        "  Alpha config: quality/value_multi/turnover_mom/mom20/short_rev/lowvol/size"
    )
    print()

    # Step 1: Load data
    print("[1/6] Loading data...")
    close, valuation, pit_lookup, all_syms = load_hs300_data()
    hs300_index = load_hs300_index()
    hs300_ret = hs300_index.pct_change()
    regime_df = load_sentiment_cycle()
    print(f"  HS300 stocks: {len(all_syms)}")
    print(f"  Regime days: {len(regime_df)}")
    print(f"  Close dates: {len(close)}")

    # Step 2: Pre-compute PureAlpha scores (full period)
    print("\n[2/6] Computing PureAlpha factor scores (full period)...")
    alpha_scores = compute_alpha_scores(close, valuation)
    print(f"  Alpha scores shape: {alpha_scores.shape}")

    # Step 3: Pre-compute regime signal (full period)
    print("\n[3/6] Computing regime signals...")
    regime_signal = compute_regime_signal(regime_df)
    print(f"  Signal distribution: {regime_signal['signal'].value_counts().to_dict()}")

    # Step 4: Pre-compute ML features (full period)
    print("\n[4/6] Computing ML features...")
    ml_features = compute_ml_features(regime_df, hs300_index)
    print(
        f"  Features: {len([c for c in ml_features.columns if c not in ['regime_next', 'ret_next']])}"
    )

    # Step 5: Walkforward evaluation
    print("\n[5/6] Running walkforward evaluation...")

    STRATEGIES = ["PureAlpha", "PA+RegimeFSM", "PA+RegimeLGBM"]
    all_results = {}

    for wi, win in enumerate(WINDOWS):
        wn = win["name"]
        ts, te = win["train"]
        vs, ve = win["test"]
        print(f"\n  [{wi + 1}/{len(WINDOWS)}] {wn}: train={ts}~{te}, test={vs}~{ve}")

        # --- PureAlpha NAV ---
        close_tr = close.loc[ts:te]
        close_te = close.loc[vs:ve]
        sv_tr = {k: v.loc[ts:te] for k, v in valuation.items()}
        sv_te = {k: v.loc[vs:ve] for k, v in valuation.items()}
        asc_tr = alpha_scores.loc[ts:te]
        asc_te = alpha_scores.loc[vs:ve]

        # IS: compute alpha scores in-sample, backtest IS
        nav_is = compute_purealpha_nav(close_tr, sv_tr, asc_tr, pit_lookup)
        # OOS: use alpha scores in test period
        nav_te = compute_purealpha_nav(close_te, sv_te, asc_te, pit_lookup)

        bench_is = hs300_index.loc[ts:te]
        bench_te = hs300_index.loc[vs:ve]

        all_results[f"{wn}_PureAlpha_IS"] = compute_metrics(nav_is, bench_is)
        all_results[f"{wn}_PureAlpha_OOS"] = compute_metrics(nav_te, bench_te)
        print(f"    PA IS: {all_results[f'{wn}_PureAlpha_IS']['sharpe']:.3f}")
        print(f"    PA OOS: {all_results[f'{wn}_PureAlpha_OOS']['sharpe']:.3f}")

        # --- Phase 1: Regime FSM overlay ---
        # Position from regime signal + 3d smoothing
        regime_tr = regime_signal.loc[ts:te].copy()
        regime_te = regime_signal.loc[vs:ve].copy()

        pos_map = {"ice": 0.8, "cold": 0.5, "neutral": 1.0, "hot": 0.3, "overheat": 0.8}
        # Refined: use the signal column for interaction effect
        for df_slice in [regime_tr, regime_te]:
            df_slice["pos_raw"] = 1.0
            df_slice.loc[(df_slice["signal"] == 1), "pos_raw"] = 1.3
            df_slice.loc[(df_slice["signal"] == -1), "pos_raw"] = 0.3
            df_slice["pos"] = df_slice["pos_raw"].rolling(3, min_periods=1).mean()

        # IS overlay
        pa_is_ret = compute_daily_returns(nav_is)
        regime_pos_is = regime_tr["pos"].reindex(pa_is_ret.index).fillna(1.0)
        overlay_is_ret = regime_pos_is.shift(1).fillna(1.0) * pa_is_ret
        overlay_nav_is = (1 + overlay_is_ret).cumprod()
        all_results[f"{wn}_PA+RegimeFSM_IS"] = compute_metrics(overlay_nav_is, bench_is)

        # OOS overlay
        pa_te_ret = compute_daily_returns(nav_te)
        regime_pos_te = regime_te["pos"].reindex(pa_te_ret.index).fillna(1.0)
        overlay_te_ret = regime_pos_te.shift(1).fillna(1.0) * pa_te_ret
        overlay_nav_te = (1 + overlay_te_ret).cumprod()
        all_results[f"{wn}_PA+RegimeFSM_OOS"] = compute_metrics(
            overlay_nav_te, bench_te
        )
        print(
            f"    RegimeFSM OOS: {all_results[f'{wn}_PA+RegimeFSM_OOS']['sharpe']:.3f}"
        )

        # --- Phase 2: LightGBM regime prediction ---
        import lightgbm as lgb
        from sklearn.preprocessing import LabelEncoder

        # Get ML features for train and test
        feat_tr = ml_features.loc[ts:te].dropna(subset=["regime_next"]).copy()
        feat_te = ml_features.loc[vs:ve].dropna(subset=["regime_next"]).copy()

        if len(feat_tr) > 50 and len(feat_te) > 10:
            # Features + target for regime multiclass classification
            feat_cols = [
                c for c in feat_tr.columns if c not in ["regime_next", "ret_next"]
            ]

            # Encode regime
            le = LabelEncoder()
            le.fit(["ice", "cold", "neutral", "hot", "overheat"])
            y_tr = le.transform(feat_tr["regime_next"])
            y_te = le.transform(feat_te["regime_next"])

            X_tr = feat_tr[feat_cols].fillna(0).values
            X_te = feat_te[feat_cols].fillna(0).values

            # Train LightGBM multiclass
            model = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=4,
                num_leaves=16,
                learning_rate=0.05,
                class_weight="balanced",
                min_child_samples=10,
                random_state=42,
                verbose=-1,
            )
            model.fit(X_tr, y_tr)

            # Predict probabilities
            proba = model.predict_proba(X_te)

            # Position from probabilities:
            # P(ice) → buy signal, P(hot) → sell signal
            # Combine with predicted prem_z direction
            ice_idx = le.transform(["ice"])[0]
            hot_idx = le.transform(["hot"])[0]
            neutral_idx = le.transform(["neutral"])[0]

            # Also get predicted prem_z direction
            # For simplicity, use current prem_z as proxy
            prem_z_te = feat_te["prem_z"].values

            # Position: P(ice) * ice_premz + P(hot) * hot_premz + P(neutral) * neutral_premz
            p_ice = proba[:, ice_idx]
            p_hot = proba[:, hot_idx]
            p_neutral = proba[:, neutral_idx]

            # Prem_z direction interaction
            prem_z_neg = (prem_z_te <= 0).astype(float)
            prem_z_pos = (prem_z_te > 0).astype(float)

            # Position function with interaction
            pos_lgbm = (
                1.0
                + p_ice * prem_z_neg * 0.4  # ICE+premz≤0 → buy
                + p_neutral * prem_z_neg * 0.15  # NEUTRAL+premz≤0 → mild buy
                - p_hot * prem_z_pos * 0.5  # HOT+premz>0 → sell
                - p_hot * 0.15
            )  # HOT (unconditional) → mild sell
            pos_lgbm = np.clip(pos_lgbm, 0.0, 1.5)

            # Create series aligned to test period
            pos_lgbm_s = pd.Series(pos_lgbm, index=feat_te.index)

            # Smooth
            pos_lgbm_smooth = pos_lgbm_s.rolling(3, min_periods=1).mean()

            # Apply to PureAlpha returns
            lgbm_pos = pos_lgbm_smooth.reindex(pa_te_ret.index).fillna(1.0)
            lgbm_ret = lgbm_pos.shift(1).fillna(1.0) * pa_te_ret
            lgbm_nav = (1 + lgbm_ret).cumprod()

            all_results[f"{wn}_PA+RegimeLGBM_IS"] = compute_metrics(
                nav_is, bench_is
            )  # Same IS as PureAlpha
            all_results[f"{wn}_PA+RegimeLGBM_OOS"] = compute_metrics(lgbm_nav, bench_te)
            print(
                f"    RegimeLGBM OOS: {all_results[f'{wn}_PA+RegimeLGBM_OOS']['sharpe']:.3f}"
            )
        else:
            # Fallback: copy from FSM
            all_results[f"{wn}_PA+RegimeLGBM_IS"] = all_results[f"{wn}_PA+RegimeFSM_IS"]
            all_results[f"{wn}_PA+RegimeLGBM_OOS"] = all_results[
                f"{wn}_PA+RegimeFSM_OOS"
            ]
            print("    RegimeLGBM: insufficient data, fallback to FSM")

    # Step 6: Aggregate and report
    print("\n\n[6/6] Aggregating results...")

    # Aggregate per strategy
    aggregate = {}
    for label in STRATEGIES:
        oos_sharpe_list = []
        oos_ann_list = []
        oos_calmar_list = []
        total = 0
        for win in WINDOWS:
            wn = win["name"]
            isk = f"{wn}_{label}_IS"
            oosk = f"{wn}_{label}_OOS"
            if isk in all_results and oosk in all_results:
                m_is = all_results[isk]
                m_oos = all_results[oosk]
                oos_sharpe_list.append(m_oos.get("sharpe", 0))
                oos_ann_list.append(m_oos.get("ann_ret", 0))
                oos_calmar_list.append(m_oos.get("calmar", 0))
                total += 1
        if total > 0:
            pw = sum(1 for s in oos_sharpe_list if s > 0)
            aggregate[label] = {
                "n_windows": total,
                "avg_oos_sharpe": round(float(np.mean(oos_sharpe_list)), 4),
                "std_oos_sharpe": round(float(np.std(oos_sharpe_list)), 4),
                "avg_oos_annret": round(float(np.mean(oos_ann_list)), 4),
                "avg_oos_calmar": round(float(np.mean(oos_calmar_list)), 4),
                "oos_sharpe_win_rate": round(pw / total, 3),
                "max_oos_sharpe": round(float(max(oos_sharpe_list)), 4),
                "min_oos_sharpe": round(float(min(oos_sharpe_list)), 4),
            }

    # Print results
    print("\n" + "=" * 130)
    print("WALKFORWARD RESULTS — PureAlpha + Regime Overlay")
    print("=" * 130)
    print()

    # Summary table
    print(
        f"{'Strategy':<24} {'AvgOOSShp':>10} {'Std':>7} {'AnnRet%':>9} {'Calmar':>8} {'Win%':>6} {'MaxShp':>8} {'MinShp':>8}"
    )
    print("-" * 85)
    for label in STRATEGIES:
        if label not in aggregate:
            continue
        a = aggregate[label]
        print(
            f"{label:<24} {a['avg_oos_sharpe']:>+8.3f}  {a['std_oos_sharpe']:>6.3f}  {a['avg_oos_annret'] * 100:>+7.1f}%  {a['avg_oos_calmar']:>7.3f}  {a['oos_sharpe_win_rate']:>4.0%}  {a['max_oos_sharpe']:>+7.3f}  {a['min_oos_sharpe']:>+7.3f}"
        )
    print()

    # Per-window table
    print("─" * 130)
    print(f"{'Per-Window OOS Sharpe':^130}")
    print("─" * 130)
    hdr = f"{'Strategy':<24}"
    for w in WINDOWS:
        hdr += f" {w['name']:>13}"
    print(hdr)
    print("-" * 130)
    for label in STRATEGIES:
        if label not in aggregate:
            continue
        row = f"{label:<24}"
        for win in WINDOWS:
            key = f"{win['name']}_{label}_OOS"
            shp = all_results.get(key, {}).get("sharpe", np.nan)
            row += f" {shp:>+12.3f}"
        print(row)
    print()

    # Save
    result_data = {
        "config": {
            "n_windows": len(WINDOWS),
            "n_strategies": len(STRATEGIES),
            "windows": [
                {
                    "name": w["name"],
                    "train": f"{w['train'][0]}~{w['train'][1]}",
                    "test": f"{w['test'][0]}~{w['test'][1]}",
                }
                for w in WINDOWS
            ],
            "alpha_config": dict(ALPHA_CONFIG),
        },
        "per_window": {k: v for k, v in all_results.items() if isinstance(v, dict)},
        "aggregate": aggregate,
    }
    with open(OUT / "result.json", "w") as f:
        json.dump(result_data, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"Total time: {time.time() - t0:.0f}s")
    print(f"Saved: {OUT}")
    print("Done.")


if __name__ == "__main__":
    main()
