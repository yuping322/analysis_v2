"""V9a_direct: Direct stock multi-factor momentum (no ETF filter).

Strategy: For each rebalance, compute multi-factor scores for all HS300 stocks
(PIT-filtered), pick top N, equal-weight, hold till next rebalance.
No ETF layer — direct stock selection via composite multi-factor momentum.

Key difference from V8: No ETF→industry→stock pipeline. Just rank stocks directly.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Parameters ──
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
TOP_N = 20
CASH_ETF = "511880.SH"  # fallback when no stocks qualify

# Multi-factor weights (same as V8 Alpha)
MOM_WT = 0.25
VOL_WT = 0.15
VOLUME_WT = 0.15
POSITION_WT = 0.15
QUALITY_WT = 0.15
VAL_WT = 0.15

OUT = Path("data_cache/temp/research/beta_alpha_v9a_direct")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════════

def compute_roc_momentum(df: pd.DataFrame, w: int) -> pd.DataFrame:
    return df.pct_change(w)

def compute_volatility(df: pd.DataFrame, w: int) -> pd.DataFrame:
    log_ret = np.log(df / df.shift(1))
    return log_ret.rolling(w).std() * np.sqrt(250)

def compute_volume_ratio(volume: pd.DataFrame, w: int) -> pd.DataFrame:
    return volume / volume.rolling(w).mean()

def compute_price_position(df: pd.DataFrame, w: int = 252) -> pd.DataFrame:
    lo = df.rolling(w).min()
    hi = df.rolling(w).max()
    return (df - lo) / (hi - lo).replace(0, np.nan)

def compute_metrics(prices: pd.Series, bench: pd.Series | None = None) -> dict:
    rets = prices.pct_change().dropna()
    if len(rets) < 5:
        return {"ann_ret": 0, "ann_vol": 0, "sharpe": 0, "max_dd": 0, "calmar": 0, "monthly_win": 0}
    ann_ret = (prices.iloc[-1] / prices.iloc[0]) ** (252.0 / len(rets)) - 1.0
    ann_vol = rets.std() * np.sqrt(252.0)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = (1.0 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_win = (monthly > 0).mean()
    result = {
        "ann_ret": round(ann_ret, 6), "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 6), "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 6), "monthly_win": round(float(monthly_win), 6),
        "n_months": len(monthly),
    }
    if bench is not None:
        brets = bench.pct_change().dropna()
        common = rets.index.intersection(brets.index)
        excess = rets.loc[common] - brets.loc[common]
        ir_denom = excess.std() * np.sqrt(250.0)
        ir = (excess.mean() * 250.0) / ir_denom if (ir_denom > 0 and len(common) > 5) else 0.0
        result["ir"] = round(ir, 6)
        result["bench_ann"] = round(
            (bench.iloc[-1] / bench.iloc[0]) ** (252.0 / len(brets)) - 1.0, 6
        )
        result["excess_ann"] = round(result["ann_ret"] - result["bench_ann"], 6)
    return result

def compute_stock_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
    pb: pd.DataFrame | None = None,
    market_cap: pd.DataFrame | None = None,
    dv_ttm: pd.DataFrame | None = None,
    pe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Multi-factor stock scores: momentum + low vol + volume + position + quality + valuation."""
    # 1. Momentum (5/10/20/60d ROC, cross-sectional percentile ranks)
    mom5 = compute_roc_momentum(close, 5).rank(axis=1, pct=True).fillna(0.5)
    mom10 = compute_roc_momentum(close, 10).rank(axis=1, pct=True).fillna(0.5)
    mom20 = compute_roc_momentum(close, 20).rank(axis=1, pct=True).fillna(0.5)
    mom60 = compute_roc_momentum(close, 60).rank(axis=1, pct=True).fillna(0.5)
    mom = (mom5 + mom10 + mom20 + mom60) / 4.0

    # 2. Low vol
    v20 = compute_volatility(close, 20).rank(axis=1, pct=True, ascending=False).fillna(0.5)
    v60 = compute_volatility(close, 60).rank(axis=1, pct=True, ascending=False).fillna(0.5)
    vol = (v20 + v60) / 2.0

    # 3. Volume flow
    if volume is not None:
        volr = compute_volume_ratio(volume, 20).rank(axis=1, pct=True).fillna(0.5)
    else:
        volr = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    # 4. Price position
    pos = compute_price_position(close, 252).rank(axis=1, pct=True).fillna(0.5)

    # 5. Quality
    sma200 = close.rolling(200).mean()
    qual = (close / sma200).fillna(1.0).rank(axis=1, pct=True).fillna(0.5)

    # 6. Valuation composite
    if pb is not None and market_cap is not None:
        pb_r = pb.ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
        cap_r = market_cap.ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
        if dv_ttm is not None:
            dv_r = dv_ttm.ffill().rank(axis=1, pct=True, ascending=True).fillna(0.5)
        else:
            dv_r = pd.DataFrame(0.5, index=close.index, columns=close.columns)
        if pe is not None:
            pe_median = pe.ffill().median(axis=1)
            pe_dev = (pe.ffill().sub(pe_median, axis=0)).abs()
            pe_r = pe_dev.rank(axis=1, pct=True, ascending=False).fillna(0.5)
        else:
            pe_r = pd.DataFrame(0.5, index=close.index, columns=close.columns)
        val = (pb_r + cap_r + dv_r + pe_r) / 4.0
    else:
        val = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    return MOM_WT * mom + VOL_WT * vol + VOLUME_WT * volr + POSITION_WT * pos + QUALITY_WT * qual + VAL_WT * val


def run_direct(
    sc: pd.DataFrame,       # stock close (fold slice, PIT-filtered)
    ss: pd.DataFrame,       # stock scores
    top_n: int = TOP_N,
    cash_code: str = CASH_ETF,
    comm: float = COMM,
    slip: float = SLIP,
    stamp: float = STAMP_DUTY,
) -> pd.Series:
    """Direct stock selection: pick top-N stocks by scores, equal weight, monthly rebalance."""
    dates = sc.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []
    cost_per_stock = comm * 2 + slip * 2 + stamp

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in sc.columns:
                    p_t = sc.loc[today, item] if today in sc.index else np.nan
                    p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
            nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
        else:
            nav.iloc[i] = nav.iloc[i - 1]

        if today not in rebal_dates:
            continue

        scores_t = ss.loc[yesterday] if yesterday in ss.index else ss.loc[today]
        valid = scores_t.dropna().sort_values(ascending=False)

        if len(valid) == 0 or valid.iloc[0] < 0.1:
            positions = [(cash_code, 1.0)]
            # Apply cost for cash switch
            nav.iloc[i] *= (1.0 - cost_per_stock)
            continue

        best = valid.head(top_n)
        total_w = 1.0
        n = len(best)
        positions = [(code, total_w / n) for code in best.index if code in sc.columns]
        if not positions:
            positions = [(cash_code, 1.0)]

        nav.iloc[i] *= (1.0 - cost_per_stock)

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Load Data
# ═══════════════════════════════════════════════════════════════════════════════

print("=" * 60, flush=True)
print("V9a_direct: Direct Stock Multi-Factor Momentum (no ETF filter)")
print("=" * 60, flush=True)

# ── HS300 Point-in-Time Memberships (for stock universe + benchmark) ──
print("\nLoading HS300 constituents (PIT)...", flush=True)
hs300_snaps = C.execute("""
    SELECT DISTINCT date::DATE AS date
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH' AND date >= '2020-01-01' AND date <= '2026-07-03'
    ORDER BY date
""").fetchdf()

hs300_by_date: dict[str, set[str]] = {}
all_hs300_syms: set[str] = set()
for snap_date in hs300_snaps["date"]:
    ds = str(snap_date)[:10]
    syms = C.execute(f"""
        SELECT DISTINCT UPPER(symbol) AS symbol
        FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
        WHERE index_code = '000300.SH' AND date = '{ds}'
    """).fetchdf()["symbol"].tolist()
    hs300_by_date[ds] = set(syms)
    all_hs300_syms.update(syms)

all_hs300_syms = sorted(all_hs300_syms)
print(f"  HS300 snapshots: {len(hs300_by_date)}, unique stocks: {len(all_hs300_syms)} [{time.time()-t0:.0f}s]", flush=True)

# ── Benchmark (HS300 ETF 510300.SH) ──
bench_df = C.execute("""
    SELECT date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code = '510300.SH' AND date >= '2020-01-01' AND date <= '2026-07-02'
""").fetchdf()
bench_nav = bench_df.drop_duplicates("date").set_index("date")["close"].sort_index()
bench_nav = bench_nav / bench_nav.iloc[0]
print(f"  Benchmark (HS300): {len(bench_nav)} days [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Close ──
print(f"\nLoading stock close for {len(all_hs300_syms)} symbols...", flush=True)
stock_list = []
for i in range(0, len(all_hs300_syms), 200):
    chunk = all_hs300_syms[i:i + 200]
    cs = ", ".join(repr(s) for s in chunk)
    stock_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf())

stock_close = pd.concat(stock_list).drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)
good = [s for s in stock_close.columns if len(stock_close[s].dropna()) >= 250]
stock_close = stock_close[good]
print(f"  After >=250d filter: {len(good)} stocks [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Volume ──
print(f"Loading stock volume for {len(stock_close.columns)} symbols...", flush=True)
sv_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i + 200]
    cs = ", ".join(repr(s) for s in chunk)
    sv_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf())
stock_volume = pd.concat(sv_list).drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="volume"
).sort_index().astype(float).fillna(0)
stock_volume = stock_volume.reindex(columns=stock_close.columns).fillna(0)
print(f"  Stock volume: {stock_volume.shape} [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Valuation ──
print(f"Loading stock valuation...", flush=True)
val_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i + 200]
    cs = ", ".join(repr(s) for s in chunk)
    val_list.append(C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date,
            pb_ratio, pe_ratio, market_cap, dv_ttm
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs}) AND date >= '{START}' AND date <= '{END}'
    """).fetchdf())
val_df = pd.concat(val_list).drop_duplicates(["date", "symbol"])

val_panels: dict[str, pd.DataFrame] = {}
for col in ['pb_ratio', 'pe_ratio', 'market_cap', 'dv_ttm']:
    panel = val_df.pivot(index="date", columns="symbol", values=col).sort_index().astype(float)
    panel = panel.reindex(stock_close.index, method="ffill")
    panel = panel.reindex(columns=stock_close.columns)
    val_panels[col] = panel
print(f"  Valuation: {val_panels['pb_ratio'].shape} [{time.time()-t0:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Compute Scores
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 2: Computing Scores")
print("=" * 60, flush=True)

print("  Computing stock scores (multi-factor + valuation)...", flush=True)
stock_scores = compute_stock_scores(
    stock_close, stock_volume,
    val_panels["pb_ratio"], val_panels["market_cap"],
    val_panels["dv_ttm"], val_panels["pe_ratio"],
)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)

# Also compute a no-valuation version for comparison
print("  Computing stock scores (no valuation)...", flush=True)
stock_scores_noval = compute_stock_scores(stock_close, stock_volume)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Walk-Forward Validation (12 folds, 2020-2026)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 3: Walk-Forward Validation")
print("=" * 60, flush=True)

FOLDS = [
    ("2020-09-01", "2021-02-28"),
    ("2021-03-01", "2021-08-31"),
    ("2021-09-01", "2022-02-28"),
    ("2022-03-01", "2022-08-31"),
    ("2022-09-01", "2023-02-28"),
    ("2023-03-01", "2023-08-31"),
    ("2023-09-01", "2024-02-29"),
    ("2024-03-01", "2024-08-31"),
    ("2024-09-01", "2025-02-28"),
    ("2025-03-01", "2025-08-31"),
    ("2025-09-01", "2026-02-28"),
    ("2026-03-01", "2026-06-30"),
]

WF_CONFIGS = [
    ("v9_direct_noval", stock_scores_noval, "direct"),
    ("v9_direct_val", stock_scores, "direct"),
]

for cost_label, stamp in [("wostamp", 0.0), ("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost model: {cost_label} (stamp={stamp:.1%}) ===", flush=True)

    wf_data: dict[str, dict] = {}
    for cfg_label, stock_sc, _strat_type in WF_CONFIGS:
        fold_results = []
        oos_rets_list = []

        for fold_idx, (fs, fe) in enumerate(FOLDS):
            # ── PIT HS300 filtering ──
            fold_sym_set: set[str] = set()
            snap_dates = sorted(hs300_by_date.keys())
            closest = None
            for sd in snap_dates:
                if sd <= fe:
                    closest = sd
                if sd > fs:
                    break
            if closest is not None:
                fold_sym_set = hs300_by_date[closest]

            sc_fold = stock_close.loc[fs:fe].copy()
            ss_fold = stock_sc.loc[fs:fe].copy()
            if fold_sym_set:
                drop = [s for s in sc_fold.columns if s not in fold_sym_set]
                if drop:
                    sc_fold[drop] = np.nan
                    ss_fold[drop] = np.nan

            local_nav = run_direct(sc_fold, ss_fold, stamp=stamp)
            bench_fold = bench_nav.loc[fs:fe]

            if len(local_nav) > 1:
                m = compute_metrics(local_nav, bench_fold)
                fold_results.append({
                    "fold": fold_idx + 1, "period": f"{fs} → {fe}",
                    "ann_ret": m["ann_ret"], "sharpe": m["sharpe"],
                    "max_dd": m["max_dd"], "ir": m.get("ir", 0),
                })
                daily_ret = local_nav.pct_change().dropna()
                oos_rets_list.append(pd.DataFrame({
                    "date": daily_ret.index, "ret": daily_ret.values,
                    "strategy": cfg_label,
                }))

        if oos_rets_list:
            oos_combined = pd.concat(oos_rets_list).sort_values("date")
            oos_nav = (1 + oos_combined["ret"]).cumprod()
            oos_nav.index = oos_combined["date"]
            agg = compute_metrics(oos_nav, bench_nav)
            wf_data[cfg_label] = {"agg": agg, "folds": fold_results}

    # Print
    print(f"\n    Walk-Forward OOS Aggregated ({cost_label}):")
    print(f"    {'Strategy':<22} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
    print(f"    {'-'*22} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cfg_label, wd in sorted(wf_data.items()):
        m = wd["agg"]
        print(f"    {cfg_label:<22} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir', 0):>7.2f}")
    bm_metrics = compute_metrics(bench_nav)
    print(f"    {'HS300':<22} {bm_metrics['ann_ret']:>7.2%} {bm_metrics['sharpe']:>7.2f} "
          f"{bm_metrics['max_dd']:>7.2%} {'-':>8}")

    # Per-fold
    for cfg_label, wd in sorted(wf_data.items()):
        print(f"\n    Per-Fold OOS ({cfg_label}):")
        for fr in wd["folds"]:
            print(f"      Fold {fr['fold']:>2}: {fr['period']:>22} | "
                  f"AnnRet={fr['ann_ret']:>7.2%} Sharpe={fr['sharpe']:>7.2f}")

    # Save
    wf_out = {}
    for cfg_label, wd in wf_data.items():
        wf_out[cfg_label] = {"oos_aggregated": wd["agg"], "folds": wd["folds"]}
    with open(OUT / f"result_{cost_label}.json", "w") as f:
        json.dump(wf_out, f, indent=2, ensure_ascii=False)

# Also save a comparison with V8 results if available
print(f"\n  ---")
print(f"  Total runtime: {time.time()-t0:.0f}s")
print(f"  Full results in: {OUT}")
