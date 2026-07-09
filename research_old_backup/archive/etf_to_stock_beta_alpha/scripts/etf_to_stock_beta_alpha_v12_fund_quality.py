"""v12: Add fundamental quality from FactorCache to Alpha factor scan.

Purpose:
  Compare price-based quality (close/SMA200) vs fundamental quality
  (F_SCORE, ROA1, yoy_roe, altman_z, yoy_eps from FactorCache) in the
  Beta+Alpha strategy's stock selection layer.

Key changes vs v11:
  - Phase 2b: Load FactorCache quality factors for full 2020-2026 period
  - New "fqual" alpha component (percentile-ranked fundamental quality composite)
  - Phase 4a: Original 5-factor scan (24 combos, v11 baseline)
  - Phase 4b: 5-factor scan with qual → fqual replacement (direct A/B)
  - Phase 4c: 6-factor combos (both qual + fqual)
  - Phase 5 walkforward includes best from each set

Usage:
  uv run python3 research/etf_to_stock_beta_alpha/scripts/etf_to_stock_beta_alpha_v12_fund_quality.py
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

# ── Parameters (same as v11) ──
START = "2020-01-01"
END = "2026-06-30"
COMM = 0.0005
SLIP = 0.001
STAMP_DUTY = 0.0005
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
WINDOW = 20
CASH_PCT_THRESHOLD = 0.0
SRC_DIR = Path(__file__).resolve().parent

# ── Output ──
OUT = Path("data_cache/temp/research/beta_alpha_v12_fund_quality")
OUT.mkdir(parents=True, exist_ok=True)

# ── ETF definitions (same as v11) ──
ETF_CODES: dict[str, str] = {
    "510300.SH": "沪深300", "510050.SH": "上证50", "510500.SH": "中证500",
    "512100.SH": "中证1000", "159915.SZ": "创业板", "512880.SH": "证券",
    "512800.SH": "银行", "512200.SH": "房地产", "512690.SH": "酒",
    "159928.SZ": "消费", "512010.SH": "医药", "512170.SH": "医疗",
    "512760.SH": "芯片", "512480.SH": "半导体", "515700.SH": "新能源车",
    "515030.SH": "新能源车2", "515050.SH": "通信", "159980.SZ": "有色",
    "518880.SH": "黄金", "513100.SH": "纳指", "513500.SH": "标普500",
    "513050.SH": "中概互联网", "513180.SH": "恒生科技",
    "511010.SH": "国债", "511220.SH": "城投债", "511880.SH": "货币",
}
ETF2IND: dict[str, str | list[str]] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": ["食品饮料", "商贸零售", "家用电器"],
    "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}
BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH",
              "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
CASH_ETF = "511880.SH"

# ── Walkforward Folds (12 folds, same as v11) ──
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

# ── Beta weight grid (same as v11) ──
BETA_COMBOS = [
    (1.0, 0.0, 0.0, 0.0),  (0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0),  (0.0, 0.0, 0.0, 1.0),
    (0.7, 0.3, 0.0, 0.0),  (0.6, 0.0, 0.4, 0.0),
    (0.6, 0.0, 0.0, 0.4),  (0.0, 0.5, 0.5, 0.0),
    (0.0, 0.5, 0.0, 0.5),  (0.0, 0.0, 0.5, 0.5),
    (0.5, 0.3, 0.2, 0.0),  (0.5, 0.3, 0.0, 0.2),
    (0.5, 0.0, 0.3, 0.2),  (0.0, 0.4, 0.3, 0.3),
    (0.30, 0.25, 0.20, 0.25), (0.35, 0.15, 0.35, 0.15),
    (0.40, 0.30, 0.10, 0.20), (0.25, 0.25, 0.25, 0.25),
    (0.20, 0.40, 0.20, 0.20), (0.50, 0.20, 0.20, 0.10),
    (0.33, 0.33, 0.00, 0.34), (0.33, 0.00, 0.33, 0.34),
]
BETA_LABELS = ["mom", "vol", "volm", "trnd"]
BETA_FACTORS = ["momentum", "vol", "volume", "trend"]

# ── Alpha weight grids ──
# Phase 4a: original 5-factor (v11 baseline, qual = price-based close/SMA200)
ALPHA_COMBOS_V11 = [
    (1.0, 0.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 1.0),
    (0.6, 0.4, 0.0, 0.0, 0.0), (0.6, 0.0, 0.4, 0.0, 0.0),
    (0.6, 0.0, 0.0, 0.4, 0.0), (0.6, 0.0, 0.0, 0.0, 0.4),
    (0.0, 0.5, 0.0, 0.0, 0.5),
    (0.4, 0.3, 0.3, 0.0, 0.0), (0.4, 0.3, 0.0, 0.3, 0.0),
    (0.4, 0.0, 0.3, 0.3, 0.0), (0.4, 0.2, 0.2, 0.0, 0.2),
    (0.3, 0.3, 0.2, 0.0, 0.2),
    (0.30, 0.20, 0.20, 0.15, 0.15), (0.25, 0.15, 0.15, 0.15, 0.15),
    (0.35, 0.25, 0.20, 0.10, 0.10), (0.20, 0.20, 0.20, 0.20, 0.20),
    (0.35, 0.15, 0.15, 0.20, 0.15), (0.25, 0.25, 0.25, 0.15, 0.10),
    (0.30, 0.10, 0.20, 0.20, 0.20), (0.15, 0.30, 0.20, 0.15, 0.20),
    (0.20, 0.20, 0.15, 0.25, 0.20),
]

# Phase 4b: qual -> fqual replacement
# Same weights structure: mom, vol, volm, pos, fqual
ALPHA_LABELS_FQUAL = ["mom", "vol", "volm", "pos", "fqual"]

# Phase 4c: 6-factor combos (both qual + fqual)
# Labels: mom, vol, volm, pos, qual, fqual
ALPHA_COMBOS_MIXED = [
    (0.5, 0.0, 0.0, 0.0, 0.25, 0.25),   # Mom + both quality
    (0.6, 0.0, 0.0, 0.0, 0.0, 0.4),     # Mom + fqual only
    (0.0, 0.0, 0.0, 0.0, 0.5, 0.5),     # Pure quality (both)
    (0.17, 0.17, 0.17, 0.17, 0.16, 0.16), # Equal 6-way
    (0.4, 0.0, 0.0, 0.0, 0.3, 0.3),     # All quality + mom
    (0.25, 0.15, 0.15, 0.15, 0.15, 0.15), # Balanced multi
    (0.2, 0.1, 0.1, 0.0, 0.3, 0.3),     # Quality heavy
    (0.5, 0.0, 0.0, 0.0, 0.25, 0.25),   # Mom + price qual + fqual
]
ALPHA_LABELS_MIXED = ["mom", "vol", "volm", "pos", "qual", "fqual"]
ALPHA_FACTORS_MIXED = ["momentum", "vol", "volume", "position", "quality", "fqual"]

# v11 labels (for Phase 4a)
ALPHA_LABELS_V11 = ["mom", "vol", "volm", "pos", "qual"]
ALPHA_FACTORS_V11 = ["momentum", "vol", "volume", "position", "quality"]


# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions (same as v11)
# ═══════════════════════════════════════════════════════════════════════════════

def compute_roc_momentum(close: pd.DataFrame, window: int) -> pd.DataFrame:
    return close.pct_change(window).fillna(0)

def compute_volatility(close: pd.DataFrame, window: int) -> pd.DataFrame:
    log_ret = np.log(close / close.shift(1))
    return log_ret.rolling(window).std().fillna(0) * np.sqrt(250)

def compute_volume_ratio(volume: pd.DataFrame, window: int) -> pd.DataFrame:
    result = volume / volume.rolling(window).mean().replace(0, np.nan)
    return result.fillna(1.0).clip(0, 5)

def compute_trend_r2(close: pd.DataFrame, window: int) -> pd.DataFrame:
    n = len(close.index)
    x_idx = np.arange(n, dtype=float)
    result = close.copy() * np.nan
    for col in close.columns:
        vals = close[col].values
        col_idx = result.columns.get_loc(col)
        for i in range(window, n):
            y = vals[i - window:i]
            mask = np.isfinite(y)
            if mask.sum() < 5:
                continue
            y_clean = y[mask]
            x_clean = x_idx[i - window:i][mask]
            cx, cy = x_clean - x_clean.mean(), y_clean - y_clean.mean()
            denom = np.sum(cx ** 2) * np.sum(cy ** 2)
            if denom < 1e-12:
                continue
            r2 = (np.sum(cx * cy) ** 2) / denom
            result.iloc[i, col_idx] = r2
    return result.fillna(0)

def compute_price_position(close: pd.DataFrame, window: int) -> pd.DataFrame:
    high = close.rolling(window).max()
    low = close.rolling(window).min()
    return ((close - low) / (high - low).replace(0, np.nan)).fillna(0.5)

def compute_metrics(prices: pd.Series, bench: pd.Series | None = None) -> dict:
    rets = prices.pct_change().dropna()
    n = len(rets)
    ann_ret = (1 + rets.mean()) ** 252 - 1
    ann_vol = rets.std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    cum = prices.values
    dd = cum / np.maximum.accumulate(cum) - 1
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else np.inf
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_win = (monthly > 0).mean()
    ir = 0.0
    if bench is not None:
        brets = bench.pct_change().dropna()
        common = rets.index.intersection(brets.index)
        excess = rets.loc[common] - brets.loc[common]
        ir = excess.mean() / excess.std() * np.sqrt(252) if excess.std() > 0 else 0
    return {
        "ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe,
        "max_dd": max_dd, "calmar": calmar,
        "monthly_win": monthly_win, "n_months": len(monthly), "ir": ir,
    }

def run_pure_beta(ec, es, top_n=BETA_TOP_N, comm=COMM, slip=SLIP,
                  stamp=STAMP_DUTY, cash_threshold=CASH_PCT_THRESHOLD):
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates_set = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []
    cost_per_trade = comm * 2 + slip * 2 + stamp
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in ec.index and yesterday in ec.index:
                    p_t = ec.loc[today, item]
                    p_y = ec.loc[yesterday, item]
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
            nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
        if today in rebal_dates_set:
            scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
            valid = scores_t.dropna()
            if len(valid) == 0:
                positions = [(CASH_ETF, 1.0)]
                continue
            ranked = valid.sort_values(ascending=False)
            best = ranked.head(top_n)
            if ranked.iloc[0] < cash_threshold:
                positions = [(CASH_ETF, 1.0)]
                continue
            positions = [(code, 1.0 / len(best)) for code in best.index]
            nav.iloc[i] *= (1.0 - cost_per_trade)
    return nav

def run_beta_alpha(ec, es, sc, ss, ind2stocks, hb,
                   top_n=ALPHA_TOP_N, broad_top_n=BROAD_TOP_N,
                   comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                   cash_threshold=CASH_PCT_THRESHOLD):
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates_set = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []
    cost_per_stock = comm * 2 + slip * 2 + stamp
    cost_per_etf = comm * 2 + slip * 2
    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in ec.columns and today in ec.index and yesterday in ec.index:
                    p_t = ec.loc[today, item]
                    p_y = ec.loc[yesterday, item]
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
                elif item in sc.columns:
                    p_t = sc.loc[today, item] if today in sc.index else np.nan
                    p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
            nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)
        if today not in rebal_dates_set:
            continue
        scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
        valid_etf_scores = scores_t.dropna()
        if len(valid_etf_scores) == 0:
            positions = [(CASH_ETF, 1.0)]
            continue
        top_etfs = valid_etf_scores.sort_values(ascending=False).head(3).index.tolist()
        # PIT filter: only consider stocks in HS300 at this rebalance date
        y_str = str(yesterday)[:10]
        snap_dates = sorted(d for d in hb if d <= y_str)
        pit_members = hb.get(snap_dates[-1], set()) if snap_dates else set()
        selected_stocks = []
        for etf_code in top_etfs:
            if etf_code in BROAD_ETFS:
                if yesterday in ss.index:
                    all_scores_t = ss.loc[yesterday].dropna().sort_values(ascending=False)
                else:
                    all_scores_t = ss.loc[today].dropna().sort_values(ascending=False)
                for sym in all_scores_t.index:
                    if sym not in selected_stocks and sym in sc.columns and sym in pit_members:
                        selected_stocks.append(sym)
                        if len(selected_stocks) >= broad_top_n:
                            break
            elif etf_code in ETF2IND:
                industry = ETF2IND[etf_code]
                industry_stocks = []
                if isinstance(industry, list):
                    for ind in industry:
                        industry_stocks.extend(ind2stocks.get(ind, []))
                else:
                    industry_stocks = ind2stocks.get(industry, [])
                industry_stocks = [s for s in industry_stocks if s in pit_members and s in sc.columns]
                if yesterday in ss.index:
                    ind_scores = ss.loc[yesterday, [s for s in industry_stocks if s in ss.columns]].dropna()
                else:
                    ind_scores = ss.loc[today, [s for s in industry_stocks if s in ss.columns]].dropna()
                top_ind = ind_scores.sort_values(ascending=False).head(top_n).index.tolist()
                for sym in top_ind:
                    if sym not in selected_stocks and sym in sc.columns:
                        selected_stocks.append(sym)
            elif etf_code in FIXED_INCOME_ETFS:
                continue
            else:
                if etf_code not in selected_stocks:
                    selected_stocks.append(etf_code)
        if not selected_stocks:
            if yesterday in ss.index:
                all_scores_t = ss.loc[yesterday].dropna().sort_values(ascending=False)
            else:
                all_scores_t = ss.loc[today].dropna().sort_values(ascending=False)
            for sym in all_scores_t.index[:broad_top_n]:
                if sym in sc.columns and sym in pit_members:
                    selected_stocks.append(sym)
            if not selected_stocks:
                positions = [(CASH_ETF, 1.0)]
                continue
        stock_count = len([s for s in selected_stocks if s in sc.columns])
        etf_count = len([s for s in selected_stocks if s in ec.columns])
        weights = []
        for sym in selected_stocks:
            if sym in sc.columns:
                weights.append((sym, 1.0 / max(stock_count, 1)))
            elif sym in ec.columns:
                weights.append((sym, 1.0 / max(etf_count, 1)))
        positions = weights
        n = max(len(selected_stocks), 1)
        avg_cost = (stock_count * cost_per_stock + etf_count * cost_per_etf) / n
        nav.iloc[i] *= (1.0 - min(avg_cost, 0.02))
    return nav
def combo_name(labels, weights):
    parts = [f"{lbl}={w:.2f}" for lbl, w in zip(labels, weights) if w > 0.01]
    return " ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# NEW: Load Fundamental Quality from FactorCache
# ═══════════════════════════════════════════════════════════════════════════════

def load_fundamental_quality(start: str, end: str, stock_close: pd.DataFrame,
                              hs300_by_date: dict[str, set[str]]) -> pd.DataFrame:
    """Load fundamental quality factors from FactorCache and compute fqual.

    Returns DataFrame index=date, columns=symbol, values=percentile rank.
    Uses F_SCORE, ROA1, yoy_roe, altman_z, yoy_eps for composite quality.
    """
    print("\n  Loading FactorCache fundamental quality data...", flush=True)
    t0 = time.time()

    C = duckdb.connect()
    raw = C.execute(f"""
        SELECT date, UPPER(symbol) AS sym,
               COALESCE(F_SCORE, f_score) AS fscore,
               COALESCE(ROA1, roa1) AS roa1_val,
               yoy_roe, altman_z, yoy_eps
        FROM read_parquet('data_cache/factors/consolidated/202*/factors_*.parquet',
                          union_by_name=True)
        WHERE date >= '{start}' AND date <= '{end}'
    """).fetchdf()
    C.close()

    print(f"    Raw: {len(raw):,} rows, {raw.date.nunique()} dates, "
          f"{raw.sym.nunique()} symbols [{time.time()-t0:.0f}s]", flush=True)

    all_hs300 = set()
    for syms in hs300_by_date.values():
        all_hs300.update(syms)

    qual_cols = ['fscore', 'roa1_val', 'yoy_roe', 'altman_z', 'yoy_eps']
    dates_sorted = sorted(raw['date'].unique())

    all_ranks: dict[str, pd.Series] = {}
    for date_str in dates_sorted:
        mask = raw['date'] == date_str
        sub = raw.loc[mask, ['sym'] + qual_cols].copy()

        z_scores = []
        for col in qual_cols:
            vals = sub[col].values.astype(float)
            m = np.nanmean(vals)
            s = np.nanstd(vals)
            if s > 1e-10:
                z = (vals - m) / s
            else:
                z = np.zeros_like(vals)
            z[~np.isfinite(z)] = 0.0
            z_scores.append(z)

        n_avail = np.sum(np.isfinite(
            np.column_stack([sub[c].values for c in qual_cols])
        ), axis=1)
        composite = np.nansum(np.column_stack(z_scores), axis=1) / np.maximum(n_avail, 1)
        composite[~np.isfinite(composite)] = 0.0

        ranks = pd.Series(composite, index=sub['sym'].values).rank(pct=True)
        all_ranks[date_str] = ranks

    all_syms = sorted(all_hs300)
    qual_panel = pd.DataFrame(index=pd.DatetimeIndex(dates_sorted), columns=all_syms, dtype=float)
    for date_str, ranks in all_ranks.items():
        date_idx = pd.Timestamp(date_str)
        for sym, rank in ranks.items():
            if sym in qual_panel.columns:
                qual_panel.loc[date_idx, sym] = rank

    qual_panel = qual_panel.fillna(0.5)
    qual_panel = qual_panel.reindex(stock_close.index, method="ffill").fillna(0.5)

    print(f"    Quality panel: {qual_panel.shape} [{time.time()-t0:.0f}s]", flush=True)
    return qual_panel


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Load Data (same as v11)
# ═══════════════════════════════════════════════════════════════════════════════
t0 = time.time()
C = duckdb.connect()

print("=" * 70, flush=True)
print("Phase 1: Loading Data")
print("=" * 70, flush=True)

print("\nLoading ETF close data...", flush=True)
etf_codes_list = list(ETF_CODES.keys())
ec_str = ", ".join(repr(c) for c in etf_codes_list)
etf_close = C.execute(f"""
    SELECT UPPER(etf_code) AS symbol, date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE UPPER(etf_code) IN ({ec_str})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_close = etf_close.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)
print(f"  ETF close: {etf_close.shape} [{time.time()-t0:.0f}s]", flush=True)

print("Loading ETF volume data...", flush=True)
etf_volume = C.execute(f"""
    SELECT UPPER(etf_code) AS symbol, date::DATE AS date, volume
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE UPPER(etf_code) IN ({ec_str})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_volume = etf_volume.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="volume"
).sort_index().astype(float)
print(f"  ETF volume: {etf_volume.shape} [{time.time()-t0:.0f}s]", flush=True)

print("Loading industry data...", flush=True)
ind_df = C.execute("""
    SELECT DISTINCT UPPER(symbol) AS symbol, industry_l1
    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
""").fetchdf()
ind2stocks_full: dict[str, list[str]] = {}
for _, row in ind_df.iterrows():
    ind2stocks_full.setdefault(str(row["industry_l1"]), []).append(str(row["symbol"]))
print(f"  Industries: {len(ind2stocks_full)} [{time.time()-t0:.0f}s]", flush=True)

print("Loading HS300 PIT constituents...", flush=True)
hs300_snaps = C.execute("""
    SELECT date, UPPER(symbol) AS symbol
    FROM read_parquet('data_cache/market_data/snapshot/index_components/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH'
      AND date >= '2019-01-01'
""").fetchdf()
hs300_by_date: dict[str, set[str]] = {}
for _, row in hs300_snaps.iterrows():
    date_str = str(row["date"])[:10]
    hs300_by_date.setdefault(date_str, set()).add(str(row["symbol"]))
print(f"  PIT snapshots: {len(hs300_by_date)} dates [{time.time()-t0:.0f}s]", flush=True)

print("Loading stock close data...", flush=True)
chunk_size = 50
latest_snap = max(hs300_by_date.keys())
hs300_all = sorted(hs300_by_date[latest_snap])
stock_close_list = []
for i in range(0, len(hs300_all), chunk_size):
    chunk = hs300_all[i:i + chunk_size]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
          AND adjust = 'none'
    """).fetchdf()
    stock_close_list.append(chunk_df)
dfc = pd.concat(stock_close_list, ignore_index=True)
stock_close = dfc.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)

good_stocks = [s for s in stock_close.columns if stock_close[s].notna().sum() >= 250]
stock_close = stock_close[good_stocks]
print(f"  Stock close: {stock_close.shape} [{time.time()-t0:.0f}s]", flush=True)

print("Loading stock volume...", flush=True)
stock_vol_list = []
for i in range(0, len(stock_close.columns), chunk_size):
    chunk = list(stock_close.columns)[i:i + chunk_size]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
          AND adjust = 'none'
    """).fetchdf()
    stock_vol_list.append(chunk_df)
dfv = pd.concat(stock_vol_list, ignore_index=True)
stock_volume = dfv.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="volume"
).sort_index().astype(float)
stock_volume = stock_volume.reindex(columns=stock_close.columns).fillna(0)
print(f"  Stock volume: {stock_volume.shape} [{time.time()-t0:.0f}s]", flush=True)

stock_close = stock_close.reindex(etf_close.index, method="ffill")
stock_volume = stock_volume.reindex(etf_close.index, method="ffill").fillna(0)
bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]
print(f"\nData loading complete [{time.time()-t0:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Pre-compute Factor Components
# ═══════════════════════════════════════════════════════════════════════════════
t1 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 2: Pre-computing Factor Components")
print("=" * 70, flush=True)

print("  Computing Beta factor components...", flush=True)
beta_mom = compute_roc_momentum(etf_close, 10)
beta_mom += compute_roc_momentum(etf_close, 20)
beta_mom += compute_roc_momentum(etf_close, 60)
beta_mom /= 3.0
beta_mom_r = beta_mom.rank(axis=1, pct=True).fillna(0.5)

beta_vol_20 = compute_volatility(etf_close, 20)
beta_vol_60 = compute_volatility(etf_close, 60)
beta_vol_r = (
    beta_vol_20.rank(axis=1, pct=True, ascending=False) +
    beta_vol_60.rank(axis=1, pct=True, ascending=False)
) / 2.0
beta_vol_r = beta_vol_r.fillna(0.5)

beta_volr = compute_volume_ratio(etf_volume, 20)
beta_volr_r = beta_volr.rank(axis=1, pct=True).fillna(0.5)

beta_r2 = compute_trend_r2(etf_close, 20)
beta_r2_r = beta_r2.rank(axis=1, pct=True).fillna(0.5)

beta_components = {
    "momentum": beta_mom_r, "vol": beta_vol_r,
    "volume": beta_volr_r, "trend": beta_r2_r,
}

print("  Computing Alpha price-based components...", flush=True)
alpha_mom = compute_roc_momentum(stock_close, 5)
alpha_mom += compute_roc_momentum(stock_close, 10)
alpha_mom += compute_roc_momentum(stock_close, 20)
alpha_mom += compute_roc_momentum(stock_close, 60)
alpha_mom /= 4.0
alpha_mom_r = alpha_mom.rank(axis=1, pct=True).fillna(0.5)

alpha_vol_20 = compute_volatility(stock_close, 20)
alpha_vol_60 = compute_volatility(stock_close, 60)
alpha_vol_r = (
    alpha_vol_20.rank(axis=1, pct=True, ascending=False) +
    alpha_vol_60.rank(axis=1, pct=True, ascending=False)
) / 2.0
alpha_vol_r = alpha_vol_r.fillna(0.5)

alpha_volr = compute_volume_ratio(stock_volume, 20)
alpha_volr_r = alpha_volr.rank(axis=1, pct=True).fillna(0.5)

alpha_pos = compute_price_position(stock_close, 252)
alpha_pos_r = alpha_pos.rank(axis=1, pct=True).fillna(0.5)

sma200 = stock_close.rolling(200).mean()
alpha_qual = (stock_close / sma200).fillna(1.0)
alpha_qual_r = alpha_qual.rank(axis=1, pct=True).fillna(0.5)

alpha_components_v11 = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_qual_r,
}
print(f"  Price-based components done [{time.time()-t1:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2b: Load Fundamental Quality
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70, flush=True)
print("Phase 2b: Loading Fundamental Quality Factors")
print("=" * 70, flush=True)

alpha_fqual = load_fundamental_quality(START, END, stock_close, hs300_by_date)

# Components with fqual replacing price-based qual
alpha_components_fqual = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_fqual,
}

# Components with both qual + fqual (6 factors)
alpha_components_mixed = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_qual_r,
    "fqual": alpha_fqual,
}

print(f"  Phase 2 complete [{time.time()-t0:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Beta Factor Scan
# ═══════════════════════════════════════════════════════════════════════════════
t2 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 3: Beta Factor Scan")
print("=" * 70, flush=True)

beta_results = []
for i, weights in enumerate(BETA_COMBOS):
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index, method="ffill")
    nav = run_pure_beta(etf_close, composite, comm=COMM, slip=SLIP, stamp=STAMP_DUTY)
    metrics = compute_metrics(nav, bench_nav)
    beta_results.append({"idx": i, "weights": weights,
                         "name": combo_name(BETA_LABELS, weights), **metrics})

beta_df = pd.DataFrame(beta_results).sort_values("sharpe", ascending=False)
beta_df.to_csv(OUT / "beta_scan_results.csv", index=False)

print(f"\n  Beta Scan Top 5:")
print(f"  {'#':>3} {'Config':<40} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8}")
print(f"  {'-'*3} {'-'*40} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for i, row in beta_df.head(5).iterrows():
    print(f"  {row['idx']:>3} {row['name']:<40} {row['ann_ret']:>7.2%} "
          f"{row['sharpe']:>7.2f} {row['max_dd']:>7.2%} {row['calmar']:>7.2f}")

best_beta_weights = beta_df.iloc[0]["weights"]
best_beta_name = beta_df.iloc[0]["name"]
print(f"\n  Best Beta: {best_beta_name} (Sharpe={beta_df.iloc[0]['sharpe']:.3f})")
print(f"  Beta scan done [{time.time()-t2:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Alpha Factor Scans (3 sets)
# ═══════════════════════════════════════════════════════════════════════════════
t3 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 4: Alpha Factor Scans")
print("=" * 70, flush=True)

beta_composite_best = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
beta_composite_best = beta_composite_best.reindex(etf_close.index, method="ffill")


def run_alpha_scan(name, labels, factors, combos, components, out_file, hb=None):
    """Run alpha combo scan."""
    print(f"\n  --- Alpha Scan: {name} ({len(combos)} combos) ---", flush=True)
    results = []
    for i, weights in enumerate(combos):
        composite = sum(w * components[fac] for w, fac in zip(weights, factors))
        composite = composite.reindex(stock_close.index, method="ffill")
        nav = run_beta_alpha(
            etf_close, beta_composite_best,
            stock_close, composite, ind2stocks_full, hb,
            comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
        )
        metrics = compute_metrics(nav, bench_nav)
        results.append({
            "idx": i, "weights": weights,
            "name": combo_name(labels, weights), **metrics,
        })
    df = pd.DataFrame(results).sort_values("sharpe", ascending=False)
    df.to_csv(OUT / out_file, index=False)
    return df


# Phase 4a: v11 baseline (price-based qual)
alpha_v11 = run_alpha_scan(
    "v11 baseline", ALPHA_LABELS_V11, ALPHA_FACTORS_V11,
    ALPHA_COMBOS_V11, alpha_components_v11, "alpha_scan_v11.csv", hs300_by_date)

# Phase 4b: qual -> fqual replacement
alpha_fqual = run_alpha_scan(
    "fqual replacement", ALPHA_LABELS_FQUAL, ALPHA_FACTORS_V11,
    ALPHA_COMBOS_V11, alpha_components_fqual, "alpha_scan_fqual.csv", hs300_by_date)

# Phase 4c: mixed 6-factor
alpha_mixed = run_alpha_scan(
    "mixed 6-factor", ALPHA_LABELS_MIXED, ALPHA_FACTORS_MIXED,
    ALPHA_COMBOS_MIXED, alpha_components_mixed, "alpha_scan_mixed.csv", hs300_by_date)

print(f"\n  Alpha scans done [{time.time()-t3:.0f}s]", flush=True)

# Print comparison
for label, df in [("v11 (price qual)", alpha_v11), ("fqual (fund qual)", alpha_fqual),
                  ("mixed 6-factor", alpha_mixed)]:
    if len(df) > 0:
        best = df.iloc[0]
        print(f"  Best {label}: {best['name']:<35} Sharpe={best['sharpe']:.3f} "
              f"AnnRet={best['ann_ret']:.2%} MaxDD={best['max_dd']:.2%}")

best_alpha_v11 = alpha_v11.iloc[0]
best_alpha_fqual = alpha_fqual.iloc[0]
best_alpha_mixed = alpha_mixed.iloc[0] if len(alpha_mixed) > 0 else None


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Walkforward Validation
# ═══════════════════════════════════════════════════════════════════════════════
t4 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 5: Walkforward Validation")
print("=" * 70, flush=True)

# Build composite scores for walkforward
wf_configs = []

# Beta top 3
for rank in range(min(3, len(beta_df))):
    row = beta_df.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index, method="ffill")
    wf_configs.append((f"beta_top{rank+1}_{row['name'][:20]}", composite, None, "beta", None))

# BA top 3 from v11
best_beta_composite = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
best_beta_composite = best_beta_composite.reindex(etf_close.index, method="ffill")

for rank in range(min(3, len(alpha_v11))):
    row = alpha_v11.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_v11[fac] for w, fac in zip(weights, ALPHA_FACTORS_V11))
    composite = composite.reindex(stock_close.index, method="ffill")
    wf_configs.append((f"v11_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", ALPHA_FACTORS_V11))

# BA top 3 from fqual scan
for rank in range(min(3, len(alpha_fqual))):
    row = alpha_fqual.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_fqual[fac] for w, fac in zip(weights, ALPHA_FACTORS_V11))
    composite = composite.reindex(stock_close.index, method="ffill")
    wf_configs.append((f"fqual_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", ALPHA_FACTORS_V11))

# BA top 2 from mixed 6-factor
for rank in range(min(2, len(alpha_mixed))):
    row = alpha_mixed.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_mixed[fac] for w, fac in zip(weights, ALPHA_FACTORS_MIXED))
    composite = composite.reindex(stock_close.index, method="ffill")
    wf_configs.append((f"mixed_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba_mixed", ALPHA_FACTORS_MIXED))

# v7 references
v7_beta_comp = sum(
    w * beta_components[fac]
    for w, fac in zip((0.30, 0.25, 0.20, 0.25), BETA_FACTORS)
)
v7_beta_comp = v7_beta_comp.reindex(etf_close.index, method="ffill")
v7_alpha_comp = sum(
    w * alpha_components_v11[fac]
    for w, fac in zip((0.30, 0.20, 0.20, 0.15, 0.15), ALPHA_FACTORS_V11)
)
v7_alpha_comp = v7_alpha_comp.reindex(stock_close.index, method="ffill")
wf_configs.append(("v7_pure_beta_ref", v7_beta_comp, None, "beta", None))
wf_configs.append(("v7_beta_alpha_ref", v7_beta_comp, v7_alpha_comp, "ba", ALPHA_FACTORS_V11))

# HS300 bench
wf_configs.append(("HS300_bench", None, None, "bench", None))

for cost_label, stamp in [("wostamp", 0.0), ("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost model: {cost_label} (stamp={stamp:.1%}) ===", flush=True)

    wf_data = {}
    for cfg_label, etf_sc, stock_sc_val, strat_type, alpha_factors in wf_configs:
        if strat_type == "bench":
            wf_data[cfg_label] = {"agg": compute_metrics(bench_nav), "folds": []}
            continue

        oos_rets_list = []
        fold_results = []

        for fold_idx, (fs, fe) in enumerate(FOLDS):
            if strat_type == "beta":
                local_nav = run_pure_beta(
                    etf_close.loc[fs:fe], etf_sc.loc[fs:fe], stamp=stamp,
                )
            else:
                fold_sym_set = set()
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
                ss_fold = stock_sc_val.loc[fs:fe].copy()
                if fold_sym_set:
                    keep = [s for s in sc_fold.columns if s in fold_sym_set]
                    drop = [s for s in sc_fold.columns if s not in fold_sym_set]
                    if drop:
                        sc_fold[drop] = np.nan
                        ss_fold[drop] = np.nan
                    if len(keep) < 50:
                        sc_fold = sc_fold[keep] if len(keep) > 0 else sc_fold
                        ss_fold = ss_fold[keep] if len(keep) > 0 else ss_fold

                fold_inds = C.execute("""
                    SELECT DISTINCT UPPER(symbol) AS symbol, industry_l1
                    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
                """).fetchdf()
                fold_ind2stocks = {}
                for _, r in fold_inds.iterrows():
                    s = str(r["symbol"]).upper()
                    ind = str(r["industry_l1"])
                    if fold_sym_set and s not in fold_sym_set:
                        continue
                    fold_ind2stocks.setdefault(ind, []).append(s)

                local_nav = run_beta_alpha(
                    etf_close.loc[fs:fe], etf_sc.loc[fs:fe],
                    sc_fold, ss_fold, fold_ind2stocks, hs300_by_date,
                    stamp=stamp,
                )

            bench_fold = bench_nav.loc[fs:fe]
            if len(local_nav) > 1:
                m = compute_metrics(local_nav, bench_fold)
                fold_results.append({
                    "fold": fold_idx + 1, "period": f"{fs}->{fe}",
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

    print(f"\n    Walk-Forward OOS ({cost_label}):")
    print(f"    {'Config':<45} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
    print(f"    {'-'*45} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cfg_label, wd in sorted(wf_data.items(), key=lambda x: x[1]["agg"]["sharpe"], reverse=True):
        m = wd["agg"]
        print(f"    {cfg_label:<45} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir', 0):>7.2f}")
    if "HS300_bench" in wf_data:
        bm = wf_data["HS300_bench"]["agg"]
        print(f"    {'HS300_bench':<45} {bm['ann_ret']:>7.2%} {bm['sharpe']:>7.2f} "
              f"{bm['max_dd']:>7.2%} {'-':>8}")

    wf_out = {}
    for cfg_label, wd in wf_data.items():
        wf_out[cfg_label] = {"oos_aggregated": wd["agg"], "folds": wd.get("folds", [])}
    with open(OUT / f"result_{cost_label}.json", "w") as f:
        json.dump(wf_out, f, indent=2, ensure_ascii=False)


C.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6: Summary
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70, flush=True)
print("SUMMARY")
print("=" * 70, flush=True)

print(f"\n  Best Beta: {best_beta_name} (weights={best_beta_weights})")
print(f"    Full-period Sharpe={beta_df.iloc[0]['sharpe']:.3f} "
      f"AnnRet={beta_df.iloc[0]['ann_ret']:.2%}")

print(f"\n  Best v11 Alpha (price qual): {best_alpha_v11['name']}")
print(f"    Full-period Sharpe={best_alpha_v11['sharpe']:.3f} "
      f"AnnRet={best_alpha_v11['ann_ret']:.2%} MaxDD={best_alpha_v11['max_dd']:.2%}")

print(f"\n  Best fqual Alpha (fund qual): {best_alpha_fqual['name']}")
print(f"    Full-period Sharpe={best_alpha_fqual['sharpe']:.3f} "
      f"AnnRet={best_alpha_fqual['ann_ret']:.2%} MaxDD={best_alpha_fqual['max_dd']:.2%}")

if best_alpha_mixed is not None:
    print(f"\n  Best mixed Alpha (both qual): {best_alpha_mixed['name']}")
    print(f"    Full-period Sharpe={best_alpha_mixed['sharpe']:.3f} "
          f"AnnRet={best_alpha_mixed['ann_ret']:.2%} MaxDD={best_alpha_mixed['max_dd']:.2%}")

print(f"\n  Walkforward (w/ stamp duty):")
try:
    with open(OUT / "result_wstamp.json") as f:
        wf_r = json.load(f)
    for cfg, data in sorted(wf_r.items(), key=lambda x: x[1]["oos_aggregated"]["sharpe"], reverse=True):
        m = data["oos_aggregated"]
        print(f"    {cfg:<45} Sharpe={m['sharpe']:.3f} AnnRet={m['ann_ret']:.2%} "
              f"MaxDD={m['max_dd']:.2%} IR={m.get('ir', 0):.3f}")
except FileNotFoundError:
    print("    (not yet saved)")

print(f"\n  Total time: {time.time()-t0:.0f}s", flush=True)
print(f"  Output: {OUT}/", flush=True)
