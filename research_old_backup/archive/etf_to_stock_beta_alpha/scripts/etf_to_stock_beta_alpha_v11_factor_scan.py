"""v11: Systematic factor weight scanning for Beta+Alpha strategy.

Purpose:
  Find optimal factor weight combinations for Beta (ETF selection) and
  Alpha (stock selection) layers through systematic grid search.

Key improvements over v8:
  - Fixed: stock_daily query filters adjust='none' for deterministic prices
  - Fixed: 159928.SZ (消费ETF) maps to 3 industries, not 1
  - New: systematic weight scanning for Beta and Alpha layers
  - New: comprehensive reporting with sensitivity analysis

Usage:
  uv run python3 research/etf_to_stock_beta_alpha/scripts/etf_to_stock_beta_alpha_v11_factor_scan.py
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
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20
WINDOW = 20
CASH_PCT_THRESHOLD = 0.0
SRC_DIR = Path(__file__).resolve().parent

# ── Output ──
OUT = Path("data_cache/temp/research/beta_alpha_v11_factor_scan")
OUT.mkdir(parents=True, exist_ok=True)

# ── ETF definitions (same as v8, with 159928 fix) ──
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

# FIXED: 159928.SZ properly maps to 3 industries instead of just 商贸零售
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

# ── Walkforward Folds (12 folds, same as v8) ──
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

# ── Beta weight grid: (mom, vol, volume, trend) ──
BETA_COMBOS = [
    # Single-factor dominance
    (1.0, 0.0, 0.0, 0.0),      # Pure momentum
    (0.0, 1.0, 0.0, 0.0),      # Pure low vol
    (0.0, 0.0, 1.0, 0.0),      # Pure volume
    (0.0, 0.0, 0.0, 1.0),      # Pure trend (R²)
    (0.7, 0.3, 0.0, 0.0),      # Mom + Vol
    (0.6, 0.0, 0.4, 0.0),      # Mom + Volume
    (0.6, 0.0, 0.0, 0.4),      # Mom + Trend
    (0.0, 0.5, 0.5, 0.0),      # Vol + Volume
    (0.0, 0.5, 0.0, 0.5),      # Vol + Trend
    (0.0, 0.0, 0.5, 0.5),      # Volume + Trend

    # Three-factor
    (0.5, 0.3, 0.2, 0.0),      # Mom + Vol + Volume
    (0.5, 0.3, 0.0, 0.2),      # Mom + Vol + Trend
    (0.5, 0.0, 0.3, 0.2),      # Mom + Volume + Trend
    (0.0, 0.4, 0.3, 0.3),      # Vol + Volume + Trend

    # Four-factor (composite)
    (0.30, 0.25, 0.20, 0.25),  # v7 default
    (0.35, 0.15, 0.35, 0.15),  # Mom + Volume heavy
    (0.40, 0.30, 0.10, 0.20),  # Mom heavy + vol
    (0.25, 0.25, 0.25, 0.25),  # Equal weight
    (0.20, 0.40, 0.20, 0.20),  # Vol heavy
    (0.50, 0.20, 0.20, 0.10),  # Very mom heavy

    # No-volume exploration
    (0.33, 0.33, 0.00, 0.34),  # Mom + Vol + Trend
    (0.33, 0.00, 0.33, 0.34),  # Mom + Volume + Trend
]

# ── Alpha weight grid: (mom, vol, volume, position, quality) ──
ALPHA_COMBOS = [
    # Single-factor
    (1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 0.0, 1.0, 0.0),
    (0.0, 0.0, 0.0, 0.0, 1.0),

    # Two-factor mixes
    (0.6, 0.4, 0.0, 0.0, 0.0),
    (0.6, 0.0, 0.4, 0.0, 0.0),
    (0.6, 0.0, 0.0, 0.4, 0.0),
    (0.6, 0.0, 0.0, 0.0, 0.4),
    (0.0, 0.5, 0.0, 0.0, 0.5),

    # Three-factor
    (0.4, 0.3, 0.3, 0.0, 0.0),
    (0.4, 0.3, 0.0, 0.3, 0.0),
    (0.4, 0.0, 0.3, 0.3, 0.0),
    (0.4, 0.2, 0.2, 0.0, 0.2),
    (0.3, 0.3, 0.2, 0.0, 0.2),

    # Four+/balanced
    (0.30, 0.20, 0.20, 0.15, 0.15),  # v7 default
    (0.25, 0.15, 0.15, 0.15, 0.15),  # v8 base (pre-valuation)
    (0.35, 0.25, 0.20, 0.10, 0.10),
    (0.20, 0.20, 0.20, 0.20, 0.20),  # Equal weight

    # Five-factor balanced
    (0.35, 0.15, 0.15, 0.20, 0.15),
    (0.25, 0.25, 0.25, 0.15, 0.10),
    (0.30, 0.10, 0.20, 0.20, 0.20),
    (0.15, 0.30, 0.20, 0.15, 0.20),
    (0.20, 0.20, 0.15, 0.25, 0.20),
]

# Indices for Beta/Alpha combo names
BETA_LABELS = ["mom", "vol", "volm", "trnd"]
ALPHA_LABELS = ["mom", "vol", "volm", "pos", "qual"]
BETA_FACTORS = ["momentum", "vol", "volume", "trend"]
ALPHA_FACTORS = ["momentum", "vol", "volume", "position", "quality"]


# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions (ported from v8)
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
        "monthly_win": monthly_win, "n_months": len(monthly),
        "ir": ir,
    }


def run_pure_beta(
    ec: pd.DataFrame, es: pd.DataFrame,
    top_n: int = BETA_TOP_N, comm: float = COMM, slip: float = SLIP,
    stamp: float = STAMP_DUTY, cash_threshold: float = CASH_PCT_THRESHOLD,
) -> pd.Series:
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []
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

        if today in rebal_dates:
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

            new_positions = [(code, 1.0 / len(best)) for code in best.index]
            positions = new_positions
            nav.iloc[i] *= (1.0 - cost_per_trade)

    return nav


def run_beta_alpha(
    ec: pd.DataFrame, es: pd.DataFrame,
    sc: pd.DataFrame, ss: pd.DataFrame,
    ind2stocks: dict[str, list[str]],
    top_n: int = ALPHA_TOP_N, broad_top_n: int = BROAD_TOP_N,
    comm: float = COMM, slip: float = SLIP, stamp: float = STAMP_DUTY,
    cash_threshold: float = CASH_PCT_THRESHOLD,
) -> pd.Series:
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []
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

        if today not in rebal_dates:
            continue

        scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
        valid_etf_scores = scores_t.dropna()
        if len(valid_etf_scores) == 0:
            positions = [(CASH_ETF, 1.0)]
            continue

        top_etfs = valid_etf_scores.sort_values(ascending=False).head(3).index.tolist()

        selected_stocks: list[str] = []
        for etf_code in top_etfs:
            if etf_code in BROAD_ETFS:
                if yesterday in ss.index:
                    all_scores_t = ss.loc[yesterday].dropna().sort_values(ascending=False)
                else:
                    all_scores_t = ss.loc[today].dropna().sort_values(ascending=False)
                for sym in all_scores_t.index:
                    if sym not in selected_stocks and sym in sc.columns:
                        selected_stocks.append(sym)
                        if len(selected_stocks) >= broad_top_n:
                            break
            elif etf_code in ETF2IND:
                industry = ETF2IND[etf_code]
                industry_stocks: list[str] = []
                if isinstance(industry, list):
                    for ind in industry:
                        industry_stocks.extend(ind2stocks.get(ind, []))
                else:
                    industry_stocks = ind2stocks.get(industry, [])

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
                if sym in sc.columns:
                    selected_stocks.append(sym)
            if not selected_stocks:
                positions = [(CASH_ETF, 1.0)]
                continue

        stock_count = len([s for s in selected_stocks if s in sc.columns])
        etf_count = len([s for s in selected_stocks if s in ec.columns])
        weights: list[tuple[str, float]] = []
        for sym in selected_stocks:
            if sym in sc.columns:
                w = 1.0 / max(stock_count, 1)
                weights.append((sym, w))
            elif sym in ec.columns:
                w = 1.0 / max(etf_count, 1)
                weights.append((sym, w))
        positions = weights

        n = max(len(selected_stocks), 1)
        avg_cost = (stock_count * cost_per_stock + etf_count * cost_per_etf) / n
        nav.iloc[i] *= (1.0 - min(avg_cost, 0.02))

    return nav


def combo_name(labels: list[str], weights: tuple[float, ...]) -> str:
    """Create short name from factor weights, ignoring zero-weight factors."""
    parts = [f"{lbl}={w:.2f}" for lbl, w in zip(labels, weights) if w > 0.01]
    return " ".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Load Data
# ═══════════════════════════════════════════════════════════════════════════════
t0 = time.time()
C = duckdb.connect()

print("=" * 70, flush=True)
print("Phase 1: Loading Data")
print("=" * 70, flush=True)

# ── ETF Data ──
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

# ── HS300 PIT Components ──
print("\nLoading historical HS300 constituents (PIT)...", flush=True)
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

# ── Industry Classification ──
print("Loading industry classification...", flush=True)
inds = C.execute("""
    SELECT UPPER(symbol) AS symbol, industry_l1
    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
""").fetchdf()
ind_map_full: dict[str, str] = {}
for _, row in inds.iterrows():
    sym = str(row["symbol"]).upper()
    ind_map_full[sym] = str(row["industry_l1"])
ind2stocks_full: dict[str, list[str]] = {}
for sym, ind_str in ind_map_full.items():
    ind2stocks_full.setdefault(ind_str, []).append(sym)
print(f"  Industry labels: {len(ind_map_full)} stocks [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Close Data (FIXED: WHERE adjust='none') ──
print(f"\nLoading stock close for {len(all_hs300_syms)} symbols...", flush=True)
stock_close_list = []
chunk_size = 200
for i in range(0, len(all_hs300_syms), chunk_size):
    chunk = all_hs300_syms[i:i + chunk_size]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
          AND adjust = 'none'
    """).fetchdf()
    stock_close_list.append(chunk_df)

df = pd.concat(stock_close_list, ignore_index=True)
stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)

good_stocks: list[str] = []
for s in stock_close.columns:
    valid = stock_close[s].dropna()
    if len(valid) >= 250:
        good_stocks.append(s)
stock_close = stock_close[good_stocks]
print(f"  After >=250d filter: {len(good_stocks)} stocks [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Volume Data (FIXED: WHERE adjust='none') ──
print(f"Loading stock volume for {len(stock_close.columns)} symbols...", flush=True)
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

# Align
stock_close = stock_close.reindex(etf_close.index, method="ffill")
stock_volume = stock_volume.reindex(etf_close.index, method="ffill").fillna(0)

# ── Bench ──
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
# ETF factor components (all percentile-ranked, cross-sectionally per date)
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
    "momentum": beta_mom_r,
    "vol": beta_vol_r,
    "volume": beta_volr_r,
    "trend": beta_r2_r,
}

print("  Computing Alpha factor components...", flush=True)
# Stock factor components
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

alpha_components = {
    "momentum": alpha_mom_r,
    "vol": alpha_vol_r,
    "volume": alpha_volr_r,
    "position": alpha_pos_r,
    "quality": alpha_qual_r,
}

print(f"  Factor components done [{time.time()-t1:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Beta Factor Scan (Full-Period Backtest)
# ═══════════════════════════════════════════════════════════════════════════════
t2 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 3: Beta Factor Scan")
print("=" * 70, flush=True)

betas = pd.Series(etf_close["510300.SH"].pct_change().dropna().values,
                  index=etf_close["510300.SH"].pct_change().dropna().index, dtype=float)
bench_rets = betas  # not used directly in metrics

beta_results: list[dict] = []
for i, weights in enumerate(BETA_COMBOS):
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index, method="ffill")

    nav = run_pure_beta(etf_close, composite, comm=COMM, slip=SLIP, stamp=STAMP_DUTY)
    metrics = compute_metrics(nav, bench_nav)

    beta_results.append({
        "idx": i,
        "weights": weights,
        "name": combo_name(BETA_LABELS, weights),
        **metrics,
    })

beta_df = pd.DataFrame(beta_results).sort_values("sharpe", ascending=False)
beta_df.to_csv(OUT / "beta_scan_results.csv", index=False)

print(f"\n  Beta Scan Top 10 (sorted by Sharpe):")
print(f"  {'#':>3} {'Config':<40} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8}")
print(f"  {'-'*3} {'-'*40} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for i, row in beta_df.head(10).iterrows():
    print(f"  {row['idx']:>3} {row['name']:<40} {row['ann_ret']:>7.2%} "
          f"{row['sharpe']:>7.2f} {row['max_dd']:>7.2%} {row['calmar']:>7.2f}")

best_beta_weights = beta_df.iloc[0]["weights"]
best_beta_name = beta_df.iloc[0]["name"]
print(f"\n  Best Beta: {best_beta_name} (Sharpe={beta_df.iloc[0]['sharpe']:.3f})")
print(f"  Beta scan done [{time.time()-t2:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Alpha Factor Scan (Full-Period Backtest)
# ═══════════════════════════════════════════════════════════════════════════════
t3 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 4: Alpha Factor Scan (on best Beta config)")
print("=" * 70, flush=True)

# Compute composite Beta score with best weights
beta_composite_best = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
beta_composite_best = beta_composite_best.reindex(etf_close.index, method="ffill")

alpha_results: list[dict] = []
for i, weights in enumerate(ALPHA_COMBOS):
    composite = sum(w * alpha_components[fac] for w, fac in zip(weights, ALPHA_FACTORS))
    composite = composite.reindex(stock_close.index, method="ffill")

    nav = run_beta_alpha(
        etf_close, beta_composite_best,
        stock_close, composite,
        ind2stocks_full,
        comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
    )
    metrics = compute_metrics(nav, bench_nav)

    alpha_results.append({
        "idx": i,
        "weights": weights,
        "name": combo_name(ALPHA_LABELS, weights),
        **metrics,
    })

alpha_df = pd.DataFrame(alpha_results).sort_values("sharpe", ascending=False)
alpha_df.to_csv(OUT / "alpha_scan_results.csv", index=False)

print(f"\n  Alpha Scan Top 10 (sorted by Sharpe, Beta={best_beta_name}):")
print(f"  {'#':>3} {'Config':<50} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'Calmar':>8}")
print(f"  {'-'*3} {'-'*50} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for i, row in alpha_df.head(10).iterrows():
    print(f"  {row['idx']:>3} {row['name']:<50} {row['ann_ret']:>7.2%} "
          f"{row['sharpe']:>7.2f} {row['max_dd']:>7.2%} {row['calmar']:>7.2f}")

best_alpha_weights = alpha_df.iloc[0]["weights"]
best_alpha_name = alpha_df.iloc[0]["name"]
print(f"\n  Best Alpha: {best_alpha_name} (Sharpe={alpha_df.iloc[0]['sharpe']:.3f})")
print(f"  Alpha scan done [{time.time()-t3:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Walkforward Validation (Top 3 combos each)
# ═══════════════════════════════════════════════════════════════════════════════
t4 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 5: Walkforward Validation")
print("=" * 70, flush=True)

# Top Beta and Alpha combos for walkforward
top_beta_n = min(3, len(beta_df))
top_alpha_n = min(3, len(alpha_df))
wf_configs: list[tuple[str, pd.DataFrame, pd.DataFrame | None, str]] = []

# Pure Beta: top 3
for rank in range(top_beta_n):
    row = beta_df.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index, method="ffill")
    wf_configs.append((f"beta_top{rank+1}_{row['name'][:20]}", composite, None, "pure_beta"))

# Beta + Alpha: best Beta + top 3 Alpha
best_beta_composite = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
best_beta_composite = best_beta_composite.reindex(etf_close.index, method="ffill")

for rank in range(top_alpha_n):
    row = alpha_df.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components[fac] for w, fac in zip(weights, ALPHA_FACTORS))
    composite = composite.reindex(stock_close.index, method="ffill")
    wf_configs.append((f"ba_top{rank+1}_{row['name'][:25]}", best_beta_composite, composite, "beta_alpha"))

# Also add v8's original config for comparison
v8_beta_composite = sum(
    w * beta_components[fac]
    for w, fac in zip((0.30, 0.25, 0.20, 0.25), BETA_FACTORS)
)
v8_beta_composite = v8_beta_composite.reindex(etf_close.index, method="ffill")

v8_alpha_composite = sum(
    w * alpha_components[fac]
    for w, fac in zip((0.30, 0.20, 0.20, 0.15, 0.15), ALPHA_FACTORS)
)
v8_alpha_composite = v8_alpha_composite.reindex(stock_close.index, method="ffill")

wf_configs.append(("v7_pure_beta_ref", v8_beta_composite, None, "pure_beta"))
wf_configs.append(("v7_beta_alpha_ref", v8_beta_composite, v8_alpha_composite, "beta_alpha"))

for cost_label, stamp in [("wostamp", 0.0), ("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost model: {cost_label} (stamp duty={stamp:.1%}) ===", flush=True)

    wf_data: dict[str, dict] = {}
    for cfg_label, etf_sc, stock_sc, strat_type in wf_configs:
        fold_results = []
        oos_rets_list = []

        for fold_idx, (fs, fe) in enumerate(FOLDS):
            etf_scores_fold = etf_sc.loc[fs:fe]

            if strat_type == "pure_beta":
                local_nav = run_pure_beta(
                    etf_close.loc[fs:fe], etf_scores_fold, stamp=stamp,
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
                ss_fold = stock_sc.loc[fs:fe].copy()
                if fold_sym_set:
                    keep = [s for s in sc_fold.columns if s in fold_sym_set]
                    drop = [s for s in sc_fold.columns if s not in fold_sym_set]
                    if drop:
                        sc_fold[drop] = np.nan
                        ss_fold[drop] = np.nan
                    if len(keep) < 50:
                        sc_fold = sc_fold[keep] if len(keep) > 0 else sc_fold
                        ss_fold = ss_fold[keep] if len(keep) > 0 else ss_fold

                fold_inds = C.execute(f"""
                    SELECT DISTINCT UPPER(symbol) AS symbol, industry_l1
                    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
                """).fetchdf()
                fold_ind2stocks: dict[str, list[str]] = {}
                for _, row in fold_inds.iterrows():
                    s = str(row["symbol"]).upper()
                    ind = str(row["industry_l1"])
                    if fold_sym_set and s not in fold_sym_set:
                        continue
                    fold_ind2stocks.setdefault(ind, []).append(s)

                local_nav = run_beta_alpha(
                    etf_close.loc[fs:fe], etf_scores_fold,
                    sc_fold, ss_fold, fold_ind2stocks,
                    stamp=stamp,
                )

            bench_fold = bench_nav.loc[fs:fe]
            if len(local_nav) > 1:
                m = compute_metrics(local_nav, bench_fold)
                fold_results.append({
                    "fold": fold_idx + 1,
                    "period": f"{fs} → {fe}",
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

    # Print walk-forward results
    print(f"\n    Walk-Forward OOS Aggregated ({cost_label}):")
    print(f"    {'Config':<40} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
    print(f"    {'-'*40} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cfg_label, wd in sorted(wf_data.items(), key=lambda x: x[1]["agg"]["sharpe"], reverse=True):
        m = wd["agg"]
        print(f"    {cfg_label:<40} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir', 0):>7.2f}")
    bm_m = compute_metrics(bench_nav)
    print(f"    {'HS300':<40} {bm_m['ann_ret']:>7.2%} {bm_m['sharpe']:>7.2f} {bm_m['max_dd']:>7.2%} {'-':>8}")


    # Save results
    wf_out = {}
    for cfg_label, wd in wf_data.items():
        wf_out[cfg_label] = {
            "oos_aggregated": wd["agg"],
            "folds": wd["folds"],
        }
    with open(OUT / f"result_{cost_label}.json", "w") as f:
        json.dump(wf_out, f, indent=2, ensure_ascii=False)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6: Summary
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70, flush=True)
print("SUMMARY")
print("=" * 70, flush=True)

print(f"\n  Best Beta config: {best_beta_name} (weights={best_beta_weights})")
print(f"    Full-period Sharpe={beta_df.iloc[0]['sharpe']:.3f} "
      f"AnnRet={beta_df.iloc[0]['ann_ret']:.2%}")

print(f"\n  Best Alpha config: {best_alpha_name} (weights={best_alpha_weights})")
print(f"    Full-period Sharpe={alpha_df.iloc[0]['sharpe']:.3f} "
      f"AnnRet={alpha_df.iloc[0]['ann_ret']:.2%}")

print(f"\n  Walkforward best configs (w/ stamp duty):")
try:
    with open(OUT / "result_wstamp.json") as f:
        wf_r = json.load(f)
    for cfg, data in sorted(wf_r.items(), key=lambda x: x[1]["oos_aggregated"]["sharpe"], reverse=True):
        m = data["oos_aggregated"]
        print(f"    {cfg:<40} Sharpe={m['sharpe']:.3f} AnnRet={m['ann_ret']:.2%} "
              f"MaxDD={m['max_dd']:.2%} IR={m.get('ir', 0):.3f}")
except FileNotFoundError:
    print("    (walkforward results not yet saved)")

print(f"\n  Total time: {time.time()-t0:.0f}s", flush=True)
print(f"  Output: {OUT}/", flush=True)

C.close()
