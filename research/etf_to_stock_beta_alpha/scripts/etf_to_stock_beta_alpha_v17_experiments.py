"""v17: VPT grid scan + multi-window VPT + stock RSRS + category diversification.

Key experiments:
1. VPT weight grid search (v14 direction): grid Mom(0.3-0.7) × VPT(0.3-0.7)
2. Multi-window VPT: VPT(10d,20d,60d) instead of cumulative
3. Stock-level RSRS-like: close/high ratio as trend strength
4. Beta forced diversification: pick top-1 from each ETF category

Adds new experiments but reuses v13's data loading and core functions.
"""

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
OUT = Path("data_cache/temp/research/beta_alpha_v17_experiments")
OUT.mkdir(parents=True, exist_ok=True)

# ── ETF definitions ──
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

# ETF category groups for forced diversification
ETF_CATEGORIES: dict[str, list[str]] = {
    "broad": ["510300.SH", "510050.SH", "510500.SH", "512100.SH", "159915.SZ"],
    "finance": ["512880.SH", "512800.SH", "512200.SH"],
    "consumer": ["512690.SH", "159928.SZ"],
    "health": ["512010.SH", "512170.SH"],
    "tech": ["512760.SH", "512480.SH", "515050.SH"],
    "auto": ["515700.SH", "515030.SH"],
    "commodity": ["159980.SZ", "518880.SH"],
    "global": ["513100.SH", "513500.SH", "513050.SH", "513180.SH"],
    "fixed_income": ["511010.SH", "511220.SH", "511880.SH"],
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

# ── Walkforward Folds ──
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

# ── Beta weight grid ──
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

# Phase 1a: VPT weight grid (Mom vs VPT)
# Grid: mom from 0.3 to 0.7, vpt from 0.3 to 0.7, step 0.1
VPT_GRID_COMBOS = []
for m in range(30, 75, 5):
    v = 100 - m
    VPT_GRID_COMBOS.append((m/100.0, 0.0, 0.0, 0.0, v/100.0))
VPT_GRID_LABELS = ["mom", "vol", "volm", "pos", "vpt"]

# Phase 1b: Multi-window VPT (only if better than single-window)
# Three VPT windows: 10d, 20d, 60d
VPT_MW_COMBOS = [
    (0.5, 0.0, 0.0, 0.0, 0.5),  # mom + vpt10
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0),  # mom + vpt20
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),  # mom + vpt60
    (0.5, 0.0, 0.0, 0.0, 0.33, 0.33, 0.34),  # mom + all3 vpt equal
    (0.6, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0),  # mom + vpt10 heavy
    (0.6, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0),  # mom + vpt20 heavy
    (0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4),  # mom + vpt60 heavy
    (0.4, 0.0, 0.0, 0.0, 0.3, 0.3, 0.0),  # mom + vpt10 + vpt20
    (0.4, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3),  # mom + vpt20 + vpt60
    (0.4, 0.0, 0.0, 0.0, 0.3, 0.0, 0.3),  # mom + vpt10 + vpt60
]
VPT_MW_LABELS = ["mom", "vol", "volm", "pos", "vpt10", "vpt20", "vpt60"]

# Phase 2: Stock RSRS-like factor (close/high ratio as trend strength)
# close/high ratio > 1 means stock is making new highs (bullish)
# Combined with momentum
RSRS_COMBOS = [
    (1.0, 0.0, 0.0, 0.0, 0.0),  # Pure RSRS
    (0.5, 0.0, 0.0, 0.0, 0.5),  # Mom + RSRS
    (0.6, 0.0, 0.0, 0.0, 0.4),  # Mom heavy + RSRS
    (0.4, 0.0, 0.0, 0.0, 0.6),  # RSRS heavy
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.5),  # Mom + RSRS20
    (0.5, 0.0, 0.0, 0.0, 0.5, 0.0),  # Mom + VPT10 (control)
    (0.33, 0.0, 0.0, 0.0, 0.33, 0.34),  # Mom + RSRS + VPT10
    (0.4, 0.0, 0.0, 0.0, 0.3, 0.3),  # Mom+RSRS+VPT10 equal-ish
]
RSRS_LABELS = ["rsrs", "vol", "volm", "pos", "mom_rsrs"]
RSRS_MW_LABELS = ["mom", "vol", "volm", "pos", "rsrs", "vpt10"]

# Phase 3: Beta forced diversification
# Pick top-1 from each category (skip fixed_income, global)
CATEGORY_TOP_N = 1  # top-1 per category

# ── Pure v11 replication (control) ──
ALPHA_LABELS_V11 = ["mom", "vol", "volm", "pos", "qual"]
ALPHA_FACTORS_V11 = ["momentum", "vol", "volume", "position", "quality"]
ALPHA_COMBOS_V11 = [
    (1.0, 0.0, 0.0, 0.0, 0.0),  # Pure momentum (best in v13)
    (0.6, 0.4, 0.0, 0.0, 0.0),
    (0.5, 0.0, 0.0, 0.0, 0.5),
    (0.4, 0.0, 0.3, 0.3, 0.0),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions (from v13)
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

def compute_vpt_windowed(close: pd.DataFrame, volume: pd.DataFrame, window: int) -> pd.DataFrame:
    """Windowed VPT: volume * percent price change over rolling window."""
    pct_chg = close.pct_change().fillna(0)
    vpt = pct_chg * volume
    vpt_windowed = vpt.rolling(window).sum() / volume.rolling(window).sum().replace(0, np.nan)
    return vpt_windowed.rank(axis=1, pct=True).fillna(0.5)

def compute_vpt(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Volume Price Trend: cumulative volume * percent price change (v13 version)."""
    pct_chg = close.pct_change().fillna(0)
    vpt = (pct_chg * volume).cumsum()
    return vpt.rank(axis=1, pct=True).fillna(0.5)

def compute_rsrs_like(close: pd.DataFrame, high: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Stock-level RSRS-like factor: beta of close regressed on high.
    
    RSRS (Rescaled Range Relative Strength) measures slope of close vs high.
    High beta = stock making new highs = bullish momentum strength.
    """
    n = len(close.index)
    result = close.copy() * np.nan
    for col in close.columns:
        cvals = close[col].values
        hvals = high[col].values
        col_idx = result.columns.get_loc(col)
        for i in range(window, n):
            y = cvals[i - window:i]
            x = hvals[i - window:i]
            mask = np.isfinite(y) & np.isfinite(x)
            if mask.sum() < 5:
                continue
            yc, xc = y[mask] - y[mask].mean(), x[mask] - x[mask].mean()
            denom = np.sum(xc ** 2)
            if denom < 1e-12:
                continue
            beta = np.sum(xc * yc) / denom
            result.iloc[i, col_idx] = beta
    return result.rank(axis=1, pct=True).fillna(0.5)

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
                  stamp=STAMP_DUTY, cash_threshold=CASH_PCT_THRESHOLD,
                  use_category_div=False, cat_etfs=None):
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
        if today not in rebal_dates_set:
            continue
        scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
        valid = scores_t.dropna()
        if len(valid) == 0:
            positions = [(CASH_ETF, 1.0)]
            continue
        
        if use_category_div and cat_etfs:
            # Pick top-1 from each category
            selected = []
            for cat_name, cat_symbols in cat_etfs.items():
                if cat_name == "fixed_income":
                    continue
                cat_valid = [s for s in cat_symbols if s in valid.index]
                if not cat_valid:
                    continue
                cat_scores = valid[cat_valid]
                best = cat_scores.sort_values(ascending=False).index[0]
                selected.append(best)
            if not selected:
                positions = [(CASH_ETF, 1.0)]
                continue
            selected = selected[:top_n] if len(selected) > top_n else selected
            positions = [(code, 1.0 / len(selected)) for code in selected]
        else:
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
                   cash_threshold=CASH_PCT_THRESHOLD,
                   use_category_div=False, cat_etfs=None):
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
        
        if use_category_div and cat_etfs:
            # Pick top-1 from each category for ETF selection
            selected_etf_codes = []
            for cat_name, cat_symbols in cat_etfs.items():
                if cat_name == "fixed_income":
                    continue
                cat_valid = [s for s in cat_symbols if s in valid_etf_scores.index]
                if not cat_valid:
                    continue
                cat_scores = valid_etf_scores[cat_valid]
                best = cat_scores.sort_values(ascending=False).index[0]
                selected_etf_codes.append(best)
            if not selected_etf_codes:
                positions = [(CASH_ETF, 1.0)]
                continue
        else:
            selected_etf_codes = valid_etf_scores.sort_values(ascending=False).head(3).index.tolist()
        
        y_str = str(yesterday)[:10]
        snap_dates = sorted(d for d in hb if d <= y_str)
        pit_members = hb.get(snap_dates[-1], set()) if snap_dates else set()
        
        selected_stocks = []
        for etf_code in selected_etf_codes:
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
# Phase 1: Load Data (same as v13)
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

print("Loading stock high/low data...", flush=True)
stock_high_list, stock_low_list = [], []
for i_ in range(0, len(stock_close.columns), chunk_size):
    chunk = list(stock_close.columns)[i_:i_ + chunk_size]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, high, low
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
          AND adjust = 'none'
    """).fetchdf()
    if len(chunk_df) > 0:
        chunk_high = chunk_df[["date","symbol","high"]].drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="high").sort_index().astype(float)
        chunk_low = chunk_df[["date","symbol","low"]].drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="low").sort_index().astype(float)
        stock_high_list.append(chunk_high)
        stock_low_list.append(chunk_low)
stock_high = pd.concat(stock_high_list, axis=1)
stock_low = pd.concat(stock_low_list, axis=1)
stock_high = stock_high.reindex(columns=stock_close.columns).ffill().bfill()
stock_low = stock_low.reindex(columns=stock_close.columns).ffill().bfill()
print(f"  Stock high/low: {stock_high.shape} [{time.time()-t0:.0f}s]", flush=True)

stock_close = stock_close.reindex(etf_close.index).ffill()
stock_volume = stock_volume.reindex(etf_close.index).ffill().fillna(0)
stock_high = stock_high.reindex(stock_close.index).ffill().ffill().bfill()
stock_low = stock_low.reindex(stock_close.index).ffill().ffill().bfill()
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

# ── Experiment-specific components ──

print("  Computing VPT (cumulative)...", flush=True)
alpha_vpt = compute_vpt(stock_close, stock_volume)
alpha_vpt_r = alpha_vpt.fillna(0.5)

print("  Computing Multi-window VPT...", flush=True)
alpha_vpt10_r = compute_vpt_windowed(stock_close, stock_volume, 10)
alpha_vpt20_r = compute_vpt_windowed(stock_close, stock_volume, 20)
alpha_vpt60_r = compute_vpt_windowed(stock_close, stock_volume, 60)
print("  Multi-window VPT done", flush=True)

print("  Computing RSRS-like factor (close vs high beta)...", flush=True)
alpha_rsrs = compute_rsrs_like(stock_close, stock_high, 20)
alpha_rsrs20 = compute_rsrs_like(stock_close, stock_high, 20)  # same for now
print("  RSRS-like done", flush=True)

# Component dictionaries

# v11 control
alpha_components_v11["vpt"] = alpha_vpt_r

# VPT grid: use mom + vpt
alpha_components_vpt = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "vpt": alpha_vpt_r,
}

# Multi-window VPT
alpha_components_vpt_mw = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "vpt10": alpha_vpt10_r, "vpt20": alpha_vpt20_r, "vpt60": alpha_vpt60_r,
}

# RSRS components
alpha_components_rsrs = {
    "rsrs": alpha_rsrs, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "mom_rsrs": alpha_mom_r,  # same as mom, used as placeholder
}

# Multi-alpha RSRS + VPT
alpha_components_rsrs_mw = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "rsrs": alpha_rsrs, "vpt10": alpha_vpt10_r,
}


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Beta Scan + Category Diversification
# ═══════════════════════════════════════════════════════════════════════════════
t2 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 3: Beta Factor Scan (with category diversification test)")
print("=" * 70, flush=True)

beta_results = []
for i, weights in enumerate(BETA_COMBOS):
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index).ffill()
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
print(f"\n  Best Beta (standard): {best_beta_name} (Sharpe={beta_df.iloc[0]['sharpe']:.3f})")

# Test category diversification on the best beta combo
print("\n  --- Beta: Category Diversification Test ---", flush=True)
beta_cat_results = []
for use_cat in [True, False]:
    label = "category_div" if use_cat else "standard"
    composite = sum(w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index).ffill()
    nav = run_pure_beta(etf_close, composite, comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                        use_category_div=use_cat, cat_etfs=ETF_CATEGORIES)
    metrics = compute_metrics(nav, bench_nav)
    beta_cat_results.append((label, metrics))
    print(f"    {label:<20} AnnRet={metrics['ann_ret']:>7.2%} Sharpe={metrics['sharpe']:>7.2f} "
          f"MaxDD={metrics['max_dd']:>7.2%}")

# Also try vol+trnd on category div
for i, weights in enumerate(BETA_COMBOS):
    if weights == (0.0, 0.5, 0.0, 0.5) or weights == (0.0, 1.0, 0.0, 0.0):
        composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
        composite = composite.reindex(etf_close.index).ffill()
        nav_cat = run_pure_beta(etf_close, composite, comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                                use_category_div=True, cat_etfs=ETF_CATEGORIES)
        nav_std = run_pure_beta(etf_close, composite, comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                                use_category_div=False, cat_etfs=ETF_CATEGORIES)
        weights_name = combo_name(BETA_LABELS, weights)
        m_cat = compute_metrics(nav_cat, bench_nav)
        m_std = compute_metrics(nav_std, bench_nav)
        print(f"    {weights_name:<40} cat_div: Sharpe={m_cat['sharpe']:.3f} AnnRet={m_cat['ann_ret']:.2%} MaxDD={m_cat['max_dd']:.2%}")
        print(f"    {'':<40} standard: Sharpe={m_std['sharpe']:.3f} AnnRet={m_std['ann_ret']:.2%} MaxDD={m_std['max_dd']:.2%}")

print(f"  Beta scan done [{time.time()-t2:.0f}s]", flush=True)

# Build best beta composite for alpha scans
best_beta_composite = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
best_beta_composite = best_beta_composite.reindex(etf_close.index).ffill()


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Alpha Scans
# ═══════════════════════════════════════════════════════════════════════════════
t3 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 4: Alpha Scans")
print("=" * 70, flush=True)

def run_alpha_scan(name, labels, factors, combos, components, out_file, hb=None):
    print(f"\n  --- Alpha Scan: {name} ({len(combos)} combos) ---", flush=True)
    results = []
    for i, weights in enumerate(combos):
        composite = sum(w * components[fac] for w, fac in zip(weights, factors))
        composite = composite.reindex(stock_close.index).ffill()
        nav = run_beta_alpha(
            etf_close, best_beta_composite,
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

# VPT-specific factors (vpt replaces quality)
VPT_ALPHA_FACTORS = ["momentum", "vol", "volume", "position", "vpt"]

# ── Control: v11 momentum (replicate v13 best) ──
alpha_control = run_alpha_scan(
    "v11 control", ALPHA_LABELS_V11, ALPHA_FACTORS_V11,
    ALPHA_COMBOS_V11, alpha_components_v11, "alpha_control.csv", hs300_by_date)
best_control = alpha_control.iloc[0]
print(f"  Control best: {best_control['name']:<35} Sharpe={best_control['sharpe']:.3f} "
      f"AnnRet={best_control['ann_ret']:.2%} MaxDD={best_control['max_dd']:.2%}")

# ── Experiment 1: VPT weight grid (Mom vs VPT) ──
alpha_vpt_grid = run_alpha_scan(
    "VPT grid", VPT_GRID_LABELS, VPT_ALPHA_FACTORS,
    VPT_GRID_COMBOS, alpha_components_vpt, "alpha_vpt_grid.csv", hs300_by_date)
print(f"\n  VPT Grid Top 3:")
for i, row in alpha_vpt_grid.head(3).iterrows():
    print(f"    {row['name']:<35} Sharpe={row['sharpe']:.3f} AnnRet={row['ann_ret']:.2%} MaxDD={row['max_dd']:.2%}")

# ── Experiment 2: Multi-window VPT ──
alpha_vpt_mw = run_alpha_scan(
    "VPT multi-window", VPT_MW_LABELS, 
    ["momentum", "vol", "volume", "position", "vpt10", "vpt20", "vpt60"],
    VPT_MW_COMBOS, alpha_components_vpt_mw, "alpha_vpt_mw.csv", hs300_by_date)
print(f"\n  VPT Multi-window Top 3:")
for i, row in alpha_vpt_mw.head(3).iterrows():
    print(f"    {row['name']:<45} Sharpe={row['sharpe']:.3f} AnnRet={row['ann_ret']:.2%} MaxDD={row['max_dd']:.2%}")

# ── Experiment 3: RSRS-like factor ──
alpha_rsrs = run_alpha_scan(
    "RSRS-like", RSRS_LABELS,
    ["rsrs", "vol", "volume", "position", "mom_rsrs"],
    RSRS_COMBOS, alpha_components_rsrs, "alpha_rsrs.csv", hs300_by_date)
print(f"\n  RSRS Top 3:")
for i, row in alpha_rsrs.head(3).iterrows():
    print(f"    {row['name']:<35} Sharpe={row['sharpe']:.3f} AnnRet={row['ann_ret']:.2%} MaxDD={row['max_dd']:.2%}")

# ── Experiment 3b: RSRS + VPT combined ──
alpha_rsrs_mw = run_alpha_scan(
    "RSRS+VPT", RSRS_MW_LABELS,
    ["momentum", "vol", "volume", "position", "rsrs", "vpt10"],
    RSRS_COMBOS, alpha_components_rsrs_mw, "alpha_rsrs_vpt.csv", hs300_by_date)
print(f"\n  RSRS+VPT Top 3:")
for i, row in alpha_rsrs_mw.head(3).iterrows():
    print(f"    {row['name']:<35} Sharpe={row['sharpe']:.3f} AnnRet={row['ann_ret']:.2%} MaxDD={row['max_dd']:.2%}")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Walkforward — Selected Best Configs
# ═══════════════════════════════════════════════════════════════════════════════
t4 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 5: Walkforward Validation")
print("=" * 70, flush=True)

wf_configs = []

# Beta benchmarks
for rank in range(min(3, len(beta_df))):
    row = beta_df.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * beta_components[fac] for w, fac in zip(weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index).ffill()
    wf_configs.append((f"beta_top{rank+1}_{row['name'][:20]}", composite, None, "beta", None, False))

# Beta with category diversification
for use_cat, cat_label in [(True, "catdiv")]:
    composite = sum(w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS))
    composite = composite.reindex(etf_close.index).ffill()
    wf_configs.append((f"beta_catdiv_{best_beta_name[:20]}", composite, None, "beta_cat", None, use_cat))

# Control: v11 mom=1.00 (v13 best)
ctrl_best = alpha_control.iloc[0]
ctrl_weights = tuple(ctrl_best["weights"])
ctrl_composite = sum(w * alpha_components_v11[fac] for w, fac in zip(ctrl_weights, ALPHA_FACTORS_V11))
ctrl_composite = ctrl_composite.reindex(stock_close.index).ffill()
wf_configs.append((f"ctrl_mom1.00", best_beta_composite, ctrl_composite, "ba", ALPHA_FACTORS_V11, False))

# VPT grid top-3 (from grid scan)
for rank in range(min(5, len(alpha_vpt_grid))):
    row = alpha_vpt_grid.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_vpt[fac] for w, fac in zip(weights, VPT_ALPHA_FACTORS))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"vpt_grid_{row['name'][:25]}", best_beta_composite, composite, "ba", VPT_ALPHA_FACTORS, False))

# VPT multi-window top-2
vpt_mw_factors = ["momentum", "vol", "volume", "position", "vpt10", "vpt20", "vpt60"]
for rank in range(min(3, len(alpha_vpt_mw))):
    row = alpha_vpt_mw.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_vpt_mw[fac] for w, fac in zip(weights, vpt_mw_factors))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"vpt_mw_{row['name'][:30]}", best_beta_composite, composite, "ba", vpt_mw_factors, False))

# RSRS top-2
rsrs_factors = ["rsrs", "vol", "volume", "position", "mom_rsrs"]
for rank in range(min(2, len(alpha_rsrs))):
    row = alpha_rsrs.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_rsrs[fac] for w, fac in zip(weights, rsrs_factors))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"rsrs_{row['name'][:25]}", best_beta_composite, composite, "ba", rsrs_factors, False))

# RSRS+VPT top-2
rsrs_vpt_factors = ["momentum", "vol", "volume", "position", "rsrs", "vpt10"]
for rank in range(min(2, len(alpha_rsrs_mw))):
    row = alpha_rsrs_mw.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_rsrs_mw[fac] for w, fac in zip(weights, rsrs_vpt_factors))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"rsrs_vpt_{row['name'][:25]}", best_beta_composite, composite, "ba", rsrs_vpt_factors, False))

# Beta+Alpha with category diversification
wf_configs.append((f"ba_catdiv_mom1.00", best_beta_composite, ctrl_composite, "ba_cat", ALPHA_FACTORS_V11, True))

# HS300 bench
wf_configs.append(("HS300_bench", None, None, "bench", None, False))

for cost_label, stamp in [("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost model: {cost_label} (stamp={stamp:.1%}) ===", flush=True)

    wf_data = {}
    for cfg_label, etf_sc, stock_sc_val, strat_type, alpha_factors, use_cat in wf_configs:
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
            elif strat_type == "beta_cat":
                local_nav = run_pure_beta(
                    etf_close.loc[fs:fe], etf_sc.loc[fs:fe], stamp=stamp,
                    use_category_div=True, cat_etfs=ETF_CATEGORIES,
                )
            else:
                fs_date = pd.Timestamp(fs)
                fe_date = pd.Timestamp(fe)
                fold_sym_set = set(stock_close.columns)
                sc_fold = stock_close.loc[fs:fe]
                ss_fold = stock_sc_val.loc[fs:fe]
                
                # PIT filter within fold
                for fold_day in list(sc_fold.index):
                    y_str = str(fold_day)[:10]
                    snap_dates = sorted(d for d in hs300_by_date if d <= y_str)
                    pit_m = hs300_by_date.get(snap_dates[-1], set()) if snap_dates else set()
                    keep = [s for s in sc_fold.columns if s in pit_m]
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
                    use_category_div=(strat_type == "ba_cat"),
                    cat_etfs=ETF_CATEGORIES if (strat_type == "ba_cat") else None,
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
    print(f"    {'Config':<50} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
    print(f"    {'-'*50} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cfg_label, wd in sorted(wf_data.items(), key=lambda x: x[1]["agg"]["sharpe"], reverse=True):
        m = wd["agg"]
        print(f"    {cfg_label:<50} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir', 0):>7.2f}")
    if "HS300_bench" in wf_data:
        bm = wf_data["HS300_bench"]["agg"]
        print(f"    {'HS300_bench':<50} {bm['ann_ret']:>7.2%} {bm['sharpe']:>7.2f} "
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

print(f"\n  Control (v11 mom=1.00): {best_control['name']}")
print(f"    Full-period Sharpe={best_control['sharpe']:.3f} "
      f"AnnRet={best_control['ann_ret']:.2%} MaxDD={best_control['max_dd']:.2%}")

print(f"\n  VPT Grid Best: {alpha_vpt_grid.iloc[0]['name']}")
print(f"    Sharpe={alpha_vpt_grid.iloc[0]['sharpe']:.3f} "
      f"AnnRet={alpha_vpt_grid.iloc[0]['ann_ret']:.2%} MaxDD={alpha_vpt_grid.iloc[0]['max_dd']:.2%}")

print(f"\n  VPT Multi-window Best: {alpha_vpt_mw.iloc[0]['name']}")
print(f"    Sharpe={alpha_vpt_mw.iloc[0]['sharpe']:.3f} "
      f"AnnRet={alpha_vpt_mw.iloc[0]['ann_ret']:.2%} MaxDD={alpha_vpt_mw.iloc[0]['max_dd']:.2%}")

print(f"\n  RSRS Best: {alpha_rsrs.iloc[0]['name']}")
print(f"    Sharpe={alpha_rsrs.iloc[0]['sharpe']:.3f} "
      f"AnnRet={alpha_rsrs.iloc[0]['ann_ret']:.2%} MaxDD={alpha_rsrs.iloc[0]['max_dd']:.2%}")

if len(alpha_rsrs_mw) > 0:
    print(f"\n  RSRS+VPT Best: {alpha_rsrs_mw.iloc[0]['name']}")
    print(f"    Sharpe={alpha_rsrs_mw.iloc[0]['sharpe']:.3f} "
          f"AnnRet={alpha_rsrs_mw.iloc[0]['ann_ret']:.2%} MaxDD={alpha_rsrs_mw.iloc[0]['max_dd']:.2%}")

print(f"\n  Walkforward (w/ stamp duty):")
try:
    with open(OUT / "result_wstamp.json") as f:
        wf_r = json.load(f)
    for cfg, data in sorted(wf_r.items(), key=lambda x: x[1]["oos_aggregated"]["sharpe"], reverse=True):
        m = data["oos_aggregated"]
        print(f"    {cfg:<50} Sharpe={m['sharpe']:.3f} AnnRet={m['ann_ret']:.2%} "
              f"MaxDD={m['max_dd']:.2%} IR={m.get('ir', 0):.3f}")
except FileNotFoundError:
    print("    (not yet saved)")

print(f"\n  Total time: {time.time()-t0:.0f}s", flush=True)
print(f"  Output: {OUT}/", flush=True)

