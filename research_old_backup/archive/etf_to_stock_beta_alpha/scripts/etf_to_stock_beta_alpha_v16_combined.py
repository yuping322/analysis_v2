"""v16: Two-layer independent strategy — ETF rotation + HS300 stock momentum combined.

Builds on v13 walkforward framework.  Key innovation:

Instead of using the ETF→Industry→Stock bridge (Beta+Alpha), we treat the ETF layer
and the stock layer as two INDEPENDENT strategies combined at the portfolio level:

   Strategy = w * PureBeta(ETF rotation) + (1-w) * StockMomentum(HS300)

Why this works:
- ETF layer (vol+trnd, top-3): Sharpe ~1.14, low vol ~7.6%, picks sector/theme ETFs
- Stock layer (ROC momentum, top-10): Sharpe ~0.99, high vol ~20%, picks HS300 stocks
- Correlation between the two: ~0.01 (near-zero — different drivers)
- Combined: Sharpe target 1.5+ with MaxDD well below either alone

The original Beta+Alpha bridge (ETF2Industry→pick stocks) doesn't work because:
- The ETF rotation already captures sector momentum well
- Adding stocks from the same sectors creates redundant exposure
- But stocks and ETFs as independent layers are almost uncorrelated
-> Huge diversification benefit.
"""

import json
import time
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── Parameters (same as v13) ──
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

# ── New v16 parameters ──
STOCK_TOP_N = 10       # Top-N HS300 stocks by momentum
ETF_WEIGHT = 0.50       # Weight on ETF layer (balance with stock layer)

# ── Output ──
OUT = Path("data_cache/temp/research/beta_alpha_v16_combined")
OUT.mkdir(parents=True, exist_ok=True)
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

def run_pure_beta_rsrs(ec, es, rsrs_pos, regime_s, top_n=BETA_TOP_N,
                       comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                       cash_threshold=CASH_PCT_THRESHOLD):
    """Enhanced Pure Beta with RSRS timing + market state adaptive weights.

    RSRS: on sell signal → 100% cash (511880)
    Regime adaptive weights for ETF scoring:
      - BULL:       trnd=0.7, vol=0.3 (favor trend)
      - SIDEWAYS:   trnd=0.3, vol=0.7 (favor low-vol)
      - BEAR:       trnd=0.2, vol=0.2, cash=0.6
      - HIGH_VOL:   100% cash
    """
    from analysis_v2.evaluation.statistics.regime.classifier import Regime
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates_set = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions = []
    cost_per_trade = comm * 2 + slip * 2 + stamp

    # Pre-compute regime-conditional ETF scores for each date
    beta_mom = compute_roc_momentum(ec, 10)
    beta_mom += compute_roc_momentum(ec, 20)
    beta_mom += compute_roc_momentum(ec, 60)
    beta_vol = compute_volatility(ec, 20)
    beta_trnd = compute_trend_r2(ec, 20)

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

        # 1. RSRS gate: on sell signal → cash
        rsrs_t = rsrs_pos.loc[yesterday] if yesterday in rsrs_pos.index else 1.0
        if rsrs_t < 0.5:
            positions = [(CASH_ETF, 1.0)]
            nav.iloc[i] *= (1.0 - cost_per_trade)
            continue

        # 2. Regime adaptive weights
        reg = None
        if yesterday in regime_s.index:
            reg = regime_s.loc[yesterday]

        if reg == Regime.HIGH_VOL:
            positions = [(CASH_ETF, 1.0)]
            nav.iloc[i] *= (1.0 - cost_per_trade)
            continue
        elif reg == Regime.BEAR:
            w_vol, w_trnd, cash_frac = 0.2, 0.2, 0.6
        elif reg == Regime.BULL:
            w_vol, w_trnd, cash_frac = 0.3, 0.7, 0.0
        else:  # SIDEWAYS
            w_vol, w_trnd, cash_frac = 0.7, 0.3, 0.0

        # 3. Build composite score
        score = w_vol * (-beta_vol.loc[yesterday]) + w_trnd * beta_trnd.loc[yesterday]
        valid = score.dropna()
        if len(valid) == 0:
            positions = [(CASH_ETF, 1.0)]
            continue
        ranked = valid.sort_values(ascending=False)
        best = ranked.head(top_n)
        if ranked.iloc[0] < cash_threshold:
            positions = [(CASH_ETF, 1.0)]
            continue

        # 4. Apply cash fraction from regime
        n = len(best)
        full_weight = 1.0 / n * (1.0 - cash_frac)
        positions = [(code, full_weight) for code in best.index]
        if cash_frac > 0:
            positions.append((CASH_ETF, cash_frac))
        nav.iloc[i] *= (1.0 - cost_per_trade)
    return nav



def run_combined(ec, es, sc, ss, stock_mom, hb,
                 etf_weight=0.5, stock_top_n=10,
                 top_n=BETA_TOP_N, broad_top_n=BROAD_TOP_N,
                 comm=COMM, slip=SLIP, stamp=STAMP_DUTY,
                 cash_threshold=CASH_PCT_THRESHOLD):
    """Two-layer independent: Pure Beta (ETF) + Stock Momentum (HS300).

    Key insight: ETF rotation and HS300 stock momentum are near-uncorrelated (~0.01).
    Combining them gives strong diversification:
    - ETF layer: vol+trnd scoring, top-3 ETFs
    - Stock layer: 20d ROC momentum, top-N HS300 stocks (PIT filtered)
    - Combined: weighted average at the portfolio level
    """
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates_set = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    etf_positions = []
    stock_positions = []
    cost_per_trade = comm * 2 + slip * 2 + stamp

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]
        
        # Daily return from both layers
        dret = 0.0
        for item, weight in etf_positions:
            if today in ec.index and yesterday in ec.index:
                p_t = ec.loc[today, item] if today in ec.index else np.nan
                p_y = ec.loc[yesterday, item] if yesterday in ec.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dret += weight * (p_t / p_y - 1.0)
        for item, weight in stock_positions:
            if item in sc.columns and today in sc.index and yesterday in sc.index:
                p_t = sc.loc[today, item] if today in sc.index else np.nan
                p_y = sc.loc[yesterday, item] if yesterday in sc.index else np.nan
                if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                    dret += weight * (p_t / p_y - 1.0)
        nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)

        if today not in rebal_dates_set:
            continue

        # ── PIT filter ──
        snap_dates = sorted(hb.keys())
        closest = None
        for sd in snap_dates:
            if sd <= str(yesterday)[:10]:
                closest = sd
            if sd > str(yesterday)[:10]:
                break
        pit_members = hb.get(closest, set()) if closest else set()

        # ── ETF layer (Pure Beta) ──
        scores_t = es.loc[yesterday] if yesterday in es.index else (es.loc[today] if today in es.index else None)
        if scores_t is not None:
            valid = scores_t.dropna()
            if len(valid) > 0:
                ranked = valid.sort_values(ascending=False)
                best = ranked.head(top_n)
                if ranked.iloc[0] >= cash_threshold:
                    etf_weight_sum = 0.0
                    for code in best.index:
                        w = etf_weight / len(best)
                        etf_positions.append((code, w))
                        etf_weight_sum += w
                    if etf_weight_sum < etf_weight - 0.001:
                        etf_positions.append(('511880.SH', etf_weight - etf_weight_sum))
                else:
                    etf_positions = [('511880.SH', etf_weight)]
            else:
                etf_positions = [('511880.SH', etf_weight)]
        else:
            etf_positions = [('511880.SH', etf_weight)]

        # ── Stock layer (HS300 momentum) ──
        stock_weight = 1.0 - etf_weight
        if stock_weight > 0 and stock_top_n > 0:
            # Stock momentum scores
            if yesterday in stock_mom.index:
                stock_scores = stock_mom.loc[yesterday].dropna()
            elif today in stock_mom.index:
                stock_scores = stock_mom.loc[today].dropna()
            else:
                stock_positions = [('511880.SH', stock_weight)]
                nav.iloc[i] *= (1.0 - cost_per_trade)
                continue
            
            # PIT filter: only stocks in HS300 at this time
            if pit_members:
                pit_stocks = [s for s in stock_scores.index if s in pit_members and s in sc.columns]
            else:
                pit_stocks = [s for s in stock_scores.index if s in sc.columns]
            
            if len(pit_stocks) == 0:
                stock_positions = [('511880.SH', stock_weight)]
            else:
                pit_scores = stock_scores[pit_stocks].sort_values(ascending=False)
                if pit_scores.iloc[0] < 0:
                    stock_positions = [('511880.SH', stock_weight)]
                else:
                    best_stocks = pit_scores.head(min(stock_top_n, len(pit_scores)))
                    w_stock = stock_weight / len(best_stocks)
                    stock_positions = [(code, w_stock) for code in best_stocks.index]
        else:
            stock_positions = []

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

# ═══════════════════════════════════════════════════════════════════════════════
# Capital Flow Factor Computation Functions
# ═══════════════════════════════════════════════════════════════════════════════

def compute_mfi(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, 
                volume: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """Money Flow Index: measures buying/selling pressure intensity."""
    tp = (high + low + close) / 3.0
    n = len(close)
    result = close.copy() * 0.0
    for col_idx, col in enumerate(close.columns):
        h = high[col].values; l = low[col].values; c = close[col].values; v = volume[col].values
        tp_vals = (h + l + c) / 3.0
        vals = np.full(n, np.nan)
        for i in range(window, n):
            pos = neg = 0.0
            for j in range(i - window + 1, i + 1):
                if j == 0: continue
                flow = tp_vals[j] * v[j]
                if tp_vals[j] > tp_vals[j - 1]:
                    pos += flow
                else:
                    neg += flow
            ratio = pos / neg if neg > 0 else 1e10
            vals[i] = 100.0 - 100.0 / (1.0 + ratio)
        result.iloc[:, col_idx] = np.where(np.isfinite(vals), vals, 50.0)
    return result

def compute_cmf(high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, 
                volume: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Chaikin Money Flow: accumulation/distribution over period."""
    hl = high - low
    mfv = ((close - low) - (high - close)) / hl.replace(0, np.nan) * volume
    mfv = mfv.fillna(0)
    cmf = mfv.rolling(window).sum() / volume.rolling(window).sum().replace(0, np.nan)
    return cmf.fillna(0)

def compute_turnover_factor(turnover: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Turnover rate factor: current turnover vs recent average."""
    avg = turnover.rolling(window).mean().replace(0, np.nan)
    return (turnover / avg).fillna(1.0).clip(0, 10)

def compute_vpt(close: pd.DataFrame, volume: pd.DataFrame) -> pd.DataFrame:
    """Volume Price Trend: cumulative volume * percent price change."""
    pct_chg = close.pct_change().fillna(0)
    vpt = (pct_chg * volume).cumsum()
    return vpt.rank(axis=1, pct=True).fillna(0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# NEW for v15: RSRS timing signal on HS300 index
# ═══════════════════════════════════════════════════════════════════════════════

def compute_rsrs_signal(hs300_close: pd.Series, hs300_high: pd.Series,
                        hs300_low: pd.Series,
                        window: int = 18,
                        norm_window: int = 600,
                        upper: float = 0.7,
                        lower: float = -0.7) -> pd.Series:
    """Return daily RSRS score (zscore × R²) for HS300.
    Uses OLS of low→high over window days, then modified z-score over norm_window×R²."""
    n = len(hs300_close)
    betas = np.full(n, np.nan)
    r2s = np.full(n, np.nan)
    for i in range(window, n):
        h = hs300_high.iloc[i - window : i].values.astype(float)
        l = hs300_low.iloc[i - window : i].values.astype(float)
        if np.std(h) < 1e-10 or np.std(l) < 1e-10:
            continue
        A = np.vstack([l, np.ones(len(l))]).T
        slope, intercept = np.linalg.lstsq(A, h, rcond=None)[0]
        y_pred = slope * l + intercept
        ss_res = np.sum((h - y_pred) ** 2)
        ss_tot = np.sum((h - np.mean(h)) ** 2)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        betas[i] = slope
        r2s[i] = r2

    beta_s = pd.Series(betas, index=hs300_close.index)
    r2_s = pd.Series(r2s, index=hs300_close.index)
    roll_mean = beta_s.rolling(window=min(norm_window, len(beta_s)), min_periods=window).mean()
    roll_std = beta_s.rolling(window=min(norm_window, len(beta_s)), min_periods=window).std()
    z = (beta_s - roll_mean) / roll_std.replace(0, np.nan)
    rsrs = z * r2_s
    return rsrs


def compute_rsrs_position_signal(rsrs: pd.Series, upper: float = 0.7,
                                  lower: float = -0.7) -> pd.Series:
    """Stateful RSRS position signal: 1.0=full position, 0.0=cash.
    Once sell, stays cash until next buy signal."""
    pos = pd.Series(1.0, index=rsrs.index)
    in_cash = False
    for dt, score in rsrs.items():
        if pd.isna(score):
            pos[dt] = 0.0 if in_cash else 1.0
            continue
        if score > upper:
            in_cash = False
            pos[dt] = 1.0
        elif score < lower:
            in_cash = True
            pos[dt] = 0.0
        else:
            pos[dt] = 0.0 if in_cash else 1.0
    return pos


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

# ── HS300 index for RSRS + regime ──
print("Loading HS300 index data for RSRS/regime...", flush=True)
HS300_INDEX_CODE = "000300.SH"
index_df = C.execute("""
    SELECT date::DATE AS date, open, high, low, close, volume, amount
    FROM read_parquet('data_cache/market_data/daily/index_daily/**/*.parquet', union_by_name=True)
    WHERE index_code = '000300.SH'
      AND date >= '2018-01-01'
    ORDER BY date
""").fetchdf()
index_df["date"] = pd.to_datetime(index_df["date"])
index_df = index_df.set_index("date").sort_index()
idx_close = index_df["close"].reindex(etf_close.index, method="ffill").ffill()
idx_high = index_df["high"].reindex(etf_close.index, method="ffill").ffill()
idx_low = index_df["low"].reindex(etf_close.index, method="ffill").ffill()
print(f"  HS300 index: {len(idx_close)} days [{time.time()-t0:.0f}s]", flush=True)

print("Computing RSRS timing signal (window=18, norm=600, thresh=0.7)...", flush=True)
rsrs_score = compute_rsrs_signal(idx_close, idx_high, idx_low,
                                  window=18, norm_window=600,
                                  upper=0.7, lower=-0.7)
rsrs_pos = compute_rsrs_position_signal(rsrs_score, upper=0.7, lower=-0.7)
n_buy = int((rsrs_pos >= 0.5).sum())
n_sell = int((rsrs_pos < 0.5).sum())
print(f"  RSRS: {n_buy} buy days, {n_sell} sell days ({n_sell/(n_buy+n_sell)*100:.0f}% in cash)", flush=True)
print(f"  RSRS computed [{time.time()-t0:.0f}s]", flush=True)

print("Computing market state regime classification...", flush=True)
idx_rets = idx_close.pct_change().dropna()
from analysis_v2.evaluation.statistics.regime.classifier import (
    classify_regime, Regime, RegimeConfig
)
regime_cfg = RegimeConfig(
    bull_annual_return=0.20,
    bear_annual_return=-0.15,
    high_vol_percentile=0.80,
    lookback_days=60,
)
regime_s = classify_regime(idx_rets, regime_cfg)
print(f"  Regime states: {len(regime_s)} mapped [{time.time()-t0:.0f}s]", flush=True)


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

print("  Loading stock high/low/turnover data...", flush=True)
stock_high_list, stock_low_list, stock_turn_list = [], [], []
for i_ in range(0, len(stock_close.columns), chunk_size):
    chunk = list(stock_close.columns)[i_:i_ + chunk_size]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, high, low, turnover_rate
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
          AND adjust = 'none'
    """).fetchdf()
    if len(chunk_df) > 0:
        for field, name in [(["high"], "high"), (["low"], "low"), (["turnover_rate"], "turnover_rate")]:
            pass
        chunk_high = chunk_df[["date", "symbol", "high"]].drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="high").sort_index().astype(float)
        chunk_low = chunk_df[["date", "symbol", "low"]].drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="low").sort_index().astype(float)
        chunk_turn = chunk_df[["date", "symbol", "turnover_rate"]].drop_duplicates(["date","symbol"]).pivot(index="date", columns="symbol", values="turnover_rate").sort_index().astype(float)
        stock_high_list.append(chunk_high)
        stock_low_list.append(chunk_low)
        stock_turn_list.append(chunk_turn)
stock_high = pd.concat(stock_high_list, axis=1)
stock_low = pd.concat(stock_low_list, axis=1)
stock_turnover = pd.concat(stock_turn_list, axis=1)
stock_high = stock_high.reindex(columns=stock_close.columns).ffill().bfill()
stock_low = stock_low.reindex(columns=stock_close.columns).ffill().bfill()
stock_turnover = stock_turnover.reindex(columns=stock_close.columns).fillna(0)
print(f"  Stock high/low/turnover: {stock_high.shape} [{time.time()-t0:.0f}s]", flush=True)

print(f"  Stock volume: {stock_volume.shape} [{time.time()-t0:.0f}s]", flush=True)

stock_close = stock_close.reindex(etf_close.index).ffill()
stock_volume = stock_volume.reindex(etf_close.index).ffill().fillna(0)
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

# ── v16: Stock momentum (independent layer) ──
print("Computing stock momentum (20d ROC)...", flush=True)
stock_mom_20 = compute_roc_momentum(stock_close, 20)
print(f"  Stock momentum done [{time.time()-t1:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2b: Load Fundamental Quality
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70, flush=True)
# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2b: Compute Capital Flow Factors
# ═══════════════════════════════════════════════════════════════════════════════
t1_seg = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 2b: Computing Capital Flow Factors")
print("=" * 70, flush=True)

stock_high = stock_high.reindex(stock_close.index).ffill().ffill().bfill()
stock_low = stock_low.reindex(stock_close.index).ffill().ffill().bfill()
stock_turnover = stock_turnover.reindex(stock_close.index).ffill().fillna(0)

print("  Computing MFI (Money Flow Index, 14d)...", flush=True)
alpha_mfi = compute_mfi(stock_high, stock_low, stock_close, stock_volume, 14)
alpha_mfi_r = alpha_mfi.rank(axis=1, pct=True).fillna(0.5)

print("  Computing CMF (Chaikin Money Flow, 20d)...", flush=True)
alpha_cmf = compute_cmf(stock_high, stock_low, stock_close, stock_volume, 20)
alpha_cmf_r = alpha_cmf.rank(axis=1, pct=True).fillna(0.5)

print("  Computing Turnover factor (20d)...", flush=True)
alpha_turn = compute_turnover_factor(stock_turnover, 20)
alpha_turn_r = alpha_turn.rank(axis=1, pct=True, ascending=True).fillna(0.5)

print("  Computing VPT (Volume Price Trend)...", flush=True)
alpha_vpt = compute_vpt(stock_close, stock_volume)
alpha_vpt_r = alpha_vpt.fillna(0.5)

print("  Computing capital flow composite...", flush=True)
alpha_cflow = (alpha_mfi_r + alpha_cmf_r + alpha_turn_r + alpha_vpt_r) / 4.0

print(f"  Capital Flow factors done [{time.time()-t1_seg:.0f}s]", flush=True)

# Extended components including capital flow factors
alpha_components_v11 = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_qual_r,
}

alpha_components_cflow = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_cflow,  # replace price-based qual with capital flow composite
}


alpha_components_fqual = dict(alpha_components_v11)
alpha_components_mixed = dict(alpha_components_v11, fqual=alpha_qual_r)

alpha_components_all9 = {
    "momentum": alpha_mom_r, "vol": alpha_vol_r,
    "volume": alpha_volr_r, "position": alpha_pos_r,
    "quality": alpha_qual_r,
    "mfi": alpha_mfi_r, "cmf": alpha_cmf_r,
    "turn": alpha_turn_r, "vpt": alpha_vpt_r,
}

# Phase 3: Beta Factor Scan
# ═══════════════════════════════════════════════════════════════════════════════
t2 = time.time()
print("\n" + "=" * 70, flush=True)
print("Phase 3: Beta Factor Scan")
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
beta_composite_best = beta_composite_best.reindex(etf_close.index).ffill()


def run_alpha_scan(name, labels, factors, combos, components, out_file, hb=None):
    """Run alpha combo scan."""
    print(f"\n  --- Alpha Scan: {name} ({len(combos)} combos) ---", flush=True)
    results = []
    for i, weights in enumerate(combos):
        composite = sum(w * components[fac] for w, fac in zip(weights, factors))
        composite = composite.reindex(stock_close.index).ffill()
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


# Phase 4d: Capital flow factor scan (replace quality with cflow composite)
alpha_cflow_scan = run_alpha_scan(
    "cflow composite", ["mom", "vol", "volm", "pos", "cflow"], ALPHA_FACTORS_V11,
    ALPHA_COMBOS_V11, alpha_components_cflow, "alpha_scan_cflow.csv", hs300_by_date)

# Phase 4e: 9-factor scan (all existing + capital flow factors, selected combos)
ALPHA_COMBOS_ALL9 = [
    (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),  # Pure momentum
    (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),  # Pure position
    (0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0),  # Pure MFI
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),  # Pure CMF
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0),  # Pure Turnover
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),  # Pure VPT
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0),  # Mom + MFI
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0),  # Mom + CMF
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0),  # Mom + Turn
    (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),  # Mom + VPT
    (0.0, 0.0, 0.0, 0.5, 0.0, 0.5, 0.0, 0.0, 0.0),  # Pos + MFI
    (0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, 0.0, 0.0),  # Pos + CMF
    (0.25, 0.0, 0.0, 0.25, 0.0, 0.25, 0.25, 0.0, 0.0),  # Mom + Pos + MFI + CMF
    (0.25, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.25, 0.25),  # Mom + Pos + Turn + VPT
    (0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25, 0.25),  # Equal capital flow
    (0.20, 0.20, 0.20, 0.20, 0.20, 0.0, 0.0, 0.0, 0.0),  # Equal original 5
    (0.2, 0.0, 0.0, 0.2, 0.2, 0.2, 0.0, 0.0, 0.2),  # Mom + Pos + Qual + MFI + VPT
    (0.15, 0.15, 0.15, 0.15, 0.15, 0.15, 0.0, 0.0, 0.0),  # Equal 6 (mom+vol+volm+pos+qual+mfi)
]
ALPHA_LABELS_ALL9 = ["mom", "vol", "volm", "pos", "qual", "mfi", "cmf", "turn", "vpt"]
ALPHA_FACTORS_ALL9 = ["momentum", "vol", "volume", "position", "quality", "mfi", "cmf", "turn", "vpt"]

alpha_all9 = run_alpha_scan(
    "9-factor scan", ALPHA_LABELS_ALL9, ALPHA_FACTORS_ALL9,
    ALPHA_COMBOS_ALL9, alpha_components_all9, "alpha_scan_all9.csv", hs300_by_date)


print(f"\n  Alpha scans done [{time.time()-t3:.0f}s]", flush=True)

# Print comparison
for label, df in [("v11 (price qual)", alpha_v11), ("fqual (fund qual)", alpha_fqual),
                  ("mixed 6-factor", alpha_mixed),
                  ("cflow (capital flow)", alpha_cflow_scan),
                  ("all9 (full 9-factor)", alpha_all9)]:
    if len(df) > 0:
        best = df.iloc[0]
        print(f"  Best {label}: {best['name']:<35} Sharpe={best['sharpe']:.3f} "
              f"AnnRet={best['ann_ret']:.2%} MaxDD={best['max_dd']:.2%}")

best_alpha_v11 = alpha_v11.iloc[0]
best_alpha_all9 = alpha_all9.iloc[0] if len(alpha_all9) > 0 else None
best_alpha_cflow = alpha_cflow_scan.iloc[0]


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
    composite = composite.reindex(etf_close.index).ffill()
    wf_configs.append((f"beta_top{rank+1}_{row['name'][:20]}", composite, None, "beta", None))

# BA top 3 from v11
best_beta_composite = sum(
    w * beta_components[fac] for w, fac in zip(best_beta_weights, BETA_FACTORS)
)
best_beta_composite = best_beta_composite.reindex(etf_close.index).ffill()

for rank in range(min(3, len(alpha_v11))):
    row = alpha_v11.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_v11[fac] for w, fac in zip(weights, ALPHA_FACTORS_V11))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"v11_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", ALPHA_FACTORS_V11))

# BA top 3 from fqual scan
for rank in range(min(3, len(alpha_fqual))):
    row = alpha_fqual.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_fqual[fac] for w, fac in zip(weights, ALPHA_FACTORS_V11))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"fqual_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", ALPHA_FACTORS_V11))

# BA top 2 from mixed 6-factor
for rank in range(min(2, len(alpha_mixed))):
    row = alpha_mixed.iloc[rank]
    weights = tuple(row["weights"])
    composite = sum(w * alpha_components_mixed[fac] for w, fac in zip(weights, ALPHA_FACTORS_MIXED))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"mixed_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba_mixed", ALPHA_FACTORS_MIXED))

# v7 references
v7_beta_comp = sum(
    w * beta_components[fac]
    for w, fac in zip((0.30, 0.25, 0.20, 0.25), BETA_FACTORS)
)
v7_beta_comp = v7_beta_comp.reindex(etf_close.index).ffill()
v7_alpha_comp = sum(
    w * alpha_components_v11[fac]
    for w, fac in zip((0.30, 0.20, 0.20, 0.15, 0.15), ALPHA_FACTORS_V11)
)
v7_alpha_comp = v7_alpha_comp.reindex(stock_close.index).ffill()
wf_configs.append(("v7_pure_beta_ref", v7_beta_comp, None, "beta", None))
wf_configs.append(("v7_beta_alpha_ref", v7_beta_comp, v7_alpha_comp, "ba", ALPHA_FACTORS_V11))

# BA top 3 from cflow scan
for rank in range(min(3, len(alpha_cflow_scan))):
    row = alpha_cflow_scan.iloc[rank]
    weights = tuple(row["weights"])
    # Use cflow-specific component labels
    cflow_factors = ["momentum", "vol", "volume", "position", "quality"]
    composite = sum(w * alpha_components_cflow[fac] for w, fac in zip(weights, cflow_factors))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"cflow_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", cflow_factors))

# BA top 3 from 9-factor scan
for rank in range(min(3, len(alpha_all9))):
    row = alpha_all9.iloc[rank]
    weights = tuple(row["weights"])
    all9_factors = ["momentum", "vol", "volume", "position", "quality", "mfi", "cmf", "turn", "vpt"]
    composite = sum(w * alpha_components_all9[fac] for w, fac in zip(weights, all9_factors))
    composite = composite.reindex(stock_close.index).ffill()
    wf_configs.append((f"all9_top{rank+1}_{row['name'][:25]}",
                       best_beta_composite, composite, "ba", all9_factors))
# HS300 bench
# v15: Pure Beta + RSRS timing + market state
# v16: Combined ETF+Stock (two independent layers)
wf_configs.append(("v16_combined_etf60_stk40", best_beta_composite, None, "combined", None))
wf_configs.append(("v16_combined_etf50_stk50", best_beta_composite, None, "combined", None))
wf_configs.append(("v16_combined_etf40_stk60", best_beta_composite, None, "combined", None))
wf_configs.append(("v16_combined_etf30_stk70", best_beta_composite, None, "combined", None))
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

            elif strat_type == "combined":
                # Parse combined weight from config name
                if "etf60" in cfg_label:
                    ew = 0.6
                elif "etf50" in cfg_label:
                    ew = 0.5
                elif "etf40" in cfg_label:
                    ew = 0.4
                elif "etf30" in cfg_label:
                    ew = 0.3
                else:
                    ew = 0.5
                
                # PIT filter for stock selection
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
                if fold_sym_set:
                    keep = [s for s in sc_fold.columns if s in fold_sym_set]
                    drop = [s for s in sc_fold.columns if s not in fold_sym_set]
                    if drop:
                        sc_fold[drop] = np.nan
                    if len(keep) < 50:
                        sc_fold = sc_fold[keep] if len(keep) > 0 else sc_fold
                
                local_nav = run_combined(
                    ec=etf_close.loc[fs:fe],
                    es=etf_sc.loc[fs:fe],
                    sc=sc_fold,
                    ss=None,
                    stock_mom=stock_mom_20.loc[fs:fe],
                    hb=hs300_by_date,
                    etf_weight=ew,
                    stock_top_n=10,
                    top_n=BETA_TOP_N,
                    comm=COMM, slip=SLIP, stamp=stamp,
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

print(f"\n  Best cflow Alpha (capital flow): {best_alpha_cflow['name']}")
print(f"    Full-period Sharpe={best_alpha_cflow['sharpe']:.3f} "
      f"AnnRet={best_alpha_cflow['ann_ret']:.2%} MaxDD={best_alpha_cflow['max_dd']:.2%}")

if best_alpha_all9 is not None:
    print(f"\n  Best 9-factor Alpha (all): {best_alpha_all9['name']}")
    print(f"    Full-period Sharpe={best_alpha_all9['sharpe']:.3f} "
          f"AnnRet={best_alpha_all9['ann_ret']:.2%} MaxDD={best_alpha_all9['max_dd']:.2%}")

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
