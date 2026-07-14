"""v8: Extended (2020-2026) + valuation factors in Alpha + PIT filtering.

Key improvements over v7:
  Extended folds (2020-2026, 12 folds)
  Valuation factors (PB, market_cap, DV) in Alpha
  PIT industry filtering per fold
  Fold-level PIT HS300 membership filtering
  1. Beta: multi-window momentum + volume confirmation + trend strength + low vol
  2. Alpha: multi-window momentum + low vol + volume flow + price position

  Walk-forward validation, stamp duty, PIT HS300 constituents — all carried forward from v6.
  Full multi-window OLS is expensive; we use ROC-based momentum for some windows.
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
COMM = 0.0005         # commission rate (5 bps each way)
SLIP = 0.001          # slippage (10 bps each way)
STAMP_DUTY = 0.0005   # A-share stamp duty (5 bps, sell side only)
BETA_TOP_N = 3
ALPHA_TOP_N = 5
BROAD_TOP_N = 20      # stocks to pick when ETF is broad-market
WINDOW = 20
MOMENTUM_WT = 0.7     # only used for V6-style comparison scoring
VOL_WT = 0.3

# Multi-factor weights for Beta
BETA_MOM_WT = 0.30     # multi-window momentum
BETA_VOL_WT = 0.25     # low volatility
BETA_VOLUME_WT = 0.20  # volume confirmation
BETA_TREND_WT = 0.25   # trend strength (R²)

# Multi-factor weights for Alpha
ALPHA_MOM_WT = 0.30
ALPHA_VOL_WT = 0.20
ALPHA_VOLUME_WT = 0.20
ALPHA_POSITION_WT = 0.15
ALPHA_QUALITY_WT = 0.15

CASH_PCT_THRESHOLD = 0.3

OUT = Path("data_cache/temp/research/beta_alpha_v8_extended")
OUT.mkdir(parents=True, exist_ok=True)
C = duckdb.connect()
t0 = time.time()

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

ETF2IND: dict[str, str] = {
    "512010.SH": "医药生物", "512170.SH": "医药生物",
    "512690.SH": "食品饮料", "512760.SH": "电子", "512480.SH": "电子",
    "512880.SH": "非银金融", "512800.SH": "银行", "512200.SH": "房地产",
    "159928.SZ": "商贸零售", "515700.SH": "汽车", "515030.SH": "汽车",
    "515050.SH": "通信", "159980.SZ": "有色金属",
}

BROAD_ETFS = {"510300.SH", "510050.SH", "510500.SH", "512100.SH",
              "159915.SZ", "588000.SH"}
FIXED_INCOME_ETFS = {"511010.SH", "511220.SH", "511880.SH"}
CASH_ETF = "511880.SH"

# ═══════════════════════════════════════════════════════════════════════════════
# Helper Functions
# ═══════════════════════════════════════════════════════════════════════════════

def risk_momentum(arr: np.ndarray) -> float:
    """Risk-adjusted momentum: slope * R2 from log-price OLS."""
    n = len(arr)
    if n < 5:
        return np.nan
    logp = np.log(arr)
    if not np.all(np.isfinite(logp)):
        return np.nan
    x = np.arange(n, dtype=float)
    A = np.vstack([x, np.ones(n)]).T
    slope, _intercept = np.linalg.lstsq(A, logp, rcond=None)[0]
    pred = slope * x + _intercept
    ss_res = np.sum((logp - pred) ** 2)
    ss_tot = max(np.sum((logp - np.mean(logp)) ** 2), 1e-10)
    r2 = 1.0 - ss_res / ss_tot
    return (np.exp(slope * 250) - 1.0) * max(r2, 0.0)


def compute_metrics(prices: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute standard performance metrics."""
    rets = prices.pct_change().dropna()
    if len(rets) < 5:
        return {"ann_ret": 0, "ann_vol": 0, "sharpe": 0, "max_dd": 0,
                "calmar": 0, "monthly_win": 0}
    ann_ret = (prices.iloc[-1] / prices.iloc[0]) ** (252.0 / len(rets)) - 1.0
    ann_vol = rets.std() * np.sqrt(252.0)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
    cum = (1.0 + rets).cumprod()
    dd = (cum - cum.cummax()) / cum.cummax()
    max_dd = dd.min()
    calmar = ann_ret / abs(max_dd) if max_dd < 0 else 0.0
    monthly = rets.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    monthly_win = (monthly > 0).mean()

    result: dict = {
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


# ── Multi-window momentum (uses ROC for speed on longer windows) ──

def compute_roc_momentum(df: pd.DataFrame, w: int) -> pd.DataFrame:
    """Simple rate-of-change momentum: (close_t / close_{t-w}) - 1."""
    return df.pct_change(w)


def compute_risk_momentum_series(df: pd.DataFrame, w: int) -> pd.DataFrame:
    """Risk-adjusted momentum for each column using rolling OLS."""
    return df.rolling(w).apply(risk_momentum, raw=False)


def compute_volatility(df: pd.DataFrame, w: int) -> pd.DataFrame:
    """Annualized volatility from log returns."""
    log_ret = np.log(df / df.shift(1))
    return log_ret.rolling(w).std() * np.sqrt(250)


def compute_volume_ratio(volume: pd.DataFrame, w: int) -> pd.DataFrame:
    """Volume ratio: current volume / w-day average volume."""
    return volume / volume.rolling(w).mean()


def compute_trend_r2(df: pd.DataFrame, w: int) -> pd.DataFrame:
    """R² from log-price linear regression over window w."""
    def _r2(arr):
        n = len(arr)
        if n < 5:
            return np.nan
        logp = np.log(arr)
        if not np.all(np.isfinite(logp)):
            return np.nan
        x = np.arange(n, dtype=float)
        A = np.vstack([x, np.ones(n)]).T
        slope, intercept = np.linalg.lstsq(A, logp, rcond=None)[0]
        pred = slope * x + intercept
        ss_res = np.sum((logp - pred) ** 2)
        ss_tot = max(np.sum((logp - np.mean(logp)) ** 2), 1e-10)
        return 1.0 - ss_res / ss_tot
    return df.rolling(w).apply(_r2, raw=False)


def compute_price_position(df: pd.DataFrame, w: int = 252) -> pd.DataFrame:
    """Position of current price in the w-day range (0-1)."""
    low = df.rolling(w).min()
    high = df.rolling(w).max()
    return (df - low) / (high - low).replace(0, np.nan)


# ── Multi-factor Score Computation ──

def compute_multifactor_beta_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute multi-factor composite score for ETFs.

    Factors:
      1. Multi-window momentum (10d, 20d, 60d ROC)
      2. Low volatility (20d, 60d)
      3. Volume confirmation (20d volume ratio)
      4. Trend strength (20d R²)

    Returns percentile-ranked composite score [0, 1] for each ETF per date.
    """
    # 1. Multi-window momentum (ROC for speed)
    mom_10 = compute_roc_momentum(close, 10)
    mom_20 = compute_roc_momentum(close, 20)
    mom_60 = compute_roc_momentum(close, 60)

    # Rank each window cross-sectionally
    mom_10_r = mom_10.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    mom_20_r = mom_20.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    mom_60_r = mom_60.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    momentum_score = (mom_10_r + mom_20_r + mom_60_r) / 3

    # 2. Low volatility
    vol_20 = compute_volatility(close, 20)
    vol_60 = compute_volatility(close, 60)
    vol_20_r = vol_20.rank(axis=1, pct=True, ascending=False).fillna(0.5)
    vol_60_r = vol_60.rank(axis=1, pct=True, ascending=False).fillna(0.5)
    vol_score = (vol_20_r + vol_60_r) / 2

    # 3. Volume confirmation
    if volume is not None:
        vol_ratio = compute_volume_ratio(volume, 20)
        volume_score = vol_ratio.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    else:
        volume_score = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    # 4. Trend strength (R²)
    r2_20 = compute_trend_r2(close, 20)
    r2_score = r2_20.rank(axis=1, pct=True, ascending=True).fillna(0.5)

    # Composite
    composite = (
        BETA_MOM_WT * momentum_score +
        BETA_VOL_WT * vol_score +
        BETA_VOLUME_WT * volume_score +
        BETA_TREND_WT * r2_score
    )
    return composite


def compute_multifactor_alpha_scores(
    close: pd.DataFrame,
    volume: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute multi-factor composite score for stocks.

    Factors:
      1. Multi-window momentum (5d, 10d, 20d, 60d ROC)
      2. Low volatility (20d, 60d)
      3. Volume/money flow (20d volume ratio)
      4. Price position (252-day high-low position)
      5. Quality proxy (close vs SMA-200 as trend health)

    Returns percentile-ranked composite score [0, 1] for each stock per date.
    """
    # 1. Multi-window momentum
    mom_5 = compute_roc_momentum(close, 5)
    mom_10 = compute_roc_momentum(close, 10)
    mom_20 = compute_roc_momentum(close, 20)
    mom_60 = compute_roc_momentum(close, 60)

    mom_5_r = mom_5.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    mom_10_r = mom_10.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    mom_20_r = mom_20.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    mom_60_r = mom_60.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    momentum_score = (mom_5_r + mom_10_r + mom_20_r + mom_60_r) / 4

    # 2. Low volatility
    vol_20 = compute_volatility(close, 20)
    vol_60 = compute_volatility(close, 60)
    vol_20_r = vol_20.rank(axis=1, pct=True, ascending=False).fillna(0.5)
    vol_60_r = vol_60.rank(axis=1, pct=True, ascending=False).fillna(0.5)
    vol_score = (vol_20_r + vol_60_r) / 2

    # 3. Volume flow
    if volume is not None:
        vol_ratio = compute_volume_ratio(volume, 20)
        volume_score = vol_ratio.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    else:
        volume_score = pd.DataFrame(0.5, index=close.index, columns=close.columns)

    # 4. Price position
    pos_252 = compute_price_position(close, 252)
    pos_score = pos_252.rank(axis=1, pct=True, ascending=True).fillna(0.5)

    # 5. Quality proxy: close above 200-day SMA
    sma200 = close.rolling(200).mean()
    quality_raw = (close / sma200).fillna(1.0)
    quality_score = quality_raw.rank(axis=1, pct=True, ascending=True).fillna(0.5)

    # Composite
    composite = (
        ALPHA_MOM_WT * momentum_score +
        ALPHA_VOL_WT * vol_score +
        ALPHA_VOLUME_WT * volume_score +
        ALPHA_POSITION_WT * pos_score +
        ALPHA_QUALITY_WT * quality_score
    )
    return composite


# ── Valuation Factors ──

def compute_valuation_score(
    pb: pd.DataFrame,
    pe: pd.DataFrame,
    market_cap: pd.DataFrame,
    dv_ttm: pd.DataFrame,
) -> pd.DataFrame:
    """Compute valuation composite score: small cap + low PB + high dividend + PE sanity."""
    # Low PB = value (rank ascending=False so low PB gets high score)
    pb_r = pb.ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
    
    # Market cap: rank ascending=True so small caps get higher score (size premium)
    cap_r = market_cap.ffill().rank(axis=1, pct=True, ascending=False).fillna(0.5)
    
    # Dividend yield: rank ascending=True so high div gets high score
    dv_r = dv_ttm.ffill().rank(axis=1, pct=True, ascending=True).fillna(0.5)
    
    # PE sanity: avoid extremes — score based on how close to median PE
    pe_sane = pe.ffill().copy()
    pe_median = pe_sane.median(axis=1)
    for idx in pe_median.index:
        pe_sane.loc[idx] = pe_sane.loc[idx].fillna(pe_median[idx])
    pe_dev = (pe_sane.sub(pe_median, axis=0)).abs()
    pe_r = pe_dev.rank(axis=1, pct=True, ascending=False).fillna(0.5)
    
    # Equal-weight composite
    val_score = (pb_r + cap_r + dv_r + pe_r) / 4.0
    return val_score

# ── V6-style Single-factor Scores (baseline comparison) ──

def compute_scores_v6(close: pd.DataFrame, window: int = WINDOW,
                      mom_wt: float = MOMENTUM_WT, vol_wt: float = VOL_WT) -> pd.DataFrame:
    """Compute combined momentum + low-volatility scores (V6 style, ROC-based for speed)."""
    mom = close.pct_change(window)
    mom_r = mom.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    vol = np.log(close / close.shift(1)).rolling(window).std() * np.sqrt(250)
    vol_r = vol.rank(axis=1, pct=True, ascending=True).fillna(0.5)
    return mom_wt * mom_r + vol_wt * vol_r


# ═══════════════════════════════════════════════════════════════════════════════
# Strategy Implementations
# ═══════════════════════════════════════════════════════════════════════════════

def run_pure_beta(
    ec: pd.DataFrame,
    es: pd.DataFrame,
    top_n: int = BETA_TOP_N,
    comm: float = COMM,
    slip: float = SLIP,
    stamp: float = STAMP_DUTY,
    cash_threshold: float = CASH_PCT_THRESHOLD,
) -> pd.Series:
    """Pure Beta: buy-and-hold top-N ETFs by scores, rebalanced monthly."""
    dates = ec.index.tolist()
    nav = pd.Series(1.0, index=dates, dtype=float)
    rebal_dates = set(pd.date_range(dates[0], dates[-1], freq="ME").intersection(dates))
    positions: list[tuple[str, float]] = []
    cost_per_trade = comm * 2 + slip * 2 + stamp

    for i, today in enumerate(dates):
        if i == 0:
            continue
        yesterday = dates[i - 1]

        # Update returns from existing positions
        if positions:
            dret = 0.0
            for item, weight in positions:
                if today in ec.index and yesterday in ec.index:
                    p_t = ec.loc[today, item]
                    p_y = ec.loc[yesterday, item]
                    if pd.notna(p_t) and pd.notna(p_y) and p_y > 0:
                        dret += weight * (p_t / p_y - 1.0)
            nav.iloc[i] = nav.iloc[i - 1] * (1.0 + dret)

        # Rebalance on schedule
        if today in rebal_dates:
            # Get scores for today (using yesterday's scores to avoid lookahead)
            scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
            valid = scores_t.dropna()
            if len(valid) == 0:
                positions = [(CASH_ETF, 1.0)]
                continue

            # Rank and pick top-N
            ranked = valid.sort_values(ascending=False)
            best = ranked.head(top_n)

            # Check if momentum is strong enough
            if ranked.iloc[0] < cash_threshold:
                positions = [(CASH_ETF, 1.0)]
                continue

            total_w = 1.0
            new_positions = [(code, total_w / len(best)) for code in best.index]
            positions = new_positions

            # Apply trading cost
            nav.iloc[i] *= (1.0 - cost_per_trade)

    return nav


def run_beta_alpha(
    ec: pd.DataFrame,
    es: pd.DataFrame,       # ETF scores
    sc: pd.DataFrame,       # stock close
    ss: pd.DataFrame,       # stock scores
    ind2stocks: dict[str, list[str]],
    top_n: int = ALPHA_TOP_N,
    broad_top_n: int = BROAD_TOP_N,
    comm: float = COMM,
    slip: float = SLIP,
    stamp: float = STAMP_DUTY,
    cash_threshold: float = CASH_PCT_THRESHOLD,
) -> pd.Series:
    """Beta+Alpha: pick ETFs → sector stocks → stock selection."""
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

        # Update returns from existing positions
        if positions:
            dret = 0.0
            for item, weight in positions:
                if item in etf_close.columns and today in ec.index and yesterday in ec.index:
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

        # ── Pick top-N ETFs by score ──
        scores_t = es.loc[yesterday] if yesterday in es.index else es.loc[today]
        valid_etf_scores = scores_t.dropna()
        if len(valid_etf_scores) == 0:
            positions = [(CASH_ETF, 1.0)]
            continue

        if valid_etf_scores.iloc[-1] > valid_etf_scores.max() * cash_threshold:
            pass  # momentum exists
        else:
            pass  # proceed anyway, may fall back to cash

        top_etfs = valid_etf_scores.sort_values(ascending=False).head(3).index.tolist()

        # ── Map ETFs to stocks ──
        selected_stocks: list[str] = []
        for etf_code in top_etfs:
            if etf_code in BROAD_ETFS:
                # Broad market: pick top stocks from entire HS300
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
                industry_stocks = ind2stocks.get(industry, [])
                # Filter to stocks that are in the scores DataFrame
                if yesterday in ss.index:
                    ind_scores = ss.loc[yesterday, [s for s in industry_stocks if s in ss.columns]].dropna()
                else:
                    ind_scores = ss.loc[today, [s for s in industry_stocks if s in ss.columns]].dropna()
                top_ind = ind_scores.sort_values(ascending=False).head(top_n).index.tolist()
                for sym in top_ind:
                    if sym not in selected_stocks and sym in sc.columns:
                        selected_stocks.append(sym)
            elif etf_code in FIXED_INCOME_ETFS:
                continue  # skip fixed income for stock selection
            else:
                # Non-mapped ETF (international, gold, etc.): hold ETF directly
                if etf_code not in selected_stocks:
                    selected_stocks.append(etf_code)

        # If no stocks selected, hold broad HS300 top or default to cash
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

        total_w = 1.0
        stock_count = len([s for s in selected_stocks if s in sc.columns])
        etf_count = len([s for s in selected_stocks if s in etf_close.columns])

        weights: list[tuple[str, float]] = []
        for sym in selected_stocks:
            if sym in sc.columns:
                # Stock: weight by sector proportion
                weight = total_w / max(stock_count, 1)
                weights.append((sym, weight))
            elif sym in etf_close.columns:
                weight = total_w / max(etf_count, 1)
                weights.append((sym, weight))
        positions = weights

        # Apply trading costs (correct: each position pays its per-trade cost × weight)
        n = max(len(selected_stocks), 1)
        avg_cost = (stock_count * cost_per_stock + etf_count * cost_per_etf) / n
        nav.iloc[i] *= (1.0 - min(avg_cost, 0.02))

    return nav


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1: Load Data
# ═══════════════════════════════════════════════════════════════════════════════

codes_str = ", ".join(repr(c) for c in ETF_CODES)

print("=" * 60, flush=True)
print("v7 Multi-factor Beta + Alpha — Data Loading")
print("=" * 60, flush=True)

# ── ETF Close ──
print("\nLoading ETF close data...", flush=True)
df = C.execute(f"""
    SELECT etf_code AS symbol, date::DATE AS date, close
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_close = df.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)
print(f"  ETF close: {etf_close.shape} [{time.time()-t0:.0f}s]", flush=True)

# ── ETF Volume ──
print("Loading ETF volume data...", flush=True)
dfv = C.execute(f"""
    SELECT etf_code AS symbol, date::DATE AS date, volume
    FROM read_parquet('data_cache/market_data/daily/etf_hist/**/*.parquet', union_by_name=True)
    WHERE etf_code IN ({codes_str})
      AND date >= '{START}' AND date <= '{END}'
""").fetchdf()
etf_volume = dfv.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="volume"
).sort_index().astype(float).fillna(0)
print(f"  ETF volume: {etf_volume.shape} [{time.time()-t0:.0f}s]", flush=True)

# ── HS300 Point-in-Time Memberships ──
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
ind_map: dict[str, str] = {}
for _, row in inds.iterrows():
    sym = str(row["symbol"]).upper()
    if sym in all_hs300_syms:
        ind_map[sym] = str(row["industry_l1"])
print(f"  Industry labels: {len(ind_map)} / {len(all_hs300_syms)} stocks", flush=True)

ind2stocks: dict[str, list[str]] = {}
for sym, ind_str in ind_map.items():
    ind2stocks.setdefault(ind_str, []).append(sym)

# ── Stock Close Data ──
print(f"\nLoading stock close for {len(all_hs300_syms)} symbols...", flush=True)
stock_close_list = []
chunk_size = 200
for i in range(0, len(all_hs300_syms), chunk_size):
    chunk = all_hs300_syms[i:i + chunk_size]
    chunk_str = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, close
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({chunk_str})
          AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    stock_close_list.append(chunk_df)

df = pd.concat(stock_close_list, ignore_index=True)
stock_close = df.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="close"
).sort_index().astype(float)

# Survival filter: >=250 days of data
min_data_days = 250
good_stocks: list[str] = []
for s in stock_close.columns:
    valid = stock_close[s].dropna()
    if len(valid) >= min_data_days:
        good_stocks.append(s)
stock_close = stock_close[good_stocks]
print(f"  After >=250d filter: {len(good_stocks)} stocks [{time.time()-t0:.0f}s]", flush=True)

# ── Stock Volume Data ──
print(f"Loading stock volume for {len(stock_close.columns)} symbols...", flush=True)
stock_vol_list = []
for i in range(0, len(stock_close.columns), chunk_size):
    chunk = list(stock_close.columns)[i:i + chunk_size]
    chunk_str = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date, volume
        FROM read_parquet('data_cache/market_data/daily/stock_daily/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({chunk_str})
          AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    stock_vol_list.append(chunk_df)

dfv = pd.concat(stock_vol_list, ignore_index=True)
stock_volume = dfv.drop_duplicates(["date", "symbol"]).pivot(
    index="date", columns="symbol", values="volume"
).sort_index().astype(float)
# Align volume to close stocks
stock_volume = stock_volume.reindex(columns=stock_close.columns).fillna(0)
print(f"  Stock volume: {stock_volume.shape} [{time.time()-t0:.0f}s]", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2: Compute Scores (all strategies)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 2: Computing Scores")
print("=" * 60, flush=True)

print("  Computing v6-style ETF scores (single 20d risk-momentum)...", flush=True)
etf_scores_v6 = compute_scores_v6(etf_close, WINDOW)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)

print("  Computing v7 multi-factor ETF scores...", flush=True)
etf_scores_v7 = compute_multifactor_beta_scores(etf_close, etf_volume)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)

print("  Computing v6-style stock scores...", flush=True)
stock_scores_v6 = compute_scores_v6(stock_close, WINDOW)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)

print("  Computing v7 multi-factor stock scores...", flush=True)
stock_scores_v7 = compute_multifactor_alpha_scores(stock_close, stock_volume)
print(f"    Done [{time.time()-t0:.0f}s]", flush=True)

# Align stock data to ETF dates
stock_close_aligned = stock_close.reindex(etf_close.index, method="ffill")
stock_close = stock_close_aligned
stock_scores_v6 = stock_scores_v6.reindex(etf_close.index, method="ffill")
stock_scores_v7 = stock_scores_v7.reindex(etf_close.index, method="ffill")

# ── Bench (HS300 ETF) ──
bench_nav = etf_close["510300.SH"] / etf_close["510300.SH"].iloc[0]


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2b: Compute Valuation-Augmented Alpha Scores
# ═══════════════════════════════════════════════════════════════════════════════

print("\nLoading stock valuation data...", flush=True)
val_list = []
for i in range(0, len(stock_close.columns), 200):
    chunk = list(stock_close.columns)[i:i + 200]
    cs = ", ".join(repr(s) for s in chunk)
    chunk_df = C.execute(f"""
        SELECT UPPER(symbol) AS symbol, date::DATE AS date,
            pb_ratio, pe_ratio, market_cap, dv_ttm
        FROM read_parquet('data_cache/market_data/daily/stock_valuation/**/*.parquet', union_by_name=True)
        WHERE UPPER(symbol) IN ({cs})
          AND date >= '{START}' AND date <= '{END}'
    """).fetchdf()
    val_list.append(chunk_df)

val_df = pd.concat(val_list, ignore_index=True).drop_duplicates(["date", "symbol"])

# Resample to weekly to reduce memory, then forward-fill to daily
val_panels: dict[str, pd.DataFrame] = {}
for col in ['pb_ratio', 'pe_ratio', 'market_cap', 'dv_ttm']:
    panel = val_df.pivot(index="date", columns="symbol", values=col).sort_index().astype(float)
    # Reindex to stock_close dates (forward-fill)
    panel = panel.reindex(stock_close.index, method="ffill")
    panel = panel.reindex(columns=stock_close.columns)
    val_panels[col] = panel

print(f"  Valuation panels: {{ {', '.join(f'{k}: {v.shape}' for k, v in val_panels.items())} }} [{time.time()-t0:.0f}s]", flush=True)

print("Computing valuation-augmented Alpha scores...", flush=True)
# Original V7 Alpha scores are stock_scores_v7
# V8 Alpha: original V7 + 15% valuation composite
val_score = compute_valuation_score(
    val_panels["pb_ratio"], val_panels["pe_ratio"],
    val_panels["market_cap"], val_panels["dv_ttm"],
)
# Keep original weights but shift 15% to valuation
V8_MOM_WT = 0.25
V8_VOL_WT = 0.15
V8_VOLUME_WT = 0.15
V8_POSITION_WT = 0.15
V8_QUALITY_WT = 0.15
V8_VAL_WT = 0.15

# Need original Alpha components for V8 scoring (reuse from stock_scores_v7)
# stock_scores_v7 = 0.30*mom + 0.20*vol + 0.20*volume + 0.15*position + 0.15*quality
# We recompute: V8 = 0.25*mom + 0.15*vol + 0.15*volume + 0.15*position + 0.15*quality + 0.15*val

# Fractional adjustment: V8 components from stock_scores_v7
# stock_scores_v7 = 0.30m + 0.20v + 0.20vo + 0.15p + 0.15q
# V8 = 0.25m + 0.15v + 0.15vo + 0.15p + 0.15q + 0.15val
# For non-valuation components, scale V7 components: new_wt / old_wt
# mom: 0.25/0.30 = 0.833, vol: 0.15/0.20 = 0.75, volume: 0.15/0.20 = 0.75
# position: 0.15/0.15 = 1.0, quality: 0.15/0.15 = 1.0
# We can reconstruct from scratch for clarity

# Compute components (reuse factor functions)
alpha_mom = compute_roc_momentum(stock_close, 5).rank(axis=1, pct=True).fillna(0.5)
alpha_mom += compute_roc_momentum(stock_close, 10).rank(axis=1, pct=True).fillna(0.5)
alpha_mom += compute_roc_momentum(stock_close, 20).rank(axis=1, pct=True).fillna(0.5)
alpha_mom += compute_roc_momentum(stock_close, 60).rank(axis=1, pct=True).fillna(0.5)
alpha_mom /= 4.0

v20_r = compute_volatility(stock_close, 20).rank(axis=1, pct=True, ascending=False).fillna(0.5)
v60_r = compute_volatility(stock_close, 60).rank(axis=1, pct=True, ascending=False).fillna(0.5)
alpha_vol_r = (v20_r + v60_r) / 2.0

alpha_volr = compute_volume_ratio(stock_volume, 20).rank(axis=1, pct=True).fillna(0.5)

alpha_pos = compute_price_position(stock_close, 252).rank(axis=1, pct=True).fillna(0.5)

sma200 = stock_close.rolling(200).mean()
alpha_qual = (stock_close / sma200).fillna(1.0).rank(axis=1, pct=True).fillna(0.5)

stock_scores_v8 = (
    V8_MOM_WT * alpha_mom + V8_VOL_WT * alpha_vol_r +
    V8_VOLUME_WT * alpha_volr + V8_POSITION_WT * alpha_pos +
    V8_QUALITY_WT * alpha_qual + V8_VAL_WT * val_score
)
stock_scores_v8 = stock_scores_v8.reindex(etf_close.index, method="ffill")
print(f"  Stock scores w/ valuation: {stock_scores_v8.shape} [{time.time()-t0:.0f}s]", flush=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3: Full-Period Backtests
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 3: Full-Period Backtests")
print("=" * 60, flush=True)

full_results = {}

for label, etf_scores, stock_scores in [
    ("v6_pure_beta", etf_scores_v6, None),
    ("v7_pure_beta", etf_scores_v7, None),
    ("v7_beta_alpha", etf_scores_v7, stock_scores_v7),
]:
    print(f"\n  Running {label}...", flush=True)
    try:
        if "beta_alpha" in label:
            nav = run_beta_alpha(
                etf_close, etf_scores, stock_close, stock_scores,
                ind2stocks,
            )
        else:
            nav = run_pure_beta(etf_close, etf_scores)

        metrics = compute_metrics(nav, bench_nav)
        full_results[label] = {"metrics": metrics}
        print(f"    AnnRet={metrics['ann_ret']:.2%} Sharpe={metrics['sharpe']:.2f} "
              f"MaxDD={metrics['max_dd']:.2%} [{time.time()-t0:.0f}s]", flush=True)
    except Exception as e:
        print(f"    FAILED: {e}", flush=True)
        full_results[label] = {"error": str(e)}

# Also run V6 baseline for pure beta + beta-alpha
print("  Running v6_beta_alpha (v6 scores for both)...", flush=True)
try:
    nav_v6_ba = run_beta_alpha(
        etf_close, etf_scores_v6, stock_close, stock_scores_v6,
        ind2stocks,
    )
    metrics = compute_metrics(nav_v6_ba, bench_nav)
    full_results["v6_beta_alpha"] = {"metrics": metrics}
    print(f"    AnnRet={metrics['ann_ret']:.2%} Sharpe={metrics['sharpe']:.2f} "
          f"MaxDD={metrics['max_dd']:.2%}", flush=True)
except Exception as e:
    print(f"    FAILED: {e}", flush=True)
    full_results["v6_beta_alpha"] = {"error": str(e)}

# Print comparison table
print("\n  Full-Period Comparison:")
print(f"  {'Strategy':<25} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
for label in ["v6_pure_beta", "v7_pure_beta", "v6_beta_alpha", "v7_beta_alpha"]:
    r = full_results.get(label, {})
    if "metrics" in r:
        m = r["metrics"]
        print(f"  {label:<25} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir',0):>7.2f}")
    else:
        print(f"  {label:<25} {'FAILED':>8}")
bm = compute_metrics(bench_nav)
print(f"  {'HS300':<25} {bm['ann_ret']:>7.2%} {bm['sharpe']:>7.2f} "
      f"{bm['max_dd']:>7.2%} {'-':>8}")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4: Walk-Forward Validation (6 folds, 2023-2025)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 4: Walk-Forward Validation")
print("=" * 60, flush=True)

FOLDS = [
    ("2020-09-01", "2021-02-28"),   # 1: Post-COVID recovery
    ("2021-03-01", "2021-08-31"),   # 2: Peak recovery
    ("2021-09-01", "2022-02-28"),   # 3: Taper tantrum
    ("2022-03-01", "2022-08-31"),   # 4: Rate hike begins
    ("2022-09-01", "2023-02-28"),   # 5: Bear market bottom
    ("2023-03-01", "2023-08-31"),   # 6: AI rally
    ("2023-09-01", "2024-02-29"),   # 7: Correction
    ("2024-03-01", "2024-08-31"),   # 8: Recovery
    ("2024-09-01", "2025-02-28"),   # 9: Further recovery
    ("2025-03-01", "2025-08-31"),   # 10: continuation
    ("2025-09-01", "2026-02-28"),   # 11: continuation
    ("2026-03-01", "2026-06-30"),   # 12: end
]

# Score configs to validate
WF_CONFIGS = [
    ("v6_pure_beta", etf_scores_v6, None, "pure_beta"),
    ("v7_pure_beta", etf_scores_v7, None, "pure_beta"),
    ("v7_beta_alpha", etf_scores_v7, stock_scores_v7, "beta_alpha"),
    ("v8_beta_alpha_val", etf_scores_v7, stock_scores_v8, "beta_alpha"),
]

for cost_label, stamp in [("wostamp", 0.0), ("wstamp", STAMP_DUTY)]:
    print(f"\n  === Cost model: {cost_label} (stamp duty={stamp:.1%}) ===", flush=True)

    wf_data: dict[str, dict] = {}
    for cfg_label, etf_sc, stock_sc, strat_type in WF_CONFIGS:
        fold_results = []
        oos_rets_list = []

        for fold_idx, (fs, fe) in enumerate(FOLDS):
            etf_scores_fold = etf_sc.loc[fs:fe]

            if strat_type == "pure_beta":
                local_nav = run_pure_beta(
                    etf_close.loc[fs:fe],
                    etf_scores_fold,
                    stamp=stamp,
                )
            else:
                # ── PIT HS300 filtering per fold ──
                fold_sym_set = set()
                # Find closest HS300 snapshot to fold start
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

                # ── PIT industry filtering per fold ──
                fold_inds = C.execute(f"""
                    SELECT DISTINCT UPPER(symbol) AS symbol, industry_l1
                    FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True)
                    WHERE fetch_date = (SELECT MAX(fetch_date) FROM read_parquet('data_cache/market_data/meta/industry/**/*.parquet', union_by_name=True) WHERE fetch_date <= '{fe}')
                """).fetchdf()
                fold_ind2stocks: dict[str, list[str]] = {}
                for _, row in fold_inds.iterrows():
                    s = str(row["symbol"]).upper()
                    ind = str(row["industry_l1"])
                    if fold_sym_set and s not in fold_sym_set:
                        continue
                    fold_ind2stocks.setdefault(ind, []).append(s)

                local_nav = run_beta_alpha(
                    etf_close.loc[fs:fe],
                    etf_scores_fold,
                    sc_fold,
                    ss_fold,
                    fold_ind2stocks,
                    stamp=stamp,
                )

            bench_fold = bench_nav.loc[fs:fe]
            if len(local_nav) > 1:
                m = compute_metrics(local_nav, bench_fold)
                fold_results.append({
                    "fold": fold_idx + 1,
                    "period": f"{fs} → {fe}",
                    "ann_ret": m["ann_ret"],
                    "sharpe": m["sharpe"],
                    "max_dd": m["max_dd"],
                    "ir": m.get("ir", 0),
                })
                daily_ret = local_nav.pct_change().dropna()
                oos_rets_list.append(pd.DataFrame({
                    "date": daily_ret.index,
                    "ret": daily_ret.values,
                    "strategy": cfg_label,
                }))

        # Aggregate OOS
        if oos_rets_list:
            oos_combined = pd.concat(oos_rets_list).sort_values("date")
            oos_nav = (1 + oos_combined["ret"]).cumprod()
            oos_nav.index = oos_combined["date"]
            agg = compute_metrics(oos_nav, bench_nav)
            wf_data[cfg_label] = {
                "agg": agg,
                "folds": fold_results,
            }

    # Print walk-forward results
    print(f"\n    Walk-Forward OOS Aggregated ({cost_label}):")
    print(f"    {'Strategy':<25} {'AnnRet':>8} {'Sharpe':>8} {'MaxDD':>8} {'IR':>8}")
    print(f"    {'-'*25} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for cfg_label, wd in wf_data.items():
        m = wd["agg"]
        print(f"    {cfg_label:<25} {m['ann_ret']:>7.2%} {m['sharpe']:>7.2f} "
              f"{m['max_dd']:>7.2%} {m.get('ir',0):>7.2f}")
    print(f"    {'HS300':<25} {bm['ann_ret']:>7.2%} {bm['sharpe']:>7.2f} "
          f"{bm['max_dd']:>7.2%} {'-':>8}")

    # Per-fold breakdown
    for cfg_label, wd in wf_data.items():
        print(f"\n    Per-Fold OOS ({cfg_label}):")
        for fr in wd["folds"]:
            print(f"      Fold {fr['fold']}: {fr['period']:>22} | "
                  f"AnnRet={fr['ann_ret']:>7.2%} Sharpe={fr['sharpe']:>7.2f}")

    # Save results
    wf_out = {}
    for cfg_label, wd in wf_data.items():
        wf_out[cfg_label] = {
            "oos_aggregated": wd["agg"],
            "folds": wd["folds"],
        }

    with open(OUT / f"result_{cost_label}.json", "w") as f:
        json.dump(wf_out, f, indent=2, ensure_ascii=False)

    # Save fold CSV for main config
    for cfg_label, wd in wf_data.items():
        pd.DataFrame(wd["folds"]).to_csv(
            OUT / f"fold_{cost_label}_{cfg_label}.csv", index=False
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5: Parameter Sensitivity (for v7 pure beta)
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 60, flush=True)
print("Phase 5: Parameter Sensitivity (v7 Pure Beta)")
print("=" * 60, flush=True)

# Test sensitivity to beta weight distribution
SENS_CONFIGS = {
    "default": (0.30, 0.25, 0.20, 0.25),
    "mom_heavy": (0.50, 0.20, 0.15, 0.15),
    "vol_heavy": (0.20, 0.40, 0.20, 0.20),
    "volume_heavy": (0.25, 0.20, 0.35, 0.20),
    "trend_heavy": (0.25, 0.20, 0.15, 0.40),
    "equal": (0.25, 0.25, 0.25, 0.25),
}

sens_results = []
for sens_label, (mw, vw, vow, tw) in SENS_CONFIGS.items():
    # Temporarily override weights
    BETA_MOM_WT, BETA_VOL_WT, BETA_VOLUME_WT, BETA_TREND_WT = mw, vw, vow, tw

    scores = compute_multifactor_beta_scores(etf_close, etf_volume)
    nav = run_pure_beta(etf_close, scores, stamp=STAMP_DUTY)
    m = compute_metrics(nav, bench_nav)
    sens_results.append({
        "config": sens_label,
        "weights": f"m{mw:.2f}_v{vw:.2f}_vo{vow:.2f}_t{tw:.2f}",
        "ann_ret": m["ann_ret"], "sharpe": m["sharpe"],
        "max_dd": m["max_dd"], "ir": m.get("ir", 0),
    })

print(f"  {'Config':<15} | {'AnnRet':>8} | {'Sharpe':>8} | {'MaxDD':>8} | {'IR':>8}")
print(f"  {'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")
for sr in sens_results:
    print(f"  {sr['config']:<15} | {sr['ann_ret']:>7.2%} | {sr['sharpe']:>7.2f} | "
          f"{sr['max_dd']:>7.2%} | {sr['ir']:>7.2f}")

# Reset to defaults
BETA_MOM_WT, BETA_VOL_WT, BETA_VOLUME_WT, BETA_TREND_WT = 0.30, 0.25, 0.20, 0.25

pd.DataFrame(sens_results).to_csv(OUT / "param_sensitivity.csv", index=False)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6: Summary
# ═══════════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70, flush=True)
print("FINAL ASSESSMENT — v7 Multi-factor Beta + Alpha")
print("=" * 70, flush=True)

# Load and compare with v6
try:
    v6_result_path = Path("data_cache/temp/research/beta_alpha_v6_wf/result_wstamp.json")
    if v6_result_path.exists():
        with open(v6_result_path) as f:
            v6_result = json.load(f)
        v6_pb = v6_result["oos_aggregated"]["pure_beta"]
        v6_ba = v6_result["oos_aggregated"]["beta_alpha"]
        print(f"\n  v6 Baseline (w/ stamp duty, OOS 2023-2025):")
        print(f"    Pure Beta:   Sharpe={v6_pb['sharpe']:.2f} AnnRet={v6_pb['ann_ret']:.2%} "
              f"MaxDD={v6_pb['max_dd']:.2%}")
        print(f"    Beta+Alpha:  Sharpe={v6_ba['sharpe']:.2f} AnnRet={v6_ba['ann_ret']:.2%} "
              f"MaxDD={v6_ba['max_dd']:.2%}")
except Exception:
    pass

print(f"\n  v7 Multi-factor (w/ stamp duty, OOS 2023-2025):")
for cfg_label in WF_CONFIGS:
    cl = cfg_label[0]
    try:
        with open(OUT / "result_wstamp.json") as f:
            v7_result = json.load(f)
        if cl in v7_result:
            m = v7_result[cl]["oos_aggregated"]
            print(f"    {cl:<20} Sharpe={m['sharpe']:.2f} AnnRet={m['ann_ret']:.2%} "
                  f"MaxDD={m['max_dd']:.2%} IR={m.get('ir',0):.2f}")
    except Exception:
        pass

print(f"\n  ---")
print(f"  Total runtime: {time.time()-t0:.0f}s")
print(f"  Full results in: {OUT}")
print(f"\n  Key questions answered by this run:")
print(f"  1. Does multi-factor Beta beat single 20d momentum?")
print(f"  2. Does multi-factor Alpha now add value over Pure Beta?")
print(f"  3. How sensitive are results to weight choices?")
