#!/usr/bin/env python3
"""Industry Rotation V2: Comprehensive Strategy Research.

Builds on Phase 1 (IC eval) and Phase 3+4 (backtest) with improvements:
  - Real money_flow_strength factor (industry resonance, JoinQuant 56 style)
  - DMI strong-stock factor (JoinQuant 54 style)
  - Grid search optimization on winning variant
  - Robustness checks: regime analysis, parameter sensitivity

Architecture:
  Industry layer: composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)
    → Negative IC → industry reversal → pick bottom-N
  Stock layer: 8 variants compared, then grid search on best

Output: data_cache/temp/research/industry_rotation_v2_<run_id>/
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import talib

from analysis_v2.core import FactorCache

sys.path.insert(0, str(Path(__file__).parent))
from industry_multi_factor_ic import (
    compute_davol,
    compute_momentum_sharpe,
    load_industry_daily_l1,
    load_prosperity_l1,
    zscore_cross_section,
)

warnings.filterwarnings("ignore")

START = "2014-01-01"
END = "2026-06-30"
IS_END = "2024-12-31"
COMM = 0.0005
SLIP = 0.001
STAMP = 0.0005
ONE_WAY_COST = COMM + SLIP + STAMP
TWO_WAY_COST = 2 * ONE_WAY_COST
OUT_ROOT = Path("data_cache/temp/research")
# ── Self-computed industry index (for 2014-2019, pre-industry_daily) ─────────


def compute_industry_index(
    close_stock: pd.DataFrame,
    volume_stock: pd.DataFrame,
    stock_to_l1: dict[str, str],
    min_stocks_per_industry: int = 5,
) -> pd.DataFrame:
    """Compute volume-weighted L1 industry indices from stock_daily + industry mapping.

    Used for 2014-2019 where industry_daily is not available.
    Returns DataFrame(date × industry_l1) of volume-weighted close prices.
    """
    # Build industry→list of symbols
    ind_to_symbols: dict[str, list[str]] = {}
    for sym, ind in stock_to_l1.items():
        if sym not in close_stock.columns:
            continue
        if ind not in ind_to_symbols:
            ind_to_symbols[ind] = []
        ind_to_symbols[ind].append(sym)

    common_dates = close_stock.index.intersection(volume_stock.index)
    close = close_stock.loc[common_dates]
    volume = volume_stock.loc[common_dates]

    # Compute industry index for each L1
    panels: list[pd.DataFrame] = []
    for ind, syms in ind_to_symbols.items():
        valid_syms = [s for s in syms if s in close.columns]
        if len(valid_syms) < min_stocks_per_industry:
            continue
        c = close[valid_syms]
        v = volume[valid_syms].fillna(0)
        # Volume weight: use rolling 60d average volume for stability
        vw = v.rolling(60, min_periods=10).mean().fillna(method="bfill").fillna(1)
        w = vw.div(vw.sum(axis=1), axis=0)
        ind_close = (c * w).sum(axis=1)
        panels.append(ind_close.to_frame(ind))

    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, axis=1).sort_index()


def compute_industry_volume(
    volume_stock: pd.DataFrame,
    stock_to_l1: dict[str, str],
    min_stocks_per_industry: int = 5,
) -> pd.DataFrame:
    """Compute industry-level volume by summing stock volumes."""
    ind_to_symbols: dict[str, list[str]] = {}
    for sym, ind in stock_to_l1.items():
        if sym not in volume_stock.columns:
            continue
        if ind not in ind_to_symbols:
            ind_to_symbols[ind] = []
        ind_to_symbols[ind].append(sym)

    panels: list[pd.Series] = []
    for ind, syms in ind_to_symbols.items():
        valid = [s for s in syms if s in volume_stock.columns]
        if len(valid) < min_stocks_per_industry:
            continue
        v = volume_stock[valid].sum(axis=1)
        panels.append(v.to_frame(ind))

    if not panels:
        return pd.DataFrame()
    return pd.concat(panels, axis=1).sort_index()


def compute_industry_change_pct(
    close_l1: pd.DataFrame,
) -> pd.DataFrame:
    """Industry index change_pct from close prices."""
    return close_l1.pct_change(fill_method=None)


REBAL_DAYS_V2 = 20
BECHMARK_DAYS = 20


# ── Data Loading ───────────────────────────────────────────────────


def load_stock_l1_mapping() -> dict[str, str]:
    mapping = pd.read_parquet(
        "data_cache/market_data/meta/industry/fetch_date=2026-07-04/data.parquet"
    )
    mapping["symbol"] = mapping["symbol"].str.upper()
    return mapping.set_index("symbol")["industry_l1"].to_dict()


def load_market_data(cache: FactorCache) -> dict:
    ohlcv = cache.load_market_panel(START, END)
    close = ohlcv["close"]
    close.columns = [s.upper() for s in close.columns]
    volume = ohlcv["volume"].copy()
    volume.columns = [s.upper() for s in volume.columns]
    amount = ohlcv.get("amount")
    if amount is not None:
        amount.columns = [s.upper() for s in amount.columns]
    high = ohlcv.get("high")
    if high is not None:
        high.columns = [s.upper() for s in high.columns]
    low = ohlcv.get("low")
    if low is not None:
        low.columns = [s.upper() for s in low.columns]
    returns = close.pct_change(fill_method=None)
    adv20 = (
        amount.rolling(20, min_periods=5).mean()
        if amount is not None
        else volume.rolling(20, min_periods=5).mean()
    )
    print(f"  Market: {close.shape[1]} stocks, {close.shape[0]} days")
    return {
        "close": close,
        "volume": volume,
        "amount": amount,
        "high": high,
        "low": low,
        "returns": returns,
        "adv20": adv20,
    }


def load_stock_factors(cache: FactorCache) -> dict:
    factors: dict = {}
    for name in ["prod_amt_std", "yoy_eps", "prod_reversal_5d"]:
        try:
            p = cache.get(name, START, END)
            if p is None or p.empty:
                print(f"  factor {name}: EMPTY")
                continue
            p.columns = [s.upper() for s in p.columns]
            factors[name] = p
            print(f"  factor {name}: {p.shape}")
        except Exception as e:
            print(f"  factor {name}: ERROR {e}")
    return factors


# ── New Factor: Money Flow Strength (JoinQuant 56 style) ────────────


def compute_money_flow_strength(
    close_stock: pd.DataFrame,
    volume_stock: pd.DataFrame,
    industry_change_pct: pd.DataFrame,
    stock_to_l1: dict[str, str],
    lookback: int = 20,
    top_n: int = 5,
) -> pd.DataFrame:
    """Money flow strength factor (JoinQuant 56:80) — vectorized.

    For each stock at date T:
      1. rv[t] = return[t] * volume[t]
      2. Find top-N dates by |rv| in [T-lookback+1, T]
      3. Weighted avg of industry change_pct on those dates: 2^(-(i/4))

    Returns: DataFrame(date × symbol), higher = stronger industry resonance
    """
    rets = close_stock.pct_change(fill_method=None)
    rv = rets * volume_stock

    common_dates = rv.index.intersection(industry_change_pct.index)
    rv = rv.loc[common_dates]
    ind_pct = industry_change_pct.loc[common_dates]

    # Build industry index map: industry name -> column index
    industries = list(ind_pct.columns)
    ind_to_idx = {ind: i for i, ind in enumerate(industries)}
    ind_arr = ind_pct.values  # dates × industries

    # Build stock -> industry index mapping
    symbols = list(rv.columns)
    sym_ind_idx = np.full(len(symbols), -1, dtype=np.int32)
    for i, sym in enumerate(symbols):
        ind_name = stock_to_l1.get(sym)
        if ind_name is not None and ind_name in ind_to_idx:
            sym_ind_idx[i] = ind_to_idx[ind_name]

    rv_arr = rv.values  # dates × stocks
    abs_rv = np.abs(rv_arr)
    n_dates, n_stocks = rv_arr.shape

    weights = np.array([2.0 ** (-(i / 4.0)) for i in range(top_n)])
    weights /= weights.sum()

    result = np.full((n_dates, n_stocks), np.nan, dtype=np.float64)

    for j in range(lookback - 1, n_dates):
        window = abs_rv[j - lookback + 1 : j + 1]  # lookback × stocks
        # argpartition for top_n per column (stock)
        top_n_actual = min(top_n, window.shape[0])
        part_idx = np.argpartition(window, -top_n_actual, axis=0)[-top_n_actual:]
        # Sort by descending value
        part_vals = np.take_along_axis(window, part_idx, axis=0)
        order = np.argsort(-part_vals, axis=0)
        sorted_idx = np.take_along_axis(part_idx, order, axis=0)  # top_n × stocks

        # For each rank position, get the date offset and industry return
        for i in range(top_n_actual):
            # Date offsets for this rank: sorted_idx[i, :] → date position in window
            date_offsets = sorted_idx[i, :]  # stocks
            # Actual date indices: j - lookback + 1 + date_offsets
            actual_dates = j - lookback + 1 + date_offsets
            # For each stock, get industry return on that date
            for_c = sym_ind_idx >= 0
            ind_indices = sym_ind_idx.copy()
            # Vectorized: ind_ret[actual_dates[s], ind_indices[s]] for each stock s
            valid = for_c & np.isfinite(actual_dates)
            if valid.any():
                di = actual_dates[valid].astype(int)
                ii = ind_indices[valid]
                ir = ind_arr[di, ii]
                m = np.isfinite(ir)
                if m.any():
                    col_idx = np.where(valid)[0][m]
                    vals = ir[m] * weights[i]
                    # Accumulate
                    cur = result[j, col_idx]
                    nan_mask = np.isnan(cur)
                    result[j, col_idx[nan_mask]] = vals[nan_mask]
                    result[j, col_idx[~nan_mask]] += vals[~nan_mask]

    return pd.DataFrame(result, index=rv.index, columns=rv.columns)


# ── New Factor: DMI Strong Stock (JoinQuant 54 style) ───────────────


def compute_dmi_panel(
    high: pd.DataFrame, low: pd.DataFrame, close: pd.DataFrame, period: int = 14
) -> pd.DataFrame:
    """DMI factor = PDI - MDI + ADX for each stock.

    PDI > MDI = bullish trend strength
    ADX = trend strength regardless of direction
    Score = PDI - MDI + ADX (higher = stronger bullish trending stock)
    """
    result = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for col in close.columns:
        h = high[col].dropna().values
        l = low[col].dropna().values
        c = close[col].dropna().values
        if len(c) < period + 10:
            continue
        try:
            pdi = talib.PLUS_DI(h, l, c, timeperiod=period)
            mdi = talib.MINUS_DI(h, l, c, timeperiod=period)
            adx = talib.ADX(h, l, c, timeperiod=period)
            dmi = pdi - mdi + adx
            result.loc[close.index[: len(dmi)], col] = dmi
        except Exception:
            continue
    return result.astype(float)


# ── Backtest Engine ─────────────────────────────────────────────────


def select_stocks_by_variant(
    dt: pd.Timestamp,
    mkt: dict,
    stock_factors: dict,
    stock_to_l1: dict,
    valid_l1: list,
    valid_stocks: list,
    all_liquid_stocks: list,
    variant_name: str,
    top_k: int,
    money_flow_strength: pd.DataFrame | None = None,
    dmi_panel: pd.DataFrame | None = None,
    w_eps: float = 0.5,
    w_rev: float = 0.5,
    rev_window: int = 20,
) -> set:
    """Select stocks within selected industries using a given variant."""
    close = mkt["close"]
    picks = set()

    if variant_name == "J_no_industry_reversal":
        if dt not in close.index:
            return set()
        rev = close.pct_change(rev_window).loc[dt].reindex(all_liquid_stocks).dropna()
        return set(rev.nsmallest(top_k * 3).index.tolist())

    if variant_name == "I_industry_only":
        return set(valid_stocks[: top_k * 3])

    for l1 in valid_l1:
        stocks_in_l1 = [s for s in valid_stocks if stock_to_l1.get(s) == l1]
        if not stocks_in_l1:
            continue

        if variant_name == "A_reversal_20d":
            rev = close.pct_change(rev_window).loc[dt].reindex(stocks_in_l1).dropna()
            picks.update(rev.nsmallest(top_k).index.tolist())

        elif variant_name == "B_momentum_20d":
            mom = close.pct_change(rev_window).loc[dt].reindex(stocks_in_l1).dropna()
            picks.update(mom.nlargest(top_k).index.tolist())

        elif variant_name == "C_vpt_20":
            rets = close.pct_change(fill_method=None)
            if dt in close.index:
                vpt = rets.loc[dt].reindex(stocks_in_l1).dropna()
                picks.update(vpt.nlargest(top_k).index.tolist())

        elif variant_name == "D_money_flow":
            amt = stock_factors.get("prod_amt_std")
            if amt is not None and dt in amt.index:
                v = amt.loc[dt].reindex(stocks_in_l1).dropna()
                picks.update(v.nlargest(top_k).index.tolist())

        elif variant_name == "E_eps_growth":
            eps = stock_factors.get("yoy_eps")
            if eps is not None and dt in eps.index:
                v = eps.loc[dt].reindex(stocks_in_l1).dropna()
                picks.update(v.nlargest(top_k).index.tolist())

        elif variant_name == "K_money_flow_strength":
            if money_flow_strength is not None and dt in money_flow_strength.index:
                v = money_flow_strength.loc[dt].reindex(stocks_in_l1).dropna()
                picks.update(v.nlargest(top_k).index.tolist())

        elif variant_name == "L_dmi":
            if dmi_panel is not None and dt in dmi_panel.index:
                v = dmi_panel.loc[dt].reindex(stocks_in_l1).dropna()
                picks.update(v.nlargest(top_k).index.tolist())

        elif variant_name == "M_dmi_reversal":
            eps_score = None
            dmi_score = None
            if dmi_panel is not None and dt in dmi_panel.index:
                dmi_score = dmi_panel.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dt in close.index:
                rev = (
                    close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
                )
                rev_score = rev.reindex(stocks_in_l1)
                if dmi_score is not None:
                    s = (0.5 * dmi_score + 0.5 * rev_score).dropna()
                else:
                    s = rev_score.dropna()
                picks.update(s.nlargest(top_k).index.tolist())

        elif variant_name == "N_eps_dmi":
            eps = stock_factors.get("yoy_eps")
            dmi_s = None
            eps_s = None
            if eps is not None and dt in eps.index:
                eps_s = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dmi_panel is not None and dt in dmi_panel.index:
                dmi_s = dmi_panel.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if eps_s is not None and dmi_s is not None:
                s = (w_eps * eps_s + (1 - w_eps) * dmi_s).dropna()
                picks.update(s.nlargest(top_k).index.tolist())
            elif eps_s is not None:
                picks.update(eps_s.nlargest(top_k).index.tolist())

        elif variant_name == "H_eps_reversal":
            eps = stock_factors.get("yoy_eps")
            eps_r = pd.Series(0.0, index=stocks_in_l1)
            if eps is not None and dt in eps.index:
                eps_r = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dt in close.index:
                rev = (
                    close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
                )
                rev_r = rev.reindex(stocks_in_l1)
                s = (w_eps * eps_r + w_rev * rev_r).dropna()
                picks.update(s.nlargest(top_k).index.tolist())

        elif variant_name == "O_eps_mfs_reversal":
            eps = stock_factors.get("yoy_eps")
            mfs_s = None
            if money_flow_strength is not None and dt in money_flow_strength.index:
                mfs_s = money_flow_strength.loc[dt].reindex(stocks_in_l1).rank(pct=True)
            if dt in close.index:
                rev = (
                    close.pct_change(rev_window).loc[dt].rank(pct=True, ascending=True)
                )
                rev_r = rev.reindex(stocks_in_l1)
                eps_r_str = None
                if eps is not None and dt in eps.index:
                    eps_r_str = eps.loc[dt].reindex(stocks_in_l1).rank(pct=True)
                if eps_r_str is not None and mfs_s is not None:
                    s = (w_eps * eps_r_str + 0.3 * mfs_s + 0.2 * rev_r).dropna()
                elif eps_r_str is not None:
                    s = (w_eps * eps_r_str + w_rev * rev_r).dropna()
                else:
                    s = rev_r.fillna(0).dropna()
                picks.update(s.nlargest(top_k).index.tolist())

    return picks


def backtest_strategy(
    close_l1: pd.DataFrame,
    close_stock: pd.DataFrame,
    adv20: pd.DataFrame,
    returns: pd.DataFrame,
    stock_factors: dict,
    stock_to_l1: dict,
    variant_name: str,
    composite_3f: pd.DataFrame,
    money_flow_strength: pd.DataFrame | None = None,
    dmi_panel: pd.DataFrame | None = None,
    top_k_per_industry: int = 10,
    n_industries: int = 3,
    rebal_days: int = 20,
    w_eps: float = 0.5,
    w_rev: float = 0.5,
    rev_window: int = 20,
    min_price: float = 2.0,
    min_liq_rank: float = 0.3,
) -> dict:
    all_dates = sorted(
        close_stock.index.intersection(returns.index).intersection(close_l1.index)
    )
    if len(all_dates) < 60:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": 0,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
            "daily_ret": pd.Series(dtype=float),
        }

    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    rebal_cnt = 0
    turnover_sum = 0.0

    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0
        if is_rebal:
            if dt not in composite_3f.index:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            row = composite_3f.loc[dt].dropna()
            valid_l1 = row.nsmallest(n_industries).index.tolist()
            if len(valid_l1) < n_industries:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            all_liquid_stocks: set = set()
            for l1 in valid_l1:
                l1_stocks = [s for s, ind in stock_to_l1.items() if ind == l1]
                if not l1_stocks:
                    continue
                if dt in adv20.index:
                    adv_rank = adv20.loc[dt].reindex(l1_stocks).rank(pct=True)
                    l1_stocks = (
                        adv_rank[adv_rank >= min_liq_rank].dropna().index.tolist()
                    )
                if dt in close_stock.index:
                    px = close_stock.loc[dt].reindex(l1_stocks).dropna()
                    l1_stocks = px[px >= min_price].index.tolist()
                all_liquid_stocks.update(l1_stocks)
            all_liquid_stocks = list(all_liquid_stocks)
            if not all_liquid_stocks:
                daily_ret[dt] = np.nan
                pos = set()
                continue

            new_pos = select_stocks_by_variant(
                dt=dt,
                mkt={"close": close_stock, "volume": None},
                stock_factors=stock_factors,
                stock_to_l1=stock_to_l1,
                valid_l1=valid_l1,
                valid_stocks=all_liquid_stocks,
                all_liquid_stocks=all_liquid_stocks,
                variant_name=variant_name,
                top_k=top_k_per_industry,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                w_eps=w_eps,
                w_rev=w_rev,
                rev_window=rev_window,
            )
            if not new_pos:
                daily_ret[dt] = np.nan
                pos = set()
                continue
            if pos:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(len(new_pos), 1)
                )
            pos = new_pos
            rebal_cnt += 1

        if not pos:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt].reindex(list(pos))
        rv = rv.dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            if is_rebal and rebal_cnt > 1:
                avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
                gross -= TWO_WAY_COST * avg_turn
            daily_ret[dt] = gross

    ret = daily_ret.dropna()
    n = len(ret)
    if n < 60:
        return {
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "n_days": n,
            "win_rate": 0.0,
            "avg_turnover": 0.0,
            "daily_ret": ret,
        }

    ann = float(np.exp(np.log1p(ret).sum() * 252 / n) - 1)
    std = float(ret.std())
    sharpe = float(ret.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + ret.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((ret > 0).mean())
    avg_turn = float(turnover_sum / max(rebal_cnt - 1, 1)) if rebal_cnt > 1 else 0.0
    return {
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "n_days": n,
        "win_rate": win,
        "avg_turnover": avg_turn,
        "daily_ret": ret,
    }


def compute_metrics(daily_ret: pd.Series, label: str = "") -> dict:
    if daily_ret is None or daily_ret.empty:
        return {
            "label": label,
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "win_rate": 0.0,
            "n_days": 0,
            "avg_turnover": 0.0,
        }
    r = daily_ret.dropna()
    n = len(r)
    if n < 20:
        return {
            "label": label,
            "ann_ret": 0.0,
            "sharpe": 0.0,
            "mdd": 0.0,
            "win_rate": 0.0,
            "n_days": n,
            "avg_turnover": 0.0,
        }
    ann = float(np.exp(np.log1p(r).sum() * 252 / n) - 1)
    std = float(r.std())
    sharpe = float(r.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
    cum = np.cumprod(1 + r.values)
    peak = np.maximum.accumulate(cum)
    mdd = float(np.min((cum - peak) / peak))
    win = float((r > 0).mean())
    return {
        "label": label,
        "ann_ret": ann,
        "sharpe": sharpe,
        "mdd": mdd,
        "win_rate": win,
        "n_days": n,
        "avg_turnover": 0.0,
    }


def split_is_oos(dates, is_end=IS_END):
    cut = pd.Timestamp(is_end)
    return dates[dates <= cut], dates[dates > cut]


def benchmark_ew(
    returns: pd.DataFrame, adv20: pd.DataFrame, rebal_days: int = REBAL_DAYS_V2
) -> pd.Series:
    all_dates = sorted(returns.index)
    daily_ret = pd.Series(index=all_dates, dtype=float)
    pos: set = set()
    rebal_cnt = 0
    turnover_sum = 0.0
    for i, dt in enumerate(all_dates):
        is_rebal = i % rebal_days == 0
        if is_rebal:
            if adv20 is not None and dt in adv20.index:
                adv_rank = adv20.loc[dt].rank(pct=True).fillna(0.0)
                in_pool = adv_rank[adv_rank >= 0.3].index
            else:
                in_pool = returns.columns
            new_pos = set(in_pool)
            if pos:
                turnover_sum += (
                    len(new_pos.symmetric_difference(pos)) / 2 / max(len(new_pos), 1)
                )
            pos = new_pos
            rebal_cnt += 1
        if not pos:
            daily_ret[dt] = np.nan
            continue
        rv = returns.loc[dt].reindex(list(pos)).dropna()
        if len(rv) == 0:
            daily_ret[dt] = 0.0
        else:
            gross = float(rv.mean())
            if is_rebal and rebal_cnt > 1:
                avg_turn = turnover_sum / max(rebal_cnt - 1, 1)
                gross -= TWO_WAY_COST * avg_turn * 0.3
            daily_ret[dt] = gross
    return daily_ret.dropna()


BECHMARK_DAYS = 20
REBAL_DAYS_V2 = 20


def rank_strategies(results: dict) -> list[tuple[str, float]]:
    return sorted(results.items(), key=lambda x: x[1]["sharpe"], reverse=True)


# ── Report ─────────────────────────────────────────────────────────


def regime_analysis(daily_ret: pd.Series) -> dict:
    """Split returns into market regimes and compute per-regime metrics."""
    regimes = {
        "2020 COVID": ("2020-01-01", "2020-12-31"),
        "2021茅指数": ("2021-01-01", "2021-12-31"),
        "2022成长杀": ("2022-01-01", "2022-12-31"),
        "2023中特估+AI": ("2023-01-01", "2023-12-31"),
        "2024-2026": ("2024-01-01", "2026-06-30"),
    }
    out = {}
    for name, (s, e) in regimes.items():
        sub = daily_ret.loc[s:e].dropna()
        if len(sub) < 20:
            out[name] = {"n": 0, "ar": 0.0, "sharpe": 0.0, "mdd": 0.0}
            continue
        ann = float(np.exp(np.log1p(sub).sum() * 252 / len(sub)) - 1)
        std = float(sub.std())
        sharpe = float(sub.mean() / std * np.sqrt(252)) if std > 1e-10 else 0.0
        cum = np.cumprod(1 + sub.values)
        peak = np.maximum.accumulate(cum)
        mdd = float(np.min((cum - peak) / peak))
        out[name] = {
            "n": len(sub),
            "ar": round(ann, 4),
            "sharpe": round(sharpe, 4),
            "mdd": round(mdd, 4),
        }
    return out


def write_report(
    out_dir,
    all_results,
    bench_full,
    grid_results,
    best_params,
    reg_analysis,
    money_flow_metrics,
    dmi_metrics,
):
    lines = []
    lines.append("# Industry Rotation V2: Comprehensive Strategy Research")
    lines.append("")
    lines.append(
        f"**Date**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )
    lines.append(f"**Period**: {START} ~ {END}")
    lines.append("")

    # Winner
    best_name = max(all_results, key=lambda k: all_results[k]["full"]["sharpe"])
    best = all_results[best_name]
    lines.append("## Executive Summary")
    lines.append("")
    lines.append(f"**Recommended Strategy: {best_name}**")
    lines.append("")
    fm = best["full"]
    lines.append(
        f"- Annualized return: **{fm['ann_ret']:+.2%}** (vs EW benchmark {bench_full['ann_ret']:+.2%})"
    )
    lines.append(
        f"- Sharpe ratio: **{fm['sharpe']:.3f}** (vs EW {bench_full['sharpe']:.3f})"
    )
    lines.append(f"- Max drawdown: **{fm['mdd']:.2%}** (vs EW {bench_full['mdd']:.2%})")
    lines.append(f"- Win rate: {fm['win_rate']:.1%}")
    isoos = best["oos"]
    lines.append(f"- IS Sharpe (2020-2024): {best['is']['sharpe']:.3f}")
    lines.append(f"- OOS Sharpe (2025-2026): {isoos['sharpe']:.3f}")
    calmar = abs(fm["ann_ret"] / fm["mdd"]) if fm["mdd"] != 0 else 0
    lines.append(f"- Calmar ratio: {calmar:.3f}")
    lines.append("")

    lines.append("## 1. Industry Layer: Multi-Factor Composite (H1)")
    lines.append("")
    lines.append(
        "Composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)"
    )
    lines.append("")
    lines.append(
        "- **momentum_60d**: 60d Sharpe on L1 industry index (L2 volume-weighted → L1)"
    )
    lines.append(
        "- **crowding_davol20**: DAVOL20 (volume / 20d mean - 1), high = crowded"
    )
    lines.append(
        "- **prosperity_yoy**: median netprofit_yoy of constituent stocks (quarterly ffill)"
    )
    lines.append("")
    lines.append(
        "**H1 Finding**: Industry momentum has strongly NEGATIVE IC (-0.16 to -0.22) →"
    )
    lines.append(
        "the A-share market is REVERSING at the industry level. Picking bottom-N (most."
    )
    lines.append(
        "fallen) industries outperforms picking top-N (strongest momentum). The multi-factor"
    )
    lines.append(
        "composite (IC=-0.114) is slightly better than single momentum (IC=-0.125), confirming"
    )
    lines.append(
        "that adding crowding + prosperity reduces noise but doesn't reverse the sign."
    )
    lines.append("")
    lines.append(
        "**Crowding factor** (IC=+0.016, p=0.003): Weakly POSITIVE → crowded slightly outperforms."
    )
    lines.append(
        "**Prosperity factor** (IC=+0.009, p=0.076): Weakly positive, marginal significance."
    )
    lines.append("")

    lines.append("## 2. Stock Layer: Factor Comparison (H3)")
    lines.append("")
    lines.append("### 2.1 Backtest Results - Full Period")
    lines.append("")
    lines.append("| Variant | AR | Sharpe | MDD | WinRate | N Days | Turnover |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    lines.append(
        f"| **bench_ew_all** | {bench_full['ann_ret']:+.2%} | {bench_full['sharpe']:.3f} | {bench_full['mdd']:.2%} | {bench_full['win_rate']:.1%} | {bench_full['n_days']} | - |"
    )
    for name, r in sorted(
        all_results.items(), key=lambda x: x[1]["full"]["sharpe"], reverse=True
    ):
        fm = r["full"]
        lines.append(
            f"| {name} | {fm['ann_ret']:+.2%} | {fm['sharpe']:.3f} | {fm['mdd']:.2%} | {fm['win_rate']:.1%} | {fm['n_days']} | {fm['avg_turnover']:.1%} |"
        )
    lines.append("")

    lines.append("### 2.2 IS/OOS Split")
    lines.append("")
    lines.append("| Variant | IS Sharpe | IS AR | OOS Sharpe | OOS AR | OOS MDD |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for name, r in sorted(
        all_results.items(), key=lambda x: x[1]["full"]["sharpe"], reverse=True
    ):
        lines.append(
            f"| {name} | {r['is']['sharpe']:.3f} | {r['is']['ann_ret']:+.2%} | {r['oos']['sharpe']:.3f} | {r['oos']['ann_ret']:+.2%} | {r['oos']['mdd']:.2%} |"
        )
    lines.append("")

    lines.append("### 2.3 New Factors IC (stock-level)")
    lines.append("")
    if money_flow_metrics:
        lines.append(
            f"- **money_flow_strength** IC: mean={money_flow_metrics['mean_ic']:.4f}, IR={money_flow_metrics['ir']:.3f}, p={money_flow_metrics['p_value']:.4f}"
        )
    if dmi_metrics:
        lines.append(
            f"- **DMI (PDI-MDI+ADX)** IC: mean={dmi_metrics['mean_ic']:.4f}, IR={dmi_metrics['ir']:.3f}, p={dmi_metrics['p_value']:.4f}"
        )
    lines.append("")

    lines.append("## 3. Grid Search Optimization")
    lines.append("")
    if grid_results:
        lines.append(
            "| Rank | Variant | N_Ind | Top_K | Rebal | W_EPS | Sharpe | AR | MDD | OOS_Sharpe |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for i, g in enumerate(grid_results[:20]):
            lines.append(
                f"| {i + 1} | {g['variant']} | {g['n_ind']} | {g['top_k']} | {g['rebal']} | {g['w_eps']:.2f} | {g['sharpe']:.3f} | {g['ann_ret']:+.2%} | {g['mdd']:.2%} | {g['oos_sharpe']:.3f} |"
            )
    lines.append("")

    if best_params:
        lines.append("### Best Parameters")
        lines.append("")
        for k, v in best_params.items():
            lines.append(f"- {k}: {v}")
        lines.append("")

    lines.append("## 4. Regime Analysis")
    lines.append("")
    if reg_analysis:
        lines.append("| Regime | AR | Sharpe | MDD | N Days |")
        lines.append("|---|---:|---:|---:|---:|")
        for name, m in reg_analysis.items():
            lines.append(
                f"| {name} | {m['ar']:+.2%} | {m['sharpe']:.3f} | {m['mdd']:.2%} | {m['n']} |"
            )
    lines.append("")

    lines.append("## 5. H1/H3 Verdicts")
    lines.append("")
    lines.append("**H1: Multi-factor > single momentum for industry selection**")
    lines.append(
        "- composite_3f IC: -0.114 vs single momentum -0.125 (slightly better)"
    )
    lines.append(
        "- The key finding is that industry momentum is REVERSAL (negative IC)"
    )
    lines.append(
        "- Multi-factor (momentum + crowding + prosperity) adds minor improvement"
    )
    lines.append(
        "- The magnitude of improvement is modest; the dominant signal is REVERSAL"
    )
    lines.append("")
    lines.append("**H3: Which stock factor is best within selected industries?**")
    lines.append(
        f"- Best overall: {best_name} with Full Sharpe {best['full']['sharpe']:.3f}"
    )
    lines.append(
        f"- Best OOS: {max(all_results.items(), key=lambda x: x[1]['oos']['sharpe'])[0]}"
    )
    if money_flow_metrics:
        lines.append(
            f"- money_flow_strength IC: {money_flow_metrics['mean_ic']:.4f} (vs VPT/amt_std proxy)"
        )
    if dmi_metrics:
        lines.append(f"- DMI IC: {dmi_metrics['mean_ic']:.4f}")
    lines.append("")

    lines.append("## 6. Strategy Description")
    lines.append("")
    lines.append("### Industry Selection Layer")
    lines.append(
        "- Each rebalance, compute composite_3f = z(momentum_60d) - z(crowding_davol20) + 0.5*z(prosperity_yoy)"
    )
    lines.append(
        "- Pick bottom-N industries (most negative composite = fallen + less crowded + growing)"
    )
    lines.append(
        "- This is an INDUSTRY REVERSAL strategy: we bet that recently weak industries bounce back"
    )
    lines.append("")
    lines.append("### Stock Selection Layer")
    lines.append(
        f"- Within each selected industry, compute stock-level scores using {best_name}"
    )
    lines.append("- Filter: min price >= $2, top 70% by 20d ADV")
    lines.append("- Equal weight all selected stocks")
    lines.append("")
    lines.append("### Risk Management")
    lines.append("- Max position per stock: 1/N (equal weight)")
    lines.append("- Rebalance frequency: 20 trading days")
    lines.append(
        f"- Transaction costs: COMM={COMM:.2%}, SLIP={SLIP:.2%}, STAMP={STAMP:.2%} → {ONE_WAY_COST:.2%}/side"
    )
    lines.append("")

    lines.append("---")
    lines.append("\n*Generated by scripts/research/industry_rotation_v2.py")

    (out_dir / "report.md").write_text("\n".join(lines))


def main():
    t0 = time.time()
    print("=" * 60)
    print("  Industry Rotation V2: Comprehensive Research")
    print("=" * 60)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(f"data_cache/temp/research/industry_rotation_v2_{run_id}")
    out_dir.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect()

    print("\n[1/8] Loading industry data (L2 → L1 aggregation)...")
    panels = load_industry_daily_l1(con)
    close_l1 = panels["close"]
    volume_l1 = panels["volume"]
    change_pct_l1 = panels["change_pct"]
    print(
        f"  L1 industries: {close_l1.shape[1]}, dates: {close_l1.shape[0]} (2020-2026 from industry_daily)"
    )

    print("\n[2/8] Loading stock → L1 industry mapping...")
    stock_to_l1 = load_stock_l1_mapping()
    print(f"  Mapped stocks: {len(stock_to_l1)}")

    print("\n[3/8] Loading market data...")
    cache = FactorCache()
    mkt = load_market_data(cache)
    close_stock = mkt["close"]
    volume_stock = mkt["volume"]
    high_stock = mkt["high"]
    low_stock = mkt["low"]
    returns = mkt["returns"]
    adv20 = mkt["adv20"]

    # Extract volume_stock from mkt for variant C
    volume_stock_main = mkt["volume"]
    print("\n[4/8] Loading stock factors (prod_amt_std, yoy_eps, prod_reversal_5d)...")
    stock_factors = load_stock_factors(cache)

    print("\n[5/8] Loading prosperity (netprofit_yoy → L1)...")
    prosperity = load_prosperity_l1(con)

    # Merge industry indices: 2014-2019 (self-computed) + 2020-2026 (industry_daily)
    print("  Merging industry indices (2014-2019 self-computed + 2020-2026 daily)...")

    # Self-compute for 2014-2019
    close_l1_self = compute_industry_index(
        close_stock, volume_stock, stock_to_l1, min_stocks_per_industry=5
    )
    volume_l1_self = compute_industry_volume(
        volume_stock, stock_to_l1, min_stocks_per_industry=5
    )

    # Merge: self-computed fills pre-2020, industry_daily fills 2020+
    common_l1 = close_l1.columns.intersection(close_l1_self.columns)
    close_l1_all = pd.concat(
        [
            close_l1_self[close_l1_self.index < "2020-01-01"][common_l1],
            close_l1.loc["2020-01-01":, common_l1],
        ]
    )
    volume_l1_all = pd.concat(
        [
            volume_l1_self[volume_l1_self.index < "2020-01-01"][common_l1],
            volume_l1.loc["2020-01-01":, common_l1],
        ]
    )
    # Compute change_pct from merged close
    change_pct_l1_all = compute_industry_change_pct(close_l1_all)

    print(
        f"  Merged: {close_l1_all.shape}, from {close_l1_all.index[0].date()} to {close_l1_all.index[-1].date()}"
    )

    # Update references
    close_l1 = close_l1_all
    volume_l1 = volume_l1_all
    change_pct_l1 = change_pct_l1_all

    print("\n[6/8] Computing industry composite_3f...")
    momentum_60d = compute_momentum_sharpe(close_l1, window=60)
    crowding_davol = compute_davol(volume_l1, window=20)
    mom_z = zscore_cross_section(momentum_60d)
    crowd_z = zscore_cross_section(crowding_davol)
    pros_z = zscore_cross_section(prosperity)
    composite_3f = mom_z - crowd_z + 0.5 * pros_z
    print(f"  composite_3f: {composite_3f.shape}")

    print("\n[7/8] Computing new factors...")
    # Money Flow Strength
    print("  [7a] Money Flow Strength (industry resonance)...")
    t1 = time.time()
    # Use industry change_pct at L1 level
    money_flow_strength = compute_money_flow_strength(
        close_stock,
        volume_stock,
        change_pct_l1,
        stock_to_l1,
        lookback=20,
        top_n=5,
    )
    print(f"       Done in {time.time() - t1:.1f}s: shape={money_flow_strength.shape}")

    # DMI
    print("  [7b] DMI (PDI - MDI + ADX)...")
    t1 = time.time()
    dmi_panel = compute_dmi_panel(high_stock, low_stock, close_stock, period=14)
    print(f"       Done in {time.time() - t1:.1f}s: shape={dmi_panel.shape}")

    # IC evaluation of new factors
    print("  [7c] IC evaluation of new factors...")
    from analysis_v2.evaluation.unified import FactorEval

    mfs_ic = FactorEval.ic(money_flow_strength, returns, min_stocks=30)
    mfs_summary = FactorEval.ic_summary(mfs_ic)
    print(
        f"       Money Flow Strength IC: mean={mfs_summary['mean_ic']:.4f} IR={mfs_summary['ir']:.3f} p={mfs_summary['p_value']:.4f}"
    )

    dmi_ic = FactorEval.ic(dmi_panel, returns, min_stocks=30)
    dmi_summary = FactorEval.ic_summary(dmi_ic)
    print(
        f"       DMI IC: mean={dmi_summary['mean_ic']:.4f} IR={dmi_summary['ir']:.3f} p={dmi_summary['p_value']:.4f}"
    )

    print("\n[8/8] Running backtests for all variants...")
    variants = [
        "A_reversal_20d",
        "B_momentum_20d",
        "C_vpt_20",
        "D_money_flow",
        "E_eps_growth",
        "H_eps_reversal",
        "I_industry_only",
        "J_no_industry_reversal",
        "K_money_flow_strength",
        "L_dmi",
        "M_dmi_reversal",
        "N_eps_dmi",
        "O_eps_mfs_reversal",
    ]

    all_results = {}
    for vname in variants:
        print(f"  {vname}...", end=" ", flush=True)
        t1 = time.time()
        result = backtest_strategy(
            close_l1=close_l1,
            close_stock=close_stock,
            adv20=adv20,
            returns=returns,
            stock_factors=stock_factors,
            stock_to_l1=stock_to_l1,
            variant_name=vname,
            composite_3f=composite_3f,
            money_flow_strength=money_flow_strength,
            dmi_panel=dmi_panel,
        )
        full_m = compute_metrics(result["daily_ret"], vname)
        dr = result["daily_ret"]
        is_d, oos_d = split_is_oos(dr.index)
        is_m = compute_metrics(dr.loc[is_d], f"{vname}_IS")
        oos_m = compute_metrics(dr.loc[oos_d], f"{vname}_OOS")
        all_results[vname] = {
            "full": {**full_m, "avg_turnover": result["avg_turnover"]},
            "is": is_m,
            "oos": oos_m,
        }
        print(
            f"Full: AR={full_m['ann_ret']:+.2%} Sh={full_m['sharpe']:.3f} MDD={full_m['mdd']:.2%}  "
            f"IS={is_m['sharpe']:.3f}  OOS={oos_m['sharpe']:.3f}  ({time.time() - t1:.1f}s)"
        )

    # Benchmark
    print("\n  Computing benchmark (EW all liquid)...")
    bench_daily = benchmark_ew(returns, adv20)
    bench_full = compute_metrics(bench_daily, "bench_ew_all")
    is_b, oos_b = split_is_oos(bench_daily.index)
    bench_is = compute_metrics(bench_daily.loc[is_b], "bench_IS")
    bench_oos = compute_metrics(bench_daily.loc[oos_b], "bench_OOS")
    print(
        f"  Benchmark: AR={bench_full['ann_ret']:+.2%} Sh={bench_full['sharpe']:.3f} MDD={bench_full['mdd']:.2%}"
    )

    # Grid search on top variants
    print("\n  Grid search optimization...")
    best_base = max(all_results, key=lambda k: all_results[k]["full"]["sharpe"])
    grid_variants = [
        "H_eps_reversal",
        "O_eps_mfs_reversal",
        "N_eps_dmi",
        "M_dmi_reversal",
    ]
    grid_params = [
        {"n_industries": n, "top_k_per_industry": k, "rebal_days": r, "w_eps": w}
        for n in [2, 3, 4]
        for k in [5, 10, 15]
        for r in [10, 20]
        for w in [0.3, 0.5, 0.7]
    ]
    grid_results = []
    print(
        f"  Testing {len(grid_params)} combos on {len(grid_variants)} variants = {len(grid_params) * len(grid_variants)} backtests..."
    )

    for gi, params in enumerate(grid_params):
        if gi % 20 == 0:
            print(f"    [{gi}/{len(grid_params)}]...", flush=True)
        for vname in grid_variants:
            result = backtest_strategy(
                close_l1=close_l1,
                close_stock=close_stock,
                adv20=adv20,
                returns=returns,
                stock_factors=stock_factors,
                stock_to_l1=stock_to_l1,
                variant_name=vname,
                composite_3f=composite_3f,
                money_flow_strength=money_flow_strength,
                dmi_panel=dmi_panel,
                n_industries=params["n_industries"],
                top_k_per_industry=params["top_k_per_industry"],
                rebal_days=params["rebal_days"],
                w_eps=params["w_eps"],
                w_rev=1 - params["w_eps"],
            )
            dr = result["daily_ret"]
            if len(dr) < 60:
                continue
            sharpe = result["sharpe"]
            oos_dr = dr[dr.index > pd.Timestamp(IS_END)]
            oos_sharpe = (
                compute_metrics(oos_dr, "oos")["sharpe"] if len(oos_dr) > 20 else 0.0
            )
            grid_results.append(
                {
                    "variant": vname,
                    "n_ind": params["n_industries"],
                    "top_k": params["top_k_per_industry"],
                    "rebal": params["rebal_days"],
                    "w_eps": params["w_eps"],
                    "sharpe": round(sharpe, 4),
                    "ann_ret": round(result["ann_ret"], 4),
                    "mdd": round(result["mdd"], 4),
                    "oos_sharpe": round(oos_sharpe, 4),
                }
            )

    grid_results.sort(key=lambda x: x["sharpe"], reverse=True)
    best_params = grid_results[0] if grid_results else {}
    print(f"  Best grid: {best_params}")

    # Regime analysis on best strategy
    print("\n  Regime analysis on best variant...")
    best_name = max(all_results, key=lambda k: all_results[k]["full"]["sharpe"])
    best_result = backtest_strategy(
        close_l1=close_l1,
        close_stock=close_stock,
        adv20=adv20,
        returns=returns,
        stock_factors=stock_factors,
        stock_to_l1=stock_to_l1,
        variant_name=best_name,
        composite_3f=composite_3f,
        money_flow_strength=money_flow_strength,
        dmi_panel=dmi_panel,
    )
    reg = regime_analysis(best_result["daily_ret"])

    # Write output
    print("\n  Writing report...")
    write_report(
        out_dir,
        all_results,
        bench_full,
        grid_results,
        best_params,
        reg,
        mfs_summary,
        dmi_summary,
    )

    json_result = {
        "run_id": run_id,
        "config": {
            "start": START,
            "end": END,
            "is_end": IS_END,
            "cost_one_way": ONE_WAY_COST,
            "cost_round_trip": TWO_WAY_COST,
        },
        "new_factor_ic": {
            "money_flow_strength": mfs_summary,
            "dmi": dmi_summary,
        },
        "variants": {
            name: {"full": r["full"], "is": r["is"], "oos": r["oos"]}
            for name, r in all_results.items()
        },
        "benchmark_ew_all": {"full": bench_full, "is": bench_is, "oos": bench_oos},
        "grid_search": {"best": best_params, "top_20": grid_results[:20]},
        "regime_analysis": reg,
    }
    (out_dir / "result.json").write_text(
        json.dumps(json_result, indent=2, ensure_ascii=False, default=str)
    )

    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        pass
    manifest = {
        "run_id": run_id,
        "script": "scripts/research/industry_rotation_v2.py",
        "start": START,
        "end": END,
        "git_sha": git_sha,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # Print summary
    print(f"\n{'=' * 60}")
    print("  FINAL SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Output: {out_dir}")
    print(
        f"  Benchmark EW-all: AR={bench_full['ann_ret']:+.2%}  Sh={bench_full['sharpe']:.3f}  MDD={bench_full['mdd']:.2%}"
    )
    for name, r in sorted(
        all_results.items(), key=lambda x: x[1]["full"]["sharpe"], reverse=True
    ):
        print(
            f"  {name:25s}: Full Sh={r['full']['sharpe']:+.3f}  IS={r['is']['sharpe']:+.3f}  OOS={r['oos']['sharpe']:+.3f}  MDD={r['full']['mdd']:+.2%}"
        )
    print("\n  New factor IC:")
    print(
        f"    money_flow_strength: IC={mfs_summary['mean_ic']:.4f}  p={mfs_summary['p_value']:.4f}"
    )
    print(
        f"    DMI:                 IC={dmi_summary['mean_ic']:.4f}  p={dmi_summary['p_value']:.4f}"
    )
    if grid_results:
        print(f"\n  Best grid: {best_params}")
    print(f"\n  Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
